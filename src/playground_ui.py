"""The J-space playground as a page in the browser: no code needed.

    python src/playground_ui.py            then open http://127.0.0.1:8770
    (or double click laptop/start_playground.cmd)

You see which word the lens reads at every layer and every prompt word, click words to remove,
swap or add them, and compare the answers. The page is in src/playground_page/, the work is done
in playground_engine.py. Everything stays on this computer: the server only answers this computer.
"""

import argparse
import json
import os
import subprocess
import sys
import threading
import time
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from play import MODELS
from playground_engine import MAX_NEW, Playground, PlaygroundError, Stopped, build_prompt

PAGE = Path(__file__).resolve().parent / "playground_page"
FILES = {"/": ("index.html", "text/html"), "/style.css": ("style.css", "text/css"),
         "/app.js": ("app.js", "text/javascript"), "/tutorial.js": ("tutorial.js", "text/javascript")}
NAMES = {"qwen4": "Qwen 4 (35B, slower)", "4b": "Qwen 3.5 (4B, faster)"}

# Another model needs a fresh program. The server then ends with one of these codes, and the
# starter (main) starts it again with that model.
RESTART_CODES = {model: 40 + i for i, model in enumerate(NAMES)}


class Job:
    """One piece of work in the background. The page asks for its state a few times per second."""

    def __init__(self, number, kind):
        self.number, self.kind = number, kind
        self.status, self.stage, self.progress, self.error = "running", "Starting", None, None
        self.texts, self.maps, self.next_words, self.change, self.ranks = {}, [], [], None, None
        self.stop = False

    def check(self):
        if self.stop:
            raise Stopped()

    def advance(self, share):
        """Note how far a long step is, and stop here if the user asked for it."""
        self.check()
        self.progress = share

    def view(self):
        return {k: v for k, v in vars(self).items() if k != "stop"}


class App:
    """The playground plus the one job that may run at a time."""

    def __init__(self):
        self.playground, self.job, self.lock, self.pieces = Playground(), None, threading.Lock(), []

    def start(self, kind, work):
        with self.lock:
            if self.job and self.job.status == "running":
                raise PlaygroundError("Qwen is still busy. Wait a moment or press Stop.")
            self.job = job = Job(self.job.number + 1 if self.job else 1, kind)

        def run():
            try:
                work(job)
                job.status = "done"
            except Stopped:
                job.status = "stopped"
            except PlaygroundError as problem:
                job.error, job.status = str(problem), "error"
            except Exception as problem:
                traceback.print_exc()
                job.error, job.status = f"Something went wrong: {problem}", "error"
        threading.Thread(target=run, daemon=True).start()
        return {"job": job.number}

    def need_model(self):
        busy_loading = self.job and self.job.kind == "load" and self.job.status == "running"
        if self.playground.session is None or busy_loading:
            raise PlaygroundError("The model is still loading.")

    # ---- What the page can ask for ----

    def state(self, _):
        p = self.playground
        ready = p.lens is not None and p.model is not None
        return {"model": p.model, "models": [{"id": m, "name": NAMES[m], "here": MODELS[m]["gguf"].exists()} for m in NAMES],
                "layers": p.lens.layers if ready else [], "pieces": self.pieces,
                "job": self.job.view() if self.job else None}

    def load(self, data):
        if data["model"] not in MODELS:
            raise PlaygroundError("Unknown model.")
        if self.playground.model == data["model"]:
            return {}
        if self.job:                       # a model was loaded before: start afresh with the other one
            if self.job.status == "running":
                raise PlaygroundError("Qwen is still busy. Wait a moment or press Stop.")
            threading.Timer(0.3, os._exit, [RESTART_CODES[data["model"]]]).start()
            return {"restarting": True}

        def work(job):
            job.stage = "Loading the model"
            self.pieces = []
            self.playground.load(data["model"])
        return self.start("load", work)

    def run(self, data):
        self.need_model()
        prompt = build_prompt(data["text"], data["mode"], data.get("opening", ""))
        new = min(max(int(data["new"]), 1), MAX_NEW)
        edits = [dict(kind=e["kind"], tokens=[int(t) for t in e["tokens"]], first=int(e["first"]), last=int(e["last"]),
                      strength=float(e["strength"]), writing=bool(e["writing"]),
                      positions=None if e["positions"] is None else [int(p) for p in e["positions"]])
                 for e in data["edits"]]

        def work(job):
            self.pieces = self.playground.pieces(prompt)
            self.playground.run(prompt, edits, new, bool(data.get("control")), job)
        return self.start("run", work)

    def trace(self, data):
        self.need_model()
        return self.start("trace", lambda job: self.playground.trace([int(t) for t in data["tokens"]], job))

    def word(self, data):
        self.need_model()
        return self.playground.find_word(data["text"], data.get("token"))

    def map(self, data):
        return self.playground.maps.get(data["name"], [])

    def stop(self, _):
        if self.job:
            self.job.stop = True
        return {}


def make_handler(app, port):
    hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}

    class Handler(BaseHTTPRequestHandler):
        def reply(self, status, body, kind="application/json"):
            self.send_response(status)
            self.send_header("Content-Type", f"{kind}; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.headers.get("Host") not in hosts or self.path not in FILES:
                return self.reply(404, b"not found", "text/plain")
            name, kind = FILES[self.path]
            self.reply(200, (PAGE / name).read_bytes(), kind)

        def do_POST(self):
            # Other websites cannot send this header, so they cannot use the playground
            if self.headers.get("Host") not in hosts or self.headers.get("X-Playground") != "1":
                return self.reply(403, b"{}")
            actions = {f"/api/{n}": getattr(app, n) for n in ("state", "load", "run", "trace", "word", "map", "stop")}
            try:
                data = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
                if self.path not in actions:
                    return self.reply(404, b"{}")
                status, answer = 200, actions[self.path](data)
            except PlaygroundError as problem:
                status, answer = 400, {"error": str(problem)}
            except (KeyError, ValueError, TypeError) as problem:
                status, answer = 400, {"error": f"The page sent something unexpected: {problem!r}"}
            self.reply(status, json.dumps(answer).encode())

        def log_message(self, *_):       # keep the window quiet
            pass
    return Handler


class Server(ThreadingHTTPServer):
    allow_reuse_address = False       # on Windows, True would let two playgrounds share one port
    daemon_threads = True


def open_server(app, port, patience):
    """The server, or None if the port stays taken. After a restart the port may need a moment."""
    for _ in range(patience):
        try:
            return Server(("127.0.0.1", port), make_handler(app, port))
        except OSError:
            time.sleep(0.5)
    return None


def serve(args):
    """One program with one model."""
    app, address = App(), f"http://127.0.0.1:{args.port}"
    server = open_server(app, args.port, patience=20 if args.restarted else 1)
    if server is None:
        print(f"The playground seems to be running already: {address}")
    else:
        app.load({"model": args.model})
        print(f"J-space playground: {address} ({NAMES[args.model]})\nClose this window to stop it.", flush=True)
    if not args.no_browser and not args.restarted:
        webbrowser.open(address)
    if server:
        server.serve_forever()


def keep_serving(options, model):
    """Start the server program, and start it again whenever the page asks for another model."""
    models = {code: name for name, code in RESTART_CODES.items()}
    restarted = []
    while model:
        command = [sys.executable, __file__, *options, "--model", model, "--serve", *restarted]
        model, restarted = models.get(subprocess.run(command).returncode), ["--restarted"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=NAMES, default="qwen4")
    parser.add_argument("--port", type=int, default=8770)
    parser.add_argument("--no-browser", action="store_true", help="do not open the page")
    parser.add_argument("--serve", action="store_true", help=argparse.SUPPRESS)        # used by keep_serving
    parser.add_argument("--restarted", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.serve:
        return serve(args)
    options = ["--port", str(args.port)] + ["--no-browser"] * args.no_browser
    try:
        keep_serving(options, args.model)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
