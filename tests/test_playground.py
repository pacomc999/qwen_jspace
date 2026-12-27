"""Checks the playground's engine and server with a tiny made-up lens. No model, a few seconds.

    .venv/Scripts/python tests/test_playground.py
"""

import json
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import playground_engine as engine
import playground_ui as ui
from play import Lens

N_WORDS, D, WIDTH, LAYERS, PROMPT = 9000, 12, 48, [0, 1, 2], 6
rng = np.random.default_rng(1)


def made_up_lens():
    lens = Lens.__new__(Lens)
    lens.layers, lens.gamma, lens.eps, lens.mixer = LAYERS, None, 1e-6, None
    lens._jacobians = rng.normal(size=(3, D, WIDTH)).astype(np.float16)
    lens.unembed = rng.normal(size=(N_WORDS, D)).astype(np.float16)
    return lens


lens = made_up_lens()
states = {l: rng.normal(size=(1 if l == 2 else PROMPT, WIDTH)).astype(np.float32) for l in LAYERS}
where = np.arange(PROMPT)


def an_edit(kind, tokens, strength=1.0, positions=None, writing=False, first=0, last=1):
    return dict(kind=kind, tokens=tokens, strength=strength, positions=positions, writing=writing, first=first, last=last)


def apply(edit, layer=0, h=None, positions=where, top_ids=None):
    return engine.build_edits(lens, [edit], states, top_ids or {})[layer](states[layer] if h is None else h, positions)


def check_reading():
    """The slices give the same top words and places as one big product. The last layer has one row."""
    rows, cells = engine.lens_rows(lens, states)
    assert len(cells) == 2 * PROMPT + 1 and cells[-1] == (2, PROMPT - 1)
    scores = rows @ lens.unembed.astype(np.float32).T
    ids, stands_out = engine.top_words(lens, rows, 12, lambda share: None)
    assert (ids == np.argsort(-scores, axis=1)[:, :12]).all()
    expected = (scores.max(1) - scores.mean(1)) / scores.std(1)
    assert np.allclose(stands_out[:, 0], expected, atol=1e-3)
    places = engine.best_place(lens, rows, [5, 8000], lambda share: None)
    assert (places == (scores > scores[:, [5, 8000]].max(1, keepdims=True) + 1e-3).sum(1) + 1).all()


def check_edits():
    h = states[0]
    amounts = lambda x, words: x @ np.linalg.pinv(np.stack([lens.concept(0, w) for w in words], axis=1)).T

    swapped = apply(an_edit("swap", [3, 4]))
    assert np.allclose(amounts(swapped, [3, 4])[1:], amounts(h, [4, 3])[1:][:, [0, 1]], atol=1e-3)
    removed = apply(an_edit("remove", [3, 4]))
    assert np.allclose(removed[1:] @ lens.concept(0, 3), 0, atol=1e-4)
    added = apply(an_edit("add", [3], 0.5))
    assert np.allclose(np.linalg.norm(added - h, axis=1)[1:], 0.5 * np.linalg.norm(h, axis=1)[1:], rtol=1e-3)

    # clear: every place loses its own words
    top_ids = {(0, p): np.array([10 * p + 1, 10 * p + 2, 10 * p + 3]) for p in where}
    cleared = apply(an_edit("clear", [], 2), top_ids=top_ids)
    for p in where[1:]:
        assert abs(cleared[p] @ lens.concept(0, 10 * p + 2)) < 1e-4 < abs(cleared[p] @ lens.concept(0, 10 * p + 3))

    for new in (swapped, removed, added, cleared):
        assert (new[0] == h[0]).all(), "the first token must never change"


def check_places():
    """Only the chosen words change; new words only when asked."""
    h = states[0]
    changed = (apply(an_edit("add", [3], positions=[0, 2, 4])) != h).any(1)
    assert changed.tolist() == [False, False, True, False, True, False]
    new_word, at = h[:1], np.array([PROMPT + 3])
    assert (apply(an_edit("add", [3]), h=new_word, positions=at) == new_word).all()
    assert (apply(an_edit("add", [3], writing=True), h=new_word, positions=at) != new_word).any()
    # the last layer hands over the final prompt word alone
    last = apply(an_edit("swap", [3, 4], last=2), layer=2, h=states[2], positions=np.array([PROMPT - 1]))
    assert last.shape == states[2].shape and (last != states[2]).any()
    # what we remember is the state before and after the whole edit
    before, after = {}, {}
    edits = engine.remember_states(engine.build_edits(lens, [an_edit("add", [3])], states, {}), before, after)
    out = edits[0](h, where)
    assert (before[0] == h).all() and (after[0] == out).all()


def check_messages():
    bad = [an_edit("swap", [3]), an_edit("swap", [3, 3]), an_edit("remove", []), an_edit("add", [N_WORDS]),
           an_edit("clear", [], 99), an_edit("add", [3], positions=[0]), an_edit("add", [3], first=2, last=1), an_edit("x", [])]
    for edit in bad:
        try:
            engine.check_edits([edit], lens, PROMPT)
        except engine.PlaygroundError:
            continue
        raise AssertionError(f"accepted {edit}")
    engine.check_edits([an_edit("swap", [3, 4])], lens, PROMPT)


def check_server():
    """The page is served; requests without our header or for another host are refused."""
    server = ui.Server(("127.0.0.1", 0), None)
    port = server.server_address[1]
    server.RequestHandlerClass = ui.make_handler(ui.App(), port)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def request(path, data=None, **headers):
        asked = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data, {k.replace("_", "-"): v for k, v in headers.items()})
        try:
            with urllib.request.urlopen(asked) as reply:
                return reply.status, reply.read()
        except urllib.error.HTTPError as problem:
            return problem.code, problem.read()
    assert request("/")[0] == request("/app.js")[0] == request("/style.css")[0] == 200
    assert request("/../playground_ui.py")[0] == 404
    assert request("/", Host="evil.example")[0] == 403 or request("/", Host="evil.example")[0] == 404
    assert request("/api/state", b"{}")[0] == 403
    status, body = request("/api/state", b"{}", X_Playground="1")
    assert status == 200 and json.loads(body)["model"] is None
    status, body = request("/api/word", b'{"text": "cat"}', X_Playground="1")
    assert status == 400 and "loading" in json.loads(body)["error"]
    server.shutdown()


if __name__ == "__main__":
    for check in (check_reading, check_edits, check_places, check_messages, check_server):
        check()
        print("ok ", check.__name__)
