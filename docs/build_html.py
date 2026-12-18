"""Turn the docs (report.md, model_anatomy.md) into HTML pages (easier to read in a browser).

    .venv/Scripts/python docs/build_html.py
"""

import pathlib

import markdown

HERE = pathlib.Path(__file__).parent

# --- Simple, readable page style ---
STYLE = """
body { font-family: Georgia, serif; max-width: 46rem; margin: 3rem auto; padding: 0 1rem;
       line-height: 1.6; color: #222; background: #fdfcf9; }
h1, h2, h3 { font-family: Helvetica, Arial, sans-serif; color: #1a3a5c; }
h1 { font-size: 1.9rem; border-bottom: 3px solid #1a3a5c; padding-bottom: .4rem; }
h2 { margin-top: 2.5rem; border-bottom: 1px solid #ccd; padding-bottom: .2rem; }
table { border-collapse: collapse; margin: 1rem 0; font-size: .92rem; width: 100%; }
th, td { border: 1px solid #ccd; padding: .35rem .6rem; text-align: left; vertical-align: top; }
th { background: #eef2f7; }
code { background: #f0f0ec; padding: .1rem .3rem; border-radius: 3px; font-size: .9em; }
pre { background: #f0f0ec; padding: .8rem 1rem; overflow-x: auto; border-radius: 4px; }
pre code { background: none; padding: 0; }
hr { border: none; border-top: 1px solid #ccd; margin: 2.5rem 0; }
"""


PAGES = {"report": "J-space of Qwen 4: plan and theory",
         "model_anatomy": "Inside Qwen3.5-4B: what the layers are"}


def build(name, title):
    """docs/<name>.md -> docs/<name>.html"""
    text = (HERE / f"{name}.md").read_text(encoding="utf-8")
    body = markdown.markdown(text, extensions=["tables", "fenced_code"])
    page = (
        "<!DOCTYPE html><html><head><meta charset='utf-8'>"
        f"<title>{title}</title>"
        f"<style>{STYLE}</style></head><body>{body}</body></html>"
    )
    (HERE / f"{name}.html").write_text(page, encoding="utf-8")
    print(f"wrote docs/{name}.html")


def main():
    for name, title in PAGES.items():
        build(name, title)


if __name__ == "__main__":
    main()
