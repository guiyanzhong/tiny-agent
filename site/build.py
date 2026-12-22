"""Render markdown docs into docs/*.html using the site template.
A maintainer tool, not a build chain: run it when docs change, commit the output.
Usage: python3 site/build.py   (needs: pip install markdown)
"""
import html
import pathlib

import markdown as mdlib

SITE = pathlib.Path(__file__).parent
ROOT = SITE.parent

TEMPLATE = """<!DOCTYPE html>
<html lang="en"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title} — tiny-agent docs</title>
<link rel="canonical" href="{canonical}">
<meta property="og:type" content="website">
<meta property="og:site_name" content="tiny-agent">
<meta property="og:title" content="tiny-agent — a tiny agent harness designed for tight context budgets">
<meta property="og:description" content="One process, one session, one agent loop. A tiny local-first coding agent harness for tight context budgets: append-only conversation, aggressive truncation, files as memory, CLI-first.">
<meta property="og:url" content="{canonical}">
<meta property="og:image" content="https://tiny-agent.dev/assets/og-image.png">
<meta property="og:image:width" content="1200">
<meta property="og:image:height" content="630">
<meta name="twitter:card" content="summary_large_image">
<meta name="twitter:title" content="tiny-agent — a tiny agent harness designed for tight context budgets">
<meta name="twitter:description" content="One process, one session, one agent loop. A tiny local-first coding agent harness for tight context budgets: append-only conversation, aggressive truncation, files as memory, CLI-first.">
<meta name="twitter:image" content="https://tiny-agent.dev/assets/og-image.png">
<link rel="icon" type="image/png" sizes="48x48" href="/favicon-48.png">
<link rel="icon" type="image/png" sizes="192x192" href="/favicon-192.png">
<link rel="icon" type="image/png" sizes="32x32" href="/favicon-32.png">
<link rel="icon" href="/favicon.svg" type="image/svg+xml">
<link rel="apple-touch-icon" href="/apple-touch-icon.png">
<link rel="stylesheet" href="../style.css">
</head><body class="docpage">
<nav class="topnav"><a href="../index.html" class="brand">tiny-agent</a>
<span class="navlinks"><a href="../index.html">home</a><a href="index.html">docs</a>
<a href="https://github.com/guiyanzhong/tiny-agent">github</a></span></nav>
<main class="doc">{body}</main>
<footer>tiny-agent — a tiny local-first agent harness · Apache-2.0 licensed</footer>
</body></html>"""

SOURCES = [
    ("README.md", "quickstart.html", "Quickstart"),
    ("AGENTS.md", "development.html", "Development guide"),
]

def main():
    links = []
    for src, out, title in SOURCES:
        text = (ROOT / src).read_text(encoding="utf-8")
        body = mdlib.markdown(text, extensions=["fenced_code", "tables"])
        (SITE / "docs" / out).write_text(
            TEMPLATE.format(title=html.escape(title), body=body,
                            canonical=f"https://tiny-agent.dev/docs/{out.removesuffix('.html')}"), encoding="utf-8")
        links.append(f'<li><a href="{out}">{html.escape(title)}</a></li>')
        print(f"rendered {out}")
    idx = TEMPLATE.format(title="index",
        body=f"<h1>Documentation</h1><ul>{''.join(links)}</ul>",
        canonical="https://tiny-agent.dev/docs/")
    (SITE / "docs" / "index.html").write_text(idx, encoding="utf-8")
    print("rendered index.html")

if __name__ == "__main__":
    main()
