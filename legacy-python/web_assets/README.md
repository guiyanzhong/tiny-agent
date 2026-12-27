# web_assets — vendored front-end libraries for rich rendering

Bundled locally so the web UI works offline; loaded on demand only
(the UI pulls these bytes solely when a message actually contains math or a mermaid block):

- `katex/` — KaTeX 0.18.1 (katex.min.js, katex.min.css, contrib/auto-render.min.js,
  fonts/*.woff2). Code: MIT license (see `katex/LICENSE`), https://katex.org.
  Fonts: licensed under the SIL Open Font License 1.1 per upstream
  (https://github.com/KaTeX/KaTeX — redistribution with the library is permitted).
- `mermaid/mermaid.min.js` — mermaid 11.16.0 IIFE build. MIT license
  (see `mermaid/LICENSE`), https://mermaid.js.org

Served by `/api/assets/{path}` (restricted to this directory against path traversal).
To upgrade, copy the dist files from the upstream package and bump the versions above;
when upgrading, also refresh the corresponding LICENSE file.
