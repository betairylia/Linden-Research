"""Build the offline fieldbook with Pandoc. The viewer needs only a local browser."""

import html
import json
import posixpath
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHAPTERS = """home architecture workshop avenue calyx vines condition seasons trees fig sections
grafts bridges shore reef flight boarding harbor strain city constellation lagoon""".split()


def chapter(name):
    page = ROOT / ("README.md" if name == "home" else f"notes/{name}.md")
    src = page.read_text(encoding="utf8")
    title = src.splitlines()[0].removeprefix("# ")
    doc = subprocess.run(
        ["pandoc", "-f", "gfm", "-t", "html5", "--wrap=none"],
        input=src.encode(),
        capture_output=True,
        check=True,
    ).stdout.decode()

    def fix(m):
        kind, url = m.groups()
        link = html.unescape(url)
        if not link.startswith(("https:", "http:", "#")):
            url = posixpath.normpath(posixpath.join("" if name == "home" else "notes", link))
            if url != "Report.html" and not (ROOT / url).exists():
                raise ValueError((name, url))
            if url.startswith("notes/") and url.endswith(".md"):
                assert Path(url).stem in CHAPTERS
                return f'href="#{Path(url).stem}"'
            if url in ["README.md", "Report.html"]:
                return 'href="#home"'
            url = html.escape(url)
        if kind == "src":
            return f'loading="lazy" src="{url}"'
        return f'target="_blank" rel="noopener" href="{url}"'

    doc = re.sub(r'(href|src)="([^"]+)"', fix, doc)
    doc = doc.replace("<table>", "<div class=scroller><table>").replace("</table>", "</table></div>")
    doc = doc.replace("<table ", "<div class=scroller><table ")
    if name == "home":
        doc = re.sub(r"<p><img [^>]*promenade/002/0.jpg[^>]*></p>", gallery(), doc, count=1)
        assert 'id="album"' in doc
        for image, movie in [("harbor/003-day.jpg", "harbor/cast-off.mp4")]:
            doc = re.sub(
                r"<p><img [^>]*" + image + r"[^>]*></p>",
                f'<video controls preload="none" playsinline poster="plates/{image}" src="plates/{movie}"></video>',
                doc,
            )
    return title, doc


def gallery():
    return """<figure id="album"><img id="town" alt="树冠城全景" src="plates/city/promenade/002/0.jpg">
    <figcaption><div class="switch" id="seeds"></div><div class="switch" id="angles"></div></figcaption>
    <div class="enter"><div id="info"></div><a id="play" target="_blank" rel="noopener" href="Nightfall.html">走进这座城　→</a></div></figure>"""


def build():
    options, pages = [], []
    for j, name in enumerate(CHAPTERS):
        title, doc = chapter(name)
        options.append(f'<option value="{name}">{j:02}　{html.escape(title)}</option>')
        pages.append(f'<template id="p-{name}">{doc}</template>')
    cities = {}
    for file in sorted((ROOT / "plates/city/promenade").glob("*/record.json")):
        d = json.loads(file.read_text(encoding="utf8"))
        cities[file.parent.name] = [
            len(d["terrain"]),
            len(d["uses"]),
            len(d["edges"]),
            d["audit"]["stands"],
            d["walk"]["best"]["steps"],
        ]
    tmpl = Path(__file__).with_name("reader.html").read_text(encoding="utf8")
    (ROOT / "Report.html").write_text(
        tmpl.replace("@OPTIONS@", "\n".join(options))
        .replace("@CONTENTS@", "\n".join(pages))
        .replace("@TOWNS@", json.dumps(list(cities.items()))).replace("\r\n", "\n"),
        encoding="utf8",
        newline="\n",
    )


if __name__ == "__main__":
    build()
