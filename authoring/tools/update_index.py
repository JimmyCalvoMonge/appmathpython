"""Write the links to every section and chapter under the five parts of the index page.

    .venv/bin/python authoring/tools/update_index.py

The sections and chapters come from _toc.yml, the five parts from the "# Part" headings of
authoring/BOOK_MAP.md, and the chapter names from the title of each notebook. Only the text
between the `contents` comments of intro.md changes. `python book.py build` and
`python book.py serve` run it, so the links follow _toc.yml.
"""

import json
import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
INTRO = ROOT / "intro.md"
PLACEHOLDER = "sample_notebook"


def title(file):
    """First heading of a notebook."""
    for cell in json.loads((ROOT / f"{file}.ipynb").read_text(encoding="utf-8"))["cells"]:
        m = re.search(r"^# (.+)$", "".join(cell["source"]), flags=re.M)
        if cell["cell_type"] == "markdown" and m:
            return m[1].strip()
    raise ValueError(f"{file} has no title")


def section_line(section):
    """One bullet: the section, then its chapters. An unwritten section links its placeholder."""
    files = [c["file"] for c in section["chapters"]]
    name = f"**{section['caption']}**"
    for f in files:
        if f.endswith(PLACEHOLDER):
            name = f"**[{section['caption']}]({f}.ipynb)**"
    chapters = [f"[{title(f)}]({f}.ipynb)" for f in files if not f.endswith(PLACEHOLDER)]
    return f"- {name}" + (": " + " · ".join(chapters) if chapters else "")


def main():
    sections = {s["chapters"][0]["file"].split("/")[1]: s
                for s in yaml.safe_load((ROOT / "_toc.yml").read_text(encoding="utf-8"))["parts"]}
    book_map = (ROOT / "authoring/BOOK_MAP.md").read_text(encoding="utf-8")
    parts = [re.findall(r"^## \d+\. .*\(`src/([^/]+)/`\)", p, flags=re.M)
             for p in re.split(r"^# Part ", book_map, flags=re.M)[1:]]
    if [f for p in parts for f in p] != list(sections):
        raise SystemExit("_toc.yml and authoring/BOOK_MAP.md list different sections, or in another order.")

    text = old = INTRO.read_text(encoding="utf-8")
    for n, folders in enumerate(parts, 1):
        start, end = f"<!-- contents of part {n} -->", f"<!-- end of part {n} -->"
        if text.count(start) != 1 or text.count(end) != 1:
            raise SystemExit(f"intro.md needs one pair of comments: {start} ... {end}")
        before, rest = text.split(start)
        after = rest.split(end)[1]
        lines = "\n".join(section_line(sections[f]) for f in folders)
        text = f"{before}{start}\n{lines}\n{end}{after}"
    if text != old:
        INTRO.write_text(text, encoding="utf-8")
        print("Updated the links in intro.md")


if __name__ == "__main__":
    main()
