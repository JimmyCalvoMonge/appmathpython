"""Run the humanizer skill (.claude/skills/humanizer) on the prose of a topic notebook.

The humanizer scores plain text. A notebook mixes prose with LaTeX, code, callout
directives, images and tables, so this tool first extracts the reader-facing prose
of the markdown cells, then calls the skill's own scanner on it.

Usage:
    .venv/bin/python authoring/tools/humanize_notebook.py scan NOTEBOOK [--limit N]
    .venv/bin/python authoring/tools/humanize_notebook.py extract NOTEBOOK [--out FILE]
    .venv/bin/python authoring/tools/humanize_notebook.py compare BEFORE.txt NOTEBOOK
    .venv/bin/python authoring/tools/humanize_notebook.py voice

`scan` prints the accent score (0-100), the band, the main contributors, every hit
with the notebook cell it comes from, and the differences from Jimmy's voice.
`extract` writes the prose to a text file: save one before a rewrite, then run
`compare` to check that no number, name or quote was lost or invented.
`voice` rebuilds the voice profile from the Gradient Descent notebook, Jimmy's
pre-AI reference, plus his corrections in authoring/voice_samples/*.jimmy.md (authoring/humanizer/jimmy_voice.json).

Book-specific rules (see "Humanizer" in authoring/STYLE_GUIDE.md):
  - Bold on a first definition and a few emoji are part of the book's style, so
    bold markup and emoji are not counted.
  - Statistical terms that the lexicon lists as stock words ("robust", "significant",
    "leverage" in regression...) are not counted when used in their technical sense.
"""

import argparse
import importlib.util
import json
import re
import sys
from pathlib import Path

import nbformat

REPO = Path(__file__).resolve().parents[2]
SKILL = REPO / ".claude/skills/humanizer"
VOICE = REPO / "authoring/humanizer/jimmy_voice.json"
REFERENCE = REPO / "src/09.Optimization/gradient_descent.ipynb"

# Lexicon entries that name a technical term in this book. They are dropped from the
# scan when they appear in their technical sense (checked by the nearby words).
TECHNICAL = {
    "robust": r"robust (summar|statistic|estimat|regression|to |method|measure)|breakdown|outlier",
    "significant": r"statistically significant|significan(t|ce) (at|level)|p-value|\balpha\b|5 ?%",
    "significantly": r"p-value|\balpha\b|level|test",
    "leverage": r"hat value|h_\{?ii|leverage point|high leverage",
    "key": r"\bkey\b",
    "crucial": r"(?!)",
}
IGNORED_PUNCT = {"bold", "emoji"}

_tells = None


def tells():
    """Import the skill's scanner from its own folder, unchanged."""
    global _tells
    if _tells is None:
        spec = importlib.util.spec_from_file_location("tells", SKILL / "scripts/tells.py")
        _tells = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_tells)
    return _tells


# --------------------------------------------------------------------------- notebook -> prose

ADMONITION = re.compile(r"```\{admonition\}\s*(?P<title>[^\n]*)\n(?P<body>.*?)\n```", re.S)
FENCE = re.compile(r"```.*?```", re.S)
DISPLAY_MATH = re.compile(r"\$\$.*?\$\$", re.S)
INLINE_MATH = re.compile(r"(?<!\\)\$[^$\n]+?\$")
HTML = re.compile(r"<[^>]+>")
LINK = re.compile(r"!?\[([^\]]*)\]\([^)]*\)")
TABLE_LINE = re.compile(r"^\s*\|.*\|\s*$", re.M)
OPTION_LINE = re.compile(r"^:[a-z-]+:.*$", re.M)


def cell_prose(src):
    """Reader-facing prose of one markdown cell."""
    def admonition(m):
        body = OPTION_LINE.sub("", m.group("body")).strip()
        return "\n\n" + body + "\n\n"   # the title is a label, not prose
    s = ADMONITION.sub(admonition, src)
    s = FENCE.sub("\n", s)
    s = DISPLAY_MATH.sub("\n", s)
    s = INLINE_MATH.sub("X", s)         # keeps the sentence readable as a sentence
    s = LINK.sub(lambda m: m.group(1), s)
    s = HTML.sub("", s)
    s = TABLE_LINE.sub("", s)
    s = re.sub(r"\\\s*$", "", s, flags=re.M)   # markdown line breaks
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


def notebook_prose(path):
    """(text, line_to_cell): the notebook's prose, and the cell each line comes from."""
    nb = nbformat.read(path, as_version=4)
    chunks, owners = [], []
    for i, c in enumerate(nb.cells):
        if c.cell_type != "markdown":
            continue
        p = cell_prose(c.source)
        if p:
            chunks.append(p)
            owners.append((i, p.count("\n") + 1))
    text = "\n\n".join(chunks)
    line_to_cell = []
    for i, n in owners:
        line_to_cell += [i] * n + [i]          # + the blank line between cells
    return text, line_to_cell


# --------------------------------------------------------------------------- scan

def technical_hit(hit, text):
    pat = TECHNICAL.get(hit["text"].lower())
    if not pat:
        return False
    line = text.split("\n")[hit["line"] - 1]
    return re.search(pat, line, re.I) is not None


def scan(path, limit=30):
    t = tells()
    text, owner = notebook_prose(path)
    res = t.scan_result(text, formal=False, limit=None)
    hits = [h for h in res["hits"]
            if not (h["category"] == "punct" and h["label"] in ("bold markup", "emoji"))
            and not (h["label"] in ("bold markup", "emoji"))
            and not technical_hit(h, text)]
    # Rescore without the ignored categories: score the text with bold and emoji removed
    # and the technical words masked, so the number reflects the book's rules.
    clean = re.sub(r"\*\*([^*\n]+)\*\*", r"\1", text)
    clean = re.sub("[\U0001F300-\U0001FAFF☀-➿⭐✅✨]", "", clean)
    for h in res["hits"]:
        if technical_hit(h, text):
            clean = re.sub(r"\b%s\b" % re.escape(h["text"]), "tech", clean, flags=re.I)
    rescored = t.scan_result(clean, formal=False, limit=None)
    for h in hits:
        h["cell"] = owner[min(h["line"] - 1, len(owner) - 1)] if owner else None
    out = {"notebook": str(Path(path).resolve().relative_to(REPO)), "words": rescored["words"],
           "score": rescored["score"], "band": rescored["band"],
           "contributors": rescored["contributors"], "rhythm": rescored["rhythm"],
           "hits": sorted(hits, key=lambda h: (-h["sev"], h["line"]))[:limit] if limit else hits,
           "hit_count": len(hits)}
    if VOICE.exists():
        out["voice"] = t.match_voice(clean, json.loads(VOICE.read_text()))
    return out


def render(res):
    L = [f"humanizer: {res['notebook']} ({res['words']} words of prose)",
         f"Accent score {res['score']}/100 ({res['band']})"]
    for i, c in enumerate(res["contributors"][:3], 1):
        L.append(f"  {i}. {c['label']}: {c['points']:.0f} pts" + (f" ({c['detail']})" if c["detail"] else ""))
    r = res["rhythm"]
    L.append(f"Rhythm: sentences {r['sentence_mean']:.1f} words on average (CV {r['sentence_cv']:.2f}), "
             f"paragraph CV {r['paragraph_cv']:.2f}, top opener '{r['top_opener']}' x{r['top_opener_count']}")
    if res["hits"]:
        L.append(f"Hits ({res['hit_count']}, worst first):")
        for h in res["hits"]:
            L.append(f"  cell {h['cell']:<4} {h['category']:<16} \"{h['text']}\" (sev {h['sev']}) -> {h['fix']}")
            L.append(f"             {h['snippet']}")
    v = res.get("voice")
    if v:
        L.append(f"Voice match against Gradient Descent: {len(v['differences'])} difference(s) in {v['checks']} checks")
        for d in v["differences"]:
            L.append("  DIFF " + d["message"])
    return "\n".join(L)


# --------------------------------------------------------------------------- commands

def cmd_voice(_):
    t = tells()
    text, _ = notebook_prose(REFERENCE)
    clean = re.sub(r"\*\*([^*\n]+)\*\*", r"\1", text)
    samples = sorted((REPO / "authoring/voice_samples").glob("*.jimmy.md"))
    prof = t.build_voice([clean] + [f.read_text() for f in samples])
    prof["_meta"]["source"] = ("src/09.Optimization/gradient_descent.ipynb (markdown prose, written by Jimmy before AI tools) + "
                               + ", ".join(f"authoring/voice_samples/{f.name}" for f in samples))
    VOICE.parent.mkdir(parents=True, exist_ok=True)
    VOICE.write_text(json.dumps(prof, indent=2) + "\n")
    print(t.render_voice(prof, f"Saved: {VOICE.relative_to(REPO)}"))


def cmd_scan(a):
    res = scan(a.notebook, a.limit)
    print(json.dumps(res, indent=2, default=str) if a.json else render(res))
    return 1 if (a.fail_above is not None and res["score"] > a.fail_above) else 0


def cmd_extract(a):
    text, _ = notebook_prose(a.notebook)
    if a.out:
        Path(a.out).write_text(text + "\n")
        print(f"wrote {a.out}")
    else:
        print(text)


def cmd_compare(a):
    t = tells()
    before = Path(a.before).read_text()
    after, _ = notebook_prose(a.notebook)
    res = t.compare_result(before, after)
    print(t.render_compare(res, a.before, a.notebook))
    return 0 if res["ok"] else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("scan"); p.add_argument("notebook"); p.add_argument("--limit", type=int, default=30)
    p.add_argument("--json", action="store_true"); p.add_argument("--fail-above", type=int)
    p.set_defaults(func=cmd_scan)
    p = sub.add_parser("extract"); p.add_argument("notebook"); p.add_argument("--out"); p.set_defaults(func=cmd_extract)
    p = sub.add_parser("compare"); p.add_argument("before"); p.add_argument("notebook"); p.set_defaults(func=cmd_compare)
    p = sub.add_parser("voice"); p.set_defaults(func=cmd_voice)
    a = ap.parse_args()
    sys.exit(a.func(a) or 0)


if __name__ == "__main__":
    main()
