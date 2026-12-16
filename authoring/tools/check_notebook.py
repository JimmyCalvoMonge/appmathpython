"""Automated checks for a topic notebook (step 3 of the pipeline in PLAN.md).

Usage:
    .venv/bin/python authoring/tools/check_notebook.py src/02.Statistics/anova.ipynb [--no-execute] [--no-links]

Checks, in order:
  1. Execute every cell in a fresh `appmath` kernel and save the outputs into the notebook.
     Errors and warnings in the outputs fail the check.
  2. Skeleton: the required headings from CONVENTIONS.md are present.
  3. Banned phrases from STYLE_GUIDE.md in markdown cells.
  4. External links answer (403/429 are reported as "could not verify", not as failures).
  5. The page builds with Jupyter Book without warnings.
  6. The prose scores at most HUMANIZER_MAX on the humanizer skill's accent scale.

Exit code 0 when every check passes, 1 otherwise.
"""

import argparse
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import nbformat
import requests
import urllib3

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
from nbclient import NotebookClient

REPO = Path(__file__).resolve().parents[2]

REQUIRED_HEADINGS = [
    "## Useful links",
    "## Let's review the theory",
    "## Applications and examples",
    "## Exercises",
    "## References",
]

BANNED = [
    r"\bdelve", r"\bdive into\b", r"let'?s dive in", r"it'?s important to note", r"it is important to note",
    r"it'?s worth noting", r"it is worth noting", r"\bin conclusion\b", r"\bin summary\b", r"\blandscape\b",
    r"\brealm\b", r"\btapestry\b", r"crucial role", r"vital role", r"\bseamless", r"\bleverag(e|es|ing) (the|our|your|this|these|its|ai|it)\b",
    r"navigate the complexit", r"\bunlock", r"\bempower", r"a testament to", r"whether you'?re a",
    r"not only .{1,60} but also",
]

URL_RE = re.compile(r"https?://[^\s)\]>\"'`]+")


def execute(nb_path):
    nb = nbformat.read(nb_path, as_version=4)
    client = NotebookClient(nb, timeout=300, kernel_name="appmath",
                            resources={"metadata": {"path": str(nb_path.parent)}})
    problems = []
    try:
        client.execute()
    except Exception as exc:  # the failing cell's traceback is in exc
        problems.append(f"execution failed: {str(exc).splitlines()[0] if str(exc) else exc!r}")
    nb.metadata["kernelspec"] = {"name": "appmath", "display_name": "Python (appmath)", "language": "python"}
    nbformat.write(nb, nb_path)
    for i, cell in enumerate(nb.cells):
        for out in cell.get("outputs", []):
            if out.get("output_type") == "error":
                problems.append(f"cell {i}: {out.get('ename')}: {out.get('evalue')}")
            if out.get("output_type") == "stream" and out.get("name") == "stderr":
                text = out.get("text", "")
                if "warning" in text.lower():
                    problems.append(f"cell {i}: warning in output: {text.strip().splitlines()[0]}")
    return problems


def markdown_text(nb):
    return [(i, c.source) for i, c in enumerate(nb.cells) if c.cell_type == "markdown"]


def check_skeleton(nb):
    text = "\n".join(src for _, src in markdown_text(nb))
    return [f"missing heading: {h}" for h in REQUIRED_HEADINGS if h not in text]


def check_banned(nb):
    problems = []
    for i, src in markdown_text(nb):
        for pattern in BANNED:
            for m in re.finditer(pattern, src, flags=re.IGNORECASE):
                problems.append(f"cell {i}: banned pattern '{m.group(0)}'")
        if src.count("—") >= 3:
            problems.append(f"cell {i}: {src.count('—')} em dashes in one cell")
    return problems


def check_math(nb):
    """A $$ block with a line break is wrapped by Sphinx in \\begin{split},
    where MathJax refuses \\tag ("\\tag not allowed in split environment").
    Such equations go in a bare \\begin{equation*} or \\begin{align*} block."""
    problems = []
    for i, src in markdown_text(nb):
        for m in re.finditer(r"\$\$(.*?)\$\$", src, flags=re.S):
            if "\\tag" in m.group(1) and "\\\\" in m.group(1):
                problems.append(f"cell {i}: $$ block with both \\\\ and \\tag; use a bare \\begin{{equation*}} block (CONVENTIONS.md)")
    return problems


def check_links(nb):
    urls = sorted({u.rstrip(".,;:") for _, src in markdown_text(nb) for u in URL_RE.findall(src)})
    failures, unverified = [], []
    headers = {"User-Agent": "Mozilla/5.0 (link checker)"}
    for url in urls:
        if "jimmycalvomonge.github.io/appmathpython/_static/" in url:
            local = REPO / url.split("/appmathpython/", 1)[1]
            if not local.exists():
                failures.append(f"{url} (no local file {local.relative_to(REPO)})")
            continue
        try:
            r = requests.head(url, headers=headers, timeout=15, allow_redirects=True)
            if r.status_code >= 400:
                r = requests.get(url, headers=headers, timeout=20, allow_redirects=True, stream=True)
            if r.status_code in (401, 403, 429):
                unverified.append(f"{url} ({r.status_code})")
            elif r.status_code >= 400:
                failures.append(f"{url} ({r.status_code})")
        except requests.exceptions.SSLError:
            # Some servers send an incomplete certificate chain; browsers cope, requests does not.
            try:
                r = requests.get(url, headers=headers, timeout=20, allow_redirects=True, stream=True, verify=False)
                bucket = failures if r.status_code >= 400 and r.status_code not in (401, 403, 429) else unverified
                bucket.append(f"{url} (certificate not verifiable by requests; status {r.status_code})")
            except requests.RequestException as exc:
                failures.append(f"{url} ({type(exc).__name__})")
        except requests.RequestException as exc:
            failures.append(f"{url} ({type(exc).__name__})")
    return failures, unverified, len(urls)


HUMANIZER_MAX = 35   # Jimmy's own corrected texts score 16 and 33; the humanizer step aims for 25 or less


def check_humanizer(nb_path):
    sys.path.insert(0, str(REPO / "authoring/tools"))
    import humanize_notebook
    res = humanize_notebook.scan(nb_path, limit=0)
    if res["score"] > HUMANIZER_MAX:
        return [f"accent score {res['score']} ({res['band']}); run "
                f"authoring/tools/humanize_notebook.py scan {nb_path.relative_to(REPO)}"]
    return []


def check_build(nb_path):
    with tempfile.TemporaryDirectory() as tmp:
        cmd = [str(REPO / ".venv/bin/jupyter-book"), "build", str(nb_path), "--path-output", tmp]
        result = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True)
    log = re.sub(r"\x1b\[[0-9;]*m", "", result.stdout + result.stderr)
    # A single-page build resolves the logo and the bibliography relative to the notebook's folder;
    # those two warnings do not happen in the full book build.
    # Links to sibling notebooks (myst.xref_missing) resolve only in the full book build.
    single_page_only = ("logo file", "could not open bibtex file", "myst.xref_missing")
    warnings = [line for line in log.splitlines()
                if ("WARNING" in line or "ERROR" in line) and not any(s in line for s in single_page_only)]
    if result.returncode != 0:
        warnings.append(f"jupyter-book exited with {result.returncode}")
    return warnings


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("notebook")
    parser.add_argument("--no-execute", action="store_true")
    parser.add_argument("--no-links", action="store_true")
    args = parser.parse_args()
    nb_path = Path(args.notebook).resolve()

    report, failed = [], False

    def section(title, problems, fail=True):
        nonlocal failed
        report.append(f"[{'FAIL' if problems and fail else 'ok' if not problems else 'note'}] {title}")
        report.extend(f"    - {p}" for p in problems)
        failed |= bool(problems) and fail

    if not args.no_execute:
        section("execution", execute(nb_path))
    nb = nbformat.read(nb_path, as_version=4)
    section("skeleton", check_skeleton(nb))
    section("banned patterns", check_banned(nb))
    section("display math", check_math(nb))
    if not args.no_links:
        failures, unverified, n = check_links(nb)
        section(f"links ({n} checked)", failures)
        section("links that refused automated checks (verify by hand)", unverified, fail=False)
    section("jupyter-book build", check_build(nb_path))
    section(f"humanizer accent score (at most {HUMANIZER_MAX})", check_humanizer(nb_path))

    print(f"Checks for {nb_path.relative_to(REPO)}")
    print("\n".join(report))
    print("RESULT:", "FAIL" if failed else "PASS")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
