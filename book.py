"""Read and run the book on your own computer.

    python book.py serve        build the book and open it in your browser, as the website shows it
    python book.py lab          open the notebooks in JupyterLab to run and edit them
    python book.py build        only build the book (HTML in _build/html)

Options:
    serve --clean    rebuild every page from scratch (otherwise only changed pages are rebuilt)
    serve --port N   use another port (default 8000)

It uses the authoring environment in .venv. Create it once with:

    python3 -m venv .venv
    .venv/bin/pip install -r requirements-authoring.txt
    .venv/bin/python -m ipykernel install --user --name appmath --display-name "Python (appmath)"

The notebooks are stored with their outputs, so `serve` shows them exactly as they were
last executed, without running any code. Use `lab` to run a notebook yourself.
"""

import argparse
import functools
import http.server
import shutil
import subprocess
import sys
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV_BIN = ROOT / ".venv" / "bin"
HTML = ROOT / "_build" / "html"


def tool(name):
    path = VENV_BIN / name
    if not path.exists():
        sys.exit(f"{path} not found. Create the authoring environment first (see `python book.py --help`).")
    return str(path)


def build(clean=False):
    if clean and (ROOT / "_build").exists():
        shutil.rmtree(ROOT / "_build")
    subprocess.run([tool("python"), str(ROOT / "authoring" / "tools" / "update_index.py")], cwd=ROOT, check=True)
    print("Building the book (only pages that changed are rebuilt)...")
    result = subprocess.run([tool("jupyter-book"), "build", str(ROOT)], cwd=ROOT,
                            capture_output=True, text=True)
    summary = [line for line in result.stdout.splitlines() if "build succeeded" in line or "build finished" in line]
    print(summary[-1] if summary else result.stdout[-2000:])
    if result.returncode != 0:
        print(result.stderr[-4000:])
        sys.exit("The build failed.")


def serve(port, clean):
    build(clean)
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(HTML))
    url = f"http://localhost:{port}/intro.html"
    with http.server.ThreadingHTTPServer(("localhost", port), handler) as server:
        print(f"Serving the book at {url}  (press Ctrl+C to stop)")
        webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\nStopped.")


def lab():
    subprocess.run([tool("jupyter"), "lab", "--notebook-dir", str(ROOT / "src")], cwd=ROOT)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("serve", help="build and open the book in your browser")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--clean", action="store_true", help="rebuild every page")
    p = sub.add_parser("build", help="only build the book")
    p.add_argument("--clean", action="store_true", help="rebuild every page")
    sub.add_parser("lab", help="open the notebooks in JupyterLab")
    a = ap.parse_args()
    if a.cmd == "serve":
        serve(a.port, a.clean)
    elif a.cmd == "build":
        build(a.clean)
    else:
        lab()


if __name__ == "__main__":
    main()
