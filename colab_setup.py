"""Give every course notebook a first code cell that makes it run on Google Colab.

Colab opens a notebook straight from GitHub (the "Open in Colab" badges of colab.lua), but only the
.ipynb file: plotting.py, which every notebook imports, and any picture that its code reads are
not there. The cell downloads them from the repository when, and only when, it runs on Colab.

    .venv/bin/python colab_setup.py [notebook ...]   (no arguments = notebooks/NN_*.ipynb)

Run it again after adding a notebook, or a picture that a notebook's code reads: it inserts the
cell (id "colab-setup") before the first code cell, or updates it in place, and touches nothing else.
"""
import glob, json, re, sys

RAW = "https://raw.githubusercontent.com/cml-fau/cml-fau.github.io/main/notebooks/"
ID = "colab-setup"


def setup_source(files):
    what = "the course's plotting helpers" + (" and the pictures this notebook reads" if len(files) > 1 else "")
    return f'''# On Google Colab, fetch {what} from GitHub (elsewhere this does nothing).
import sys
if "google.colab" in sys.modules:
    import pathlib, urllib.request
    for f in {files!r}:
        pathlib.Path(f).parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve("{RAW}" + f, f)'''


def lines(text):
    parts = text.split("\n")
    return [p + "\n" for p in parts[:-1]] + [parts[-1]]


def update(path):
    raw = open(path, encoding="utf-8").read()
    nb = json.loads(raw)
    cells = [c for c in nb["cells"] if c.get("id") != ID]
    code = "\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "code")
    files = ["plotting.py"] + sorted(set(re.findall(r"""["'](images/[^"']+)["']""", code)))
    cell = {"cell_type": "code", "execution_count": None, "id": ID, "metadata": {}, "outputs": [],
            "source": lines(setup_source(files))}
    old = next((c for c in nb["cells"] if c.get("id") == ID), None)
    if old is not None:
        old["source"] = cell["source"]
    else:
        first = next(i for i, c in enumerate(nb["cells"]) if c["cell_type"] == "code")
        nb["cells"].insert(first, cell)
    out = json.dumps(nb, indent=1, ensure_ascii=False) + ("\n" if raw.endswith("\n") else "")
    if out != raw:
        if open(path, encoding="utf-8").read() != raw:
            sys.exit(f"{path} changed while it was being updated; nothing written, run again")
        open(path, "w", encoding="utf-8").write(out)
        print(f"{path}: {'updated' if old else 'added'} ({', '.join(files)})")


if __name__ == "__main__":
    for path in sys.argv[1:] or sorted(glob.glob("notebooks/[0-9][0-9]_*.ipynb")):
        update(path)
