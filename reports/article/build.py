"""Build the article in both layouts: python reports/article/build.py

The text, figures, tables and references are the same files for both. main_twocolumn.tex and main_onecolumn.tex only choose the layout.
The numbers (tables/numbers.tex), the notation, the bibliography style and the references are read from reports/paper and never changed there,
so that the article and the long manuscript cannot contain different values. Writes article_twocolumn.pdf, article_onecolumn.pdf and
supplement.pdf here, and one Overleaf project with the three main files in outputs/share/article_overleaf.zip. The zip is compiled as it is.
"""
import re
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent / "paper"

NAMES = r"""% Names of the training conditions in the article (no-RN, original RN and extended-RN in the protocol).
\renewcommand{\noRN}{no noise}\renewcommand{\origRN}{original noise}\renewcommand{\extRN}{extended noise}
\crefname{table}{Table}{Tables}
"""

README = """Overleaf project of the article. Upload the zip with New Project > Upload Project.

main_twocolumn.tex   the article, primary layout (set as main document)
main_onecolumn.tex   the same article, one column
supplement.tex       the supplementary materials

Compiler: pdfLaTeX. Change the main document in the menu to compile another file.
Text: sections/ and floats/. Both layouts read the same files. Numbers: tables/, written by programs from the saved results; do not edit.
"""
OUT = {"main_twocolumn": "article_twocolumn.pdf", "main_onecolumn": "article_onecolumn.pdf", "supplement": "supplement.pdf"}


def compile_project(folder, name):
    for command in ("pdflatex", "bibtex", "pdflatex", "pdflatex", "pdflatex"):
        args = [command, name] if command == "bibtex" else [command, "-interaction=nonstopmode", "-file-line-error", f"{name}.tex"]
        subprocess.run(args, cwd=folder, capture_output=True, stdin=subprocess.DEVNULL, timeout=600)
    log = (folder / f"{name}.log").read_text(encoding="latin-1").replace("\r", "")
    problems = re.findall(r"^.*:\d+: .*$", log, re.M) + re.findall(r"^(?:LaTeX|Package \w+) Warning:.*$", log, re.M)
    problems += [f"{size} pt too wide {where}" for size, where in re.findall(r"^Overfull \\hbox \(([\d.]+)pt too wide\) (.*)$", log, re.M) if float(size) > 1]
    print(name, re.search(r"\((\d+) pages?", log)[1], "pages; problems:", *(problems or ["none"]), sep="\n  ")
    shutil.copy(folder / f"{name}.pdf", HERE / OUT[name])


files = {}
for pattern in ("*.tex", "style/*", "sections/*.tex", "floats/**/*.tex", "figures/**/*.pdf"):
    files.update({file.relative_to(HERE).as_posix(): file.read_bytes() for file in HERE.glob(pattern)})
for name in ("style/notation.tex", "style/paper.bst", "tables/numbers.tex", "references.bib"):
    files[name] = (PAPER / name).read_bytes()
for table in {t for data in list(files.values()) for t in re.findall(rb"\\input\{tables/(tab\w+)\}", data)}:
    text = (PAPER / f"tables/{table.decode()}.tex").read_text(encoding="utf-8")
    for old, new in (("Original RN", "Original noise"), ("frozen", "planned")):  # words of the protocol, no values
        text = text.replace(old, new)
    files[f"tables/{table.decode()}.tex"] = text.encode()
files["tables/extra.tex"], files["README.txt"] = NAMES.encode(), README.encode()
project = HERE.parents[1] / "outputs/share/article_overleaf.zip"
project.parent.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(project, "w", zipfile.ZIP_DEFLATED) as z:
    for name in sorted(files, key=lambda n: (n != "main_twocolumn.tex", n)):
        z.writestr(zipfile.ZipInfo(name, (2026, 1, 1, 0, 0, 0)), files[name], zipfile.ZIP_DEFLATED)
with tempfile.TemporaryDirectory() as folder:
    zipfile.ZipFile(project).extractall(folder)
    for name in OUT:
        compile_project(Path(folder), name)
