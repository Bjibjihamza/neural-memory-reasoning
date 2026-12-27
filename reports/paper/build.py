"""Build the paper: python reports/paper/build.py [--overleaf]

1. Writes the tables and result numbers again, and copies research/references.bib here (edit the original).
2. Compiles main.tex in a temporary folder and writes main.pdf.
3. Checks: LaTeX warnings, figure and table numbers, and the page where each section starts.
--overleaf also writes outputs/share/paper_overleaf.zip: upload it with New Project > Upload Project.
"""
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def sources():
    files = [HERE / "main.tex", HERE / "references.bib"]
    for pattern in ("style/*", "sections/*.tex", "floats/*.tex", "tables/*.tex", "figures/main/*.pdf", "figures/appendix/*.pdf"):
        files += sorted(HERE.glob(pattern))
    return files


def compile_paper(name="main.pdf", before=""):
    """The sources are copied, so that this folder stays without temporary files and the zip is what we test."""
    with tempfile.TemporaryDirectory() as folder:
        for file in sources():
            target = Path(folder) / file.relative_to(HERE)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(file, target)
        if before:
            main = Path(folder) / "main.tex"
            main.write_text(main.read_text(encoding="utf-8").replace("\\title{", before + "\n\\title{", 1), encoding="utf-8")
        for command in ("pdflatex", "bibtex", "pdflatex", "pdflatex", "pdflatex"):
            args = [command, "main"] if command == "bibtex" else [command, "-interaction=nonstopmode", "-file-line-error", "main.tex"]
            run = subprocess.run(args, cwd=folder, capture_output=True, stdin=subprocess.DEVNULL, timeout=300)
        out = Path(folder)
        log = (out / "main.log").read_text(encoding="latin-1")
        if not (out / "main.pdf").exists():
            sys.exit("No PDF.\n" + "\n".join(re.findall(r"^.*:\d+:.*$", log, re.M)[:10]))
        shutil.copy(out / "main.pdf", HERE / name)
        return log.replace("\r", ""), (out / "main.aux").read_text(encoding="latin-1"), (out / "main.blg").read_text(encoding="latin-1")


def report(log, aux, blg):
    problems = re.findall(r"^.*:\d+: .*$", log, re.M) + re.findall(r"^(?:LaTeX|Package \w+) Warning:.*$", log, re.M)
    problems += [f"{size} pt too wide, {where}" for size, where in re.findall(r"^Overfull \\hbox \(([\d.]+)pt too wide\) (.*)$", log, re.M) if float(size) > 1]
    problems += re.findall(r"^Warning--.*$", blg, re.M)
    print("problems:", *(problems or ["none"]), sep="\n  ")
    labels = dict(re.findall(r"\\newlabel\{([^}@]+)\}\{\{([^}]*)\}", aux))
    pages = dict(re.findall(r"\\newlabel\{([^}@]+)\}\{\{[^}]*\}\{(\d+)\}", aux))
    for file in sorted((HERE / "floats").glob("*.tex")):  # fig07_... must be Figure 7, tabA2_... Table A2
        label = re.search(r"\\label\{(.*?)\}", file.read_text(encoding="utf-8"))[1]
        expected = file.name.split("_")[0][3:].lstrip("0")
        assert labels[label] == expected, (file.name, labels[label])
    print("figure and table numbers agree with the file names")
    print("pages:", ", ".join(f"{labels[k] or k}: {p}" for k, p in pages.items() if k.startswith(("sec:", "app:")) and "." not in labels[k]), "| main text ends on page", pages["end:main"])
    print("floats:", ", ".join(f"{labels[k]} p.{p}" for k, p in pages.items() if k.startswith(("fig:", "tab:"))))


if __name__ == "__main__":
    subprocess.run([sys.executable, str(HERE / "make_tables.py")], check=True)
    shutil.copy(ROOT / "research/references.bib", HERE / "references.bib")
    report(*compile_paper())
    _, aux, _ = compile_paper("no_notes.pdf", before="\\showplanfalse")
    (HERE / "no_notes.pdf").unlink()
    words = sum(int(n) for file in (HERE / "sections").glob("[01]*.tex") for n in re.findall(r"\\filler\{(\d+)\}", file.read_text(encoding="utf-8")))
    print("page budget without the notes: main text ends on page", re.search(r"\\newlabel\{end:main\}\{\{[^}]*\}\{(\d+)\}", aux)[1], "with", f"{words:,} words of filler")
    if "--overleaf" in sys.argv:
        target = ROOT / "outputs/share/paper_overleaf.zip"
        target.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as archive:
            for file in sources():
                archive.write(file, file.relative_to(HERE).as_posix())
        print("Overleaf archive:", target.relative_to(ROOT).as_posix(), f"{target.stat().st_size / 1e6:.1f} MB")
