"""Build the public manuscript from the shared science of reports/paper: python reports/public/build.py

Only main.tex (title page) and statements.tex are different from reports/paper. All sections, floats, tables, figures and references are the
files of reports/paper, copied without a change. Nothing is written in reports/paper.
Writes public_manuscript.pdf here, and outputs/share/public_manuscript_overleaf.zip.
"""
import re
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent / "paper"
sys.path.insert(0, str(PAPER))
import build as paper  # noqa: E402

own = {"main.tex": HERE / "main.tex", "statements.tex": HERE / "statements.tex"}
body = [re.findall(r"\\(?:input|bibliography|startappendix)\{(.*?)\}", (folder / "main.tex").read_text(encoding="utf-8")) for folder in (PAPER, HERE)]
assert [x for x in body[0] if "backmatter" not in x] == [x for x in body[1] if x != "statements"], "other sections than in reports/paper"

with tempfile.TemporaryDirectory() as folder:
    stage = Path(folder)
    files = {f.relative_to(PAPER).as_posix(): f for f in paper.sources() if f.name not in ("main.tex", "13_backmatter.tex")}
    for name, file in {**files, **own}.items():
        (stage / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(file, stage / name)
    sources = paper.sources
    paper.HERE = stage
    paper.sources = lambda: [*sources(), stage / "statements.tex"]
    paper.report(*paper.compile_paper())
    shutil.copyfile(stage / "main.pdf", HERE / "public_manuscript.pdf")
    target = paper.ROOT / "outputs/share/public_manuscript_overleaf.zip"
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as archive:
        for name in sorted({**files, **own}):
            archive.write(stage / name, name)
print("still pending:", *re.findall(r"\\pending\{(.*?)\}", own["statements.tex"].read_text(encoding="utf-8")), sep="\n  ")
