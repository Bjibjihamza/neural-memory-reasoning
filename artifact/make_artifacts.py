"""Build the archives of the reproducibility package. Publishes nothing.

python artifact/make_artifacts.py data      four data archives and CONTENTS.csv; stops if a source file differs from its recorded checksum
python artifact/make_artifacts.py code      archive of the committed code, the documents and SHA256SUMS.txt; needs a clean commit
python artifact/make_artifacts.py public    the package for publication, in outputs/artifact_public/: the same four data archives, byte for byte, and new code.zip

Output: outputs/artifact/ (not in Git). The same files always give the same archives: names are sorted, dates are fixed.
Inside the archives, every path starts at the main folder of the project.
"""
import csv
import hashlib
import io
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT / "outputs/artifact"
DOCUMENTS = ["README.md", "THIRD_PARTY.md", "CONTENTS.csv", "requirements.txt", "requirements-tested.txt", "environment.yml", "verify_artifacts.py"]
# AI-assisted illustration of the proposal: not our model, and not used in the paper
LEFT_OUT = [":(exclude)reports/proposal/*.png"]
# course documents, and the PDFs and title page of the long working version (the published article is reports/article)
LEFT_OUT_PUBLIC = [":(exclude)reports/proposal", ":(exclude)reports/paper/main.pdf", ":(exclude)reports/public", ":(exclude)docs/VERIFY_ON_ANOTHER_COMPUTER.md"]
DATA = ["predictions_core.zip", "stories.zip", "checkpoints.zip", "predictions_attention.zip"]
LICENSES = ["LICENSE", "LICENSES.md", "CITATION.cff"]
STORIES_NOTE = """Test stories of bAbI tasks QA1 to QA3 (version 1.2, folder en-10k), changed: some sentences were removed or added.
Original: bAbI tasks data, Copyright (c) 2015-present, Facebook, Inc., license CC BY 3.0
(https://creativecommons.org/licenses/by/3.0/), https://s3.amazonaws.com/text-datasets/babi_tasks_1-20_v1-2.tar.gz
Changes: questions without an eligible distractor were left out, and 5, 10 or 20 movements of unrelated people were added.
"""


def sha(data):
    return hashlib.sha256(data).hexdigest()


def recorded():
    """Checksums written directly after the experiments, {path: sha256}."""
    result = {}
    for file, start in (("experiments/lab09/outputs_sha256.txt", ""), ("experiments/lab12_followup/outputs_sha256.txt", "outputs/")):
        for line in (ROOT / file).read_text(encoding="utf-8").splitlines():
            checksum, path = line.split(maxsplit=1)
            result[start + path.lstrip("*")] = checksum
    return result


def without_attention(data):
    """The same .npz file without its attention arrays."""
    with np.load(io.BytesIO(data)) as arrays:
        kept = {k: arrays[k] for k in arrays.files if not k.endswith("_attention")}
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **kept)  # NumPy writes a fixed date
    return buffer.getvalue()


def write_zip(path, files):
    """``files``: {name: bytes}. .pt, .npz are already compressed or small; everything is compressed again without loss."""
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for name in sorted(files):
            info = zipfile.ZipInfo(name, date_time=(2026, 12, 27, 0, 0, 0))
            info.compress_type, info.external_attr, info.create_system = zipfile.ZIP_DEFLATED, 0o644 << 16, 3
            archive.writestr(info, files[name])


def data_archives():
    checksums = recorded()

    def read(pattern, expected):
        found = {p.relative_to(ROOT).as_posix(): p.read_bytes() for p in sorted(ROOT.glob(pattern))}
        if len(found) != expected:
            sys.exit(f"{pattern}: {len(found)} files, expected {expected}")
        different = [name for name, data in found.items() if checksums.get(name) != sha(data)]
        if different:
            sys.exit(f"Different from the recorded checksums: {different}")
        return found

    main = read("outputs/predictions/lab09_final/test/*.npz", 85)
    noise = read("outputs/predictions/lab12_followup/original_rn/*.npz", 15)
    draws = read("outputs/predictions/lab12_followup/draw*.npz", 20)
    questions = read("outputs/predictions/lab12_followup/questions*.npz", 5)
    models = {**read("outputs/checkpoints/lab09_final/*.pt", 85), **read("outputs/checkpoints/lab12_original_rn/*.pt", 15)}
    stories = read("data/distractors/*_test_seed42.json", 3)
    stories["data/distractors/SOURCE.txt"] = STORIES_NOTE.encode()
    archives = {"predictions_core.zip": {**{k: without_attention(v) for k, v in {**main, **noise}.items()}, **draws, **questions},
                "stories.zip": stories, "checkpoints.zip": models, "predictions_attention.zip": {**main, **noise}}

    OUT.mkdir(parents=True, exist_ok=True)
    with open(HERE / "CONTENTS.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["archive", "path", "bytes", "sha256"])
        for archive, files in archives.items():
            writer.writerows([archive, name, len(files[name]), sha(files[name])] for name in sorted(files))
            write_zip(OUT / archive, files)
            print(f"{archive:28}{len(files):4} files {(OUT / archive).stat().st_size / 1e6:8.1f} MB")


def public_package():
    """Never changes outputs/artifact: its data archives are checked and copied."""
    global OUT
    old, OUT = OUT, OUT.with_name("artifact_public")
    sums = dict(reversed(line.split(maxsplit=1)) for line in (old / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines())
    OUT.mkdir(exist_ok=True)
    for name in DATA:
        if sha((old / name).read_bytes()) != sums[name]:
            sys.exit(f"{name}: checksum")
        shutil.copyfile(old / name, OUT / name)
    for name in LICENSES:
        shutil.copyfile(ROOT / name, OUT / name)
    code_archive(LEFT_OUT + LEFT_OUT_PUBLIC)


def code_archive(left_out=LEFT_OUT):
    def git(*command):
        return subprocess.run(["git", *command], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()

    changed = [line for line in git("status", "--porcelain", "-uno").splitlines() if "notebooks/04_attention" not in line]
    if changed:
        sys.exit("Commit first:\n" + "\n".join(changed))
    commit = git("rev-parse", "HEAD")
    subprocess.run(["git", "-c", "core.autocrlf=false", "archive", "--format=zip", "-9", "--prefix=neural-memory-reasoning/", "-o", str(OUT / "code.zip"), commit, "--", ".", *left_out], cwd=ROOT, check=True)
    for name in DOCUMENTS:
        shutil.copyfile(HERE / name, OUT / name)
    (OUT / "COMMIT.txt").write_text(commit + "\n", encoding="utf-8", newline="\n")
    names = sorted(p.name for p in OUT.iterdir() if p.is_file() and p.name != "SHA256SUMS.txt")
    (OUT / "SHA256SUMS.txt").write_text("".join(f"{sha((OUT / n).read_bytes())}  {n}\n" for n in names), encoding="utf-8", newline="\n")
    print(f"code.zip {(OUT / 'code.zip').stat().st_size / 1e6:.1f} MB, commit {commit[:7]}; package {sum((OUT / n).stat().st_size for n in names) / 1e6:.1f} MB")


if __name__ == "__main__":
    if sys.argv[1:] not in (["data"], ["code"], ["public"]):
        sys.exit(__doc__)
    {"data": data_archives, "code": code_archive, "public": public_package}[sys.argv[1]]()
