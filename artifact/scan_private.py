"""Search for private information in every file of the package, also inside archives, notebooks, PDF files and PNG texts.

python artifact/scan_private.py FOLDER_OR_FILE ...      exit code 1 if something must be read by a person

The private words (user name of the computer, home folder, computer name, Git e-mail) are read from this computer and never printed in full.
Pictures are not read: text inside a picture must be checked by eye.
"""
import base64
import getpass
import io
import json
import platform
import re
import subprocess
import sys
import tarfile
import zipfile
import zlib
from collections import defaultdict
from pathlib import Path

email = subprocess.run(["git", "config", "user.email"], capture_output=True, text=True).stdout.strip()
user, computer = getpass.getuser(), platform.node()
PATTERNS = {
    "path with a user name": rb"(?i)(?:[a-z]:)?[\\/]+(?:users|home)[\\/]+(?!task_|runner)[a-z0-9_.-]+[\\/]",
    "e-mail address": rb"[A-Za-z0-9._%+-]{2,}@[A-Za-z0-9-]{2,}\.(?:com|org|net|edu|gov|de|fr|ma|io|ai|uk|ac\.[a-z]{2})\b",
    "key or token": rb"gh[pousr]_[A-Za-z0-9]{30,}|github_pat_\w{30,}|\bsk-[A-Za-z0-9_-]{24,}|\bAKIA[0-9A-Z]{16}\b|\bhf_[A-Za-z0-9]{30,}|\bxox[baprs]-[\w-]{12,}|-----BEGIN [A-Z ]*PRIVATE KEY|(?i:password|passwd|api[_-]?key|secret)\s*[=:]\s*[\"'][^\"'\s]{6,}",
    "phone number": rb"(?<![\w.])\+\d{2,3}[ .-]?\d{2,3}(?:[ .-]\d{2,4}){2,}(?![\w.])",
    "cloud folder": rb"(?i)onedrive[\\/]",
}
if email:
    PATTERNS["Git e-mail of this computer"] = re.escape(email.encode())
if len(computer) > 4 and computer.lower() != user.lower():  # else the name says nothing new
    PATTERNS["name of this computer"] = rb"(?i)\b" + re.escape(computer.encode()) + rb"\b"
PATTERNS["user name of this computer in a path"] = rb"(?i)[\\/]" + re.escape(user.encode()) + rb"[\\/]"
PATTERNS = {k: re.compile(v) for k, v in PATTERNS.items()}
found, count = defaultdict(list), defaultdict(int)


def text_forms(data):
    yield data
    if data[:2] in (b"\xff\xfe", b"\xfe\xff"):
        yield data.decode("utf-16", "ignore").encode()
    if data[:5] == b"%PDF-":
        for stream in re.finditer(rb"stream\r?\n(.*?)endstream", data, re.S):
            try:
                yield zlib.decompress(stream[1].rstrip(b"\r\n"))
            except zlib.error:
                pass
        try:
            import pymupdf
        except ImportError:
            count["PDF files without text extraction (install pymupdf)"] += 1
        else:
            with pymupdf.open(stream=data, filetype="pdf") as document:
                yield (json.dumps(document.metadata) + "\n".join(page.get_text() for page in document)).encode()


def scan(name, data):
    count["files"] += 1
    if zipfile.is_zipfile(io.BytesIO(data)) and data[:2] == b"PK":  # also .npz and .pt
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            scan_text(name + " (comment)", archive.comment)
            for member in archive.infolist():
                scan_text(f"{name} > name", member.filename.encode()), scan(f"{name} > {member.filename}", archive.read(member))
        return
    if data[:2] == b"\x1f\x8b":
        with tarfile.open(fileobj=io.BytesIO(data)) as archive:
            for member in archive.getmembers():
                if member.isfile():
                    scan(f"{name} > {member.name}", archive.extractfile(member).read())
        return
    if data[:8] == b"\x89PNG\r\n\x1a\n":  # only the texts: random picture bytes look like anything
        position = 8
        while position + 8 <= len(data):
            size, kind = int.from_bytes(data[position:position + 4], "big"), data[position + 4:position + 8]
            if kind in (b"tEXt", b"iTXt", b"zTXt", b"eXIf"):
                scan_text(name + " (PNG text)", data[position + 8:position + 8 + size])
            position += size + 12
        count["pictures not read"] += 1
        return
    if name.endswith(".ipynb"):
        for cell in json.loads(data).get("cells", []):
            for output in cell.get("outputs", []):
                for kind, value in output.get("data", {}).items():
                    if kind == "image/png":
                        scan(name + " (picture)", base64.b64decode("".join(value)))
                        output["data"][kind] = ""
    for form in text_forms(data):
        scan_text(name, form)


def scan_text(name, data):
    for kind, pattern in PATTERNS.items():
        for match in pattern.finditer(data):
            if b"mps.mpg.de" not in match[0]:  # notice of the original author in paper.bst
                shown = match[0].decode("utf-8", "replace")
                found[kind, name].append(shown[:3] + "..." + shown[-3:] if len(shown) > 8 else shown)


for argument in sys.argv[1:] or sys.exit(__doc__):
    paths = [Path(argument)] if Path(argument).is_file() else sorted(p for p in Path(argument).rglob("*") if p.is_file())
    for path in paths:
        scan(path.name, path.read_bytes())
print(dict(count))
for (kind, name), values in found.items():
    print(f"FOUND {kind} | {name} | {len(values)} times | {sorted(set(values))[:4]}")
print("FAIL: read these lines" if found else "PASS: nothing private found")
sys.exit(bool(found))
