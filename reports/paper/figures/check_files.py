"""Checks of the exported PDF and SVG files. Needs only PyMuPDF: python reports/paper/figures/check_files.py"""
from pathlib import Path

import pymupdf

HERE = Path(__file__).resolve().parent
files = sorted((HERE / "main").glob("*.pdf")) + sorted((HERE / "appendix").glob("*.pdf"))
for path in files:
    page = pymupdf.open(path)[0]
    width, height = (v / 72 * 25.4 for v in (page.rect.width, page.rect.height))
    spans = [s for b in page.get_text("dict", clip=pymupdf.INFINITE_RECT())["blocks"] for line in b.get("lines", []) for s in line["spans"] if s["text"].strip()]
    assert round(width) in (77, 160) and height <= 110, (path.name, width, height)
    assert not page.get_images() and all(font[1] != "n/a" for font in page.get_fonts()), path.name
    for s in spans:  # origin and end of the text, horizontal text only
        if s["bbox"][0] < -0.3 and s["bbox"][2] - s["bbox"][0] > 15 or s["bbox"][2] > page.rect.width + 0.3:
            print("  cut:", s["text"], [round(v, 1) for v in s["bbox"]])
    for suffix in (".svg", "_preview.png", "_gray.png"):
        assert path.with_name(path.stem + suffix).exists(), path.stem + suffix
    assert "<image" not in path.with_suffix(".svg").read_text(encoding="utf-8"), path.name
    sizes = [s["size"] for s in spans]
    print(f"{path.stem:28s} {width:5.0f} x {height:3.0f} mm   text {min(sizes):.1f} to {max(sizes):.1f} pt")
print(f"{len(files)} figures: fonts embedded, no image inside, sizes correct")
