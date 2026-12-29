#!/usr/bin/env python3
"""Build the Chinese print edition: zh-CN/*.md -> zh-CN/vllm_sglang_zh-CN.pdf

Needs: pandoc, `pip install typst`, and the fonts Noto Serif/Sans CJK SC,
DejaVu Sans (Mono), and Source Serif 4 (TTF/OTF). Usage:

    python3 zh-CN/print/build.py [--fonts DIR]
"""
import argparse, pathlib, shutil, subprocess, sys, tempfile
import typst

here = pathlib.Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("--fonts", default=None, help="directory with additional fonts")
ap.add_argument("--out", default=str(here.parent / "vllm_sglang_zh-CN.pdf"))
a = ap.parse_args()
with tempfile.TemporaryDirectory() as d:
    d = pathlib.Path(d)
    for f in ("lib.typ", "main.typ"):
        shutil.copy(here / f, d / f)
    subprocess.run([sys.executable, str(here / "convert.py"), str(here.parent), str(d / "build")], check=True)
    fonts = ["/usr/share/fonts"] + ([a.fonts] if a.fonts else [])
    _, warnings = typst.compile_with_warnings(str(d / "main.typ"), output=a.out, root=str(d), font_paths=fonts)
    for w in warnings:
        print("warning:", w.message)
print("written:", a.out)
