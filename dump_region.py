"""Crop a small region out of a wide panorama for visual review.

Usage:
    uv run python dump_region.py <panorama_path> <x0> <x1> [out_path]
"""
import sys
from pathlib import Path
import cv2

from sheetsnap.diagnostics import dump_region

if len(sys.argv) < 4:
    print(__doc__); sys.exit(1)
src = Path(sys.argv[1])
x0 = int(sys.argv[2])
x1 = int(sys.argv[3])
out = Path(sys.argv[4]) if len(sys.argv) > 4 else src.with_name(f"{src.stem}_x{x0}-{x1}.png")
img = cv2.imread(str(src))
if img is None:
    print(f"cannot read {src}"); sys.exit(1)
p = dump_region(img, x0, x1, out)
print(f"wrote {p} ({cv2.imread(str(p)).shape})")
