"""Print a health report for a panorama / large system image.

Usage:
    uv run python inspect_panorama.py <image_path> [window_px]
"""
import sys
from pathlib import Path
import cv2

from sheetsnap.diagnostics import inspect, format_report

if len(sys.argv) < 2:
    print(__doc__); sys.exit(1)
img = cv2.imread(sys.argv[1])
if img is None:
    print(f"cannot read {sys.argv[1]}"); sys.exit(1)
win = int(sys.argv[2]) if len(sys.argv) > 2 else 1000

r = inspect(img, window_w=win)
print(format_report(r))
