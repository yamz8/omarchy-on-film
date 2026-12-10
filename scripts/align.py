#!/usr/bin/env python3
"""Find the logo in every frame by multi-scale edge template matching (normalized cross-correlation).

Works for logos of any shape and any material (printed, embossed, neon, engraved) because it
matches the logo's edge structure rather than its color. Writes boxes.json:
  {frame_name: [cx, cy, width, height]} in source-frame pixels.

Usage:
  python scripts/align.py --frames work/frames --logo /usr/share/omarchy/icon.png --out work/boxes.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter


def load_logo(path: Path) -> Image.Image:
    """Logo as a grayscale shape mask, cropped tight (alpha if present, else dark-on-light)."""
    im = Image.open(path)
    if "A" in im.getbands():
        mask = im.getchannel("A")
    else:
        mask = Image.eval(im.convert("L"), lambda v: 255 - v)
    ys, xs = np.where(np.asarray(mask) > 127)
    return mask.crop((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))


def edges(img: Image.Image, blur: float) -> np.ndarray:
    a = np.asarray(img.filter(ImageFilter.GaussianBlur(blur)), dtype=np.float32)
    gx = np.zeros_like(a)
    gy = np.zeros_like(a)
    gx[:, 1:-1] = a[:, 2:] - a[:, :-2]
    gy[1:-1] = a[2:] - a[:-2]
    return np.hypot(gx, gy)


def window_sums(img: np.ndarray, h: int, w: int) -> np.ndarray:
    s = np.pad(img, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    return s[h:, w:] - s[:-h, w:] - s[h:, :-w] + s[:-h, :-w]


def ncc(field: np.ndarray, tmpl: np.ndarray) -> np.ndarray:
    th, tw = tmpl.shape
    t = tmpl - tmpl.mean()
    t /= np.linalg.norm(t) + 1e-6
    h, w = field.shape
    shape = (h + th, w + tw)
    corr = np.fft.irfft2(np.fft.rfft2(field, s=shape) * np.fft.rfft2(t[::-1, ::-1], s=shape), s=shape)
    corr = corr[th - 1:h, tw - 1:w]
    s1 = window_sums(field, th, tw)
    s2 = window_sums(field * field, th, tw)
    return corr / np.sqrt(np.maximum(s2 - s1 * s1 / (th * tw), 1e-3))


def search(gray: Image.Image, logo: Image.Image, work_w: int, widths, blur: float):
    small = gray.resize((work_w, round(gray.height * work_w / gray.width)), Image.LANCZOS)
    field = edges(small, blur)
    best_score, best = -1.0, None
    for tw in widths:
        th = max(4, round(tw * logo.height / logo.width))
        tw = max(4, round(tw))
        r = ncc(field, edges(logo.resize((tw, th), Image.LANCZOS), blur))
        iy, ix = np.unravel_index(np.argmax(r), r.shape)
        if r[iy, ix] > best_score:
            best_score, best = float(r[iy, ix]), (ix, iy, tw, th)
    ix, iy, tw, th = best
    f = gray.width / work_w
    return best_score, ((ix + tw / 2) * f, (iy + th / 2) * f, tw * f)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames", default="work/frames")
    ap.add_argument("--logo", default="/usr/share/omarchy/icon.png")
    ap.add_argument("--out", default="work/boxes.json")
    ap.add_argument("--min-width", type=float, default=0.30, help="Smallest logo width as a fraction of frame width.")
    ap.add_argument("--max-width", type=float, default=0.94, help="Largest logo width as a fraction of frame width.")
    args = ap.parse_args()

    logo = load_logo(Path(args.logo))
    boxes = {}
    for p in sorted(Path(args.frames).glob("*.png")):
        gray = Image.open(p).convert("L")
        # Coarse pass at 360 px wide, then a fine pass at 900 px within +-6% of the coarse size.
        coarse = np.arange(360 * args.min_width, 360 * args.max_width, 4)
        s1, (cx, cy, w) = search(gray, logo, 360, coarse, 1.2)
        k = 900 / gray.width
        s2, (cx2, cy2, w2) = search(gray, logo, 900, np.linspace(w * k * 0.94, w * k * 1.06, 13), 1.5)
        if abs(cx2 - cx) > 0.08 * w or abs(cy2 - cy) > 0.08 * w:  # fine pass wandered off; keep coarse
            cx2, cy2, w2, s2 = cx, cy, w, s1
        boxes[p.name] = [round(cx2, 2), round(cy2, 2), round(w2, 2), round(w2 * logo.height / logo.width, 2)]
        flag = "  <-- low score, check debug_grid.jpg" if s2 < 0.35 else ""
        print(f"{p.name:50s} score={s2:.3f} center=({cx2:.0f},{cy2:.0f}) width={w2:.0f}{flag}", flush=True)

    Path(args.out).write_text(json.dumps(boxes, indent=1))
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
