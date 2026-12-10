#!/usr/bin/env python3
"""Lock every logo to one size and position, then render the reel, cover, GIF and debug sheets.

Usage:
  python scripts/render.py --frames work/frames --boxes work/boxes.json --out work [--aspect 4:5]
Outputs in --out: reel.mp4, reel_x.mp4 (X/Twitter-safe), preview.gif, cover_3x3.jpg,
debug_grid.jpg, debug_average.jpg, aligned/aligned_NN.png
"""
import argparse
import json
import math
import subprocess
import wave
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

W, H, SR = 1080, 1920, 48000  # W/H are reset from --aspect in main()


def align(frames, boxes, out_dir: Path):
    # Shared logo width = the largest logo (relative to its frame), so every frame is only ever
    # zoomed in (scale >= 1) and no frame needs padding.
    rel = max(boxes[p.name][2] / Image.open(p).width for p in frames)
    target = rel * W
    print(f"Shared logo width: {target:.0f}px of {W}, centered at ({W // 2}, {H // 2})")
    adir = out_dir / "aligned"
    adir.mkdir(parents=True, exist_ok=True)
    paths = []
    for i, p in enumerate(frames, 1):
        im = Image.open(p).convert("RGB")
        cx, cy, w = boxes[p.name][:3]
        s = target / w
        ww, wh = W / s, H / s
        left = min(max(0.0, cx - ww / 2), im.width - ww)
        top = min(max(0.0, cy - wh / 2), im.height - wh)
        out = im.transform((W, H), Image.Transform.AFFINE, (1 / s, 0, left, 0, 1 / s, top),
                           resample=Image.Resampling.BICUBIC)
        dst = adir / f"aligned_{i:02d}.png"
        out.save(dst)
        paths.append(dst)
    return paths, target


def debug_sheets(paths, target, logo_aspect, out_dir: Path):
    cols = 4
    rows = math.ceil(len(paths) / cols)
    tw, th = 270, round(270 * H / W)
    grid = Image.new("RGB", (cols * tw, rows * th))
    acc = np.zeros((H, W, 3), np.float64)
    hw, hh = target / 2, target * logo_aspect / 2
    for i, p in enumerate(paths):
        im = Image.open(p)
        acc += np.asarray(im, np.float64)
        d = ImageDraw.Draw(im)
        d.rectangle([W / 2 - hw, H / 2 - hh, W / 2 + hw, H / 2 + hh], outline=(255, 40, 40), width=5)
        d.line([W / 2, H / 2 - 30, W / 2, H / 2 + 30], fill=(0, 255, 0), width=4)
        d.line([W / 2 - 30, H / 2, W / 2 + 30, H / 2], fill=(0, 255, 0), width=4)
        r, c = divmod(i, cols)
        grid.paste(im.resize((tw, th), Image.LANCZOS), (c * tw, r * th))
    grid.save(out_dir / "debug_grid.jpg", quality=90)
    Image.fromarray((acc / len(paths)).clip(0, 255).astype(np.uint8)).save(out_dir / "debug_average.jpg", quality=90)


def cover(paths, picks, out_dir: Path):
    canvas = Image.new("RGB", (W, H))
    for k, i in enumerate(picks[:9]):
        r, c = divmod(k, 3)
        canvas.paste(Image.open(paths[i]).resize((W // 3, H // 3), Image.LANCZOS), (c * W // 3, r * H // 3))
    canvas.save(out_dir / "cover_3x3.jpg", quality=95, subsampling=0)


def preview_gif(paths, sec, out_dir: Path):
    tiles = [Image.open(p).resize((360, round(360 * H / W)), Image.LANCZOS).convert("P", palette=Image.ADAPTIVE, colors=192)
             for p in paths]
    tiles[0].save(out_dir / "preview.gif", save_all=True, append_images=tiles[1:],
                  duration=int(sec * 1000), loop=0, optimize=True)


def shutter_track(n_cuts, sec, path: Path, seed=7):
    """Dry two-stage mechanical shutter (open + softer close) on every cut, ~-10 dBFS peak."""
    rng = np.random.default_rng(seed)
    n = int(math.ceil(n_cuts * sec * SR))
    buf = np.zeros((n, 2), np.float32)
    t = np.arange(int(0.14 * SR)) / SR
    for k in range(n_cuts):
        noise = rng.standard_normal(t.size).astype(np.float32)
        hp = np.empty_like(noise)  # one-pole high-pass: crisp, not boomy
        prev_x = prev_y = 0.0
        for j, x in enumerate(noise):
            prev_y = 0.86 * (prev_y + x - prev_x)
            prev_x = x
            hp[j] = prev_y
        gap = 0.085 + rng.uniform(-0.006, 0.006)
        env = np.exp(-t / 0.006) + 0.6 * np.exp(-np.maximum(0, t - gap) / 0.009) * (t >= gap)
        click = hp * env * rng.uniform(0.85, 1.0)
        pan = rng.uniform(-0.12, 0.12)
        i0 = int(round(k * sec * SR))
        i1 = min(n, i0 + click.size)
        buf[i0:i1, 0] += click[: i1 - i0] * (1 - max(0, pan))
        buf[i0:i1, 1] += click[: i1 - i0] * (1 - max(0, -pan))
    buf *= 0.316 / (np.abs(buf).max() + 1e-6)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes((buf * 32767).astype(np.int16).tobytes())


def ffmpeg(args):
    subprocess.run(["ffmpeg", "-y", "-v", "error", *args], check=True)


def render(paths, sec, loops, out_dir: Path):
    lst = out_dir / "concat.txt"
    seq = [p for _ in range(loops) for p in paths]
    lines = [f"file '{p.resolve().as_posix()}'\nduration {sec:.4f}" for p in seq] + [f"file '{seq[-1].resolve().as_posix()}'"]
    lst.write_text("\n".join(lines) + "\n")
    wav = out_dir / "shutter.wav"
    shutter_track(len(seq), sec, wav)
    total = f"{len(seq) * sec:.4f}"
    reel = out_dir / "reel.mp4"
    ffmpeg(["-f", "concat", "-safe", "0", "-i", str(lst), "-i", str(wav), "-t", total,
            "-vf", "fps=30,noise=alls=5:allf=t+u,format=yuv420p",
            "-c:v", "libx264", "-preset", "slow", "-crf", "16",
            "-c:a", "aac", "-b:a", "256k", "-ar", str(SR), "-movflags", "+faststart", str(reel)])
    # X/Twitter: portrait max 1200x1900 and <=25 Mbps.
    k = min(1.0, 1200 / W, 1900 / H)
    xw, xh = int(W * k) // 2 * 2, int(H * k) // 2 * 2
    ffmpeg(["-i", str(reel), "-vf", f"scale={xw}:{xh}:flags=lanczos,format=yuv420p",
            "-c:v", "libx264", "-profile:v", "high", "-preset", "slow", "-b:v", "16M", "-maxrate", "20M",
            "-bufsize", "32M", "-c:a", "aac", "-b:a", "192k", "-ar", str(SR), "-movflags", "+faststart",
            str(out_dir / "reel_x.mp4")])
    lst.unlink()
    wav.unlink()
    return reel


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames", default="work/frames")
    ap.add_argument("--boxes", default="work/boxes.json")
    ap.add_argument("--out", default="work")
    ap.add_argument("--sec-per-frame", type=float, default=0.16)
    ap.add_argument("--loops", type=int, default=2)
    ap.add_argument("--aspect", default="9:16", help="Output aspect ratio, e.g. 9:16 or 4:5 (width is 1080).")
    ap.add_argument("--cover", default="0,1,4,6,8,10,12,13,14", help="Frame indices (0-based) for the 3x3 cover.")
    args = ap.parse_args()

    global W, H
    aw, ah = (float(x) for x in args.aspect.split(":"))
    W, H = 1080, round(1080 * ah / aw / 2) * 2
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    frames = sorted(Path(args.frames).glob("*.png"))
    boxes = json.loads(Path(args.boxes).read_text())
    paths, target = align(frames, boxes, out_dir)
    b0 = next(iter(boxes.values()))
    debug_sheets(paths, target, (b0[3] / b0[2]) if len(b0) > 3 else 1.0, out_dir)
    cover(paths, [int(x) for x in args.cover.split(",")], out_dir)
    preview_gif(paths, args.sec_per_frame, out_dir)
    reel = render(paths, args.sec_per_frame, args.loops, out_dir)
    print(f"Done: {reel}  (inspect debug_average.jpg: the logo should be sharp)")


if __name__ == "__main__":
    main()
