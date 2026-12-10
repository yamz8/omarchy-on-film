#!/usr/bin/env python3
"""Generate the 9:16 frames with Gemini (Nano Banana 3), sending the logo as an image reference.

Usage:
  export GEMINI_API_KEY=...
  python scripts/generate.py --prompts prompts.json --logo /usr/share/omarchy/icon.png --out work/frames
"""
import argparse
import base64
import io
import json
import os
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

API = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"


def logo_reference(path: Path) -> str:
    """Flatten the (possibly transparent) logo onto white with padding; return base64 PNG."""
    im = Image.open(path).convert("RGBA")
    side = max(im.size)
    canvas = Image.new("RGBA", (int(side * 1.14), int(side * 1.14)), "white")
    canvas.alpha_composite(im, ((canvas.width - im.width) // 2, (canvas.height - im.height) // 2))
    canvas = canvas.convert("RGB").resize((1024, 1024), Image.NEAREST)
    buf = io.BytesIO()
    canvas.save(buf, "PNG")
    return base64.b64encode(buf.getvalue()).decode()


def generate(key, model, ref_b64, prompt, size, aspect, out: Path, label, retries=6):
    body = {
        "contents": [{"parts": [
            {"inline_data": {"mime_type": "image/png", "data": ref_b64}},
            {"text": "The reference image above is the exact emblem (shape only; recolor and "
                     "change material to suit the scene). " + prompt},
        ]}],
        "generationConfig": {"responseModalities": ["IMAGE"],
                             "imageConfig": {"aspectRatio": aspect, "imageSize": size}},
    }
    req_body = json.dumps(body).encode()
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(API.format(model=model), req_body,
                                         {"Content-Type": "application/json", "x-goog-api-key": key})
            resp = json.load(urllib.request.urlopen(req, timeout=300))
            for cand in resp.get("candidates", []):
                for part in cand.get("content", {}).get("parts", []):
                    data = part.get("inlineData") or part.get("inline_data")
                    if data and data.get("data"):
                        out.write_bytes(base64.b64decode(data["data"]))
                        return f"{label} saved {out.name}"
            err = f"no image in response: {str(resp)[:200]}"
        except urllib.error.HTTPError as e:
            err = f"HTTP {e.code}: {e.read().decode(errors='replace')[:200]}"
        except Exception as e:  # network hiccups, timeouts
            err = repr(e)[:200]
        print(f"{label} attempt {attempt} failed: {err}", flush=True)
        time.sleep(8 * attempt)
    return f"{label} FAILED"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prompts", default="prompts.json")
    ap.add_argument("--logo", default="/usr/share/omarchy/icon.png", help="Logo image used as the shape reference.")
    ap.add_argument("--out", default="work/frames")
    ap.add_argument("--model", default="gemini-nano-banana-3")
    ap.add_argument("--size", default="2K", choices=["1K", "2K", "4K"])
    ap.add_argument("--aspect", default="9:16", help="e.g. 9:16, 4:5, 1:1")
    ap.add_argument("--only", default="", help="Comma-separated 1-based frame numbers to generate (default: all).")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not key:
        raise SystemExit("Set GEMINI_API_KEY first.")
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    ref = logo_reference(Path(args.logo))
    items = json.loads(Path(args.prompts).read_text())
    only = {int(x) for x in args.only.split(",") if x.strip()}

    def job(pair):
        i, item = pair
        out = out_dir / f"frame_{i:02d}_{item['slug']}.png"
        if out.exists() and out.stat().st_size > 10_000:
            return f"[{i:02d}] cached {out.name}"
        if only and i not in only:
            return f"[{i:02d}] skipped"
        return generate(key, args.model, ref, item["prompt"], args.size, args.aspect, out, f"[{i:02d}]")

    with ThreadPoolExecutor(args.workers) as ex:
        for line in ex.map(job, enumerate(items, 1)):
            print(line, flush=True)


if __name__ == "__main__":
    main()
