# Omarchy On Film

A 5-second 35mm-style match-cut reel of the [Omarchy](https://omarchy.org) logo on 16 real-world surfaces: enamel, neon, leather, PCB, cast iron, and more. Each frame was generated with Gemini (Nano Banana 3), then locked to the same size and position so the logo holds still while everything around it changes.

<p align="center">
  <img src="assets/preview.gif" width="300" alt="Omarchy On Film match-cut preview" />
  &nbsp;&nbsp;
  <img src="assets/cover_3x3.jpg" width="300" alt="3x3 contact-sheet cover" />
</p>

▶ **Full reel with sound:** [`assets/omarchy_on_film.mp4`](assets/omarchy_on_film.mp4) (1064×1892, 30 fps, sized for X/Twitter)

<details>
<summary><strong>Alignment proof</strong>: all 16 frames averaged together</summary>
<br/>
<p align="center">
  <img src="assets/alignment_proof.jpg" width="300" alt="16-frame onion-skin average" />
  &nbsp;&nbsp;
  <img src="assets/alignment_grid.jpg" width="300" alt="16 aligned frames with reference box" />
</p>
If any frame were off by even a few pixels, the averaged logo would blur. It stays sharp.
</details>

---

## Part 2: the wordmark

The same recipe applied to the OMARCHY wordmark (`/usr/share/omarchy/logo.svg`): 16 new surfaces chosen for wide lettering (shop-window gold leaf, enamel street sign, bronze plaque, neon, rubber stamp…), in **4:5**, which shows almost uncropped in the X timeline.

<p align="center">
  <img src="assets/wordmark/preview.gif" width="300" alt="Omarchy wordmark match-cut preview" />
  &nbsp;&nbsp;
  <img src="assets/wordmark/cover_3x3.jpg" width="300" alt="Wordmark 3x3 contact-sheet cover" />
</p>

▶ **Full reel with sound:** [`assets/wordmark/omarchy_wordmark_on_film.mp4`](assets/wordmark/omarchy_wordmark_on_film.mp4) (1080×1350, 30 fps)

Text is where image models usually slip, but with the wordmark as a reference image Nano Banana 3 spelled all 16 frames correctly with the exact blocky letterforms. Prompts are in [`prompts_wordmark.json`](prompts_wordmark.json); the alignment proof is in [`assets/wordmark/`](assets/wordmark/).

---

## How it was made

### 1. Generate 16 frames, with the logo as an image reference

Image models don't know the Omarchy mark, and text alone won't reproduce its exact pixel geometry. So each request sends the logo image (`/usr/share/omarchy/icon.png` on an Omarchy machine) together with a prompt like:

> Vertical 9:16 35mm analog film macro photograph (Kodak Portra 400). Dead-center … is the Omarchy emblem reproduced EXACTLY from the reference image … Weathered 1960s porcelain enamel wall sign in cream with the emblem in fired leaf-green enamel …

All 16 prompts are in [`prompts.json`](prompts.json). The model kept the shape accurate on every surface.

### 2. Find the logo in every frame

The model never puts the logo at exactly the same size: here it ranged from 56% to 85% of the frame width. The usual trick of finding the logo by color contrast fails on a thin, square, maze-like mark that is sometimes embossed leather, sometimes glowing neon.

[`scripts/align.py`](scripts/align.py) does multi-scale **edge template matching** instead. It turns the logo and each frame into edge maps, then slides the logo across the frame at many sizes using FFT-based normalized cross-correlation. Matching edges rather than colors makes it work regardless of material, color, or whether the logo is light-on-dark or dark-on-light.

### 3. Lock, render, and add sound

[`scripts/render.py`](scripts/render.py) crops and scales every frame so the logo lands at the same size and center. It only ever zooms in, so no frame needs padding. It then cuts them together at 0.16 s per frame with a dry mechanical shutter click on every cut, adds light film grain with FFmpeg, and writes the reel, an X-ready copy, the GIF, the 3×3 cover and the debug sheets.

---

## Run it yourself

Requirements: Python 3.10+, FFmpeg, and a [Gemini API key](https://aistudio.google.com/apikey).

```bash
pip install -r requirements.txt
export GEMINI_API_KEY="your-key"

python scripts/generate.py --prompts prompts.json --logo /usr/share/omarchy/icon.png --out work/frames
python scripts/align.py    --frames work/frames --logo /usr/share/omarchy/icon.png --out work/boxes.json
python scripts/render.py   --frames work/frames --boxes work/boxes.json --out work
```

Then open `work/debug_average.jpg`: if the logo is sharp, the alignment is good. `align.py` also flags any frame with a low match score.

**The wordmark version (part 2)**, in 4:5:

```bash
rsvg-convert -w 2430 /usr/share/omarchy/logo.svg -o work/wordmark.png
python scripts/generate.py --prompts prompts_wordmark.json --logo work/wordmark.png --out work/wm_frames --aspect 4:5
python scripts/align.py    --frames work/wm_frames --logo work/wordmark.png --out work/wm_boxes.json
python scripts/render.py   --frames work/wm_frames --boxes work/wm_boxes.json --out work/wm --aspect 4:5
```

**Use your own logo:** point `--logo` at any PNG (a transparent background works best) and edit the surfaces in the prompts file. Any logo shape works, and `--aspect` takes `9:16`, `4:5`, `1:1`, etc. A run of 16 frames at 2K is 16 Gemini image calls.

---

## Credits

- The format (16 surfaces, 0.16 s hard cuts, contact-sheet cover) comes from [**Brand On Film**](https://github.com/amirmushichge/brand-on-film-template) by amirmushichge. This repo is an independent reimplementation for the Omarchy mark; no code or assets from that template are included.
- Frames generated with Google's Nano Banana 3 (`gemini-nano-banana-3`).
- This is a fan project, not affiliated with or endorsed by the Omarchy project. The Omarchy logo belongs to its owners.

Code is MIT licensed (see [LICENSE](LICENSE)). The generated images and video are shared for showcase purposes.
