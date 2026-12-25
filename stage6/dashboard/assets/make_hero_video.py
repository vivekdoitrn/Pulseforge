"""Generates the Overview hero loop (original illustrative animation, drawn with code: no third-party footage).
Output: static/hero_loop.mp4 (silent, H.264), static/hero_loop.webm (VP9) and static/hero_poster.jpg. Needs numpy, Pillow, scipy and ffmpeg. Fully deterministic (fixed seed).
Usage: python stage6/dashboard/assets/make_hero_video.py"""
import math, subprocess, sys, tempfile, shutil
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter

OUT = Path(__file__).resolve().parents[1] / "static"
W, H, S = 1280, 540, 2            # output size and supersampling factor
FPS, SECS = 24, 8; N = FPS * SECS; T = float(SECS)
AMBER = (224, 165, 38); STEEL = (92, 108, 128); DARK = (14, 18, 23)
rng = np.random.default_rng(7)

def gear(d, cx, cy, r, teeth, ang, col, width):
    pts = []
    for i in range(teeth * 4):
        a = ang + i * math.pi * 2 / (teeth * 4); rr = r * (1.14 if i % 4 in (1, 2) else 1.0)
        pts.append((cx + rr * math.cos(a), cy + rr * math.sin(a)))
    d.polygon(pts, outline=col, width=width); d.ellipse((cx - r * .35, cy - r * .35, cx + r * .35, cy + r * .35), outline=col, width=width)

def background(ph):
    img = Image.new("RGB", (W * S, H * S), DARK); d = ImageDraw.Draw(img)
    for x in range(0, W * S, 64 * S): d.line((x, 0, x, H * S), fill=(24, 31, 40), width=S)          # blueprint grid
    for y in range(0, H * S, 64 * S): d.line((0, y, W * S, y), fill=(24, 31, 40), width=S)
    # turning gears: rotation per loop is a whole number of tooth steps, so the loop is seamless
    for cx, cy, r, z, k, sgn in ((1000, 150, 150, 18, 1, 1), (1000 + 150 * 1.14 + 105 * 1.14 - 4, 150 + 20, 105, 12, 1.5, -1), (160, 470, 120, 14, 1, -1)):
        gear(d, cx * S, cy * S, r * S, z, sgn * ph * 2 * math.pi / z * k * 2, (58, 70, 86), 3 * S)
    # robotic arm, two links, low contrast
    bx, by = 330, 500; a1 = -1.15 + .35 * math.sin(2 * math.pi * ph); a2 = .9 + .5 * math.sin(2 * math.pi * ph + 1.2)
    x1, y1 = bx + 210 * math.cos(a1), by + 210 * math.sin(a1); x2, y2 = x1 + 170 * math.cos(a1 + a2), y1 + 170 * math.sin(a1 + a2)
    for p, q, w in (((bx, by), (x1, y1), 26), ((x1, y1), (x2, y2), 18)): d.line((p[0] * S, p[1] * S, q[0] * S, q[1] * S), fill=(40, 50, 64), width=w * S)
    for p in ((bx, by), (x1, y1), (x2, y2)): d.ellipse(((p[0] - 17) * S, (p[1] - 17) * S, (p[0] + 17) * S, (p[1] + 17) * S), fill=(52, 64, 80))
    bg = np.asarray(img.resize((W, H), Image.LANCZOS), dtype=np.float32)
    return gaussian_filter(bg, (2.2, 2.2, 0))                                                          # depth of field

SPARKS = [(rng.random(), rng.uniform(-1, 1), rng.uniform(1.2, 3.4), rng.uniform(.5, 1.0)) for _ in range(70)]   # phase offset, side, speed, life

def frame(i):
    ph = i / N; img = Image.new("RGB", (W * S, H * S), (0, 0, 0)); d = ImageDraw.Draw(img)
    base = background(ph)
    # machine: workpiece and gantry in front
    wy = 400; d.rectangle((250 * S, wy * S, 1030 * S, (wy + 80) * S), fill=(30, 38, 49), outline=(70, 84, 102), width=2 * S)
    d.rectangle((250 * S, wy * S, 1030 * S, (wy + 8) * S), fill=(46, 58, 74))
    d.rectangle((120 * S, 90 * S, 1160 * S, 112 * S), fill=(34, 43, 56), outline=(70, 84, 102), width=2 * S)       # rail
    cx = 640 + 330 * math.sin(2 * math.pi * ph)                                                                  # carriage position
    for k in range(0, 1040, 52): d.line(((120 + k) * S, 92 * S, (120 + k) * S, 110 * S), fill=(52, 64, 80), width=S)
    d.rectangle(((cx - 56) * S, 100 * S, (cx + 56) * S, 150 * S), fill=(48, 60, 76), outline=(96, 112, 132), width=2 * S)
    d.rectangle(((cx - 34) * S, 150 * S, (cx + 34) * S, 262 * S), fill=(40, 50, 64), outline=(96, 112, 132), width=2 * S)    # spindle
    d.rectangle(((cx - 6) * S, 262 * S, (cx + 6) * S, (wy - 2) * S), fill=(150, 165, 184))                                  # cutter
    spin = ph * 2 * math.pi * 40                                                                                   # integer turns per loop
    for k in range(4):
        yy = 272 + ((k * 28 + spin * 9) % 112); d.line(((cx - 6) * S, yy * S, (cx + 6) * S, (yy - 9) * S), fill=(70, 80, 94), width=2 * S)
    d.rectangle(((cx - 34) * S, 248 * S, (cx + 34) * S, 258 * S), fill=AMBER)                                       # amber collar
    fg = np.asarray(img.resize((W, H), Image.LANCZOS), dtype=np.float32)
    mask = (fg.sum(2, keepdims=True) > 0)
    comp = np.where(mask, fg, base)
    # glow: cut trail, tool tip and sparks on an additive layer
    gl = Image.new("RGB", (W * S, H * S), (0, 0, 0)); g = ImageDraw.Draw(gl)
    for k in range(0, 1000):                                                                                       # heat trail behind the tool
        xx = 250 + k * .78; phx = (math.asin(max(-1, min(1, (xx - 640) / 330))) / (2 * math.pi)) % 1.0
        for pp in (phx, (.5 - phx) % 1.0):
            age = (ph - pp) % 1.0
            if age < .22 and ph > 0: g.line((xx * S, wy * S, (xx + 1) * S, wy * S), fill=tuple(int(c * (1 - age / .22) ** 2) for c in (255, 120, 30)), width=5 * S)
    g.ellipse(((cx - 15) * S, (wy - 15) * S, (cx + 15) * S, (wy + 15) * S), fill=(255, 150, 40))
    vx = 330 * 2 * math.pi / T * math.cos(2 * math.pi * ph)
    for off, side, sp, life in SPARKS:
        age = ((ph - off) % 1.0) * 1.6
        if age > life * .6: continue
        t = age * 1.0
        x = cx + (side * 26 + side * sp * 70 * t) + np.sign(vx) * -8 * t * 40; y = wy - 4 - (150 * sp * t - 330 * t * t)
        fade = max(0, 1 - age / (life * .6)); r = 2.2
        g.line((x * S, y * S, (x - side * 5) * S, (y + 7) * S), fill=(int(255 * fade), int(190 * fade), int(70 * fade)), width=int(r * S))
    gla = np.asarray(gl.resize((W, H), Image.LANCZOS), dtype=np.float32)
    comp = comp + gla + gaussian_filter(gla, (14, 14, 0)) * 1.6 + gaussian_filter(gla, (40, 40, 0)) * 1.2
    yy, xx = np.mgrid[0:H, 0:W]; vig = 1 - .55 * (((xx - W / 2) / (W / 2)) ** 2 * .6 + ((yy - H / 2) / (H / 2)) ** 2 * .9)     # vignette
    comp = 255.0 * np.clip(comp / 255.0, 0, 1) ** 0.72 * 1.12                                                  # lift the dark scene (tone curve)
    comp = comp * np.clip(vig, .35, 1)[..., None]
    comp[..., 2] *= 1.04
    return Image.fromarray(np.clip(comp, 0, 255).astype(np.uint8))

if __name__ == "__main__":
    OUT.mkdir(exist_ok=True); tmp = Path(tempfile.mkdtemp())
    for i in range(N): frame(i).save(tmp / f"f{i:04d}.png")
    frame(int(N * .30)).save(OUT / "hero_poster.jpg", quality=84, optimize=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS), "-i", str(tmp / "f%04d.png"), "-an", "-c:v", "libx264", "-preset", "slow", "-crf", "30", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(OUT / "hero_loop.mp4")], check=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(OUT / "hero_loop.mp4"), "-an", "-c:v", "libvpx-vp9", "-crf", "38", "-b:v", "0", "-row-mt", "1", str(OUT / "hero_loop.webm")], check=True)   # WebM fallback for browsers without H.264
    shutil.rmtree(tmp); print("written", OUT)
