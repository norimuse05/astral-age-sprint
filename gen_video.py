#!/usr/bin/env python3
"""Astral Age Sprint — procedural pilot video generator.

Renders a 60 second vertical (1080x1920) 80s New Age space-magic fantasy
pilot entirely from code: nebula skies, chrome geometry, glowing sigils,
synth pads, and a hooded traveller who opens and closes the film.
Everything is drawn with numpy + Pillow and encoded with ffmpeg; the
soundtrack is synthesised from sine partials with numpy. No stock, no
borrowed art, no real people.

Usage: python3 gen_video.py --out-dir <dir>
Writes video.mp4 (with audio) into <out-dir>.
"""
import argparse
import math
import os
import random
import subprocess
import sys

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter

W, H = 540, 960          # render resolution; ffmpeg upscales to 1080x1920
FPS = 15
DURATION = 60.0
N_FRAMES = int(DURATION * FPS)
SHOT_LEN = DURATION / 8  # 7.5 s per shot

# ---------------------------------------------------------------- palette
DEEP = (10, 6, 32)
VIOLET = (58, 17, 95)
MAGENTA = (255, 93, 162)
PINK = (255, 150, 200)
CYAN = (34, 211, 238)
GOLD = (255, 209, 102)
CHROME_HI = (232, 236, 244)
CHROME_MID = (154, 167, 189)
CHROME_LO = (91, 107, 133)
CLOAK = (16, 10, 38)


def lerp(a, b, t):
    return tuple(int(a[i] + (b[i] - a[i]) * t) for i in range(3))


def smooth_noise(rng, w, h, grid):
    """One octave of smooth value noise via a small random grid upscaled."""
    gw, gh = grid
    small = rng.random((gh, gw)).astype(np.float32)
    img = Image.fromarray((small * 255).astype(np.uint8)).resize(
        (w, h), Image.BICUBIC)
    return np.asarray(img, dtype=np.float32) / 255.0


def nebula(rng, hue_shift=0.0):
    """Airbrushed nebula sky: vertical gradient + layered colour clouds."""
    yy = np.linspace(0, 1, H)[:, None]
    xx = np.linspace(0, 1, W)[None, :]
    base = np.zeros((H, W, 3), dtype=np.float32)
    for c, (top, bot) in enumerate(zip((10, 6, 32), (46, 14, 88))):
        base[:, :, c] = top + (bot - top) * yy
    clouds = np.zeros((H, W), dtype=np.float32)
    for grid, amp in (((6, 11), 0.55), ((11, 20), 0.30), ((22, 40), 0.15)):
        clouds += smooth_noise(rng, W, H, grid) * amp
    clouds = np.clip(clouds - 0.25, 0, 1) ** 1.4
    pink = np.array([255, 93, 162], dtype=np.float32)
    violet = np.array([139, 92, 246], dtype=np.float32)
    teal = np.array([34, 211, 238], dtype=np.float32)
    mix = 0.5 + 0.5 * np.sin(xx * 5.0 + hue_shift + clouds * 4.0)
    tint = pink[None, None, :] * mix[:, :, None] + \
        violet[None, None, :] * (1 - mix)[:, :, None]
    tint = np.where((clouds > 0.45)[:, :, None], teal[None, None, :], tint)
    out = base + tint * (clouds[:, :, None] * 0.85)
    # horizon glow near the bottom third
    glow = np.exp(-((yy - 0.72) ** 2) / 0.02) * 0.35
    out += np.array([255, 170, 120], dtype=np.float32)[None, None, :] * \
        glow[:, :, None]
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


def star_field(rng, n=170):
    stars = []
    for _ in range(n):
        x = rng.uniform(0, W)
        y = rng.uniform(0, H * 0.9)
        r = rng.uniform(0.6, 2.4)
        bright = rng.uniform(0.35, 1.0)
        freq = rng.uniform(0.4, 2.2)
        phase = rng.uniform(0, 6.28)
        tint = rng.choice([0, 1, 2])  # white / warm / cool
        stars.append((x, y, r, bright, freq, phase, tint))
    return stars


def draw_stars(draw, stars, t, big=0):
    for x, y, r, b, f, ph, tint in stars:
        v = b * (0.65 + 0.35 * math.sin(2 * math.pi * f * t + ph))
        if v < 0.12:
            continue
        col = [(255, 255, 255), (255, 224, 178), (190, 225, 255)][tint]
        col = tuple(int(c * v) for c in col)
        draw.ellipse([x - r, y - r, x + r, y + r], fill=col)
        if r > 1.9 and v > 0.8:  # sparkle cross on the brightest stars
            draw.line([x - r * 3, y, x + r * 3, y], fill=col, width=1)
            draw.line([x, y - r * 3, x, y + r * 3], fill=col, width=1)


def draw_traveller(draw, cx, cy, s, rim=CYAN, cloak=CLOAK):
    """Hooded traveller silhouette, s = height in px. Faces away / profile."""
    # cloak: tapered robe
    draw.polygon([
        (cx - 0.16 * s, cy - 0.10 * s), (cx + 0.16 * s, cy - 0.10 * s),
        (cx + 0.30 * s, cy + 0.50 * s), (cx - 0.30 * s, cy + 0.50 * s),
    ], fill=cloak)
    # hood: rounded head + point
    draw.ellipse([cx - 0.17 * s, cy - 0.46 * s,
                  cx + 0.17 * s, cy - 0.14 * s], fill=cloak)
    draw.polygon([
        (cx - 0.15 * s, cy - 0.34 * s), (cx + 0.02 * s, cy - 0.52 * s),
        (cx + 0.17 * s, cy - 0.30 * s),
    ], fill=cloak)
    # face shadow with a faint star-glint eye
    draw.ellipse([cx - 0.09 * s, cy - 0.34 * s,
                  cx + 0.09 * s, cy - 0.20 * s], fill=(5, 3, 16))
    # rim light on the cloak edge (light from the sky)
    draw.line([cx + 0.16 * s, cy - 0.10 * s, cx + 0.30 * s, cy + 0.50 * s],
              fill=rim, width=max(2, int(0.02 * s)))
    draw.arc([cx - 0.17 * s, cy - 0.46 * s, cx + 0.17 * s, cy - 0.14 * s],
             start=300, end=60, fill=rim, width=max(2, int(0.02 * s)))


def draw_staff(draw, glow_draw, cx, cy, s, t):
    x = cx + 0.34 * s
    draw.line([x, cy - 0.30 * s, x, cy + 0.50 * s],
              fill=(40, 30, 70), width=max(3, int(0.025 * s)))
    pulse = 0.75 + 0.25 * math.sin(2 * math.pi * 0.5 * t)
    r = 0.07 * s * pulse
    glow_draw.ellipse([x - r * 3, cy - 0.30 * s - r * 3,
                       x + r * 3, cy - 0.30 * s + r * 3],
                      fill=tuple(int(c * 0.9) for c in GOLD))
    draw.ellipse([x - r, cy - 0.30 * s - r, x + r, cy - 0.30 * s + r],
                 fill=(255, 240, 200))


def draw_sigil(draw, glow_draw, cx, cy, r, t, rot_speed=0.12):
    """Glowing circular sigil: rings, radial ticks, rune marks."""
    ang = 2 * math.pi * rot_speed * t
    for rr, wdt, col in ((r, 4, GOLD), (r * 0.78, 2, CYAN),
                         (r * 0.55, 3, MAGENTA)):
        glow_draw.ellipse([cx - rr, cy - rr, cx + rr, cy + rr],
                          outline=col, width=wdt)
        draw.ellipse([cx - rr, cy - rr, cx + rr, cy + rr],
                     outline=tuple(int(c * 0.9) for c in col), width=max(2, wdt - 1))
    for k in range(12):
        a = ang + k * math.pi / 6
        x0 = cx + math.cos(a) * r * 0.80
        y0 = cy + math.sin(a) * r * 0.80
        x1 = cx + math.cos(a) * r * 0.95
        y1 = cy + math.sin(a) * r * 0.95
        draw.line([x0, y0, x1, y1], fill=GOLD, width=3)
    for k in range(8):  # inner rune ticks, counter-rotating
        a = -ang * 1.6 + k * math.pi / 4
        x0 = cx + math.cos(a) * r * 0.30
        y0 = cy + math.sin(a) * r * 0.30
        x1 = cx + math.cos(a) * r * 0.52
        y1 = cy + math.sin(a) * r * 0.52
        draw.line([x0, y0, x1, y1], fill=CYAN, width=3)
    # heart star
    pr = r * 0.16 * (1 + 0.08 * math.sin(2 * math.pi * t))
    draw.ellipse([cx - pr, cy - pr, cx + pr, cy + pr], fill=(255, 255, 255))
    glow_draw.ellipse([cx - pr * 3, cy - pr * 3, cx + pr * 3, cy + pr * 3],
                      fill=(255, 200, 120))


def draw_chrome_pyramid(draw, glow_draw, cx, cy, s, t):
    """Floating chrome pyramid with a halo ring."""
    bob = math.sin(2 * math.pi * 0.25 * t) * 0.02 * s
    apex = (cx, cy - s * 0.55 + bob)
    left = (cx - s * 0.5, cy + s * 0.35 + bob)
    right = (cx + s * 0.5, cy + s * 0.35 + bob)
    base_mid = (cx, cy + s * 0.35 + bob)
    draw.polygon([apex, left, base_mid], fill=CHROME_HI)
    draw.polygon([apex, base_mid, right], fill=CHROME_MID)
    draw.polygon([left, right, base_mid], fill=CHROME_LO)
    # neon edge
    draw.line([apex, left], fill=CYAN, width=3)
    draw.line([apex, right], fill=MAGENTA, width=3)
    glow_draw.ellipse([cx - s * 0.62, cy - s * 0.12 + bob,
                       cx + s * 0.62, cy + s * 0.12 + bob],
                      outline=CYAN, width=4)
    # orbiting chrome sphere
    a = 2 * math.pi * 0.2 * t
    ox = cx + math.cos(a) * s * 0.75
    oy = cy + math.sin(a) * s * 0.28 + bob
    draw.ellipse([ox - s * 0.09, oy - s * 0.09, ox + s * 0.09, oy + s * 0.09],
                 fill=CHROME_HI, outline=MAGENTA, width=2)


def draw_crystals(draw, glow_draw, base_y, t, rng_seed=7):
    rng = random.Random(rng_seed)
    for i in range(5):
        cx = 60 + i * 105 + rng.uniform(-18, 18)
        h = rng.uniform(150, 300)
        w = rng.uniform(42, 70)
        lean = rng.uniform(-18, 18)
        col = [(150, 220, 255), (200, 160, 255), (255, 150, 200)][i % 3]
        pts = [(cx - w, base_y), (cx - w * 0.5, base_y - h),
               (cx + lean, base_y - h - 46), (cx + w * 0.6, base_y - h * 0.7),
               (cx + w, base_y)]
        draw.polygon(pts, fill=tuple(int(c * 0.55) for c in col),
                     outline=tuple(int(c * 0.95) for c in col))
        draw.line([cx - w * 0.5, base_y - h, cx + lean, base_y - h - 46],
                  fill=(255, 255, 255), width=2)
        gl = 0.6 + 0.4 * math.sin(2 * math.pi * 0.4 * t + i)
        glow_draw.ellipse([cx - w, base_y - h - 60, cx + w, base_y - h + 30],
                          fill=tuple(int(c * 0.35 * gl) for c in col))


def draw_portal(draw, glow_draw, cx, cy, r, t):
    """Vertical ring portal of light with a bright core."""
    breathe = 1 + 0.04 * math.sin(2 * math.pi * 0.6 * t)
    rr = r * breathe
    glow_draw.ellipse([cx - rr, cy - rr * 1.35, cx + rr, cy + rr * 1.35],
                      outline=(120, 220, 255), width=10)
    draw.ellipse([cx - rr, cy - rr * 1.35, cx + rr, cy + rr * 1.35],
                 outline=(255, 255, 255), width=4)
    inner = rr * 0.82
    glow_draw.ellipse([cx - inner, cy - inner * 1.35,
                       cx + inner, cy + inner * 1.35],
                      fill=(60, 120, 220))
    # light beams upward
    for k, off in enumerate((-46, 0, 46)):
        a = 0.25 + 0.1 * math.sin(2 * math.pi * 0.5 * t + k)
        draw.polygon([(cx + off - 8, cy - rr), (cx + off + 8, cy - rr),
                      (cx + off + 26, 0), (cx + off - 26, 0)],
                     fill=(140, 200, 255))


def draw_ridge(draw, y, amp=26):
    pts = [(0, H)]
    for x in range(0, W + 40, 40):
        pts.append((x, y + amp * math.sin(x / 170.0) + amp * 0.4 *
                    math.sin(x / 61.0)))
    pts.append((W, H))
    draw.polygon(pts, fill=(8, 5, 24))


def draw_constellation(draw, glow_draw, t):
    """A great phoenix drawn in stars, wings slowly opening."""
    cx, cy, s = W * 0.5, H * 0.42, 300
    flap = math.sin(2 * math.pi * 0.12 * t) * 0.12
    wing = [(0.0, 0.0), (-0.42, -0.30 - flap), (-0.85, -0.18 - flap),
            (-0.55, 0.05), (-0.95, 0.28), (-0.45, 0.22), (-0.15, 0.12)]
    body = [(0.0, 0.0), (0.12, -0.28), (0.30, -0.42), (0.10, -0.10),
            (0.22, 0.30), (0.05, 0.10), (-0.05, 0.34)]
    for pts, flip in ((wing, 1), (wing, -1), (body, 1)):
        xy = [(cx + px * s * flip, cy + py * s) for px, py in pts]
        draw.line(xy, fill=(255, 220, 150), width=2)
        for x, y in xy:
            draw.ellipse([x - 5, y - 5, x + 5, y + 5], fill=(255, 240, 200))
            glow_draw.ellipse([x - 14, y - 14, x + 14, y + 14],
                              fill=(255, 190, 90))
    # head star
    hx, hy = cx + 0.30 * s, cy - 0.42 * s
    draw.ellipse([hx - 8, hy - 8, hx + 8, hy + 8], fill=(255, 255, 255))


# ---------------------------------------------------------------- shots
def shot_frame(shot, bg, stars, t, lt):
    """Render one frame. t = seconds within the shot, lt = local 0..1."""
    frame = bg.copy()
    glow = Image.new("RGB", (W, H), (0, 0, 0))
    d = ImageDraw.Draw(frame)
    g = ImageDraw.Draw(glow)
    if shot == 0:      # opening: traveller on a ridge under a great moon
        d.ellipse([W - 330, 90, W - 30, 390], fill=(245, 235, 220))
        g.ellipse([W - 360, 60, W, 420], fill=(120, 90, 90))
        draw_stars(d, stars, t)
        draw_ridge(d, H * 0.78)
        draw_traveller(d, W * 0.62, H * 0.60, 300)
        draw_staff(d, g, W * 0.62, H * 0.60, 300, t)
    elif shot == 1:    # nebula cloudscape with a comet
        draw_stars(d, stars, t)
        cx = W * (0.15 + 0.7 * lt)
        cy = H * (0.30 - 0.12 * lt)
        g.line([cx - 150, cy + 60, cx, cy], fill=(160, 220, 255), width=6)
        d.line([cx - 150, cy + 60, cx, cy], fill=(255, 255, 255), width=3)
        d.ellipse([cx - 7, cy - 7, cx + 7, cy + 7], fill=(255, 255, 255))
    elif shot == 2:    # the sigil ignites
        draw_stars(d, stars, t)
        draw_sigil(d, g, W * 0.5, H * 0.44, 210, t)
        draw_ridge(d, H * 0.86)
    elif shot == 3:    # chrome geometry floats
        draw_stars(d, stars, t)
        draw_chrome_pyramid(d, g, W * 0.5, H * 0.42, 230, t)
        draw_ridge(d, H * 0.88)
    elif shot == 4:    # crystal field; traveller reaches for the light
        draw_stars(d, stars, t)
        draw_crystals(d, g, H * 0.92, t)
        draw_traveller(d, W * 0.72, H * 0.66, 190)
    elif shot == 5:    # the portal opens; traveller walks toward it
        draw_stars(d, stars, t)
        walk = W * (0.30 + 0.10 * lt)
        draw_portal(d, g, W * 0.5, H * 0.40, 130, t)
        draw_ridge(d, H * 0.86)
        draw_traveller(d, walk, H * 0.68, 210)
    elif shot == 6:    # constellation phoenix above the traveller
        draw_stars(d, stars, t)
        draw_constellation(d, g, t)
        draw_ridge(d, H * 0.84)
        draw_traveller(d, W * 0.5, H * 0.66, 200)
    else:              # closing: traveller returns, sigil on the cloak
        d.ellipse([W * 0.5 - 120, 120, W * 0.5 + 120, 360],
                  fill=(255, 244, 214))
        g.ellipse([W * 0.5 - 160, 80, W * 0.5 + 160, 400],
                  fill=(140, 110, 80))
        draw_stars(d, stars, t)
        draw_ridge(d, H * 0.78)
        draw_traveller(d, W * 0.5, H * 0.60, 300, rim=GOLD)
        draw_sigil(d, g, W * 0.5, H * 0.60, 42, t, rot_speed=0.3)
        draw_staff(d, g, W * 0.5, H * 0.60, 300, t)
    # merge glow (screen blend) + gentle blur for the airbrush feel
    frame = ImageChops.screen(frame, glow.filter(ImageFilter.GaussianBlur(6)))
    # slow push-in: zoom 1.00 -> 1.06 across the shot
    z = 1.0 + 0.06 * lt
    zw, zh = int(W * z), int(H * z)
    big = frame.resize((zw, zh), Image.BICUBIC)
    dx = int((zw - W) * 0.5 * (1 - lt))
    dy = int((zh - H) * 0.35)
    return big.crop((dx, dy, dx + W, dy + H))


def synth_audio(path, duration=DURATION, sr=44100):
    """Slow synth pads: four chords, detuned partials, bell plucks."""
    chords = [
        [110.0, 130.81, 164.81, 246.94],   # A2 C3 E3 B3  (Am9)
        [87.31, 110.0, 130.81, 164.81],   # F2 A2 C3 E3  (Fmaj7)
        [130.81, 164.81, 196.0, 246.94],  # C3 E3 G3 B3  (Cmaj7)
        [98.0, 123.47, 146.83, 220.0],    # G2 B2 D3 A3  (Gadd9)
    ]
    n = int(duration * sr)
    t = np.arange(n, dtype=np.float32) / sr
    out = np.zeros(n, dtype=np.float32)
    chord_len = duration / len(chords)
    for ci, freqs in enumerate(chords):
        start = int(ci * chord_len * sr)
        end = int(min((ci + 1) * chord_len + 1.0, duration) * sr)
        seg = t[start:end] - t[start]
        env = np.minimum(1.0, seg / 2.5) * np.minimum(
            1.0, (t[end - 1] - t[start:end] + 1.0) / 2.5)
        env = np.clip(env, 0, 1)
        pad = np.zeros(end - start, dtype=np.float32)
        for f in freqs:
            for mult, amp in ((1.0, 0.30), (2.0, 0.12), (3.0, 0.05),
                              (0.5, 0.14)):
                det = 1.0 + 0.0015 * np.sin(2 * np.pi * 0.07 * seg)
                pad += amp * np.sin(2 * math.pi * f * mult * det * seg)
        trem = 0.85 + 0.15 * np.sin(2 * math.pi * 0.11 * seg + ci)
        out[start:end] += pad * env * trem
    # bell plucks on the pentatonic at each shot change
    pent = [440.0, 523.25, 587.33, 659.25, 783.99, 880.0]
    for i in range(8):
        at = int(i * SHOT_LEN * sr)
        f = pent[i % len(pent)]
        ln = int(2.2 * sr)
        seg = np.arange(ln, dtype=np.float32) / sr
        decay = np.exp(-seg * 2.2)
        tone = (np.sin(2 * math.pi * f * seg) * 0.5 +
                np.sin(2 * math.pi * f * 2.76 * seg) * 0.12) * decay
        e = min(ln, n - at)
        out[at:at + e] += tone[:e] * 0.5
    out = np.tanh(out * 1.4) * 0.8
    stereo = np.stack([out, out * 0.96], axis=1)
    pcm = (np.clip(stereo, -1, 1) * 32767).astype(np.int16)
    import wave
    with wave.open(path, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    rng = random.Random(20261207)
    nprng = np.random.RandomState(20261207)
    bgs, starsets = [], []
    for s in range(8):
        bgs.append(nebula(nprng, hue_shift=s * 0.7))
        starsets.append(star_field(rng, n=150 + s * 8))
    # vignette (shared)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    dist = np.sqrt(((xx - W / 2) / (W / 2)) ** 2 +
                   ((yy - H / 2) / (H / 2)) ** 2)
    vig = np.clip(1 - 0.28 * np.clip(dist - 0.75, 0, 1) ** 2, 0, 1)
    vig_img = Image.fromarray((vig * 255).astype(np.uint8)).convert("L")

    audio = os.path.join(args.out_dir, "audio.wav")
    synth_audio(audio)
    tmp = os.path.join(args.out_dir, "video_noaudio.mp4")
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt",
           "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
           "-preset", "medium", "-movflags", "+faststart", tmp]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for i in range(N_FRAMES):
        gt = i / FPS
        shot = min(7, int(gt // SHOT_LEN))
        lt = (gt - shot * SHOT_LEN) / SHOT_LEN
        frame = shot_frame(shot, bgs[shot], starsets[shot],
                           gt - shot * SHOT_LEN, lt)
        frame = Image.composite(frame, Image.new("RGB", (W, H), (0, 0, 0)),
                                vig_img)
        proc.stdin.write(frame.tobytes())
        if i % 150 == 0:
            print(f"frame {i}/{N_FRAMES} shot {shot}", flush=True)
    proc.stdin.close()
    proc.wait()
    if proc.returncode != 0:
        sys.exit("ffmpeg video encode failed")
    final = os.path.join(args.out_dir, "video.mp4")
    mux = ["ffmpeg", "-v", "error", "-y", "-i", tmp, "-i", audio,
           "-c:v", "copy", "-c:a", "aac", "-b:a", "160k",
           "-shortest", final]
    subprocess.run(mux, check=True)
    os.remove(tmp)
    print("wrote", final)


if __name__ == "__main__":
    main()
