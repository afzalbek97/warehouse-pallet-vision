"""Build a short, privacy-safe demo GIF from a counting run.

Takes the raw video and the annotated video the counting script wrote
(same frames, same order), blurs the raw scene so labels, brands and faces
are unreadable, and puts back only the overlay the script drew (lines,
boxes, counter panel). Selected time windows are joined into one GIF.

Example:
    python tools/make_demo_gif.py --raw raw.mp4 --annotated annotated.mp4 \
        --segments 1-8 18-23 37-42 55-60 --out outputs/demo/elevator.gif
"""

import argparse
import shutil
import subprocess

import cv2
import numpy as np
from PIL import Image


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--raw", required=True, help="original video")
    p.add_argument("--annotated", required=True, help="annotated video written by the counting script")
    p.add_argument("--segments", nargs="+", required=True, help="time windows in seconds, e.g. 1-8 18-23")
    p.add_argument("--out", required=True, help="output .gif path")
    p.add_argument("--crop-x", default="0-1", help="horizontal crop as fractions, e.g. 0-0.83")
    p.add_argument("--width", type=int, default=1000, help="GIF width in pixels")
    p.add_argument("--step", type=int, default=3, help="keep every Nth frame")
    p.add_argument("--gif-fps", type=float, default=15, help="GIF playback fps")
    p.add_argument("--blur", type=float, default=2.5, help="Gaussian sigma applied to the scene after resizing")
    p.add_argument("--diff", type=int, default=45, help="pixel difference that counts as overlay")
    p.add_argument("--thicken", type=int, default=9, help="dilate overlay by this many pixels before resizing")
    p.add_argument("--hold-last", type=float, default=0, help="seconds to hold the final frame (shows final counts)")
    p.add_argument("--colors", type=int, default=256, help="GIF palette size")
    p.add_argument("--dither", default="sierra2_4a",
                   help="ffmpeg paletteuse dither (sierra2_4a, bayer, none); 'pil' uses the old PIL encoder")
    p.add_argument("--panel", default="", help="panel box as fractions x0,y0,x1,y1 to enlarge (optional)")
    p.add_argument("--panel-scale", type=float, default=1.6, help="extra zoom for the panel")
    p.add_argument("--panel-bold", type=int, default=0,
                   help="thicken the panel's dark text by N px (keeps 1-px fonts readable in the GIF)")
    return p.parse_args()


def main():
    a = parse_args()
    windows = [tuple(float(v) for v in s.split("-")) for s in a.segments]
    cx0, cx1 = (float(v) for v in a.crop_x.split("-"))

    raw = cv2.VideoCapture(a.raw)
    ann = cv2.VideoCapture(a.annotated)
    fps = raw.get(cv2.CAP_PROP_FPS) or 30
    last_t = max(w[1] for w in windows)

    frames = []
    idx = 0
    while True:
        ok1, fr = raw.read()
        ok2, fa = ann.read()
        if not (ok1 and ok2):
            break
        t = idx / fps
        idx += 1
        if t > last_t:
            break
        if not any(s <= t <= e for s, e in windows) or (idx - 1) % a.step:
            continue

        h, w = fr.shape[:2]
        x0, x1 = int(cx0 * w), int(cx1 * w)
        fr, fa = fr[:, x0:x1], fa[:, x0:x1]

        # Overlay = pixels the counting script changed.
        diff = cv2.absdiff(fr, fa).max(axis=2)
        mask = (diff > a.diff).astype(np.uint8)
        # Thicken the overlay so thin lines survive the downscale, keeping their colour.
        # Box-sum of overlay pixels / box-sum of mask = mean overlay colour nearby.
        k = (a.thicken, a.thicken)
        overlay = cv2.boxFilter((fa * mask[..., None]).astype(np.float32), -1, k, normalize=False)
        mask = cv2.boxFilter(mask.astype(np.float32), -1, k, normalize=False)
        overlay = overlay / np.maximum(mask, 1e-3)[..., None] * (mask > 0)[..., None]
        mask = (mask > 0).astype(np.float32)

        out_w = a.width
        out_h = int(round(fr.shape[0] * out_w / fr.shape[1]))
        scene = cv2.resize(fr, (out_w, out_h), interpolation=cv2.INTER_AREA)
        scene = cv2.GaussianBlur(scene, (0, 0), a.blur)
        num = cv2.resize(overlay.astype(np.float32), (out_w, out_h), interpolation=cv2.INTER_AREA)
        den = cv2.resize(mask, (out_w, out_h), interpolation=cv2.INTER_AREA)[..., None]
        colour = num / np.maximum(den, 1e-3)
        m = np.clip(den * 3, 0, 1)
        out = np.clip(colour * m + scene * (1 - m), 0, 255).astype(np.uint8)

        if a.panel:
            px0, py0, px1, py1 = (float(v) for v in a.panel.split(","))
            cw = fa.shape[1]
            ys, xs = slice(int(py0 * h), int(py1 * h)), slice(int(px0 * cw), int(px1 * cw))
            panel, under = fa[ys, xs], fr[ys, xs]
            s = out_w / cw * a.panel_scale
            # The panel crop also holds some scene: keep the white table rows and
            # anything the script drew, blur the rest like the main scene.
            white_rows = np.median(cv2.cvtColor(panel, cv2.COLOR_BGR2GRAY), axis=1) > 180
            drawn = cv2.absdiff(panel, under).max(axis=2) > a.diff
            keep = (white_rows[:, None] | drawn)[..., None]
            if a.panel_bold:
                # Thicker strokes for the table text only (labels on scene would be eaten).
                bold = cv2.erode(panel, np.ones((a.panel_bold + 1,) * 2, np.uint8))
                panel = np.where(white_rows[:, None, None], bold, panel)
            panel = np.where(keep, panel, cv2.GaussianBlur(under, (0, 0), a.blur / s))
            panel = cv2.resize(panel, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            ph, pw = panel.shape[:2]
            ph, pw = min(ph, out_h), min(pw, out_w)
            out[out_h - ph:, :pw] = panel[-ph:, :pw]

        frames.append(out)

    raw.release()
    ann.release()
    if not frames:
        raise SystemExit("no frames selected")

    if a.dither == "pil" or not shutil.which("ffmpeg"):
        write_gif_pil(frames, a)
    else:
        write_gif_ffmpeg(frames, a)
    print(f"{len(frames)} frames -> {a.out}")


def write_gif_ffmpeg(frames, a):
    """One global palette built from all frames, error-diffusion dither, only
    changed rectangles re-encoded: far better quality per byte than PIL."""
    h, w = frames[0].shape[:2]
    hold = int(round(a.hold_last * a.gif_fps))
    dither = a.dither if a.dither != "bayer" else "bayer:bayer_scale=3"
    vf = (f"split[a][b];[a]palettegen=max_colors={a.colors}:stats_mode=full[p];"
          f"[b][p]paletteuse=dither={dither}:diff_mode=rectangle")
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
           "-s", f"{w}x{h}", "-r", str(a.gif_fps), "-i", "-", "-filter_complex", vf,
           "-loop", "0", a.out]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for f in frames + [frames[-1]] * hold:
        proc.stdin.write(f.tobytes())
    proc.stdin.close()
    if proc.wait():
        raise SystemExit("ffmpeg failed")


def write_gif_pil(frames, a):
    pal = [Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)).quantize(
        colors=a.colors, method=Image.Quantize.MEDIANCUT) for f in frames]
    durations = [int(1000 / a.gif_fps)] * len(pal)
    durations[-1] += int(a.hold_last * 1000)
    pal[0].save(a.out, save_all=True, append_images=pal[1:],
                duration=durations, loop=0, optimize=True)


if __name__ == "__main__":
    main()
