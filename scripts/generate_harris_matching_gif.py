"""
Generate an animated GIF comparing keypoint detectors / matchers
on the UAS orthomosaic lecture slide.

Cycles through:  Harris + ORB  ->  ORB  ->  SIFT  ->  Summary
Each section detects keypoints, then draws matches, showing how
different algorithms perform on the same overlapping aerial images.
"""

import os
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import ConnectionPatch
from PIL import Image

# ── Paths ───────────────────────────────────────────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SLIDE_PATH = os.path.join(SCRIPT_DIR, "demo_photos",
                          "Lecture 6_ Low Level Computer Vision.jpg")
OUT_DIR = os.path.join(SCRIPT_DIR, "demo_photos")

# ── Style ───────────────────────────────────────────────────────────
BG = "white"
TEXT_COLOR = "#222222"
SUBTITLE_COLOR = "#555555"
CORNER_COLOR = "#27ae60"
MATCH_COLOR = "#3498db"
COLORS_PER_ALG = {
    "Harris + ORB": ("#e74c3c", "#e74c3c"),    # red
    "ORB":          ("#9b59b6", "#9b59b6"),     # purple
    "SIFT":         ("#27ae60", "#27ae60"),      # green
}


# ── Image loading ───────────────────────────────────────────────────

def load_and_split():
    """Load the lecture slide and extract the two aerial images."""
    slide = Image.open(SLIDE_PATH).convert("RGB")
    arr = np.array(slide)
    h, w = arr.shape[:2]
    top = int(h * 0.36)
    bot = int(h * 0.98)
    mid = w // 2
    margin = int(w * 0.02)

    img_left = arr[top:bot, margin:mid - margin]
    img_right = arr[top:bot, mid + margin:w - margin]

    target_h, target_w = 300, 360
    img_left = np.array(Image.fromarray(img_left).resize(
        (target_w, target_h), Image.LANCZOS))
    img_right = np.array(Image.fromarray(img_right).resize(
        (target_w, target_h), Image.LANCZOS))
    return img_left, img_right


# ── Detection + matching per algorithm ──────────────────────────────

def _harris_orb(gray_l, gray_r):
    """Harris corner detection + ORB descriptors."""
    corners_l = cv2.goodFeaturesToTrack(
        gray_l, maxCorners=200, qualityLevel=0.008,
        minDistance=10, useHarrisDetector=True, k=0.04)
    corners_r = cv2.goodFeaturesToTrack(
        gray_r, maxCorners=200, qualityLevel=0.008,
        minDistance=10, useHarrisDetector=True, k=0.04)
    if corners_l is None or corners_r is None:
        return [], [], [], []

    kp_l = [cv2.KeyPoint(float(p[0][0]), float(p[0][1]), 20)
            for p in corners_l]
    kp_r = [cv2.KeyPoint(float(p[0][0]), float(p[0][1]), 20)
            for p in corners_r]

    orb = cv2.ORB_create()
    kp_l, desc_l = orb.compute(gray_l, kp_l)
    kp_r, desc_r = orb.compute(gray_r, kp_r)
    return kp_l, kp_r, desc_l, desc_r


def _orb(gray_l, gray_r):
    """Full ORB (detect + describe)."""
    orb = cv2.ORB_create(nfeatures=300)
    kp_l, desc_l = orb.detectAndCompute(gray_l, None)
    kp_r, desc_r = orb.detectAndCompute(gray_r, None)
    return kp_l, kp_r, desc_l, desc_r


def _sift(gray_l, gray_r):
    """SIFT detect + describe."""
    sift = cv2.SIFT_create(nfeatures=300)
    kp_l, desc_l = sift.detectAndCompute(gray_l, None)
    kp_r, desc_r = sift.detectAndCompute(gray_r, None)
    return kp_l, kp_r, desc_l, desc_r


def run_algorithm(name, img_l, img_r):
    """Run one algorithm, return (kp_l_xy, kp_r_xy, matches_list)."""
    gray_l = cv2.cvtColor(img_l, cv2.COLOR_RGB2GRAY)
    gray_r = cv2.cvtColor(img_r, cv2.COLOR_RGB2GRAY)

    if name == "Harris + ORB":
        kp_l, kp_r, desc_l, desc_r = _harris_orb(gray_l, gray_r)
        norm = cv2.NORM_HAMMING
    elif name == "ORB":
        kp_l, kp_r, desc_l, desc_r = _orb(gray_l, gray_r)
        norm = cv2.NORM_HAMMING
    elif name == "SIFT":
        kp_l, kp_r, desc_l, desc_r = _sift(gray_l, gray_r)
        norm = cv2.NORM_L2
    else:
        raise ValueError(name)

    if desc_l is None or desc_r is None or len(kp_l) < 2 or len(kp_r) < 2:
        pts_l = np.array([[k.pt[0], k.pt[1]] for k in (kp_l or [])])
        pts_r = np.array([[k.pt[0], k.pt[1]] for k in (kp_r or [])])
        return pts_l, pts_r, []

    pts_l = np.array([[k.pt[0], k.pt[1]] for k in kp_l])
    pts_r = np.array([[k.pt[0], k.pt[1]] for k in kp_r])

    bf = cv2.BFMatcher(norm)
    raw = bf.knnMatch(desc_l, desc_r, k=2)

    good = []
    for pair in raw:
        if len(pair) < 2:
            continue
        m, n = pair
        if m.distance < 0.75 * n.distance:
            good.append((m.queryIdx, m.trainIdx, float(m.distance)))
    good.sort(key=lambda x: x[2])
    return pts_l, pts_r, good[:50]


# ── Frame rendering ─────────────────────────────────────────────────

def render_frame(img_l, img_r, alg_name, kp_l, kp_r, matches,
                 n_kp_show_frac, n_match_show_frac, show_summary,
                 kp_color, match_color):
    """Render a single frame and return a PIL Image."""
    fig = plt.figure(figsize=(12, 6.75), facecolor=BG, dpi=80)

    # Title
    fig.text(0.5, 0.96, "Keypoint Detection & Matching Comparison",
             fontsize=28, fontweight="bold", color=TEXT_COLOR,
             ha="center", va="top")

    # Algorithm name badge
    fig.text(0.5, 0.875, alg_name,
             fontsize=22, fontweight="bold", color=kp_color,
             ha="center", va="top",
             bbox=dict(boxstyle="round,pad=0.3", facecolor="#f8f9fa",
                       edgecolor=kp_color, linewidth=2))

    # Image axes
    ax_l = fig.add_axes([0.03, 0.13, 0.44, 0.72])
    ax_r = fig.add_axes([0.53, 0.13, 0.44, 0.72])
    ax_l.imshow(img_l)
    ax_r.imshow(img_r)
    ax_l.axis("off")
    ax_r.axis("off")
    ax_l.set_title("Image A", fontsize=15, fontweight="bold",
                    color=TEXT_COLOR, pad=6)
    ax_r.set_title("Image B", fontsize=15, fontweight="bold",
                    color=TEXT_COLOR, pad=6)

    # Draw keypoints — large, bold markers for visibility on aerial imagery
    n_kp_l = max(1, int(n_kp_show_frac * len(kp_l))) if len(kp_l) > 0 else 0
    n_kp_r = max(1, int(n_kp_show_frac * len(kp_r))) if len(kp_r) > 0 else 0
    if n_kp_l > 0:
        ax_l.scatter(kp_l[:n_kp_l, 0], kp_l[:n_kp_l, 1],
                     s=60, c=kp_color, marker="+", linewidths=2.0,
                     zorder=5, alpha=0.95)
    if n_kp_r > 0:
        ax_r.scatter(kp_r[:n_kp_r, 0], kp_r[:n_kp_r, 1],
                     s=60, c=kp_color, marker="+", linewidths=2.0,
                     zorder=5, alpha=0.95)

    # Draw matches — thick lines with bright circles at endpoints
    n_m = max(1, int(n_match_show_frac * len(matches))) if len(matches) > 0 and n_match_show_frac > 0 else 0
    for mi in range(n_m):
        il, ir, _ = matches[mi]
        lx, ly = kp_l[il]
        rx, ry = kp_r[ir]
        con = ConnectionPatch(
            xyA=(lx, ly), coordsA=ax_l.transData,
            xyB=(rx, ry), coordsB=ax_r.transData,
            color=match_color, linewidth=2.0, alpha=0.8)
        fig.add_artist(con)
        ax_l.plot(lx, ly, "o", color="yellow", markersize=8,
                  markeredgecolor=match_color, markeredgewidth=2.0,
                  zorder=6)
        ax_r.plot(rx, ry, "o", color="yellow", markersize=8,
                  markeredgecolor=match_color, markeredgewidth=2.0,
                  zorder=6)

    # Stats bar
    stats = (f"Keypoints:  A={n_kp_l}  B={n_kp_r}"
             f"      Matches: {n_m}")
    fig.text(0.5, 0.07, stats, fontsize=14, color=kp_color,
             ha="center", fontweight="bold")

    if show_summary:
        fig.text(0.5, 0.02,
                 "More sophisticated descriptors (SIFT) find more "
                 "reliable matches across viewpoint changes",
                 fontsize=13, color=SUBTITLE_COLOR, ha="center",
                 fontstyle="italic")

    # Convert to PIL
    fig.canvas.draw()
    w_px, h_px = fig.canvas.get_width_height()
    buf = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8)
    buf = buf.reshape(h_px, w_px, 4)
    pil = Image.fromarray(buf[:, :, :3])
    plt.close(fig)
    return pil


# ── Build full animation ────────────────────────────────────────────

def build_all_frames(img_l, img_r, results):
    """
    results: dict  alg_name -> (kp_l, kp_r, matches)

    Per algorithm:  2 frames intro + 6 frames keypoints appear +
                    6 frames matches appear + 4 frames hold
    """
    frames = []
    durations = []
    alg_names = list(results.keys())

    for ai, alg in enumerate(alg_names):
        kp_l, kp_r, matches = results[alg]
        kp_c, m_c = COLORS_PER_ALG[alg]
        is_last = (ai == len(alg_names) - 1)

        # Phase A: intro (1 frame, long pause)
        fr = render_frame(img_l, img_r, alg, kp_l, kp_r, matches,
                          n_kp_show_frac=0, n_match_show_frac=0,
                          show_summary=False, kp_color=kp_c,
                          match_color=m_c)
        frames.append(fr)
        durations.append(800)

        # Phase B: keypoints appear (4 steps)
        for f in range(4):
            frac = (f + 1) / 4
            fr = render_frame(img_l, img_r, alg, kp_l, kp_r, matches,
                              n_kp_show_frac=frac, n_match_show_frac=0,
                              show_summary=False, kp_color=kp_c,
                              match_color=m_c)
            frames.append(fr)
            durations.append(150)

        # Phase C: matches appear (4 steps)
        for f in range(4):
            frac = (f + 1) / 4
            fr = render_frame(img_l, img_r, alg, kp_l, kp_r, matches,
                              n_kp_show_frac=1.0, n_match_show_frac=frac,
                              show_summary=False, kp_color=kp_c,
                              match_color=m_c)
            frames.append(fr)
            durations.append(150)

        # Phase D: hold (1 frame, long pause)
        fr = render_frame(img_l, img_r, alg, kp_l, kp_r, matches,
                          n_kp_show_frac=1.0, n_match_show_frac=1.0,
                          show_summary=is_last, kp_color=kp_c,
                          match_color=m_c)
        frames.append(fr)
        durations.append(2000 if is_last else 1200)

    return frames, durations


def main():
    print("Loading and splitting lecture slide ...")
    img_l, img_r = load_and_split()

    algorithms = ["Harris + ORB", "ORB", "SIFT"]
    results = {}
    for alg in algorithms:
        print(f"Running {alg} ...")
        kp_l, kp_r, matches = run_algorithm(alg, img_l, img_r)
        print(f"  Keypoints: A={len(kp_l)}, B={len(kp_r)}, "
              f"Matches={len(matches)}")
        results[alg] = (kp_l, kp_r, matches)

    print("Building animation frames ...")
    frames, durations = build_all_frames(img_l, img_r, results)

    # Ensure consistent size
    target_size = frames[0].size
    frames = [f.resize(target_size, Image.LANCZOS) if f.size != target_size
              else f for f in frames]

    # Quantize to 64 colors to shrink file size
    frames_q = [f.quantize(colors=64, method=Image.Quantize.MEDIANCUT,
                           dither=Image.Dither.FLOYDSTEINBERG).convert("RGB")
                for f in frames]

    out_path = os.path.join(OUT_DIR, "harris_corner_matching.gif")
    frames_q[0].save(
        out_path,
        save_all=True,
        append_images=frames_q[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )
    print(f"Saved: {out_path}  ({len(frames_q)} frames)")


if __name__ == "__main__":
    main()
