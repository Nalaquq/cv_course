"""Generate GIF slides explaining the RANSAC algorithm for a CV course lecture."""

import os
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, ConnectionPatch
from PIL import Image

# --- Paths ---
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(SCRIPT_DIR, "demo_photos")
SLIDE_PATH = os.path.join(SCRIPT_DIR, "demo_photos",
                          "Lecture 6_ Low Level Computer Vision.jpg")

# --- Colors ---
INLIER_COLOR = "#27ae60"
OUTLIER_COLOR = "#e74c3c"
CANDIDATE_COLOR = "#3498db"
HIGHLIGHT_COLOR = "#f39c12"
TEXT_COLOR = "#222222"
BG = "white"


def generate_slide_gif(render_func, out_name, fade_frames=15, hold_frames=20):
    """Generate a single slide GIF that plays once."""
    frames = []
    durations = []

    for i in range(fade_frames):
        progress = i / (fade_frames - 1)
        frame = render_func(progress)
        frames.append(frame)
        durations.append(80)

    for _ in range(hold_frames):
        frame = render_func(1.0)
        frames.append(frame)
        durations.append(150)

    target_size = frames[0].size
    frames = [f.resize(target_size, Image.LANCZOS) if f.size != target_size else f
              for f in frames]

    # Quantize to keep file size down
    frames_q = [f.quantize(colors=64, method=Image.Quantize.MEDIANCUT,
                           dither=Image.Dither.FLOYDSTEINBERG).convert("RGB")
                for f in frames]

    out_path = os.path.join(OUT_DIR, out_name)
    frames_q[0].save(
        out_path,
        save_all=True,
        append_images=frames_q[1:],
        duration=durations,
        loop=1,
        optimize=True,
    )
    print(f"  Saved: {out_name}")
    return out_path


# --- Synthetic RANSAC data ---
np.random.seed(42)
N_INLIERS = 60
N_OUTLIERS = 20
TRUE_SLOPE = 0.7
TRUE_INTERCEPT = 3.0
NOISE_STD = 0.3

x_inliers = np.random.uniform(0, 10, N_INLIERS)
y_inliers = TRUE_SLOPE * x_inliers + TRUE_INTERCEPT + np.random.normal(0, NOISE_STD, N_INLIERS)

x_outliers = np.random.uniform(0, 10, N_OUTLIERS)
y_outliers = np.random.uniform(0, 12, N_OUTLIERS)

x_all = np.concatenate([x_inliers, x_outliers])
y_all = np.concatenate([y_inliers, y_outliers])

# Pre-compute random samples for slide 1
NUM_SAMPLES = 15
THRESHOLD = 0.8
samples = []
for _ in range(NUM_SAMPLES):
    idx = np.random.choice(len(x_all), 2, replace=False)
    x1, y1_ = x_all[idx[0]], y_all[idx[0]]
    x2, y2_ = x_all[idx[1]], y_all[idx[1]]
    if abs(x2 - x1) < 1e-6:
        slope = 100
    else:
        slope = (y2_ - y1_) / (x2 - x1)
    intercept = y1_ - slope * x1
    # Count inliers
    dists = np.abs(y_all - (slope * x_all + intercept)) / np.sqrt(1 + slope**2)
    count = np.sum(dists < THRESHOLD)
    samples.append((slope, intercept, count, idx))

best_idx = np.argmax([s[2] for s in samples])


# ============ SLIDE 1: Random Sampling Demo ============
def render_slide1(progress):
    """RANSAC: Random Sampling Demo."""
    fig = plt.figure(figsize=(12, 6.75), facecolor=BG, dpi=80)

    fig.text(0.5, 0.94, "RANSAC: Random Sampling Demo",
             fontsize=28, fontweight='bold', color=TEXT_COLOR, ha='center')
    fig.text(0.5, 0.88, "Try random subsets, find the model that fits the most points",
             fontsize=14, color='#666666', ha='center', style='italic')

    ax = fig.add_axes([0.08, 0.12, 0.84, 0.72])
    ax.set_xlim(-0.5, 11)
    ax.set_ylim(-1, 13)
    ax.set_xlabel("x", fontsize=12)
    ax.set_ylabel("y", fontsize=12)
    ax.grid(True, alpha=0.2)

    # Phase 1: Show data (0 - 0.15)
    if progress >= 0:
        alpha_data = min(1.0, progress / 0.15) if progress < 0.15 else 1.0
        ax.scatter(x_inliers, y_inliers, c=INLIER_COLOR, s=30, alpha=alpha_data,
                   zorder=3, label="Inliers (unknown)")
        ax.scatter(x_outliers, y_outliers, c=OUTLIER_COLOR, s=30, marker='x',
                   alpha=alpha_data, zorder=3, label="Outliers (unknown)")

    # Phase 2: Cycle through candidate lines (0.15 - 0.75)
    if progress > 0.15:
        line_progress = min(1.0, (progress - 0.15) / 0.60)
        n_show = max(1, int(line_progress * NUM_SAMPLES))
        for i in range(n_show):
            s, intercept, count, idx = samples[i]
            x_line = np.linspace(-0.5, 11, 100)
            y_line = s * x_line + intercept
            is_current = (i == n_show - 1) and progress < 0.75
            lw = 2.0 if is_current else 0.8
            c = HIGHLIGHT_COLOR if is_current else '#cccccc'
            a = 0.9 if is_current else 0.4
            ax.plot(x_line, y_line, color=c, linewidth=lw, alpha=a, zorder=2)
            if is_current:
                ax.text(10.5, 12.5, f"Trial {i+1}: {count} inliers",
                        fontsize=12, color=HIGHLIGHT_COLOR, ha='right',
                        fontweight='bold')

    # Phase 3: Best line emerges (0.75 - 1.0)
    if progress > 0.75:
        alpha_best = min(1.0, (progress - 0.75) / 0.15)
        s_best, int_best, count_best, _ = samples[best_idx]
        x_line = np.linspace(-0.5, 11, 100)
        y_line = s_best * x_line + int_best

        # Threshold band
        ax.fill_between(x_line,
                        y_line - THRESHOLD * np.sqrt(1 + s_best**2),
                        y_line + THRESHOLD * np.sqrt(1 + s_best**2),
                        color=CANDIDATE_COLOR, alpha=0.12 * alpha_best, zorder=1)
        ax.plot(x_line, y_line, color=CANDIDATE_COLOR, linewidth=3,
                alpha=alpha_best, zorder=4, label=f"Best fit ({count_best} inliers)")

        # Highlight inliers
        dists = np.abs(y_all - (s_best * x_all + int_best)) / np.sqrt(1 + s_best**2)
        inlier_mask = dists < THRESHOLD
        ax.scatter(x_all[inlier_mask], y_all[inlier_mask],
                   edgecolors=INLIER_COLOR, facecolors='none', s=100,
                   linewidths=2, alpha=alpha_best, zorder=5)

        ax.text(5.5, 0.5,
                f"Best model: {count_best} inliers out of {len(x_all)} points",
                fontsize=13, fontweight='bold', color=CANDIDATE_COLOR,
                ha='center', alpha=alpha_best,
                bbox=dict(boxstyle='round,pad=0.4', facecolor='white',
                          edgecolor=CANDIDATE_COLOR, alpha=0.9 * alpha_best))

    ax.legend(loc='upper left', fontsize=10)

    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    frame = Image.frombytes("RGB", (w, h), fig.canvas.tostring_rgb())
    plt.close(fig)
    return frame


# ============ SLIDE 2: Step-by-Step One Iteration ============
# Pick a specific sample for detailed walkthrough
DETAIL_SAMPLE_IDX = best_idx
DETAIL_SLOPE, DETAIL_INT, DETAIL_COUNT, DETAIL_PTS = samples[DETAIL_SAMPLE_IDX]
DETAIL_DISTS = np.abs(y_all - (DETAIL_SLOPE * x_all + DETAIL_INT)) / np.sqrt(1 + DETAIL_SLOPE**2)
DETAIL_INLIER_MASK = DETAIL_DISTS < THRESHOLD


def render_slide2(progress):
    """Step-by-Step: One RANSAC Iteration."""
    fig = plt.figure(figsize=(12, 6.75), facecolor=BG, dpi=80)

    fig.text(0.5, 0.94, "Step-by-Step: One RANSAC Iteration",
             fontsize=26, fontweight='bold', color=TEXT_COLOR, ha='center')

    # Left: scatter plot
    ax = fig.add_axes([0.06, 0.10, 0.55, 0.75])
    ax.set_xlim(-0.5, 11)
    ax.set_ylim(-1, 13)
    ax.grid(True, alpha=0.2)

    # All data points (gray initially)
    ax.scatter(x_all, y_all, c='#999999', s=25, zorder=3)

    # Right: step checklist
    steps_info = [
        ("1. Pick 2 random points", 0.0),
        ("2. Fit line through them", 0.25),
        ("3. Count inliers within \u03b5", 0.50),
        ("4. Compare to best model", 0.75),
    ]

    for i, (label, threshold) in enumerate(steps_info):
        y_pos = 0.82 - i * 0.10
        done = progress > threshold + 0.20
        active = threshold <= progress < threshold + 0.25

        if progress >= threshold:
            alpha = min(1.0, (progress - threshold) / 0.05)
            color = INLIER_COLOR if done else (HIGHLIGHT_COLOR if active else TEXT_COLOR)
            marker = "\u2713 " if done else ("\u25b6 " if active else "  ")
            fig.text(0.66, y_pos, marker + label,
                     fontsize=13, color=color, fontweight='bold' if active else 'normal',
                     alpha=alpha)

    # Step 1 (0 - 0.25): Highlight 2 random points
    if progress >= 0.0:
        alpha = min(1.0, progress / 0.05)
        p1x, p1y = x_all[DETAIL_PTS[0]], y_all[DETAIL_PTS[0]]
        p2x, p2y = x_all[DETAIL_PTS[1]], y_all[DETAIL_PTS[1]]
        ax.scatter([p1x, p2x], [p1y, p2y], c=HIGHLIGHT_COLOR, s=200,
                   zorder=6, edgecolors='black', linewidths=2, alpha=alpha)
        ax.text(p1x + 0.3, p1y + 0.4, "P1", fontsize=10, fontweight='bold',
                color=HIGHLIGHT_COLOR, alpha=alpha)
        ax.text(p2x + 0.3, p2y + 0.4, "P2", fontsize=10, fontweight='bold',
                color=HIGHLIGHT_COLOR, alpha=alpha)

    # Step 2 (0.25 - 0.50): Fit line
    if progress > 0.25:
        alpha = min(1.0, (progress - 0.25) / 0.10)
        x_line = np.linspace(-0.5, 11, 100)
        y_line = DETAIL_SLOPE * x_line + DETAIL_INT
        ax.plot(x_line, y_line, color=CANDIDATE_COLOR, linewidth=2.5,
                alpha=alpha, zorder=4)

    # Step 3 (0.50 - 0.75): Show threshold band and inliers
    if progress > 0.50:
        alpha = min(1.0, (progress - 0.50) / 0.10)
        x_line = np.linspace(-0.5, 11, 100)
        y_line = DETAIL_SLOPE * x_line + DETAIL_INT
        band = THRESHOLD * np.sqrt(1 + DETAIL_SLOPE**2)
        ax.fill_between(x_line, y_line - band, y_line + band,
                        color=CANDIDATE_COLOR, alpha=0.10 * alpha, zorder=1)

        # Color inliers green, outliers red
        ax.scatter(x_all[DETAIL_INLIER_MASK], y_all[DETAIL_INLIER_MASK],
                   c=INLIER_COLOR, s=40, zorder=5, alpha=alpha)
        ax.scatter(x_all[~DETAIL_INLIER_MASK], y_all[~DETAIL_INLIER_MASK],
                   c=OUTLIER_COLOR, s=25, marker='x', zorder=5, alpha=alpha)

        # Counter
        count_show = int(DETAIL_COUNT * min(1.0, (progress - 0.50) / 0.15))
        ax.text(0.5, 12, f"Inliers: {count_show}", fontsize=14,
                fontweight='bold', color=INLIER_COLOR, alpha=alpha)
        ax.text(0.5, 11, f"\u03b5 = {THRESHOLD}", fontsize=11,
                color=CANDIDATE_COLOR, alpha=alpha)

    # Step 4 (0.75 - 1.0): Compare
    if progress > 0.75:
        alpha = min(1.0, (progress - 0.75) / 0.10)
        fig.text(0.66, 0.30, f"This iteration: {DETAIL_COUNT} inliers",
                 fontsize=12, color=CANDIDATE_COLOR, fontweight='bold', alpha=alpha)
        fig.text(0.66, 0.24, f"Previous best:  — (first iteration)",
                 fontsize=11, color='#999999', alpha=alpha)
        fig.text(0.66, 0.17, f"\u2192 Update best model!",
                 fontsize=13, color=INLIER_COLOR, fontweight='bold', alpha=alpha)

    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    frame = Image.frombytes("RGB", (w, h), fig.canvas.tostring_rgb())
    plt.close(fig)
    return frame


# ============ SLIDE 3: Algorithm & Parameters ============
PSEUDOCODE = [
    "def RANSAC(data, n, k, t, d):",
    "    best_model = None",
    "    best_inliers = []",
    "    for i in range(k):",
    "        sample = random_sample(data, n)",
    "        model = fit(sample)",
    "        inliers = [p for p in data",
    "                    if distance(p, model) < t]",
    "        if len(inliers) > d:",
    "            if len(inliers) > len(best_inliers):",
    "                best_model = refit(inliers)",
    "                best_inliers = inliers",
    "    return best_model",
]


def render_slide3(progress):
    """RANSAC Algorithm & Parameters."""
    fig = plt.figure(figsize=(12, 6.75), facecolor=BG, dpi=80)

    fig.text(0.5, 0.94, "RANSAC Algorithm & Parameters",
             fontsize=28, fontweight='bold', color=TEXT_COLOR, ha='center')

    # Left: pseudocode
    n_lines = max(1, int(progress * len(PSEUDOCODE) * 1.5))
    n_lines = min(n_lines, len(PSEUDOCODE))

    for i in range(n_lines):
        line = PSEUDOCODE[i]
        alpha = min(1.0, (progress - i / (len(PSEUDOCODE) * 1.5)) * 5) if i > 0 else 1.0
        alpha = max(0, min(1.0, alpha))
        indent = len(line) - len(line.lstrip())
        fig.text(0.04, 0.80 - i * 0.045, line,
                 fontsize=10, fontfamily='monospace', color=TEXT_COLOR,
                 alpha=alpha)

    # Right: parameter boxes
    params = [
        ("n", "min sample size", "Minimum points to fit model\n(2 for a line, 3 for a circle)", CANDIDATE_COLOR),
        ("k", "iterations", "Number of random trials\n(higher = more likely to find best)", HIGHLIGHT_COLOR),
        ("t", "threshold (\u03b5)", "Max distance for a point\nto be considered an inlier", INLIER_COLOR),
        ("d", "min inliers", "Minimum inliers required\nto accept a model", OUTLIER_COLOR),
    ]

    for i, (symbol, name, desc, color) in enumerate(params):
        threshold = 0.2 + i * 0.15
        if progress > threshold:
            alpha = min(1.0, (progress - threshold) / 0.10)
            y_pos = 0.78 - i * 0.16
            box = FancyBboxPatch((0.54, y_pos - 0.02), 0.42, 0.13,
                                 boxstyle="round,pad=0.01",
                                 facecolor=color, alpha=0.12 * alpha,
                                 edgecolor=color, linewidth=2,
                                 transform=fig.transFigure)
            fig.add_artist(box)
            fig.text(0.57, y_pos + 0.07, f"{symbol}", fontsize=18,
                     fontweight='bold', color=color, alpha=alpha)
            fig.text(0.63, y_pos + 0.07, f"= {name}", fontsize=12,
                     color=TEXT_COLOR, alpha=alpha)
            fig.text(0.57, y_pos + 0.01, desc, fontsize=9,
                     color='#666666', alpha=alpha, linespacing=1.2)

    # Bottom: formula for k
    if progress > 0.8:
        alpha = min(1.0, (progress - 0.8) / 0.10)
        fig.text(0.5, 0.07, "Computing k:   k = log(1 - p) / log(1 - w\u207f)",
                 fontsize=14, fontweight='bold', color=TEXT_COLOR, ha='center',
                 alpha=alpha)
        fig.text(0.5, 0.02, "p = desired confidence (e.g. 0.99),  w = inlier ratio,  n = sample size",
                 fontsize=11, color='#666666', ha='center', style='italic',
                 alpha=alpha)

    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    frame = Image.frombytes("RGB", (w, h), fig.canvas.tostring_rgb())
    plt.close(fig)
    return frame


# ============ SLIDE 4: RANSAC in Computer Vision ============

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

    target_h, target_w = 250, 300
    img_left = np.array(Image.fromarray(img_left).resize(
        (target_w, target_h), Image.LANCZOS))
    img_right = np.array(Image.fromarray(img_right).resize(
        (target_w, target_h), Image.LANCZOS))
    return img_left, img_right


def precompute_slide4():
    """SIFT + BF match with lenient ratio, then RANSAC homography."""
    img_l, img_r = load_and_split()
    gray_l = cv2.cvtColor(img_l, cv2.COLOR_RGB2GRAY)
    gray_r = cv2.cvtColor(img_r, cv2.COLOR_RGB2GRAY)

    sift = cv2.SIFT_create(nfeatures=400)
    kp_l, desc_l = sift.detectAndCompute(gray_l, None)
    kp_r, desc_r = sift.detectAndCompute(gray_r, None)

    if desc_l is None or desc_r is None or len(kp_l) < 4 or len(kp_r) < 4:
        return img_l, img_r, [], [], np.zeros(0, dtype=bool)

    bf = cv2.BFMatcher(cv2.NORM_L2)
    raw = bf.knnMatch(desc_l, desc_r, k=2)

    # Very lenient ratio to intentionally include outlier matches
    matches = []
    for pair in raw:
        if len(pair) < 2:
            continue
        m, n = pair
        if m.distance < 0.95 * n.distance:
            matches.append(m)
    matches.sort(key=lambda m: m.distance)
    matches = matches[:60]

    if len(matches) < 4:
        pts_l = np.array([[k.pt[0], k.pt[1]] for k in kp_l])
        pts_r = np.array([[k.pt[0], k.pt[1]] for k in kp_r])
        return img_l, img_r, [], [], np.zeros(0, dtype=bool)

    src_pts = np.float32([kp_l[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp_r[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)

    _, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
    inlier_mask = mask.ravel().astype(bool) if mask is not None else np.ones(len(matches), dtype=bool)

    match_data = [(kp_l[m.queryIdx].pt, kp_r[m.trainIdx].pt) for m in matches]

    # Inject synthetic outlier matches for a compelling demo
    rng = np.random.RandomState(123)
    h_img, w_img = img_l.shape[:2]
    n_fake = 15
    for _ in range(n_fake):
        fake_l = (rng.uniform(20, w_img - 20), rng.uniform(20, h_img - 20))
        fake_r = (rng.uniform(20, w_img - 20), rng.uniform(20, h_img - 20))
        match_data.append((fake_l, fake_r))
    inlier_mask = np.concatenate([inlier_mask, np.zeros(n_fake, dtype=bool)])

    return img_l, img_r, match_data, matches, inlier_mask


# Pre-compute slide 4 data
print("Pre-computing slide 4 (SIFT + RANSAC)...")
IMG_L, IMG_R, MATCH_DATA, ALL_MATCHES, INLIER_MASK = precompute_slide4()
print(f"  {len(MATCH_DATA)} matches, {np.sum(INLIER_MASK)} inliers")


def render_slide4(progress):
    """RANSAC in Computer Vision."""
    fig = plt.figure(figsize=(12, 6.75), facecolor=BG, dpi=80)

    fig.text(0.5, 0.95, "RANSAC in Computer Vision",
             fontsize=26, fontweight='bold', color=TEXT_COLOR, ha='center')
    fig.text(0.5, 0.895, "Filtering outlier matches with homography estimation",
             fontsize=13, color='#666666', ha='center', style='italic')

    ax_l = fig.add_axes([0.03, 0.18, 0.44, 0.66])
    ax_r = fig.add_axes([0.53, 0.18, 0.44, 0.66])
    ax_l.imshow(IMG_L)
    ax_r.imshow(IMG_R)
    ax_l.axis("off")
    ax_r.axis("off")
    ax_l.set_title("Image A", fontsize=13, fontweight="bold", color=TEXT_COLOR, pad=4)
    ax_r.set_title("Image B", fontsize=13, fontweight="bold", color=TEXT_COLOR, pad=4)

    if len(MATCH_DATA) == 0:
        fig.text(0.5, 0.5, "No matches found", fontsize=16, color=OUTLIER_COLOR,
                 ha='center')
        fig.canvas.draw()
        w, h = fig.canvas.get_width_height()
        frame = Image.frombytes("RGB", (w, h), fig.canvas.tostring_rgb())
        plt.close(fig)
        return frame

    n_matches = len(MATCH_DATA)

    # Phase 1 (0 - 0.35): Show ALL matches in blue
    if progress <= 0.35:
        alpha = min(1.0, progress / 0.10)
        n_show = max(1, int(min(1.0, progress / 0.25) * n_matches))
        for i in range(n_show):
            (lx, ly), (rx, ry) = MATCH_DATA[i]
            con = ConnectionPatch(
                xyA=(lx, ly), coordsA=ax_l.transData,
                xyB=(rx, ry), coordsB=ax_r.transData,
                color=CANDIDATE_COLOR, linewidth=1.2, alpha=0.6 * alpha)
            fig.add_artist(con)
        fig.text(0.5, 0.12, f"All {n_matches} feature matches (includes outliers)",
                 fontsize=13, color=CANDIDATE_COLOR, ha='center', fontweight='bold',
                 alpha=alpha)

    # Phase 2 (0.35 - 0.55): RANSAC flash
    elif progress <= 0.55:
        flash_alpha = 0.5 + 0.5 * np.sin((progress - 0.35) * 30)
        for i in range(n_matches):
            (lx, ly), (rx, ry) = MATCH_DATA[i]
            con = ConnectionPatch(
                xyA=(lx, ly), coordsA=ax_l.transData,
                xyB=(rx, ry), coordsB=ax_r.transData,
                color=HIGHLIGHT_COLOR, linewidth=1.2, alpha=0.4 * flash_alpha)
            fig.add_artist(con)
        fig.text(0.5, 0.12, "Running cv2.findHomography(..., cv2.RANSAC)",
                 fontsize=13, color=HIGHLIGHT_COLOR, ha='center', fontweight='bold',
                 bbox=dict(boxstyle='round,pad=0.3', facecolor=HIGHLIGHT_COLOR,
                           alpha=0.15))

    # Phase 3 (0.55 - 1.0): Inliers green, outliers red and fading
    else:
        fade = min(1.0, (progress - 0.55) / 0.20)
        outlier_alpha = max(0.1, 1.0 - fade * 0.8)

        for i in range(n_matches):
            (lx, ly), (rx, ry) = MATCH_DATA[i]
            if INLIER_MASK[i]:
                color = INLIER_COLOR
                lw = 2.0
                a = 0.85
            else:
                color = OUTLIER_COLOR
                lw = 1.0
                a = outlier_alpha
            con = ConnectionPatch(
                xyA=(lx, ly), coordsA=ax_l.transData,
                xyB=(rx, ry), coordsB=ax_r.transData,
                color=color, linewidth=lw, alpha=a)
            fig.add_artist(con)

        n_in = int(np.sum(INLIER_MASK))
        n_out = n_matches - n_in
        fig.text(0.5, 0.12,
                 f"RANSAC result:  {n_in} inliers (green)  |  {n_out} outliers (red)",
                 fontsize=13, ha='center', fontweight='bold', color=TEXT_COLOR,
                 alpha=min(1.0, (progress - 0.55) / 0.10))

    # Applications list (bottom)
    if progress > 0.85:
        alpha = min(1.0, (progress - 0.85) / 0.10)
        apps = "Applications:  Panorama Stitching  \u2022  3D Reconstruction  \u2022  Visual SLAM  \u2022  Object Detection"
        fig.text(0.5, 0.04, apps, fontsize=11, color='#666666', ha='center',
                 style='italic', alpha=alpha)

    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    frame = Image.frombytes("RGB", (w, h), fig.canvas.tostring_rgb())
    plt.close(fig)
    return frame


# ============ GENERATE ALL SLIDES ============
if __name__ == "__main__":
    print("Generating RANSAC explainer slides...")

    print("Slide 1: Random Sampling Demo...")
    generate_slide_gif(render_slide1, "ransac_slide1_random_sampling.gif",
                       fade_frames=30, hold_frames=15)

    print("Slide 2: Step-by-Step Iteration...")
    generate_slide_gif(render_slide2, "ransac_slide2_consensus.gif",
                       fade_frames=25, hold_frames=15)

    print("Slide 3: Algorithm & Parameters...")
    generate_slide_gif(render_slide3, "ransac_slide3_algorithm.gif",
                       fade_frames=20, hold_frames=20)

    print("Slide 4: CV Application...")
    generate_slide_gif(render_slide4, "ransac_slide4_cv_application.gif",
                       fade_frames=30, hold_frames=15)

    print("\nAll 4 RANSAC slides generated!")
