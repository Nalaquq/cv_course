"""
Generate slides + GIFs explaining Support Vector Machines for non-experts.
Compares SVM to the Perceptron and covers key math intuitively.

Slides:
  1. PNG  — Title: What is an SVM?
  2. GIF  — Perceptron recap: many valid boundaries exist
  3. GIF  — The margin: a "street" between classes
  4. GIF  — Support vectors: the points that matter most
  5. GIF  — Maximising the margin: widest street wins
  6. GIF  — The math: hyperplane equation w·x + b = 0
  7. GIF  — Margin width = 2/||w||  →  minimise ||w||
  8. GIF  — Soft margin: what if data isn't perfectly separable?
  9. GIF  — The kernel trick: handling non-linear data
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle
from matplotlib.lines import Line2D
from PIL import Image
from sklearn.svm import SVC

# ── Paths ─────────────────────────────────────────────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(SCRIPT_DIR, "demo_photos")

# ── Style ─────────────────────────────────────────────────────────────
BG      = "white"
TEXT    = "#222222"
SUB     = "#555555"
ACCENT  = "#3498db"   # blue
ACCENT2 = "#e74c3c"   # red
GREEN   = "#27ae60"
ORANGE  = "#f39c12"
PURPLE  = "#9b59b6"
PANEL_BG = "#F8F9FA"
FIG_SIZE = (16, 9)
DPI = 150

# ── Helpers ───────────────────────────────────────────────────────────

def fig_to_pil(fig):
    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    frame = Image.frombytes("RGB", (w, h), fig.canvas.tostring_rgb())
    plt.close(fig)
    return frame


def save_png(fig, name):
    out = os.path.join(OUT_DIR, name)
    fig.savefig(out, dpi=DPI, facecolor=BG, bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)
    print(f"  Saved: {out}")


def save_gif(frames, durations, name):
    target = frames[0].size
    frames = [f.resize(target, Image.LANCZOS) if f.size != target else f
              for f in frames]
    durations[-1] = 60_000   # hold last frame 60 s
    out = os.path.join(OUT_DIR, name)
    frames[0].save(out, save_all=True, append_images=frames[1:],
                   duration=durations, loop=1, optimize=True)
    print(f"  Saved: {out}")


def draw_left_panel(fig, lines):
    """Draw the standard left info-panel.
    lines: list of (y_axes, text, fontsize, color, fontweight)
    """
    ax = fig.add_axes([0.02, 0.06, 0.30, 0.78])
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.add_patch(FancyBboxPatch((0.1, 0.1), 9.8, 9.8,
                                boxstyle="round,pad=0.4",
                                facecolor=PANEL_BG, edgecolor=ACCENT, lw=2))
    for yp, txt, fs, col, fw in lines:
        ax.text(5, yp, txt, fontsize=fs, color=col, ha="center",
                fontweight=fw, wrap=True)
    return ax


# ── Reproducible toy datasets ─────────────────────────────────────────
rng = np.random.default_rng(42)

def _linearly_separable():
    """Two-class linearly separable 2-D dataset."""
    n = 18
    pos = rng.multivariate_normal([3, 3], [[0.5, 0], [0, 0.5]], n)
    neg = rng.multivariate_normal([1, 1], [[0.5, 0], [0, 0.5]], n)
    return pos, neg


def _non_linear():
    """Concentric rings — not linearly separable."""
    n = 120
    theta = rng.uniform(0, 2 * np.pi, n)
    r_inner = rng.uniform(0.3, 1.0, n // 2)
    r_outer = rng.uniform(1.6, 2.5, n - n // 2)
    inner = np.column_stack([r_inner * np.cos(theta[:n // 2]),
                             r_inner * np.sin(theta[:n // 2])])
    outer = np.column_stack([r_outer * np.cos(theta[n // 2:]),
                             r_outer * np.sin(theta[n // 2:])])
    return inner, outer


def _svm_boundary(pos_pts, neg_pts, C=1e6):
    """Fit a linear SVM and return (slope, intercept, margin_y_offset).

    Orientation is normalised so the positive class is always ABOVE the
    decision boundary line (y > slope*x + intercept).
    margin_y_offset is the y-distance from the boundary to each margin line.
    """
    X = np.vstack([pos_pts, neg_pts])
    y_labels = np.hstack([np.ones(len(pos_pts)), -np.ones(len(neg_pts))])
    clf = SVC(kernel='linear', C=C)
    clf.fit(X, y_labels)
    w = clf.coef_[0].copy()
    b = float(clf.intercept_[0])
    # Ensure w[1] > 0 so that "above the line" == predicted class +1
    if w[1] < 0:
        w, b = -w, -b
    slope_val = -w[0] / w[1]
    intercept_val = -b / w[1]
    margin_y_off = 1.0 / w[1]      # always positive
    return slope_val, intercept_val, margin_y_off


def _ann_x(slope, intercept, target_y=4.0, lo=1.5, hi=6.5):
    """Return an x coordinate where the boundary sits at target_y, clamped."""
    if abs(slope) > 0.05:
        x = (target_y - intercept) / slope
    else:
        x = (lo + hi) / 2
    return float(np.clip(x, lo, hi))


# =====================================================================
# SLIDE 1 — PNG: Title / What is an SVM?
# =====================================================================
def make_slide1():
    fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

    # Title
    fig.text(0.5, 0.95, "Support Vector Machines",
             fontsize=34, fontweight="bold", color=TEXT, ha="center")
    fig.text(0.5, 0.895,
             "A smarter way to draw the line between two categories",
             fontsize=17, color=SUB, ha="center", style="italic")

    # Left panel
    draw_left_panel(fig, [
        (9.3, "The Big Idea",          17, ACCENT,  "bold"),
        (8.1, "The perceptron finds",  13, TEXT,    "normal"),
        (7.4, "any line that separates",13, TEXT,   "normal"),
        (6.7, "two classes.",           13, TEXT,   "normal"),
        (5.5, "The SVM finds the",     13, TEXT,    "normal"),
        (4.8, "BEST line — the one",   13, ACCENT2, "bold"),
        (4.1, "with the widest gap",   13, ACCENT2, "bold"),
        (3.4, "between the classes.",  13, ACCENT2, "bold"),
        (2.2, "That gap is called",    13, TEXT,    "normal"),
        (1.5, "the margin.",           14, GREEN,   "bold"),
        (0.5, "Wider = more confident",12, SUB,     "normal"),
    ])

    # Right: side-by-side comparison diagram
    ax = fig.add_axes([0.35, 0.14, 0.62, 0.72])
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 7)
    ax.axis("off")

    pos, neg = _linearly_separable()
    # Scale both classes TOGETHER using shared min/max so they stay separated
    all_pts_s1 = np.vstack([pos, neg])
    mn1, mx1   = all_pts_s1.min(0), all_pts_s1.max(0)

    def _scale_shared(pts, xl, xh, yl, yh):
        s = pts.copy().astype(float)
        s[:, 0] = (pts[:, 0] - mn1[0]) / (mx1[0] - mn1[0]) * (xh - xl) + xl
        s[:, 1] = (pts[:, 1] - mn1[1]) / (mx1[1] - mn1[1]) * (yh - yl) + yl
        return s

    # Panel 1: Perceptron (left half)
    p_pos = _scale_shared(pos, 0.3, 4.2, 0.8, 6.2)
    p_neg = _scale_shared(neg, 0.3, 4.2, 0.8, 6.2)

    ax.scatter(p_pos[:, 0], p_pos[:, 1], color=ACCENT,  s=60, zorder=3)
    ax.scatter(p_neg[:, 0], p_neg[:, 1], color=ACCENT2, s=60, marker="^", zorder=3)

    # Three valid boundaries: same slope as SVM, spread across valid intercept range
    svm_s_p, svm_i_p, _ = _svm_boundary(p_pos, p_neg)
    neg_res_p = p_neg[:, 1] - svm_s_p * p_neg[:, 0]
    pos_res_p = p_pos[:, 1] - svm_s_p * p_pos[:, 0]
    i_lo_p, i_hi_p = neg_res_p.max(), pos_res_p.min()
    xs_p = np.array([0.2, 4.5])
    for t_frac in [0.2, 0.5, 0.8]:
        i_t = i_lo_p + t_frac * (i_hi_p - i_lo_p)
        ax.plot(xs_p, svm_s_p * xs_p + i_t,
                color=SUB, lw=1.5, alpha=0.35, linestyle="--")

    ax.text(2.25, 6.75, "Perceptron", fontsize=15, color=TEXT,
            fontweight="bold", ha="center")
    ax.text(2.25, 6.35, "Any separating line\nwill do", fontsize=11,
            color=SUB, ha="center")

    ax.axvline(4.7, color="#cccccc", lw=1.5)

    # Panel 2: SVM (right half)
    s_pos = _scale_shared(pos, 5.2, 9.2, 0.8, 6.2)
    s_neg = _scale_shared(neg, 5.2, 9.2, 0.8, 6.2)

    ax.scatter(s_pos[:, 0], s_pos[:, 1], color=ACCENT,  s=60, zorder=3)
    ax.scatter(s_neg[:, 0], s_neg[:, 1], color=ACCENT2, s=60, marker="^", zorder=3)

    # True SVM boundary for the SVM panel data
    svm_s_s, svm_i_s, svm_m_s = _svm_boundary(s_pos, s_neg)
    xs_s = np.linspace(5.0, 9.5, 100)
    db_y_s = svm_s_s * xs_s + svm_i_s
    ax.plot(xs_s, db_y_s, color=GREEN, lw=2.5, zorder=4)
    ax.fill_between(xs_s, db_y_s - svm_m_s, db_y_s + svm_m_s,
                    color=GREEN, alpha=0.10, zorder=2)
    ax.plot(xs_s, db_y_s + svm_m_s, color=GREEN, lw=1.5, linestyle="--", zorder=4)
    ax.plot(xs_s, db_y_s - svm_m_s, color=GREEN, lw=1.5, linestyle="--", zorder=4)

    ax.text(7.2, 6.75, "SVM", fontsize=15, color=TEXT,
            fontweight="bold", ha="center")
    ax.text(7.2, 6.35, "Maximum margin —\none unique answer",
            fontsize=11, color=SUB, ha="center")

    # Margin annotation — place where boundary sits near mid-panel height
    x_ann_s = _ann_x(svm_s_s, svm_i_s, target_y=3.5, lo=5.5, hi=8.8)
    y_ann_s  = svm_s_s * x_ann_s + svm_i_s
    ax.annotate("", xy=(x_ann_s, y_ann_s + svm_m_s),
                xytext=(x_ann_s, y_ann_s - svm_m_s),
                arrowprops=dict(arrowstyle="<->", color=GREEN, lw=2))
    ax.text(x_ann_s + 0.15, y_ann_s, "margin", fontsize=11, color=GREEN,
            fontweight="bold", va="center")

    save_png(fig, "svm_slide01_title.png")


# =====================================================================
# SLIDE 2 — GIF: Perceptron recap — many valid boundaries
# =====================================================================
def make_slide2():
    pos, neg = _linearly_separable()

    # Scale into a nice coordinate range
    all_pts = np.vstack([pos, neg])
    mn, mx = all_pts.min(0), all_pts.max(0)

    def _sc(pts):
        s = pts.copy().astype(float)
        s[:, 0] = (pts[:, 0] - mn[0]) / (mx[0] - mn[0]) * 6 + 1
        s[:, 1] = (pts[:, 1] - mn[1]) / (mx[1] - mn[1]) * 6 + 1
        return s

    sp = _sc(pos)
    sn = _sc(neg)

    panel_info = [
        (9.3, "Perceptron Recap",      17, ACCENT,  "bold"),
        (8.2, "The perceptron finds",   13, TEXT,   "normal"),
        (7.5, "a separating line by",   13, TEXT,   "normal"),
        (6.8, "trial and error.",       13, TEXT,   "normal"),
        (5.6, "Problem:",              14, ACCENT2, "bold"),
        (4.8, "There are infinitely",   13, TEXT,   "normal"),
        (4.1, "many lines that work!",  13, TEXT,   "normal"),
        (2.9, "The perceptron stops",   13, TEXT,   "normal"),
        (2.2, "at the first one it",    13, TEXT,   "normal"),
        (1.5, "finds — not the best.",  13, TEXT,   "normal"),
        (0.4, "Which line is safest?",  12, PURPLE, "bold"),
    ]

    # Compute 3 valid boundaries from the actual scaled data.
    # All share the SVM slope (guaranteeing separation) but use intercepts
    # spread across the full valid gap — showing the boundary can sit anywhere.
    svm_s2, _, _ = _svm_boundary(sp, sn)
    neg_res2 = sn[:, 1] - svm_s2 * sn[:, 0]
    pos_res2 = sp[:, 1] - svm_s2 * sp[:, 0]
    i_lo2, i_hi2 = neg_res2.max(), pos_res2.min()
    i_a2 = i_lo2 + 0.15 * (i_hi2 - i_lo2)
    i_b2 = i_lo2 + 0.50 * (i_hi2 - i_lo2)
    i_c2 = i_lo2 + 0.85 * (i_hi2 - i_lo2)
    candidates = [
        (svm_s2, i_a2, "#aaaaaa", "--",  "Boundary A (valid)"),
        (svm_s2, i_b2, "#aaaaaa", ":",   "Boundary B (valid)"),
        (svm_s2, i_c2, "#aaaaaa", "-.",  "Boundary C (valid)"),
    ]

    phases = [
        ("data",),
        ("data", "lineA"),
        ("data", "lineA", "lineB"),
        ("data", "lineA", "lineB", "lineC"),
        ("data", "lineA", "lineB", "lineC", "question"),
    ]

    frames, durations = [], []

    for phase_set in phases:
        fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

        fig.text(0.5, 0.95,
                 "The Perceptron Problem: Too Many Right Answers",
                 fontsize=30, fontweight="bold", color=TEXT, ha="center")
        fig.text(0.5, 0.895,
                 "All three lines correctly separate the blue circles from the red triangles — so which should we pick?",
                 fontsize=15, color=SUB, ha="center")

        draw_left_panel(fig, panel_info)

        ax = fig.add_axes([0.35, 0.14, 0.60, 0.72])
        ax.set_xlim(0.5, 7.5)
        ax.set_ylim(0.5, 7.5)
        ax.set_facecolor(BG)
        ax.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)
        for spine in ax.spines.values():
            spine.set_color("#cccccc")

        xs = np.linspace(0.5, 7.5, 100)

        if "data" in phase_set:
            ax.scatter(sp[:, 0], sp[:, 1], color=ACCENT,  s=80,
                       label="Class A (circles)", zorder=4)
            ax.scatter(sn[:, 0], sn[:, 1], color=ACCENT2, s=80,
                       marker="^", label="Class B (triangles)", zorder=4)
            ax.legend(loc="upper left", fontsize=11, framealpha=0.9)

        line_keys = ["lineA", "lineB", "lineC"]
        colors_used = [ACCENT, ORANGE, PURPLE]
        for i, (key, (slope, intercept, _, lstyle, lbl)) in enumerate(
                zip(line_keys, candidates)):
            if key in phase_set:
                ys = slope * xs + intercept
                ax.plot(xs, ys, color=colors_used[i], lw=2.2,
                        linestyle=lstyle, zorder=3, label=lbl)
                ax.legend(loc="upper left", fontsize=11, framealpha=0.9)

        if "question" in phase_set:
            ax.text(3.9, 6.8,
                    "All valid — but which is safest?",
                    fontsize=14, color=ACCENT2, fontweight="bold",
                    ha="center",
                    bbox=dict(boxstyle="round,pad=0.4", facecolor="#fff3f3",
                              edgecolor=ACCENT2, lw=1.5))

        frames.append(fig_to_pil(fig))
        durations.append(900)

    save_gif(frames, durations, "svm_slide02_perceptron_recap.gif")


# =====================================================================
# SLIDE 3 — GIF: The margin — a "street" between the classes
# =====================================================================
def make_slide3():
    pos, neg = _linearly_separable()

    all_pts = np.vstack([pos, neg])
    mn, mx = all_pts.min(0), all_pts.max(0)

    def _sc(pts):
        s = pts.copy().astype(float)
        s[:, 0] = (pts[:, 0] - mn[0]) / (mx[0] - mn[0]) * 6 + 1
        s[:, 1] = (pts[:, 1] - mn[1]) / (mx[1] - mn[1]) * 6 + 1
        return s

    sp = _sc(pos)
    sn = _sc(neg)

    # True SVM decision boundary for this scaled dataset
    slope, intercept, margin_dist = _svm_boundary(sp, sn)

    panel_info = [
        (9.3, "The Margin",            17, ACCENT,  "bold"),
        (8.2, "Imagine a street",      13, TEXT,    "normal"),
        (7.5, "running between",       13, TEXT,    "normal"),
        (6.8, "the two classes.",      13, TEXT,    "normal"),
        (5.6, "The decision boundary", 13, TEXT,    "normal"),
        (4.9, "is the centre line",    13, TEXT,    "normal"),
        (4.2, "of that street.",       13, TEXT,    "normal"),
        (3.0, "The margin is the",     13, TEXT,    "normal"),
        (2.3, "width of the street —", 13, TEXT,    "normal"),
        (1.6, "the empty gap between", 13, TEXT,    "normal"),
        (0.8, "the two classes.",      13, GREEN,   "bold"),
    ]

    phases = [
        ("data",),
        ("data", "boundary"),
        ("data", "boundary", "margin_lines"),
        ("data", "boundary", "margin_lines", "shade"),
        ("data", "boundary", "margin_lines", "shade", "labels"),
    ]

    xs = np.linspace(0.5, 7.5, 200)
    db_y   = slope * xs + intercept
    high_y = db_y + margin_dist
    low_y  = db_y - margin_dist

    frames, durations = [], []

    for phase_set in phases:
        fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

        fig.text(0.5, 0.95,
                 "The Margin: A Safety Zone Between Classes",
                 fontsize=30, fontweight="bold", color=TEXT, ha="center")
        fig.text(0.5, 0.895,
                 "The SVM looks for the widest possible \"street\" — "
                 "a gap that keeps the two classes as far apart as possible.",
                 fontsize=15, color=SUB, ha="center")

        draw_left_panel(fig, panel_info)

        ax = fig.add_axes([0.35, 0.14, 0.60, 0.72])
        ax.set_xlim(0.5, 7.5)
        ax.set_ylim(0.5, 7.5)
        ax.set_facecolor(BG)
        ax.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)
        for spine in ax.spines.values():
            spine.set_color("#cccccc")

        ax.scatter(sp[:, 0], sp[:, 1], color=ACCENT,  s=80, zorder=5)
        ax.scatter(sn[:, 0], sn[:, 1], color=ACCENT2, s=80, marker="^", zorder=5)

        if "boundary" in phase_set:
            ax.plot(xs, db_y, color=GREEN, lw=2.5, zorder=4,
                    label="Decision boundary")
            ax.legend(loc="upper left", fontsize=11, framealpha=0.9)

        if "margin_lines" in phase_set:
            ax.plot(xs, high_y, color=GREEN, lw=1.8, linestyle="--",
                    zorder=4, alpha=0.8, label="Margin edges")
            ax.plot(xs, low_y,  color=GREEN, lw=1.8, linestyle="--",
                    zorder=4, alpha=0.8)
            ax.legend(loc="upper left", fontsize=11, framealpha=0.9)

        if "shade" in phase_set:
            ax.fill_between(xs, low_y, high_y, color=GREEN,
                            alpha=0.12, zorder=2)

        if "labels" in phase_set:
            # Margin width arrow — place where boundary is near mid-plot
            x_ann = _ann_x(slope, intercept, target_y=4.0, lo=2.0, hi=6.5)
            y_db  = slope * x_ann + intercept
            ax.annotate("", xy=(x_ann, y_db + margin_dist),
                        xytext=(x_ann, y_db - margin_dist),
                        arrowprops=dict(arrowstyle="<->", color=GREEN, lw=2),
                        zorder=6)
            ax.text(x_ann + 0.15, y_db, "margin",
                    fontsize=13, color=GREEN, fontweight="bold", va="center")

            # Class labels — placed away from annotations
            ax.text(5.5, 6.9, "Class A\n(circles)",
                    fontsize=12, color=ACCENT, fontweight="bold", ha="center")
            ax.text(1.8, 1.1, "Class B\n(triangles)",
                    fontsize=12, color=ACCENT2, fontweight="bold", ha="center")

        frames.append(fig_to_pil(fig))
        durations.append(900)

    save_gif(frames, durations, "svm_slide03_margin.gif")


# =====================================================================
# SLIDE 4 — GIF: Support vectors — the points that define the margin
# =====================================================================
def make_slide4():
    # Handcrafted small dataset so support vectors are obvious
    rng2 = np.random.default_rng(7)
    pos_pts = np.array([
        [3.0, 3.2], [4.0, 4.5], [3.5, 5.0], [4.8, 3.8],
        [2.5, 4.2], [5.0, 5.2], [4.2, 2.9],
    ])
    neg_pts = np.array([
        [1.2, 1.5], [2.0, 2.6], [0.8, 2.8], [1.8, 1.2],
        [0.5, 1.8], [2.2, 0.8], [1.0, 3.4],
    ])

    # True SVM decision boundary for this handcrafted dataset
    slope, intercept, margin_dist = _svm_boundary(pos_pts, neg_pts)

    # Support vectors: one from each class closest to the boundary
    # Class A (pos): point closest to line y = x  =>  (3.0, 3.2)
    # Class B (neg): point closest to line         =>  (2.0, 2.6) and (1.8,1.2)?
    # Let's compute actual distances: d = |y - slope*x - intercept| / sqrt(1+slope^2)
    denom = np.sqrt(1 + slope ** 2)
    sv_pos_idx = np.argmin(np.abs(pos_pts[:, 1] - slope * pos_pts[:, 0] - intercept) / denom)
    sv_neg_idx = np.argmin(np.abs(neg_pts[:, 1] - slope * neg_pts[:, 0] - intercept) / denom)

    sv_pos = pos_pts[sv_pos_idx]
    sv_neg = neg_pts[sv_neg_idx]

    xs = np.linspace(-0.5, 6.0, 200)
    db_y   = slope * xs + intercept
    high_y = db_y + margin_dist
    low_y  = db_y - margin_dist

    panel_info = [
        (9.3, "Support Vectors",       17, ACCENT,  "bold"),
        (8.2, "Most data points are",  13, TEXT,    "normal"),
        (7.5, "far from the boundary", 13, TEXT,    "normal"),
        (6.8, "— they don't matter.",  13, TEXT,    "normal"),
        (5.6, "The points ON the",     13, TEXT,    "normal"),
        (4.9, "margin edges are the",  13, TEXT,    "normal"),
        (4.2, "support vectors.",      14, ACCENT2, "bold"),
        (3.0, "They are the only",     13, TEXT,    "normal"),
        (2.3, "points that define",    13, TEXT,    "normal"),
        (1.6, "where the boundary",    13, TEXT,    "normal"),
        (0.8, "must sit.",             13, GREEN,   "bold"),
    ]

    phases = [
        ("data", "boundary", "margin"),
        ("data", "boundary", "margin", "highlight_sv"),
        ("data", "boundary", "margin", "highlight_sv", "label_sv"),
        ("data", "boundary", "margin", "highlight_sv", "label_sv", "dim_others"),
    ]

    frames, durations = [], []

    for phase_set in phases:
        fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

        fig.text(0.5, 0.95,
                 "Support Vectors: The Points That Matter",
                 fontsize=30, fontweight="bold", color=TEXT, ha="center")
        fig.text(0.5, 0.895,
                 "Only a handful of data points touch the margin edges — "
                 "these are called support vectors and they define the boundary.",
                 fontsize=15, color=SUB, ha="center")

        draw_left_panel(fig, panel_info)

        ax = fig.add_axes([0.35, 0.14, 0.60, 0.72])
        ax.set_xlim(-0.5, 6.0)
        ax.set_ylim(-0.5, 6.5)
        ax.set_facecolor(BG)
        ax.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)
        for spine in ax.spines.values():
            spine.set_color("#cccccc")

        # Data points
        alpha_others = 0.25 if "dim_others" in phase_set else 1.0
        non_sv_pos = np.array([p for i, p in enumerate(pos_pts) if i != sv_pos_idx])
        non_sv_neg = np.array([p for i, p in enumerate(neg_pts) if i != sv_neg_idx])

        ax.scatter(non_sv_pos[:, 0], non_sv_pos[:, 1],
                   color=ACCENT, s=70, alpha=alpha_others, zorder=4)
        ax.scatter(non_sv_neg[:, 0], non_sv_neg[:, 1],
                   color=ACCENT2, s=70, marker="^", alpha=alpha_others, zorder=4)

        # Boundary and margin
        if "boundary" in phase_set:
            ax.plot(xs, db_y,   color=GREEN, lw=2.5, zorder=4)
        if "margin" in phase_set:
            ax.plot(xs, high_y, color=GREEN, lw=1.8, linestyle="--", zorder=4)
            ax.plot(xs, low_y,  color=GREEN, lw=1.8, linestyle="--", zorder=4)
            ax.fill_between(xs, low_y, high_y, color=GREEN, alpha=0.10, zorder=2)

        # Support vectors
        sv_alpha = 1.0
        sv_size  = 160 if "highlight_sv" in phase_set else 80
        sv_edge  = ORANGE if "highlight_sv" in phase_set else ACCENT

        ax.scatter([sv_pos[0]], [sv_pos[1]], color=ACCENT,
                   s=sv_size, edgecolors=sv_edge,
                   linewidths=2.5, zorder=6)
        ax.scatter([sv_neg[0]], [sv_neg[1]], color=ACCENT2,
                   s=sv_size, marker="^", edgecolors=sv_edge,
                   linewidths=2.5, zorder=6)

        if "label_sv" in phase_set:
            ax.text(sv_pos[0] + 0.18, sv_pos[1] + 0.3,
                    "support vector", fontsize=12, color=ORANGE,
                    fontweight="bold")
            ax.text(sv_neg[0] + 0.18, sv_neg[1] - 0.45,
                    "support vector", fontsize=12, color=ORANGE,
                    fontweight="bold")

        frames.append(fig_to_pil(fig))
        durations.append(900)

    save_gif(frames, durations, "svm_slide04_support_vectors.gif")


# =====================================================================
# SLIDE 5 — GIF: Maximising the margin — widest street wins
# =====================================================================
def make_slide5():
    """Animate three candidate boundaries with their margins to show
    that the widest margin is unique and optimal."""

    pos, neg = _linearly_separable()
    all_pts = np.vstack([pos, neg])
    mn, mx = all_pts.min(0), all_pts.max(0)

    def _sc(pts):
        s = pts.copy().astype(float)
        s[:, 0] = (pts[:, 0] - mn[0]) / (mx[0] - mn[0]) * 6 + 1
        s[:, 1] = (pts[:, 1] - mn[1]) / (mx[1] - mn[1]) * 6 + 1
        return s

    sp = _sc(pos)
    sn = _sc(neg)

    panel_info = [
        (9.3, "Maximise the Margin", 17, ACCENT,  "bold"),
        (8.2, "Of all valid lines,", 13, TEXT,    "normal"),
        (7.5, "the SVM picks the one", 13, TEXT,  "normal"),
        (6.8, "with the widest",     13, TEXT,    "normal"),
        (6.1, "margin.",             13, TEXT,    "normal"),
        (5.0, "A wider margin means:", 13, TEXT,  "normal"),
        (4.3, "• More confidence",   12, GREEN,   "normal"),
        (3.7, "• Fewer mistakes on", 12, GREEN,   "normal"),
        (3.1, "  new data",          12, GREEN,   "normal"),
        (2.0, "Narrow margins are",  13, TEXT,    "normal"),
        (1.3, "fragile — one noisy", 13, TEXT,    "normal"),
        (0.6, "point can flip things.", 12, ACCENT2, "normal"),
    ]

    # True SVM boundary for c2 (maximum margin)
    svm_slope, svm_intercept, svm_margin = _svm_boundary(sp, sn)

    # Compute valid intercept range for the SVM slope on this actual data.
    # c0/c1 use the same slope (guaranteed separation) but shifted intercepts,
    # so they show narrower margins; c2 is the SVM with the widest margin.
    neg_res5 = sn[:, 1] - svm_slope * sn[:, 0]
    pos_res5 = sp[:, 1] - svm_slope * sp[:, 0]
    i_lo5, i_hi5 = neg_res5.max(), pos_res5.min()
    i_c0 = i_lo5 + 0.25 * (i_hi5 - i_lo5)   # close to neg boundary
    i_c1 = i_lo5 + 0.65 * (i_hi5 - i_lo5)   # closer to centre
    mw_c0 = i_c0 - i_lo5                      # min margin (constrained by neg side)
    mw_c1 = i_hi5 - i_c1                      # min margin (constrained by pos side)

    candidates = [
        (svm_slope, i_c0, mw_c0, "Narrow margin",  False,
         _ann_x(svm_slope, i_c0, target_y=4.0, lo=1.5, hi=6.3)),
        (svm_slope, i_c1, mw_c1, "Medium margin",  False,
         _ann_x(svm_slope, i_c1, target_y=4.0, lo=1.5, hi=6.3)),
        (svm_slope, svm_intercept, svm_margin, "Maximum margin", True,
         _ann_x(svm_slope, svm_intercept, target_y=4.0, lo=1.5, hi=5.5)),
    ]

    xs = np.linspace(0.5, 7.5, 200)

    phases = [
        ("c0",),
        ("c0", "c1"),
        ("c0", "c1", "c2"),
        ("c0", "c1", "c2", "highlight"),
    ]

    colors = [ACCENT2, ORANGE, GREEN]

    frames, durations = [], []

    for phase_set in phases:
        fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

        fig.text(0.5, 0.95,
                 "Maximising the Margin: The SVM Objective",
                 fontsize=30, fontweight="bold", color=TEXT, ha="center")
        fig.text(0.5, 0.895,
                 "We compare three valid boundaries — "
                 "the one with the widest margin is the winner.",
                 fontsize=15, color=SUB, ha="center")

        draw_left_panel(fig, panel_info)

        ax = fig.add_axes([0.35, 0.14, 0.60, 0.72])
        ax.set_xlim(0.5, 7.5)
        ax.set_ylim(0.5, 7.5)
        ax.set_facecolor(BG)
        ax.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)
        for spine in ax.spines.values():
            spine.set_color("#cccccc")

        ax.scatter(sp[:, 0], sp[:, 1], color=ACCENT,  s=70, zorder=5)
        ax.scatter(sn[:, 0], sn[:, 1], color=ACCENT2, s=70, marker="^", zorder=5)

        for ci, (slope, intercept, mw, lbl, is_best, x_ann) in enumerate(candidates):
            key = f"c{ci}"
            if key not in phase_set:
                continue

            col   = colors[ci]
            lw    = 3.0 if is_best else 1.8
            alpha = 0.20 if is_best else 0.08
            db_y   = slope * xs + intercept
            ax.plot(xs, db_y, color=col, lw=lw, zorder=4)
            ax.fill_between(xs, db_y - mw, db_y + mw,
                            color=col, alpha=alpha, zorder=2)
            ax.plot(xs, db_y + mw, color=col, lw=1.2, linestyle="--", alpha=0.7)
            ax.plot(xs, db_y - mw, color=col, lw=1.2, linestyle="--", alpha=0.7)

            # Width annotation — per-candidate x to stay in a visible region
            y_db  = slope * x_ann + intercept
            ax.annotate("", xy=(x_ann, y_db + mw), xytext=(x_ann, y_db - mw),
                        arrowprops=dict(arrowstyle="<->", color=col, lw=1.8),
                        zorder=6)
            ax.text(x_ann + 0.12, y_db, lbl,
                    fontsize=11, color=col, fontweight="bold", va="center")

        if "highlight" in phase_set:
            slope_c2, intercept_c2, mw_c2, _, _, x_ann_c2 = candidates[2]
            y_db  = slope_c2 * x_ann_c2 + intercept_c2
            ax.text(x_ann_c2 + 0.12, y_db + mw_c2 + 0.3,
                    "← SVM picks this!",
                    fontsize=13, color=GREEN, fontweight="bold")

        frames.append(fig_to_pil(fig))
        durations.append(900)

    save_gif(frames, durations, "svm_slide05_max_margin.gif")


# =====================================================================
# SLIDE 6 — GIF: The math — hyperplane equation  w·x + b = 0
# =====================================================================
def make_slide6():
    """Progressive reveal of the three parallel hyperplanes (+1, 0, -1)
    with plain-English annotations for each."""

    panel_info = [
        (9.3, "The Math",             17, ACCENT,  "bold"),
        (8.2, "A line in 2D can be",  13, TEXT,    "normal"),
        (7.5, "written as:",          13, TEXT,    "normal"),
        (6.6, "w·x + b = 0",         14, ACCENT,  "bold"),
        (5.5, "w = weight vector",    12, TEXT,    "normal"),
        (4.8, "x = input point",      12, TEXT,    "normal"),
        (4.1, "b = bias (shift)",     12, TEXT,    "normal"),
        (3.0, "SVM adds two more:",   13, TEXT,    "normal"),
        (2.3, "w·x + b = +1",        12, ACCENT,  "bold"),
        (1.6, "w·x + b = –1",        12, ACCENT2, "bold"),
        (0.5, "Points between = margin", 11, GREEN, "normal"),
    ]

    # A simple 2D dataset for illustration
    rng3 = np.random.default_rng(99)
    pos_pts = rng3.multivariate_normal([3.5, 4.0], [[0.3, 0], [0, 0.3]], 12)
    neg_pts = rng3.multivariate_normal([1.5, 2.0], [[0.3, 0], [0, 0.3]], 12)

    # True SVM decision boundary for this dataset
    slope, intercept, margin_y_offset = _svm_boundary(pos_pts, neg_pts)

    xs = np.linspace(0.0, 5.5, 200)
    db_y   = slope * xs + intercept
    high_y = db_y + margin_y_offset
    low_y  = db_y - margin_y_offset

    phases = [
        ("data",),
        ("data", "boundary"),
        ("data", "boundary", "margin_pos"),
        ("data", "boundary", "margin_pos", "margin_neg"),
        ("data", "boundary", "margin_pos", "margin_neg", "labels"),
        ("data", "boundary", "margin_pos", "margin_neg", "labels", "classify"),
    ]

    frames, durations = [], []

    for phase_set in phases:
        fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

        fig.text(0.5, 0.95,
                 "The SVM Equation: Writing the Boundary in Math",
                 fontsize=30, fontweight="bold", color=TEXT, ha="center")
        fig.text(0.5, 0.895,
                 "The SVM defines three parallel lines (or planes in higher dimensions): "
                 "the boundary and two margin edges.",
                 fontsize=15, color=SUB, ha="center")

        draw_left_panel(fig, panel_info)

        ax = fig.add_axes([0.35, 0.14, 0.60, 0.72])
        ax.set_xlim(0.0, 5.5)
        ax.set_ylim(0.0, 5.5)
        ax.set_facecolor(BG)
        ax.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)
        for spine in ax.spines.values():
            spine.set_color("#cccccc")

        if "data" in phase_set:
            ax.scatter(pos_pts[:, 0], pos_pts[:, 1], color=ACCENT,
                       s=70, zorder=5, label="Class +1")
            ax.scatter(neg_pts[:, 0], neg_pts[:, 1], color=ACCENT2,
                       s=70, marker="^", zorder=5, label="Class −1")
            ax.legend(loc="upper left", fontsize=11, framealpha=0.9)

        if "boundary" in phase_set:
            ax.plot(xs, db_y, color=GREEN, lw=2.5, zorder=4,
                    label="w·x + b = 0")
            ax.legend(loc="upper left", fontsize=11, framealpha=0.9)

        if "margin_pos" in phase_set:
            ax.plot(xs, high_y, color=ACCENT, lw=2.0,
                    linestyle="--", zorder=4, label="w·x + b = +1")
            ax.legend(loc="upper left", fontsize=11, framealpha=0.9)

        if "margin_neg" in phase_set:
            ax.plot(xs, low_y, color=ACCENT2, lw=2.0,
                    linestyle="--", zorder=4, label="w·x + b = −1")
            ax.fill_between(xs, low_y, high_y, color=GREEN, alpha=0.10, zorder=2)
            ax.legend(loc="upper left", fontsize=11, framealpha=0.9)

        if "labels" in phase_set:
            # Place each label at the empty corner of its line to avoid
            # overlapping with data points or other labels:
            #   +1 line  → near top of plot  (upper-left clear area)
            #   boundary → mid-plot
            #   -1 line  → near bottom of plot (lower-right clear area)
            def _x_at_y(target_y, inc):
                """x where the line y = slope*x + inc crosses target_y."""
                if abs(slope) > 0.01:
                    return float(np.clip((target_y - inc) / slope, 0.3, 4.0))
                return 2.75

            x_p = _x_at_y(4.9, intercept + margin_y_offset)
            ax.text(x_p + 0.1, slope * x_p + intercept + margin_y_offset + 0.1,
                    r"$\mathbf{w \cdot x + b = +1}$",
                    fontsize=12, color=ACCENT, fontweight="bold", va="bottom")

            x_0 = _x_at_y(2.5, intercept)
            ax.text(x_0 + 0.1, slope * x_0 + intercept + 0.1,
                    r"$\mathbf{w \cdot x + b = 0}$",
                    fontsize=12, color=GREEN, fontweight="bold", va="bottom")

            x_n = _x_at_y(0.6, intercept - margin_y_offset)
            ax.text(x_n + 0.1, slope * x_n + intercept - margin_y_offset - 0.1,
                    r"$\mathbf{w \cdot x + b = -1}$",
                    fontsize=12, color=ACCENT2, fontweight="bold", va="top")

        if "classify" in phase_set:
            # Place classify boxes in the data-free corners
            ax.text(4.5, 3.8,
                    "Predict +1 if\nw·x + b > 0",
                    fontsize=12, color=ACCENT, fontweight="bold",
                    ha="center",
                    bbox=dict(boxstyle="round,pad=0.4", facecolor="#eaf4fb",
                              edgecolor=ACCENT, lw=1.5))
            ax.text(0.9, 1.0,
                    "Predict −1 if\nw·x + b < 0",
                    fontsize=12, color=ACCENT2, fontweight="bold",
                    ha="center",
                    bbox=dict(boxstyle="round,pad=0.4", facecolor="#fdecea",
                              edgecolor=ACCENT2, lw=1.5))

        frames.append(fig_to_pil(fig))
        durations.append(900)

    save_gif(frames, durations, "svm_slide06_hyperplane_math.gif")


# =====================================================================
# SLIDE 7 — GIF: Margin width = 2 / ||w||  →  minimise ||w||
# =====================================================================
def make_slide7():
    """Show geometrically and algebraically that margin = 2/||w||,
    so maximising margin = minimising ||w||."""

    panel_info = [
        (9.3, "Margin Width Formula",  17, ACCENT,  "bold"),
        (8.2, "The perpendicular",     13, TEXT,    "normal"),
        (7.5, "distance between the",  13, TEXT,    "normal"),
        (6.8, "two margin lines is:",  13, TEXT,    "normal"),
        (5.8, "margin = 2 / ||w||",    14, GREEN,   "bold"),
        (4.7, "||w|| = length of",     13, TEXT,    "normal"),
        (4.0, "the weight vector.",    13, TEXT,    "normal"),
        (2.9, "Bigger ||w||",          13, TEXT,    "normal"),
        (2.2, "→ smaller margin.",     13, ACCENT2, "bold"),
        (1.1, "So SVM minimises ||w||",13, GREEN,   "bold"),
        (0.4, "to get the widest gap.",12, GREEN,   "normal"),
    ]

    # We'll illustrate with two weight vectors of different magnitudes
    # and show how ||w|| relates to margin width
    phases = [
        ("equation",),
        ("equation", "small_w"),
        ("equation", "small_w", "large_w"),
        ("equation", "small_w", "large_w", "comparison"),
    ]

    frames, durations = [], []

    for phase_set in phases:
        fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

        fig.text(0.5, 0.95,
                 "Why Maximising Margin = Minimising ||w||",
                 fontsize=30, fontweight="bold", color=TEXT, ha="center")
        fig.text(0.5, 0.895,
                 "The distance between the two margin lines is always exactly 2 / ||w||. "
                 "So to widen the gap, we shrink the weights.",
                 fontsize=15, color=SUB, ha="center")

        draw_left_panel(fig, panel_info)

        ax = fig.add_axes([0.35, 0.14, 0.60, 0.72])
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        ax.axis("off")

        # ── Core formula box ──────────────────────────────────────────
        if "equation" in phase_set:
            formula_box = FancyBboxPatch(
                (0.5, 7.0), 9.0, 2.7,
                boxstyle="round,pad=0.3",
                facecolor="#eafaf1", edgecolor=GREEN, lw=2,
                transform=ax.transData)
            ax.add_patch(formula_box)

            ax.text(5.0, 9.3, "Margin Width Formula",
                    fontsize=17, color=GREEN, fontweight="bold", ha="center",
                    transform=ax.transData)
            ax.text(5.0, 8.45,
                    r"$\mathrm{margin} = \dfrac{2}{\|w\|}$",
                    fontsize=22, color=TEXT, ha="center",
                    transform=ax.transData)
            ax.text(5.0, 7.25,
                    r"$\|w\| = \sqrt{w_1^2 + w_2^2 + \ldots}$  "
                    r"(length of the weight vector)",
                    fontsize=13, color=SUB, ha="center",
                    transform=ax.transData)

        # ── Example A: small ||w|| → wide margin ─────────────────────
        if "small_w" in phase_set:
            ax.add_patch(FancyBboxPatch(
                (0.5, 3.8), 3.8, 2.8,
                boxstyle="round,pad=0.3",
                facecolor="#eaf4fb", edgecolor=ACCENT, lw=1.5,
                transform=ax.transData))

            ax.text(2.4, 6.3, r"$\|w\| = 1$",
                    fontsize=14, color=ACCENT, fontweight="bold", ha="center",
                    transform=ax.transData)
            ax.text(2.4, 5.65, r"margin = $\dfrac{2}{1}$ = 2.0",
                    fontsize=13, color=TEXT, ha="center",
                    transform=ax.transData)
            # Visual margin bar
            ax.annotate("", xy=(3.8, 4.35), xytext=(3.8, 5.85),
                        xycoords="data", textcoords="data",
                        arrowprops=dict(arrowstyle="<->", color=ACCENT, lw=2))
            ax.text(3.9 + 0.1, 5.1, "wide",
                    fontsize=12, color=ACCENT, fontweight="bold",
                    va="center", transform=ax.transData)

        # ── Example B: large ||w|| → narrow margin ───────────────────
        if "large_w" in phase_set:
            ax.add_patch(FancyBboxPatch(
                (5.7, 3.8), 3.8, 2.8,
                boxstyle="round,pad=0.3",
                facecolor="#fdecea", edgecolor=ACCENT2, lw=1.5,
                transform=ax.transData))

            ax.text(7.6, 6.3, r"$\|w\| = 4$",
                    fontsize=14, color=ACCENT2, fontweight="bold", ha="center",
                    transform=ax.transData)
            ax.text(7.6, 5.65, r"margin = $\dfrac{2}{4}$ = 0.5",
                    fontsize=13, color=TEXT, ha="center",
                    transform=ax.transData)
            # Visual margin bar (narrow)
            ax.annotate("", xy=(9.2, 4.7), xytext=(9.2, 5.5),
                        xycoords="data", textcoords="data",
                        arrowprops=dict(arrowstyle="<->", color=ACCENT2, lw=2))
            ax.text(9.3 + 0.1, 5.1, "narrow",
                    fontsize=12, color=ACCENT2, fontweight="bold",
                    va="center", transform=ax.transData)

        # ── Summary comparison box ────────────────────────────────────
        if "comparison" in phase_set:
            ax.add_patch(FancyBboxPatch(
                (0.5, 0.4), 9.0, 2.9,
                boxstyle="round,pad=0.3",
                facecolor="#fffbea", edgecolor=ORANGE, lw=2,
                transform=ax.transData))

            ax.text(5.0, 3.0,
                    "SVM goal: find w that correctly separates the data",
                    fontsize=13, color=TEXT, ha="center", transform=ax.transData)
            ax.text(5.0, 2.35,
                    "while making ||w|| as small as possible",
                    fontsize=14, color=GREEN, fontweight="bold",
                    ha="center", transform=ax.transData)
            ax.text(5.0, 1.65,
                    r"This is a constrained optimisation problem — solved automatically by maths!",
                    fontsize=12, color=SUB, ha="center", transform=ax.transData)

        frames.append(fig_to_pil(fig))
        durations.append(900)

    save_gif(frames, durations, "svm_slide07_margin_formula.gif")


# =====================================================================
# SLIDE 8 — GIF: Soft margin — what if data isn't perfectly separable?
# =====================================================================
def make_slide8():
    """Show a dataset that is not perfectly separable and introduce
    the soft-margin SVM with slack variables and the C parameter."""

    rng4 = np.random.default_rng(17)
    # Overlapping clusters
    pos_pts = rng4.multivariate_normal([3.5, 3.8], [[0.7, 0.1], [0.1, 0.7]], 20)
    neg_pts = rng4.multivariate_normal([1.8, 2.0], [[0.7, 0.1], [0.1, 0.7]], 20)

    # Soft-margin SVM boundary (C=0.5 allows some violations)
    slope, intercept, margin_y = _svm_boundary(pos_pts, neg_pts, C=0.5)

    xs = np.linspace(0.0, 6.0, 200)
    db_y   = slope * xs + intercept
    high_y = db_y + margin_y
    low_y  = db_y - margin_y

    # Identify which points violate the margin
    def signed_dist(pts):
        return (pts[:, 1] - slope * pts[:, 0] - intercept) / np.sqrt(1 + slope ** 2)

    sd_pos = signed_dist(pos_pts)
    sd_neg = signed_dist(neg_pts)
    # Positive class: should be > margin_y/sqrt(2) from boundary
    margin_thresh = margin_y / np.sqrt(1 + slope ** 2)
    violated_pos = pos_pts[sd_pos < margin_thresh]
    ok_pos       = pos_pts[sd_pos >= margin_thresh]
    violated_neg = neg_pts[sd_neg > -margin_thresh]
    ok_neg       = neg_pts[sd_neg <= -margin_thresh]

    panel_info = [
        (9.3, "Soft Margin SVM",       17, ACCENT,  "bold"),
        (8.2, "Real data is messy —",  13, TEXT,    "normal"),
        (7.5, "some points may cross", 13, TEXT,    "normal"),
        (6.8, "the margin or even",    13, TEXT,    "normal"),
        (6.1, "the boundary itself.",  13, TEXT,    "normal"),
        (5.0, "Slack variables (ξ)",   13, TEXT,    "normal"),
        (4.3, "allow violations with", 13, TEXT,    "normal"),
        (3.6, "a penalty.",            13, TEXT,    "normal"),
        (2.5, "C controls the trade-off:", 13, ORANGE, "bold"),
        (1.8, "Large C = strict",      12, ACCENT2, "normal"),
        (1.1, "Small C = forgiving",   12, GREEN,   "normal"),
    ]

    phases = [
        ("data",),
        ("data", "boundary_margin"),
        ("data", "boundary_margin", "violations"),
        ("data", "boundary_margin", "violations", "c_note"),
    ]

    frames, durations = [], []

    for phase_set in phases:
        fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

        fig.text(0.5, 0.95,
                 "Soft Margin SVM: Handling Messy, Real-World Data",
                 fontsize=30, fontweight="bold", color=TEXT, ha="center")
        fig.text(0.5, 0.895,
                 "When perfect separation is impossible, the SVM allows some points "
                 "to be on the wrong side — but penalises them.",
                 fontsize=15, color=SUB, ha="center")

        draw_left_panel(fig, panel_info)

        ax = fig.add_axes([0.35, 0.14, 0.60, 0.72])
        ax.set_xlim(0.0, 6.0)
        ax.set_ylim(0.0, 6.0)
        ax.set_facecolor(BG)
        ax.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)
        for spine in ax.spines.values():
            spine.set_color("#cccccc")

        if "data" in phase_set:
            ax.scatter(ok_pos[:, 0],       ok_pos[:, 1],
                       color=ACCENT,  s=70, zorder=5)
            ax.scatter(ok_neg[:, 0],       ok_neg[:, 1],
                       color=ACCENT2, s=70, marker="^", zorder=5)
            if len(violated_pos):
                ax.scatter(violated_pos[:, 0], violated_pos[:, 1],
                           color=ACCENT,  s=70, zorder=5)
            if len(violated_neg):
                ax.scatter(violated_neg[:, 0], violated_neg[:, 1],
                           color=ACCENT2, s=70, marker="^", zorder=5)

        if "boundary_margin" in phase_set:
            ax.plot(xs, db_y,   color=GREEN, lw=2.5, zorder=4)
            ax.plot(xs, high_y, color=GREEN, lw=1.8, linestyle="--", zorder=4)
            ax.plot(xs, low_y,  color=GREEN, lw=1.8, linestyle="--", zorder=4)
            ax.fill_between(xs, low_y, high_y, color=GREEN, alpha=0.10, zorder=2)

        if "violations" in phase_set:
            # Re-draw violated points with red ring
            if len(violated_pos):
                ax.scatter(violated_pos[:, 0], violated_pos[:, 1],
                           color=ACCENT, s=130,
                           edgecolors=ORANGE, linewidths=2.5, zorder=6)
            if len(violated_neg):
                ax.scatter(violated_neg[:, 0], violated_neg[:, 1],
                           color=ACCENT2, s=130, marker="^",
                           edgecolors=ORANGE, linewidths=2.5, zorder=6)

            ax.text(4.8, 5.5,
                    "Margin\nviolations",
                    fontsize=11, color=ORANGE, fontweight="bold", ha="center",
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="#fffbea",
                              edgecolor=ORANGE, lw=1.5))

        if "c_note" in phase_set:
            # C parameter explanation box
            ax.add_patch(FancyBboxPatch(
                (0.05, 0.05), 3.4, 1.6,
                boxstyle="round,pad=0.2",
                facecolor="#f8f9fa", edgecolor=ORANGE, lw=1.5,
                transform=ax.transData))
            ax.text(1.75, 1.45, "C  =  penalty per violation",
                    fontsize=12, color=ORANGE, fontweight="bold",
                    ha="center", transform=ax.transData)
            ax.text(1.75, 0.98, "Large C → hard margin (few violations OK)",
                    fontsize=10, color=ACCENT2, ha="center", transform=ax.transData)
            ax.text(1.75, 0.52, "Small C → soft margin (more violations OK)",
                    fontsize=10, color=GREEN, ha="center", transform=ax.transData)

        frames.append(fig_to_pil(fig))
        durations.append(900)

    save_gif(frames, durations, "svm_slide08_soft_margin.gif")


# =====================================================================
# SLIDE 9 — GIF: The kernel trick — handling non-linear data
# =====================================================================
def make_slide9():
    """Animate: concentric-ring data that is not linearly separable,
    then show it becomes linearly separable in a higher dimension."""

    inner, outer = _non_linear()

    panel_info = [
        (9.3, "The Kernel Trick",      17, ACCENT,  "bold"),
        (8.2, "Some data can't be",    13, TEXT,    "normal"),
        (7.5, "separated by any",      13, TEXT,    "normal"),
        (6.8, "straight line.",        13, TEXT,    "normal"),
        (5.6, "Kernels map data to",   13, TEXT,    "normal"),
        (4.9, "a higher dimension",    13, TEXT,    "normal"),
        (4.2, "where it IS separable.",13, TEXT,    "normal"),
        (3.0, "Common kernels:",       13, TEXT,    "normal"),
        (2.4, "• Polynomial",          12, ACCENT,  "normal"),
        (1.9, "• RBF (radial basis)",  12, ACCENT,  "normal"),
        (1.4, "• Sigmoid",             12, ACCENT,  "normal"),
        (0.5, "No change to data —",   11, GREEN,   "normal"),
    ]

    phases = [
        ("2d_raw",),
        ("2d_raw", "no_line"),
        ("2d_raw", "no_line", "lift_label"),
        ("3d",),
        ("3d", "plane"),
        ("3d", "plane", "boundary_label"),
    ]

    frames, durations = [], []

    # ── Phases 1–3: 2-D plot showing non-separability ─────────────────
    for phase_set in phases[:3]:
        fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

        fig.text(0.5, 0.95,
                 "The Kernel Trick: Seeing in Higher Dimensions",
                 fontsize=30, fontweight="bold", color=TEXT, ha="center")
        fig.text(0.5, 0.895,
                 "When data forms circles or curves, no straight line works — "
                 "so the kernel transforms the space until one does.",
                 fontsize=15, color=SUB, ha="center")

        draw_left_panel(fig, panel_info)

        ax = fig.add_axes([0.35, 0.14, 0.58, 0.72])
        ax.set_aspect("equal")
        ax.set_xlim(-3.0, 3.0)
        ax.set_ylim(-3.0, 3.0)
        ax.set_facecolor(BG)
        ax.set_title("Original 2-D Space", fontsize=14, color=SUB, pad=6)
        ax.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)
        for spine in ax.spines.values():
            spine.set_color("#cccccc")

        if "2d_raw" in phase_set:
            ax.scatter(inner[:, 0], inner[:, 1],
                       color=ACCENT,  s=30, alpha=0.8, zorder=4,
                       label="Inner class")
            ax.scatter(outer[:, 0], outer[:, 1],
                       color=ACCENT2, s=30, marker="^", alpha=0.8, zorder=4,
                       label="Outer class")
            ax.legend(fontsize=11, loc="upper right")

        if "no_line" in phase_set:
            # A few attempted straight lines that fail
            xs = np.linspace(-3, 3, 100)
            for slope, intercept, alpha in [(0.5, 0.0, 0.3), (-0.5, 0.0, 0.3),
                                             (0.0, 0.5, 0.3)]:
                ax.plot(xs, slope * xs + intercept,
                        color=ACCENT2, lw=1.5, linestyle="--", alpha=alpha)
            ax.text(0.0, -2.5, "No line separates the rings!",
                    fontsize=13, color=ACCENT2, fontweight="bold",
                    ha="center",
                    bbox=dict(boxstyle="round,pad=0.4", facecolor="#fdecea",
                              edgecolor=ACCENT2, lw=1.5))

        if "lift_label" in phase_set:
            ax.text(0.0, 2.6,
                    "Kernel: add a new feature  r = x² + y²",
                    fontsize=13, color=PURPLE, fontweight="bold",
                    ha="center",
                    bbox=dict(boxstyle="round,pad=0.4", facecolor="#f5eef8",
                              edgecolor=PURPLE, lw=1.5))

        frames.append(fig_to_pil(fig))
        durations.append(900)

    # ── Phases 4–6: 3-D scatter showing separability ──────────────────
    for phase_set in phases[3:]:
        fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

        fig.text(0.5, 0.95,
                 "The Kernel Trick: Seeing in Higher Dimensions",
                 fontsize=30, fontweight="bold", color=TEXT, ha="center")
        fig.text(0.5, 0.895,
                 "Adding a new feature r = x² + y² lifts the data — "
                 "now the two classes sit at different heights and a flat plane separates them.",
                 fontsize=15, color=SUB, ha="center")

        draw_left_panel(fig, panel_info)

        ax3d = fig.add_axes([0.34, 0.10, 0.62, 0.76],
                            projection="3d")
        ax3d.set_facecolor(BG)
        ax3d.tick_params(labelsize=9, colors=SUB)
        ax3d.set_xlabel(r"$x$",  fontsize=12, color=SUB, labelpad=4)
        ax3d.set_ylabel(r"$y$",  fontsize=12, color=SUB, labelpad=4)
        ax3d.set_zlabel(r"$r = x^2 + y^2$", fontsize=11, color=PURPLE, labelpad=6)
        ax3d.set_title("After Kernel Mapping: 3-D View",
                       fontsize=13, color=SUB, pad=8)
        ax3d.view_init(elev=25, azim=-60)

        if "3d" in phase_set:
            r_inner = inner[:, 0] ** 2 + inner[:, 1] ** 2
            r_outer = outer[:, 0] ** 2 + outer[:, 1] ** 2

            ax3d.scatter(inner[:, 0], inner[:, 1], r_inner,
                         color=ACCENT,  s=25, alpha=0.8, zorder=4)
            ax3d.scatter(outer[:, 0], outer[:, 1], r_outer,
                         color=ACCENT2, s=25, marker="^", alpha=0.8, zorder=4)

        if "plane" in phase_set:
            # Separating plane at r = threshold between inner/outer r values
            r_sep = 1.3 ** 2  # midpoint
            xp = np.linspace(-3, 3, 20)
            yp = np.linspace(-3, 3, 20)
            Xp, Yp = np.meshgrid(xp, yp)
            Zp = np.full_like(Xp, r_sep)
            ax3d.plot_surface(Xp, Yp, Zp, alpha=0.25, color=GREEN, zorder=2)

        if "boundary_label" in phase_set:
            ax3d.text2D(0.55, 0.62,
                        "Flat separating\nplane in 3-D\n= circle boundary in 2-D",
                        transform=ax3d.transAxes,
                        fontsize=11, color=GREEN, fontweight="bold",
                        bbox=dict(boxstyle="round,pad=0.4", facecolor="#eafaf1",
                                  edgecolor=GREEN, lw=1.5))

        frames.append(fig_to_pil(fig))
        durations.append(900)

    save_gif(frames, durations, "svm_slide09_kernel_trick.gif")


# =====================================================================
# MAIN
# =====================================================================
if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    print("Generating SVM explainer slides...")

    print("\nSlide 1 — Title")
    make_slide1()

    print("\nSlide 2 — Perceptron recap")
    make_slide2()

    print("\nSlide 3 — The margin")
    make_slide3()

    print("\nSlide 4 — Support vectors")
    make_slide4()

    print("\nSlide 5 — Maximising the margin")
    make_slide5()

    print("\nSlide 6 — Hyperplane math")
    make_slide6()

    print("\nSlide 7 — Margin width formula")
    make_slide7()

    print("\nSlide 8 — Soft margin")
    make_slide8()

    print("\nSlide 9 — Kernel trick")
    make_slide9()

    print("\nDone. All files saved to demo_photos/")
