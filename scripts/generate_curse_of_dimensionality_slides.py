"""
Generate slides explaining the Curse of Dimensionality for non-experts.

Placed after the k-NN slides — students already know "find the nearest
neighbors." These slides show why that breaks in high dimensions.

Intuition chain:
  1. PNG  — What is a "dimension"? Each feature you measure adds one.
  2. GIF  — Same 20 points in 1D, 2D, 3D — watch them spread apart.
  3. GIF  — The distance problem: nearest vs farthest neighbor converge.
  4. GIF  — What this means for k-NN: the "neighborhood" has to grow huge.
  5. PNG  — Summary: why it matters and what to do about it.
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.lines import Line2D
from mpl_toolkits.mplot3d import Axes3D
from PIL import Image

# ── Paths ────────────────────────────────────────────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(SCRIPT_DIR, "demo_photos")
os.makedirs(OUT_DIR, exist_ok=True)

# ── Style ────────────────────────────────────────────────────────────
BG = "white"
TEXT = "#222222"
SUB = "#555555"
ACCENT = "#3498db"
ACCENT2 = "#e74c3c"
GREEN = "#27ae60"
ORANGE = "#f39c12"
PURPLE = "#9b59b6"
PANEL_BG = "#F8F9FA"
GRID_COLOR = "#CCCCCC"
FIG_SIZE = (16, 9)
DPI = 150

# ── Helpers ──────────────────────────────────────────────────────────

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
    durations[-1] = 60_000
    out = os.path.join(OUT_DIR, name)
    frames[0].save(out, save_all=True, append_images=frames[1:],
                   duration=durations, loop=1, optimize=True)
    print(f"  Saved: {out}")


def draw_info_panel(fig, lines, x0=0.02, y0=0.04, w=0.30, h=0.78):
    ax = fig.add_axes([x0, y0, w, h])
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    bg = FancyBboxPatch((0.1, 0.1), 9.8, 9.8,
                        boxstyle="round,pad=0.4",
                        facecolor=PANEL_BG, edgecolor=ACCENT, lw=2)
    ax.add_patch(bg)
    for yp, txt, fs, col, fw in lines:
        ax.text(5, yp, txt, fontsize=fs, color=col, ha="center",
                fontweight=fw, wrap=True)
    return ax


# ── Shared random data ──────────────────────────────────────────────
np.random.seed(42)
N_PTS = 20
# Points in [0, 1]^D for various D
PTS_HIGH = np.random.rand(N_PTS, 100)  # up to 100 dimensions


# =====================================================================
# SLIDE 1 — PNG: What is a "dimension"?
# =====================================================================
def make_slide1():
    fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

    fig.text(0.5, 0.95, "What Is a \"Dimension\"?",
             fontsize=30, fontweight="bold", color=TEXT, ha="center")
    fig.text(0.5, 0.895,
             "Each feature you measure about a data point adds one dimension",
             fontsize=16, color=SUB, ha="center", style="italic")

    info = [
        (9.3, "Dimensions =", 17, ACCENT, "bold"),
        (8.5, "Features", 17, ACCENT, "bold"),
        (7.3, "1 feature (e.g. height)", 13, TEXT, "normal"),
        (6.6, "\u2192 1D: a line", 13, PURPLE, "bold"),
        (5.4, "2 features (height,", 13, TEXT, "normal"),
        (4.7, "weight) \u2192 2D: a plane", 13, PURPLE, "bold"),
        (3.5, "3 features (height,", 13, TEXT, "normal"),
        (2.8, "weight, age)", 13, TEXT, "normal"),
        (2.1, "\u2192 3D: a cube", 13, PURPLE, "bold"),
        (0.9, "An image with 1000", 12, ACCENT2, "bold"),
        (0.2, "pixels = 1000 dimensions!", 12, ACCENT2, "bold"),
    ]
    draw_info_panel(fig, info)

    np.random.seed(42)

    # 1D: points on a line
    ax1 = fig.add_axes([0.36, 0.66, 0.56, 0.14])
    ax1.set_xlim(-0.05, 1.05)
    ax1.set_ylim(-0.5, 0.5)
    ax1.set_yticks([])
    ax1.set_title("1 dimension: points on a line", fontsize=14,
                   fontweight="bold", color=ACCENT, pad=6)
    ax1.axhline(0, color=GRID_COLOR, lw=1)
    pts_1d = np.random.rand(N_PTS)
    ax1.scatter(pts_1d, np.zeros(N_PTS), c=ACCENT, s=80, zorder=5,
                edgecolors="white", linewidths=0.5)
    ax1.set_xlabel("Feature 1 (e.g. height)", fontsize=11, color=SUB)

    # 2D: points on a plane
    ax2 = fig.add_axes([0.36, 0.33, 0.26, 0.26])
    ax2.set_xlim(-0.05, 1.05)
    ax2.set_ylim(-0.05, 1.05)
    ax2.set_aspect("equal")
    ax2.set_title("2 dimensions", fontsize=14,
                   fontweight="bold", color=ACCENT, pad=6)
    ax2.grid(True, color=GRID_COLOR, ls="--", lw=0.5, alpha=0.5)
    pts_2d = np.random.rand(N_PTS, 2)
    ax2.scatter(pts_2d[:, 0], pts_2d[:, 1], c=ACCENT, s=80, zorder=5,
                edgecolors="white", linewidths=0.5)
    ax2.set_xlabel("Feature 1", fontsize=10, color=SUB)
    ax2.set_ylabel("Feature 2", fontsize=10, color=SUB)

    # 3D: points in a cube
    ax3 = fig.add_axes([0.67, 0.24, 0.30, 0.36], projection="3d")
    ax3.set_xlim(0, 1)
    ax3.set_ylim(0, 1)
    ax3.set_zlim(0, 1)
    ax3.set_title("3 dimensions", fontsize=14,
                   fontweight="bold", color=ACCENT, pad=6)
    pts_3d = np.random.rand(N_PTS, 3)
    ax3.scatter(pts_3d[:, 0], pts_3d[:, 1], pts_3d[:, 2],
                c=ACCENT, s=60, edgecolors="white", linewidths=0.5)
    ax3.set_xlabel("F1", fontsize=9, color=SUB)
    ax3.set_ylabel("F2", fontsize=9, color=SUB)
    ax3.set_zlabel("F3", fontsize=9, color=SUB)
    ax3.view_init(elev=25, azim=45)

    # Bottom text
    fig.text(0.36, 0.10,
             "More features = more dimensions = the space gets",
             fontsize=14, color=TEXT, ha="left")
    fig.text(0.36, 0.05,
             "exponentially bigger.  With 20 points, watch how they spread out...",
             fontsize=14, color=ORANGE, ha="left", fontweight="bold")

    save_png(fig, "cod_slide01_what_is_dimension.png")


# =====================================================================
# SLIDE 2 — GIF: Same 20 points, 1D → 2D → 3D — watch them spread
# =====================================================================
def make_slide2():
    """Side-by-side: 1D (crowded), 2D (spread), 3D (very spread).
    Animate the transition from one to the next, highlighting how
    nearest-neighbor distance grows."""
    np.random.seed(42)
    pts = np.random.rand(N_PTS, 3)

    # Precompute nearest-neighbor distances
    from scipy.spatial.distance import pdist, squareform

    def avg_nn_dist(data):
        D = squareform(pdist(data))
        np.fill_diagonal(D, np.inf)
        return np.mean(np.min(D, axis=1))

    nn1 = avg_nn_dist(pts[:, :1])
    nn2 = avg_nn_dist(pts[:, :2])
    nn3 = avg_nn_dist(pts[:, :3])

    phases = [
        ("dim1", 8),
        ("dim2", 8),
        ("dim3", 8),
        ("compare", 10),
    ]

    frames = []
    durations = []
    phases_done = set()

    for phase_name, n_frames in phases:
        for fi in range(n_frames):
            t = fi / max(n_frames - 1, 1)
            fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

            fig.text(0.5, 0.95,
                     "More Dimensions = Points Spread Apart",
                     fontsize=30, fontweight="bold", color=TEXT, ha="center")
            fig.text(0.5, 0.895,
                     "Same 20 points, but the space they live in keeps getting bigger",
                     fontsize=16, color=SUB, ha="center", style="italic")

            info = [
                (9.3, "The Core Problem", 16, ACCENT2, "bold"),
                (8.2, "20 points in a line:", 13, TEXT, "normal"),
                (7.5, "packed close together.", 13, TEXT, "normal"),
                (6.3, "20 points in a square:", 13, TEXT, "normal"),
                (5.6, "more room to spread.", 13, TEXT, "normal"),
                (4.4, "20 points in a cube:", 13, TEXT, "normal"),
                (3.7, "very spread out!", 13, TEXT, "normal"),
                (2.5, "Your nearest neighbor", 13, ACCENT2, "bold"),
                (1.8, "keeps getting farther", 13, ACCENT2, "normal"),
                (1.1, "away as dimensions", 13, ACCENT2, "normal"),
                (0.4, "increase.", 13, ACCENT2, "normal"),
            ]
            draw_info_panel(fig, info)

            # --- 1D panel ---
            show_1d = True
            alpha_1d = 1.0
            if phase_name == "dim1" and "dim1" not in phases_done:
                alpha_1d = min(1.0, t * 2)

            if show_1d:
                ax1 = fig.add_axes([0.36, 0.68, 0.58, 0.12])
                ax1.set_xlim(-0.05, 1.05)
                ax1.set_ylim(-0.4, 0.4)
                ax1.set_yticks([])
                ax1.axhline(0, color=GRID_COLOR, lw=1)
                ax1.scatter(pts[:, 0], np.zeros(N_PTS), c=ACCENT, s=80,
                            zorder=5, edgecolors="white", linewidths=0.5,
                            alpha=alpha_1d)
                ax1.set_title(f"1D — Avg nearest-neighbor distance: {nn1:.3f}",
                              fontsize=13, fontweight="bold", color=ACCENT, pad=4)

                # Show nearest pair
                D1 = squareform(pdist(pts[:, :1]))
                np.fill_diagonal(D1, np.inf)
                i1, j1 = np.unravel_index(np.argmin(D1), D1.shape)
                ax1.plot([pts[i1, 0], pts[j1, 0]], [0.15, 0.15],
                         color=GREEN, lw=2.5, alpha=alpha_1d)
                ax1.text((pts[i1, 0] + pts[j1, 0]) / 2, 0.28,
                         f"{D1[i1, j1]:.3f}", fontsize=10, color=GREEN,
                         ha="center", fontweight="bold", alpha=alpha_1d)

            # --- 2D panel ---
            if "dim1" in phases_done:
                alpha_2d = 1.0
                if phase_name == "dim2" and "dim2" not in phases_done:
                    alpha_2d = min(1.0, t * 2)
                ax2 = fig.add_axes([0.36, 0.30, 0.26, 0.32])
                ax2.set_xlim(-0.05, 1.05)
                ax2.set_ylim(-0.05, 1.05)
                ax2.set_aspect("equal")
                ax2.grid(True, color=GRID_COLOR, ls="--", lw=0.5, alpha=0.3)
                ax2.scatter(pts[:, 0], pts[:, 1], c=ACCENT, s=80, zorder=5,
                            edgecolors="white", linewidths=0.5, alpha=alpha_2d)
                ax2.set_title(f"2D — Avg NN dist: {nn2:.3f}",
                              fontsize=12, fontweight="bold", color=ACCENT, pad=4)

                D2 = squareform(pdist(pts[:, :2]))
                np.fill_diagonal(D2, np.inf)
                i2, j2 = np.unravel_index(np.argmin(D2), D2.shape)
                ax2.plot([pts[i2, 0], pts[j2, 0]],
                         [pts[i2, 1], pts[j2, 1]],
                         color=GREEN, lw=2.5, alpha=alpha_2d, zorder=4)

            # --- 3D panel ---
            if "dim2" in phases_done:
                alpha_3d = 1.0
                if phase_name == "dim3" and "dim3" not in phases_done:
                    alpha_3d = min(1.0, t * 2)
                ax3 = fig.add_axes([0.66, 0.27, 0.30, 0.37], projection="3d")
                ax3.set_xlim(0, 1)
                ax3.set_ylim(0, 1)
                ax3.set_zlim(0, 1)
                ax3.scatter(pts[:, 0], pts[:, 1], pts[:, 2],
                            c=ACCENT, s=60, edgecolors="white",
                            linewidths=0.5, alpha=alpha_3d)
                ax3.set_title(f"3D — Avg NN dist: {nn3:.3f}",
                              fontsize=12, fontweight="bold", color=ACCENT, pad=4)
                ax3.view_init(elev=25, azim=45)

            # --- Compare bar ---
            if "dim3" in phases_done:
                alpha_c = 1.0
                if phase_name == "compare" and "compare" not in phases_done:
                    alpha_c = min(1.0, t * 2)

                # Bar chart of NN distances
                ax_bar = fig.add_axes([0.40, 0.04, 0.52, 0.18])
                dims = ["1D", "2D", "3D", "10D", "50D", "100D"]
                nn_dists = []
                for d in [1, 2, 3, 10, 50, 100]:
                    data = PTS_HIGH[:, :d]
                    Dd = squareform(pdist(data))
                    np.fill_diagonal(Dd, np.inf)
                    nn_dists.append(np.mean(np.min(Dd, axis=1)))

                colors = [GREEN, GREEN, ORANGE, ORANGE, ACCENT2, ACCENT2]
                bars = ax_bar.bar(dims, nn_dists, color=colors, alpha=alpha_c,
                                  edgecolor="white", linewidth=1.5)
                ax_bar.set_ylabel("Avg NN dist", fontsize=11, color=SUB)
                ax_bar.set_title(
                    "Nearest neighbor gets farther away as dimensions increase!",
                    fontsize=13, fontweight="bold", color=ACCENT2, pad=4)
                for bar, val in zip(bars, nn_dists):
                    ax_bar.text(bar.get_x() + bar.get_width() / 2,
                                bar.get_height() + 0.05,
                                f"{val:.2f}", ha="center", fontsize=10,
                                color=TEXT, fontweight="bold", alpha=alpha_c)
                ax_bar.spines["top"].set_visible(False)
                ax_bar.spines["right"].set_visible(False)

            frames.append(fig_to_pil(fig))
            durations.append(500)

        phases_done.add(phase_name)

    save_gif(frames, durations, "cod_slide02_points_spread.gif")


# =====================================================================
# SLIDE 3 — GIF: Nearest vs farthest neighbor distance converge
# =====================================================================
def make_slide3():
    """Plot the ratio (farthest / nearest) neighbor distance as
    dimensions grow. In low D the ratio is large (nearest is close,
    farthest is far). In high D, the ratio → 1 (everything is ~same
    distance). This is the mathematical heart of the curse."""
    from scipy.spatial.distance import pdist, squareform

    dims = list(range(1, 101))
    ratios = []
    nn_means = []
    fn_means = []

    for d in dims:
        data = PTS_HIGH[:, :d]
        D = squareform(pdist(data))
        np.fill_diagonal(D, np.inf)
        nn = np.min(D, axis=1)
        np.fill_diagonal(D, -np.inf)
        fn = np.max(D, axis=1)
        nn_means.append(np.mean(nn))
        fn_means.append(np.mean(fn))
        ratios.append(np.mean(fn) / np.mean(nn))

    phases = [
        ("show_axes", 5),
        ("draw_curves", 16),
        ("highlight", 10),
    ]

    frames = []
    durations = []
    phases_done = set()

    for phase_name, n_frames in phases:
        for fi in range(n_frames):
            t = fi / max(n_frames - 1, 1)
            fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

            fig.text(0.5, 0.95,
                     "The Distance Problem: Everything Looks the Same",
                     fontsize=28, fontweight="bold", color=TEXT, ha="center")
            fig.text(0.5, 0.895,
                     "In high dimensions, the nearest and farthest neighbors "
                     "are almost the same distance away",
                     fontsize=15, color=SUB, ha="center", style="italic")

            info = [
                (9.3, "Why This Breaks", 16, ACCENT2, "bold"),
                (8.5, "k-NN", 16, ACCENT2, "bold"),
                (7.3, "k-NN relies on some", 13, TEXT, "normal"),
                (6.6, "points being close and", 13, TEXT, "normal"),
                (5.9, "others being far away.", 13, TEXT, "normal"),
                (4.7, "In high dimensions,", 13, TEXT, "normal"),
                (4.0, "all points become", 13, TEXT, "normal"),
                (3.3, "roughly the same", 13, TEXT, "normal"),
                (2.6, "distance apart.", 13, TEXT, "normal"),
                (1.4, "\"Nearest\" neighbor", 13, ACCENT2, "bold"),
                (0.7, "has no real meaning", 13, ACCENT2, "bold"),
                (0.0, "anymore!", 13, ACCENT2, "bold"),
            ]
            draw_info_panel(fig, info)

            # Top plot: nearest vs farthest distance
            ax_top = fig.add_axes([0.38, 0.52, 0.56, 0.32])
            ax_top.set_xlim(0, 105)
            ax_top.grid(True, color=GRID_COLOR, ls="--", lw=0.5, alpha=0.3)
            ax_top.set_xlabel("Number of dimensions", fontsize=12, color=SUB)
            ax_top.set_ylabel("Average distance", fontsize=12, color=SUB)
            ax_top.set_title("Nearest vs farthest neighbor distance",
                             fontsize=14, fontweight="bold", color=ACCENT, pad=6)

            # Bottom plot: ratio
            ax_bot = fig.add_axes([0.38, 0.10, 0.56, 0.32])
            ax_bot.set_xlim(0, 105)
            ax_bot.grid(True, color=GRID_COLOR, ls="--", lw=0.5, alpha=0.3)
            ax_bot.set_xlabel("Number of dimensions", fontsize=12, color=SUB)
            ax_bot.set_ylabel("Farthest / Nearest\nratio", fontsize=11, color=SUB)
            ax_bot.set_title("How distinct is \"nearest\" from \"farthest\"?",
                             fontsize=14, fontweight="bold", color=ORANGE, pad=6)

            if phase_name == "draw_curves" and "draw_curves" not in phases_done:
                n_show = max(1, int(t * 100))
                ax_top.plot(dims[:n_show], nn_means[:n_show],
                            color=GREEN, lw=2.5, label="Nearest neighbor")
                ax_top.plot(dims[:n_show], fn_means[:n_show],
                            color=ACCENT2, lw=2.5, label="Farthest neighbor")
                ax_bot.plot(dims[:n_show], ratios[:n_show],
                            color=ORANGE, lw=2.5)
            elif "draw_curves" in phases_done:
                ax_top.plot(dims, nn_means, color=GREEN, lw=2.5,
                            label="Nearest neighbor")
                ax_top.plot(dims, fn_means, color=ACCENT2, lw=2.5,
                            label="Farthest neighbor")
                ax_bot.plot(dims, ratios, color=ORANGE, lw=2.5)

            ax_top.legend(loc="center right", fontsize=11, framealpha=0.9)

            # Set consistent y limits after data is known
            ax_top.set_ylim(0, max(fn_means) * 1.1)
            ax_bot.set_ylim(0, max(ratios) * 1.1)

            # Highlight annotations
            if "draw_curves" in phases_done:
                alpha_h = 1.0
                if phase_name == "highlight" and "highlight" not in phases_done:
                    alpha_h = min(1.0, t * 2)

                # Arrow showing convergence on top plot
                ax_top.annotate("Gap shrinks!",
                                xy=(80, (nn_means[79] + fn_means[79]) / 2),
                                xytext=(60, fn_means[79] + 0.3),
                                fontsize=12, color=PURPLE, fontweight="bold",
                                alpha=alpha_h,
                                arrowprops=dict(arrowstyle="->", color=PURPLE,
                                                lw=2, alpha=alpha_h))

                # Arrow showing ratio → 1 on bottom plot
                ax_bot.axhline(1.0, color=ACCENT2, ls="--", lw=1.5,
                               alpha=0.5 * alpha_h)
                ax_bot.text(85, 1.15, "ratio \u2192 1",
                            fontsize=13, color=ACCENT2, fontweight="bold",
                            ha="center", alpha=alpha_h)
                ax_bot.text(85, ratios[0] * 0.85,
                            f"1D: ratio = {ratios[0]:.1f}",
                            fontsize=11, color=GREEN, fontweight="bold",
                            ha="center", alpha=alpha_h)

            frames.append(fig_to_pil(fig))
            durations.append(500)

        phases_done.add(phase_name)

    save_gif(frames, durations, "cod_slide03_distance_problem.gif")


# =====================================================================
# SLIDE 4 — GIF: What this means for k-NN
# =====================================================================
def make_slide4():
    """Show a query point with its k-NN neighborhood circle.
    In 2D the circle is small and captures local structure.
    In high-D (simulated by spreading points) the circle has to grow
    so large it covers nearly the entire dataset."""
    from scipy.spatial.distance import pdist, squareform

    K = 5

    # 2D data — nicely clustered
    np.random.seed(42)
    class_a_2d = np.random.randn(15, 2) * 0.5 + [2, 2]
    class_b_2d = np.random.randn(15, 2) * 0.5 + [4, 4]
    all_2d = np.vstack([class_a_2d, class_b_2d])
    labels_2d = np.array([0] * 15 + [1] * 15)
    query_2d = np.array([3.0, 3.0])

    d_2d = np.sqrt(np.sum((all_2d - query_2d) ** 2, axis=1))
    k_idx_2d = np.argsort(d_2d)[:K]
    k_dist_2d = d_2d[k_idx_2d[-1]]
    max_dist_2d = np.max(d_2d)

    # "High-D effect" — same labels but points are spread far apart
    # (simulating what happens when you add many noisy dimensions)
    np.random.seed(42)
    class_a_hd = np.random.randn(15, 2) * 2.0 + [3, 3]
    class_b_hd = np.random.randn(15, 2) * 2.0 + [3, 3]
    all_hd = np.vstack([class_a_hd, class_b_hd])
    labels_hd = labels_2d.copy()
    query_hd = np.array([3.0, 3.0])

    d_hd = np.sqrt(np.sum((all_hd - query_hd) ** 2, axis=1))
    k_idx_hd = np.argsort(d_hd)[:K]
    k_dist_hd = d_hd[k_idx_hd[-1]]
    max_dist_hd = np.max(d_hd)

    phases = [
        ("low_d", 10),
        ("high_d", 10),
        ("side_by_side", 10),
    ]

    frames = []
    durations = []
    phases_done = set()

    CLASS_A_COL = ACCENT
    CLASS_B_COL = ACCENT2

    for phase_name, n_frames in phases:
        for fi in range(n_frames):
            t = fi / max(n_frames - 1, 1)
            fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

            fig.text(0.5, 0.95,
                     "What the Curse Means for k-NN",
                     fontsize=30, fontweight="bold", color=TEXT, ha="center")
            fig.text(0.5, 0.895,
                     "In high dimensions, the neighborhood must grow so large "
                     "it loses local structure",
                     fontsize=15, color=SUB, ha="center", style="italic")

            info = [
                (9.3, "The Consequence", 16, ACCENT2, "bold"),
                (8.1, "Low dimensions:", 13, GREEN, "bold"),
                (7.3, "Neighbors are close.", 13, TEXT, "normal"),
                (6.6, "The neighborhood is", 13, TEXT, "normal"),
                (5.9, "small and local.", 13, TEXT, "normal"),
                (4.7, "High dimensions:", 13, ACCENT2, "bold"),
                (3.9, "Must search a huge", 13, TEXT, "normal"),
                (3.2, "region to find k", 13, TEXT, "normal"),
                (2.5, "neighbors. The circle", 13, TEXT, "normal"),
                (1.8, "covers almost the", 13, TEXT, "normal"),
                (1.1, "entire dataset!", 13, TEXT, "normal"),
                (0.0, "Local = meaningless.", 13, ACCENT2, "bold"),
            ]
            draw_info_panel(fig, info)

            if phase_name in ("low_d", "high_d") and phase_name not in phases_done:
                # Single large plot
                ax = fig.add_axes([0.36, 0.10, 0.58, 0.72])

                if phase_name == "low_d":
                    data, labels, query, k_idx, k_dist = (
                        all_2d, labels_2d, query_2d, k_idx_2d, k_dist_2d)
                    title = "Low dimensions: small, local neighborhood"
                    title_color = GREEN
                    lim = 6.5
                else:
                    data, labels, query, k_idx, k_dist = (
                        all_hd, labels_hd, query_hd, k_idx_hd, k_dist_hd)
                    title = "High dimensions (simulated): huge neighborhood"
                    title_color = ACCENT2
                    lim = 9

                alpha = min(1.0, t * 2)
                ax.set_xlim(-0.5, lim)
                ax.set_ylim(-0.5, lim)
                ax.set_aspect("equal")
                ax.grid(True, color=GRID_COLOR, ls="--", lw=0.5, alpha=0.3)
                ax.set_title(title, fontsize=16, fontweight="bold",
                             color=title_color, pad=8)

                # Data points
                mask_a = labels == 0
                mask_b = labels == 1
                ax.scatter(data[mask_a, 0], data[mask_a, 1], c=CLASS_A_COL,
                           s=70, zorder=5, edgecolors="white", linewidths=0.5,
                           alpha=alpha, label="Class A")
                ax.scatter(data[mask_b, 0], data[mask_b, 1], c=CLASS_B_COL,
                           s=70, zorder=5, edgecolors="white", linewidths=0.5,
                           alpha=alpha, label="Class B")

                # Query
                ax.scatter(*query, c=ORANGE, s=200, marker="*", zorder=7,
                           edgecolors="black", linewidths=1.0, alpha=alpha,
                           label="Query")

                # Neighborhood circle
                circle = plt.Circle(query, k_dist + 0.05, fill=True,
                                    facecolor=ORANGE, alpha=0.08 * alpha,
                                    edgecolor=ORANGE, lw=2, ls="--", zorder=2)
                ax.add_patch(circle)

                # Lines to k neighbors
                for idx in k_idx:
                    c = CLASS_A_COL if labels[idx] == 0 else CLASS_B_COL
                    ax.plot([query[0], data[idx, 0]],
                            [query[1], data[idx, 1]],
                            color=c, ls="--", lw=1.5, alpha=0.5 * alpha,
                            zorder=4)
                    ax.scatter(data[idx, 0], data[idx, 1], s=180,
                               facecolors="none", edgecolors=c,
                               linewidths=2.5, zorder=6, alpha=alpha)

                ax.legend(loc="upper right", fontsize=10, framealpha=0.9)

            elif "high_d" in phases_done:
                # Side by side
                alpha_ss = 1.0
                if phase_name == "side_by_side" and "side_by_side" not in phases_done:
                    alpha_ss = min(1.0, t * 2)

                configs = [
                    (all_2d, labels_2d, query_2d, k_idx_2d, k_dist_2d,
                     "Low-D: tight neighborhood", GREEN, 6.5),
                    (all_hd, labels_hd, query_hd, k_idx_hd, k_dist_hd,
                     "High-D: huge neighborhood", ACCENT2, 9),
                ]
                for pi, (data, labels, query, k_idx, k_dist,
                         title, tc, lim) in enumerate(configs):
                    x0 = 0.36 + pi * 0.31
                    ax = fig.add_axes([x0, 0.14, 0.28, 0.56])
                    ax.set_xlim(-0.5, lim)
                    ax.set_ylim(-0.5, lim)
                    ax.set_aspect("equal")
                    ax.grid(True, color=GRID_COLOR, ls="--", lw=0.5, alpha=0.3)
                    ax.set_title(title, fontsize=13, fontweight="bold",
                                 color=tc, pad=6)

                    mask_a = labels == 0
                    mask_b = labels == 1
                    ax.scatter(data[mask_a, 0], data[mask_a, 1], c=CLASS_A_COL,
                               s=50, zorder=5, edgecolors="white", linewidths=0.5)
                    ax.scatter(data[mask_b, 0], data[mask_b, 1], c=CLASS_B_COL,
                               s=50, zorder=5, edgecolors="white", linewidths=0.5)
                    ax.scatter(*query, c=ORANGE, s=150, marker="*", zorder=7,
                               edgecolors="black", linewidths=1.0)

                    circle = plt.Circle(query, k_dist + 0.05, fill=True,
                                        facecolor=ORANGE, alpha=0.08,
                                        edgecolor=ORANGE, lw=2, ls="--",
                                        zorder=2)
                    ax.add_patch(circle)
                    for idx in k_idx:
                        c = CLASS_A_COL if labels[idx] == 0 else CLASS_B_COL
                        ax.scatter(data[idx, 0], data[idx, 1], s=140,
                                   facecolors="none", edgecolors=c,
                                   linewidths=2.5, zorder=6)

                # Bottom caption
                fig.text(0.52, 0.05,
                         "When the neighborhood covers everything, "
                         "k-NN is just voting by the whole dataset — "
                         "no local structure left!",
                         fontsize=14, color=ACCENT2, fontweight="bold",
                         ha="center", alpha=alpha_ss)

            frames.append(fig_to_pil(fig))
            durations.append(500)

        phases_done.add(phase_name)

    save_gif(frames, durations, "cod_slide04_knn_impact.gif")


# =====================================================================
# SLIDE 5 — PNG: Summary & what to do about it
# =====================================================================
def make_slide5():
    fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

    fig.text(0.5, 0.95, "The Curse of Dimensionality: Summary",
             fontsize=28, fontweight="bold", color=TEXT, ha="center")
    fig.text(0.5, 0.895,
             "More features isn't always better — it can make your model worse",
             fontsize=16, color=SUB, ha="center", style="italic")

    # Two panels: The Problem | The Solutions
    card_w = 0.42
    card_h = 0.68
    card_y = 0.10
    gap = 0.06
    lx = (1.0 - 2 * card_w - gap) / 2

    # Left: the problem
    card_l = FancyBboxPatch(
        (lx, card_y), card_w, card_h,
        boxstyle="round,pad=0.015", facecolor=PANEL_BG,
        edgecolor=ACCENT2, lw=2.5, transform=fig.transFigure)
    fig.patches.append(card_l)

    fig.text(lx + card_w / 2, card_y + card_h - 0.04,
             "The Problem", fontsize=20, color=ACCENT2, fontweight="bold",
             ha="center", va="top")

    problem_lines = [
        ("More dimensions =", TEXT, "normal"),
        ("exponentially more space.", TEXT, "normal"),
        ("", TEXT, "normal"),
        ("Points spread apart.", ACCENT2, "bold"),
        ("Nearest \u2248 farthest.", ACCENT2, "bold"),
        ("\"Local\" stops meaning", ACCENT2, "bold"),
        ("anything useful.", ACCENT2, "bold"),
        ("", TEXT, "normal"),
        ("Distance-based methods", TEXT, "normal"),
        ("(k-NN, clustering) suffer", TEXT, "normal"),
        ("most from this effect.", TEXT, "normal"),
        ("", TEXT, "normal"),
        ("You need exponentially", PURPLE, "bold"),
        ("more data to fill a", PURPLE, "normal"),
        ("high-dimensional space.", PURPLE, "normal"),
    ]
    for li, (line, col, fw) in enumerate(problem_lines):
        ly = card_y + card_h - 0.11 - li * 0.038
        fig.text(lx + card_w / 2, ly, line, fontsize=12, color=col,
                 ha="center", fontweight=fw)

    # Right: solutions
    rx = lx + card_w + gap
    card_r = FancyBboxPatch(
        (rx, card_y), card_w, card_h,
        boxstyle="round,pad=0.015", facecolor=PANEL_BG,
        edgecolor=GREEN, lw=2.5, transform=fig.transFigure)
    fig.patches.append(card_r)

    fig.text(rx + card_w / 2, card_y + card_h - 0.04,
             "What Can We Do?", fontsize=20, color=GREEN, fontweight="bold",
             ha="center", va="top")

    solution_lines = [
        ("1. Feature selection:", ACCENT, "bold"),
        ("   Only keep the features", TEXT, "normal"),
        ("   that actually matter.", TEXT, "normal"),
        ("", TEXT, "normal"),
        ("2. Dimensionality reduction:", ACCENT, "bold"),
        ("   PCA, autoencoders \u2014", TEXT, "normal"),
        ("   compress many features", TEXT, "normal"),
        ("   into fewer, useful ones.", TEXT, "normal"),
        ("", TEXT, "normal"),
        ("3. Get more data:", ACCENT, "bold"),
        ("   More points help fill", TEXT, "normal"),
        ("   the space (but expensive).", TEXT, "normal"),
        ("", TEXT, "normal"),
        ("4. Use models less affected:", ACCENT, "bold"),
        ("   Trees, neural networks", TEXT, "normal"),
        ("   handle high-D better.", TEXT, "normal"),
    ]
    for li, (line, col, fw) in enumerate(solution_lines):
        ly = card_y + card_h - 0.11 - li * 0.035
        fig.text(rx + 0.03, ly, line, fontsize=11, color=col,
                 fontweight=fw)

    # Bottom
    fig.text(0.5, 0.03,
             "Rule of thumb: if you have N training points, "
             "you need dimensions << N for k-NN to work well.",
             fontsize=14, color=ORANGE, fontweight="bold", ha="center")

    save_png(fig, "cod_slide05_summary.png")


# =====================================================================
# Main
# =====================================================================
if __name__ == "__main__":
    print("Generating Curse of Dimensionality slides...")
    print("\n[Slide 1] What is a dimension? (PNG)")
    make_slide1()
    print("\n[Slide 2] Points spread apart (GIF)")
    make_slide2()
    print("\n[Slide 3] Distance problem (GIF)")
    make_slide3()
    print("\n[Slide 4] k-NN impact (GIF)")
    make_slide4()
    print("\n[Slide 5] Summary (PNG)")
    make_slide5()
    print("\nDone!")
