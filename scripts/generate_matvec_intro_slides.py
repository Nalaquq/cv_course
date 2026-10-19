"""
Generate minimal slides introducing matrix-vector multiplication
as a prerequisite for eigenvectors and eigenvalues.

Clean math-focused slides with minimal text:
  1. GIF — Ax = y with a 2×3 example, row-by-row dot product.
  2. GIF — Dimensionality: R³→R², R³→R⁴, square matrix R³→R³ → eigen teaser.
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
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
FIG_SIZE = (16, 9)
DPI = 150

# ── Helpers ──────────────────────────────────────────────────────────

def fig_to_pil(fig):
    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    frame = Image.frombytes("RGB", (w, h), fig.canvas.tostring_rgb())
    plt.close(fig)
    return frame


def save_gif(frames, durations, name):
    target = frames[0].size
    frames = [f.resize(target, Image.LANCZOS) if f.size != target else f
              for f in frames]
    durations[-1] = 60_000
    out = os.path.join(OUT_DIR, name)
    frames[0].save(out, save_all=True, append_images=frames[1:],
                   duration=durations, loop=1, optimize=True)
    print(f"  Saved: {out}")


def _draw_bracket(ax, x, y_top, y_bot, direction, color, lw=2.5, alpha=1.0):
    """Draw a single square bracket (left or right)."""
    bw = 0.2
    sd = 1 if direction == "left" else -1
    ax.plot([x + sd * bw, x, x, x + sd * bw],
            [y_top, y_top, y_bot, y_bot],
            color=color, lw=lw, alpha=alpha, clip_on=False)


def _draw_col_vector(ax, cx, top_y, values, color, alpha=1.0,
                     fontsize=26, row_gap=1.1):
    """Draw a column vector with brackets."""
    n = len(values)
    bot_y = top_y - (n - 1) * row_gap
    _draw_bracket(ax, cx - 0.55, top_y + 0.35, bot_y - 0.35,
                  "left", color, alpha=alpha)
    _draw_bracket(ax, cx + 0.55, top_y + 0.35, bot_y - 0.35,
                  "right", color, alpha=alpha)
    for i, v in enumerate(values):
        ax.text(cx, top_y - i * row_gap, str(int(v)),
                fontsize=fontsize, fontfamily="monospace", color=color,
                fontweight="bold", ha="center", va="center", alpha=alpha)


def _draw_matrix(ax, cx, top_y, data, color, alpha=1.0,
                 fontsize=26, row_gap=1.1, col_gap=1.2,
                 highlight_row=None, hl_color="#FFEAA7"):
    """Draw a matrix with brackets. Optional row highlight."""
    rows, cols = data.shape
    bot_y = top_y - (rows - 1) * row_gap
    half_w = (cols - 1) * col_gap / 2
    _draw_bracket(ax, cx - half_w - 0.65, top_y + 0.35, bot_y - 0.35,
                  "left", color, alpha=alpha)
    _draw_bracket(ax, cx + half_w + 0.65, top_y + 0.35, bot_y - 0.35,
                  "right", color, alpha=alpha)

    if highlight_row is not None:
        hy = top_y - highlight_row * row_gap
        hbox = FancyBboxPatch(
            (cx - half_w - 0.5, hy - 0.4),
            2 * half_w + 1.0, 0.8,
            boxstyle="round,pad=0.05",
            facecolor=hl_color, edgecolor="none",
            alpha=0.45 * alpha, zorder=0)
        ax.add_patch(hbox)

    for r in range(rows):
        for c in range(cols):
            x = cx + (c - (cols - 1) / 2) * col_gap
            y = top_y - r * row_gap
            ax.text(x, y, str(int(data[r, c])),
                    fontsize=fontsize, fontfamily="monospace", color=color,
                    fontweight="bold", ha="center", va="center", alpha=alpha)


# ── Data ─────────────────────────────────────────────────────────────
A_23 = np.array([[1, 2, 3],
                 [4, 5, 6]])
x_3 = np.array([2, 1, 3])
y_2 = A_23 @ x_3  # [13, 31]


# =====================================================================
# SLIDE 1 — GIF: Ax = y, row-by-row dot product
# =====================================================================
def make_slide1():
    phases = [
        ("show", 6),
        ("row0", 10),
        ("row1", 10),
        ("done", 6),
    ]

    frames, durations, phases_done = [], [], set()

    for phase_name, n_frames in phases:
        for fi in range(n_frames):
            t = fi / max(n_frames - 1, 1)
            fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

            fig.text(0.5, 0.93,
                     r"$A\vec{x} = \vec{y}$",
                     fontsize=36, fontweight="bold", color=TEXT, ha="center")

            ax = fig.add_axes([0.05, 0.05, 0.90, 0.82])
            ax.set_xlim(0, 16)
            ax.set_ylim(0, 10)
            ax.axis("off")

            alpha = 1.0
            if phase_name == "show" and "show" not in phases_done:
                alpha = min(1.0, t * 2.5)

            # Determine highlight
            hl_row = None
            if phase_name == "row0" and "row0" not in phases_done:
                hl_row = 0
            elif phase_name == "row1" and "row1" not in phases_done:
                hl_row = 1

            # Matrix A
            _draw_matrix(ax, cx=3.5, top_y=7.5, data=A_23, color=ACCENT,
                         alpha=alpha, fontsize=28, row_gap=1.3, col_gap=1.3,
                         highlight_row=hl_row)
            ax.text(3.5, 8.8, r"$A$", fontsize=24, color=ACCENT,
                    ha="center", fontweight="bold", alpha=alpha)

            # ×
            ax.text(6.2, 7.0, r"$\times$", fontsize=30, color=TEXT,
                    ha="center", va="center", alpha=alpha)

            # Vector x
            _draw_col_vector(ax, cx=7.5, top_y=7.8, values=x_3,
                             color=PURPLE, alpha=alpha, fontsize=28,
                             row_gap=1.1)
            ax.text(7.5, 9.2, r"$\vec{x}$", fontsize=24, color=PURPLE,
                    ha="center", fontweight="bold", alpha=alpha)

            # =
            ax.text(9.2, 7.0, r"$=$", fontsize=30, color=TEXT,
                    ha="center", va="center", alpha=alpha)

            # Vector y (reveal progressively)
            show0 = "row0" in phases_done or (phase_name == "row0" and t > 0.85)
            show1 = "row1" in phases_done or (phase_name == "row1" and t > 0.85)

            ry_top = 7.5
            ry_gap = 1.3
            _draw_bracket(ax, 10.2, ry_top + 0.35, ry_top - ry_gap - 0.35,
                          "left", GREEN, alpha=alpha)
            _draw_bracket(ax, 11.3, ry_top + 0.35, ry_top - ry_gap - 0.35,
                          "right", GREEN, alpha=alpha)
            ax.text(10.75, 9.2, r"$\vec{y}$", fontsize=24, color=GREEN,
                    ha="center", fontweight="bold", alpha=alpha)

            if show0:
                ax.text(10.75, ry_top, "13", fontsize=28,
                        fontfamily="monospace", color=GREEN,
                        fontweight="bold", ha="center", va="center")
            else:
                ax.text(10.75, ry_top, "?", fontsize=28,
                        fontfamily="monospace", color="#CCCCCC",
                        ha="center", va="center", alpha=alpha)
            if show1:
                ax.text(10.75, ry_top - ry_gap, "31", fontsize=28,
                        fontfamily="monospace", color=GREEN,
                        fontweight="bold", ha="center", va="center")
            else:
                ax.text(10.75, ry_top - ry_gap, "?", fontsize=28,
                        fontfamily="monospace", color="#CCCCCC",
                        ha="center", va="center", alpha=alpha)

            # Dimension labels (below the tallest element — vec x ends at y≈5.25)
            if "show" in phases_done:
                ax.text(3.5, 4.5, r"$2 \times 3$", fontsize=16,
                        color=ACCENT, ha="center")
                ax.text(7.5, 4.5, r"$3 \times 1$", fontsize=16,
                        color=PURPLE, ha="center")
                ax.text(10.75, 4.5, r"$2 \times 1$", fontsize=16,
                        color=GREEN, ha="center")

            # --- Dot product computation ---
            if phase_name == "row0" and "row0" not in phases_done:
                wa = min(1.0, t * 2.5)
                ax.text(1.0, 3.5,
                        r"Row 1 $\cdot$ $\vec{x}$:   "
                        r"$(1)(2) + (2)(1) + (3)(3)$",
                        fontsize=20, color=TEXT, alpha=wa)
                if t > 0.4:
                    ax.text(5.3, 2.5,
                            r"$= 2 + 2 + 9 = 13$",
                            fontsize=22, color=GREEN, fontweight="bold",
                            alpha=min(1.0, (t - 0.4) * 3))

            elif phase_name == "row1" and "row1" not in phases_done:
                # Keep row 0 result
                ax.text(1.0, 3.5,
                        r"Row 1 $\cdot$ $\vec{x}$ $= 13$  $\checkmark$",
                        fontsize=18, color=GREEN, fontweight="bold")
                wa = min(1.0, t * 2.5)
                ax.text(1.0, 2.3,
                        r"Row 2 $\cdot$ $\vec{x}$:   "
                        r"$(4)(2) + (5)(1) + (6)(3)$",
                        fontsize=20, color=TEXT, alpha=wa)
                if t > 0.4:
                    ax.text(5.3, 1.3,
                            r"$= 8 + 5 + 18 = 31$",
                            fontsize=22, color=GREEN, fontweight="bold",
                            alpha=min(1.0, (t - 0.4) * 3))

            elif "row1" in phases_done:
                ax.text(1.0, 3.5,
                        r"Row 1 $\cdot$ $\vec{x}$ $= 13$  $\checkmark$",
                        fontsize=18, color=GREEN, fontweight="bold")
                ax.text(1.0, 2.3,
                        r"Row 2 $\cdot$ $\vec{x}$ $= 31$  $\checkmark$",
                        fontsize=18, color=GREEN, fontweight="bold")

            frames.append(fig_to_pil(fig))
            durations.append(500)
        phases_done.add(phase_name)

    save_gif(frames, durations, "matvec_slide01_multiplication.gif")


# =====================================================================
# SLIDE 2 — GIF: Dimensionality change + square matrix insight
# =====================================================================
def make_slide2():
    A_43 = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9], [10, 11, 12]])
    y_4 = A_43 @ x_3
    A_33 = np.array([[2, 1, 0], [0, 3, 1], [1, 0, 2]])
    x_3b = np.array([1, 2, 3])
    y_3b = A_33 @ x_3b  # [4, 9, 7]

    phases = [
        ("two_by_three", 8),
        ("four_by_three", 8),
        ("square", 8),
        ("eigen", 8),
    ]

    frames, durations, phases_done = [], [], set()

    for phase_name, n_frames in phases:
        for fi in range(n_frames):
            t = fi / max(n_frames - 1, 1)
            fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

            fig.text(0.5, 0.93,
                     "Matrices Can Change Dimensionality",
                     fontsize=30, fontweight="bold", color=TEXT, ha="center")
            fig.text(0.5, 0.885,
                     "The shape of the matrix determines the "
                     "dimensionality of the output",
                     fontsize=16, color=SUB, ha="center", style="italic")

            ax = fig.add_axes([0.05, 0.05, 0.90, 0.80])
            ax.set_xlim(0, 16)
            ax.set_ylim(0, 10)
            ax.axis("off")

            # --- Top: 2×3 case  (3D input → 2D output) ---
            alpha1 = 1.0
            if phase_name == "two_by_three" and "two_by_three" not in phases_done:
                alpha1 = min(1.0, t * 2.5)

            # Label
            ax.text(0.3, 9.2, r"$2 \times 3$ matrix:",
                    fontsize=16, color=SUB, alpha=alpha1)

            # Matrix A
            _draw_matrix(ax, cx=2.5, top_y=8.2, data=A_23, color=ACCENT,
                         alpha=alpha1, fontsize=22, row_gap=1.1, col_gap=1.0)

            # ×
            ax.text(4.6, 7.7, r"$\times$", fontsize=26, color=TEXT,
                    ha="center", va="center", alpha=alpha1)

            # Vector x
            _draw_col_vector(ax, cx=5.8, top_y=8.4, values=x_3,
                             color=PURPLE, alpha=alpha1, fontsize=22,
                             row_gap=0.9)

            # =
            ax.text(7.0, 7.7, r"$=$", fontsize=26, color=TEXT,
                    ha="center", va="center", alpha=alpha1)

            # Vector y
            _draw_col_vector(ax, cx=8.2, top_y=8.0, values=y_2,
                             color=GREEN, alpha=alpha1, fontsize=22,
                             row_gap=0.9)

            # Flow diagram
            ax.text(10.5, 8.5, r"$\mathbb{R}^3$",
                    fontsize=26, color=PURPLE, fontweight="bold",
                    ha="center", alpha=alpha1)
            ax.annotate("", xy=(13.0, 8.5), xytext=(11.5, 8.5),
                        arrowprops=dict(arrowstyle="-|>", color=ACCENT,
                                        lw=3, alpha=alpha1))
            ax.text(12.25, 8.95, r"$A_{2\times3}$", fontsize=15,
                    color=ACCENT, ha="center", alpha=alpha1)
            ax.text(14.0, 8.5, r"$\mathbb{R}^2$",
                    fontsize=26, color=GREEN, fontweight="bold",
                    ha="center", alpha=alpha1)
            ax.text(12.25, 7.7, "3 elements in, 2 out",
                    fontsize=13, color=SUB, ha="center", alpha=alpha1)

            # --- Middle: 4×3 case  (3D input → 4D output) ---
            # Only show during four_by_three phase; hide once square starts
            if "two_by_three" in phases_done and phase_name in ("four_by_three",):
                alpha2 = 1.0
                if phase_name == "four_by_three" and "four_by_three" not in phases_done:
                    alpha2 = min(1.0, t * 2.5)

                ax.text(0.3, 5.3, r"$4 \times 3$ matrix:",
                        fontsize=16, color=SUB, alpha=alpha2)

                _draw_matrix(ax, cx=2.5, top_y=4.5, data=A_43, color=ORANGE,
                             alpha=alpha2, fontsize=18, row_gap=0.85,
                             col_gap=0.9)

                ax.text(4.6, 3.5, r"$\times$", fontsize=26, color=TEXT,
                        ha="center", va="center", alpha=alpha2)

                _draw_col_vector(ax, cx=5.8, top_y=4.5, values=x_3,
                                 color=PURPLE, alpha=alpha2, fontsize=20,
                                 row_gap=0.85)

                ax.text(7.0, 3.5, r"$=$", fontsize=26, color=TEXT,
                        ha="center", va="center", alpha=alpha2)

                _draw_col_vector(ax, cx=8.2, top_y=4.7, values=y_4,
                                 color=ORANGE, alpha=alpha2, fontsize=20,
                                 row_gap=0.85)

                # Flow diagram
                ax.text(10.5, 4.5, r"$\mathbb{R}^3$",
                        fontsize=26, color=PURPLE, fontweight="bold",
                        ha="center", alpha=alpha2)
                ax.annotate("", xy=(13.0, 4.5), xytext=(11.5, 4.5),
                            arrowprops=dict(arrowstyle="-|>", color=ORANGE,
                                            lw=3, alpha=alpha2))
                ax.text(12.25, 4.95, r"$A_{4\times3}$", fontsize=15,
                        color=ORANGE, ha="center", alpha=alpha2)
                ax.text(14.0, 4.5, r"$\mathbb{R}^4$",
                        fontsize=26, color=ORANGE, fontweight="bold",
                        ha="center", alpha=alpha2)
                ax.text(12.25, 3.7, "3 elements in, 4 out",
                        fontsize=13, color=SUB, ha="center", alpha=alpha2)

                # Summary text
                if "four_by_three" in phases_done or (phase_name == "four_by_three" and t > 0.7):
                    sa = 1.0 if "four_by_three" in phases_done else min(1.0, (t - 0.7) * 4)
                    ax.text(8.0, 1.2,
                            "The number of rows in the matrix "
                            "determines the output dimensionality.",
                            fontsize=17, color=ACCENT2, fontweight="bold",
                            ha="center", alpha=sa)

            # --- Square matrix: preserves dimensionality ---
            if "four_by_three" in phases_done:
                alpha3 = 1.0
                if phase_name == "square" and "square" not in phases_done:
                    alpha3 = min(1.0, t * 2.5)

                ax.text(0.3, 5.3, r"$3 \times 3$ square matrix:",
                        fontsize=16, color=SUB, alpha=alpha3)

                _draw_matrix(ax, cx=2.5, top_y=4.3, data=A_33, color=GREEN,
                             alpha=alpha3, fontsize=20, row_gap=0.9,
                             col_gap=0.9)

                ax.text(4.6, 3.5, r"$\times$", fontsize=26, color=TEXT,
                        ha="center", va="center", alpha=alpha3)

                _draw_col_vector(ax, cx=5.8, top_y=4.3, values=x_3b,
                                 color=PURPLE, alpha=alpha3, fontsize=20,
                                 row_gap=0.9)

                ax.text(7.0, 3.5, r"$=$", fontsize=26, color=TEXT,
                        ha="center", va="center", alpha=alpha3)

                _draw_col_vector(ax, cx=8.2, top_y=4.3, values=y_3b,
                                 color=GREEN, alpha=alpha3, fontsize=20,
                                 row_gap=0.9)

                # Flow diagram
                ax.text(10.5, 4.5, r"$\mathbb{R}^3$",
                        fontsize=26, color=PURPLE, fontweight="bold",
                        ha="center", alpha=alpha3)
                ax.annotate("", xy=(13.0, 4.5), xytext=(11.5, 4.5),
                            arrowprops=dict(arrowstyle="-|>", color=GREEN,
                                            lw=3, alpha=alpha3))
                ax.text(12.25, 4.95, r"$A_{3\times3}$", fontsize=15,
                        color=GREEN, ha="center", alpha=alpha3)
                ax.text(14.0, 4.5, r"$\mathbb{R}^3$",
                        fontsize=26, color=GREEN, fontweight="bold",
                        ha="center", alpha=alpha3)
                ax.text(12.25, 3.7,
                        "Same dimensionality!",
                        fontsize=14, color=GREEN, fontweight="bold",
                        ha="center", alpha=alpha3)

                # Updated summary
                ax.text(8.0, 1.2,
                        r"A square matrix ($n \times n$) preserves "
                        r"dimensionality:  $\mathbb{R}^n \rightarrow "
                        r"\mathbb{R}^n$",
                        fontsize=17, color=GREEN, fontweight="bold",
                        ha="center", alpha=alpha3)

            # --- Eigen teaser ---
            if "square" in phases_done:
                alpha4 = 1.0
                if phase_name == "eigen" and "eigen" not in phases_done:
                    alpha4 = min(1.0, t * 2.5)

                box = FancyBboxPatch(
                    (1.5, -0.2), 13.0, 1.2,
                    boxstyle="round,pad=0.15",
                    facecolor="#FFF8E1", edgecolor=ACCENT2, lw=2.5,
                    alpha=alpha4)
                ax.add_patch(box)
                ax.text(8.0, 0.4,
                        r"$A\vec{x} = \vec{y}$, with $A$ square  "
                        r"$\longrightarrow$  eigenvectors & eigenvalues",
                        fontsize=20, color=ACCENT2, fontweight="bold",
                        ha="center", alpha=alpha4)

            frames.append(fig_to_pil(fig))
            durations.append(500)
        phases_done.add(phase_name)

    save_gif(frames, durations, "matvec_slide02_dimensionality.gif")


# =====================================================================
if __name__ == "__main__":
    print("Generating matrix-vector intro slides...")
    print("\n[Slide 1] Ax = y (GIF)")
    make_slide1()
    print("\n[Slide 2] Dimensionality & square matrices (GIF)")
    make_slide2()
    print("\nDone!")
