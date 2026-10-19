"""
Generate CNN Slide 02: FC Networks — No Spatial Awareness.

Shows why fully-connected networks struggle with images:
  - Flattening a 2D image into a 1D vector destroys spatial structure
  - Shifting an image by a few pixels changes most vector values
  - FC network treats original and shifted digit as completely different inputs

Outputs: cnn_slide02_fc_problem.gif
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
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


def save_gif(frames, durations, name):
    target = frames[0].size
    frames = [f.resize(target, Image.LANCZOS) if f.size != target else f
              for f in frames]
    durations[-1] = 60_000
    out = os.path.join(OUT_DIR, name)
    frames[0].save(out, save_all=True, append_images=frames[1:],
                   duration=durations, loop=1, optimize=True)
    print(f"  Saved: {out}")


def make_synthetic_digit(d, size=28):
    """Render digit d into a size x size numpy array with good contrast."""
    render_size = 140
    fig_tmp = plt.figure(figsize=(1, 1), dpi=render_size)
    ax_tmp = fig_tmp.add_axes([0, 0, 1, 1])
    ax_tmp.set_xlim(0, 1)
    ax_tmp.set_ylim(0, 1)
    ax_tmp.axis("off")
    ax_tmp.set_facecolor("black")
    fig_tmp.patch.set_facecolor("black")
    ax_tmp.text(0.5, 0.28, str(d), fontsize=100, color="white",
                ha="center", va="center", fontweight="bold",
                fontfamily="serif")
    fig_tmp.canvas.draw()
    w, h = fig_tmp.canvas.get_width_height()
    buf = np.frombuffer(fig_tmp.canvas.tostring_rgb(), dtype=np.uint8)
    buf = buf.reshape(h, w, 3)
    plt.close(fig_tmp)
    gray = buf[:, :, 0].astype(float) / 255.0
    img = Image.fromarray((gray * 255).astype(np.uint8), mode="L")
    img = img.resize((size, size), Image.LANCZOS)
    return np.array(img).astype(float) / 255.0


def draw_info_panel(fig, lines, x0=0.02, y0=0.06, w=0.22, h=0.78):
    ax = fig.add_axes([x0, y0, w, h])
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


# ── Main slide ──────────────────────────────────────────────────────

def make_fc_problem_slide():
    digit = make_synthetic_digit(3, size=28)
    shifted = np.roll(digit, 3, axis=1)  # shift right 3 pixels

    # Find a row range with actual content for the bar chart
    # Use a middle row slice (rows 10-14) which crosses the digit body
    row_start = 10
    n_show = 28  # show a full row of 28 pixels
    v_orig = digit[row_start, :n_show]
    v_shift = shifted[row_start, :n_show]

    frames, durs = [], []
    phases = ["original", "shifted", "vectors", "fail"]

    for pi in range(len(phases)):
        phases_done = phases[:pi + 1]
        fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

        # ── Title ──
        fig.text(0.5, 0.93, "FC Networks: No Spatial Awareness",
                 fontsize=30, fontweight="bold", color=TEXT, ha="center")
        fig.text(0.5, 0.88,
                 "Flattening destroys spatial relationships between pixels",
                 fontsize=16, color=SUB, ha="center", style="italic")

        # ── Info panel (left) ──
        draw_info_panel(fig, [
            (9.2, "The Problem", 15, ACCENT, "bold"),
            (7.8, "FC networks flatten", 11, TEXT, "normal"),
            (7.1, "images into a", 11, TEXT, "normal"),
            (6.4, "long 1D vector", 11, TEXT, "normal"),
            (5.0, "Shift image 3 pixels:", 11, TEXT, "normal"),
            (4.2, "MOST values in the", 12, ACCENT2, "bold"),
            (3.5, "vector change!", 12, ACCENT2, "bold"),
            (2.0, "FC network sees this", 11, TEXT, "normal"),
            (1.3, "as totally different", 12, ACCENT2, "bold"),
        ])

        # ── Original digit image ──
        if "original" in phases_done:
            ax1 = fig.add_axes([0.27, 0.42, 0.15, 0.38])
            ax1.imshow(digit, cmap="gray_r", vmin=0, vmax=1,
                       interpolation="nearest")
            ax1.set_title("Original", fontsize=13, color=TEXT,
                          fontweight="bold", pad=8)
            ax1.axis("off")
            for spine in ax1.spines.values():
                spine.set_visible(True)
                spine.set_edgecolor(ACCENT)
                spine.set_linewidth(2)

            # Draw the row highlight
            if "vectors" in phases_done:
                rect = Rectangle((-0.5, row_start - 0.5), 28, 1,
                                 linewidth=2, edgecolor=ORANGE,
                                 facecolor=ORANGE, alpha=0.3, zorder=5)
                ax1.add_patch(rect)
                # Place "row 10" label below the image, not on it
                ax1.text(14, 27.5, f"← row {row_start}",
                         fontsize=8, color=ORANGE, ha="center",
                         fontweight="bold")

        # ── Shifted digit image ──
        if "shifted" in phases_done:
            ax2 = fig.add_axes([0.45, 0.42, 0.15, 0.38])
            ax2.imshow(shifted, cmap="gray_r", vmin=0, vmax=1,
                       interpolation="nearest")
            ax2.set_title("Shifted 3px →", fontsize=13, color=ACCENT2,
                          fontweight="bold", pad=8)
            ax2.axis("off")
            for spine in ax2.spines.values():
                spine.set_visible(True)
                spine.set_edgecolor(ACCENT2)
                spine.set_linewidth(2)

            # Arrow between images
            fig.text(0.425, 0.61, "→", fontsize=24, ha="center",
                     va="center", color=SUB)

            # "Same digit!" label — placed below both images
            fig.text(0.445, 0.38, "Same digit!  Different pixels.",
                     fontsize=11, color=ACCENT2, fontweight="bold",
                     ha="center")

            # Draw the row highlight
            if "vectors" in phases_done:
                rect = Rectangle((-0.5, row_start - 0.5), 28, 1,
                                 linewidth=2, edgecolor=ORANGE,
                                 facecolor=ORANGE, alpha=0.3, zorder=5)
                ax2.add_patch(rect)

        # ── Bar chart: pixel value comparison ──
        if "vectors" in phases_done:
            ax3 = fig.add_axes([0.65, 0.15, 0.32, 0.65])
            x = np.arange(n_show)
            width = 0.35
            bars1 = ax3.bar(x - width / 2, v_orig, width, color=ACCENT,
                            alpha=0.7, label="Original")
            bars2 = ax3.bar(x + width / 2, v_shift, width, color=ACCENT2,
                            alpha=0.7, label="Shifted")

            ax3.set_xlabel(f"Pixel index (row {row_start})", fontsize=10,
                           color=SUB)
            ax3.set_ylabel("Pixel value", fontsize=10, color=SUB)
            ax3.set_title("Same row, different values!", fontsize=13,
                          fontweight="bold", color=TEXT, pad=10)
            ax3.legend(fontsize=9, loc="upper left")
            ax3.set_ylim(0, 1.15)
            ax3.set_xticks(x[::4])
            ax3.grid(axis="y", alpha=0.2)
            ax3.spines["top"].set_visible(False)
            ax3.spines["right"].set_visible(False)

            # Text annotation below the chart instead of an arc on bars
            ax3.text(14, 1.08, "← bars shift 3 positions →",
                     fontsize=9, color=ORANGE, fontweight="bold",
                     ha="center")

        # ── Bottom bar: "flatten" visualization ──
        if "original" in phases_done:
            # Show the flatten concept
            ax_flat = fig.add_axes([0.27, 0.10, 0.33, 0.22])
            ax_flat.set_xlim(0, 10)
            ax_flat.set_ylim(0, 3)
            ax_flat.axis("off")

            # 2D grid icon
            for r in range(3):
                for c in range(4):
                    rect = Rectangle((0.2 + c * 0.5, 0.5 + r * 0.7), 0.4, 0.6,
                                     facecolor=ACCENT if (r + c) % 3 == 0 else PANEL_BG,
                                     edgecolor=SUB, lw=0.8, alpha=0.7)
                    ax_flat.add_patch(rect)

            ax_flat.text(1.2, 2.7, "2D Image", fontsize=9, ha="center",
                         color=TEXT, fontweight="bold")

            # Arrow
            ax_flat.annotate("", xy=(3.8, 1.4), xytext=(2.6, 1.4),
                             arrowprops=dict(arrowstyle="->,head_width=0.2",
                                             color=SUB, lw=1.5))
            ax_flat.text(3.2, 1.8, "flatten", fontsize=9, ha="center",
                         color=SUB, style="italic")

            # 1D vector
            for i in range(12):
                rect = Rectangle((4.0 + i * 0.45, 1.0, ), 0.4, 0.8,
                                 facecolor=ACCENT if i % 3 == 0 else PANEL_BG,
                                 edgecolor=SUB, lw=0.8, alpha=0.7)
                ax_flat.add_patch(rect)
            ax_flat.text(4.0, 2.1, "...  784 values  ...", fontsize=9,
                         color=SUB, style="italic")
            ax_flat.text(6.7, 0.5, "1D Vector → FC layer",
                         fontsize=9, ha="center", color=TEXT, fontweight="bold")

        # ── "Enter CNNs" callout ──
        if "fail" in phases_done:
            fig.text(0.50, 0.04,
                     "We need spatial structure!  →  Enter CNNs",
                     fontsize=16, ha="center", color=GREEN, fontweight="bold",
                     bbox=dict(boxstyle="round,pad=0.4", facecolor="#E8F5E9",
                               edgecolor=GREEN, lw=2))

        frames.append(fig_to_pil(fig))
        durs.append(4000)

    save_gif(frames, durs, "cnn_slide02_fc_problem.gif")


# ── Entry point ─────────────────────────────────────────────────────
if __name__ == "__main__":
    print("Generating FC problem slide...")
    make_fc_problem_slide()
    print("Done.")
