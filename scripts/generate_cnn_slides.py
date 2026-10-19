"""
Generate slides + GIFs explaining Convolutional Neural Networks for non-experts.
Covers motivation, convolution, filters, pooling, hierarchy, and full pipeline.

Slides:
  1. PNG  — Why Do We Need CNNs?
  2. GIF  — FC Networks: No Spatial Awareness
  3. GIF  — Local Connectivity: Looking at Patches
  4. GIF  — The Convolution Operation
  5. GIF  — What Do Filters Detect?
  6. GIF  — Feature Maps: One Filter = One Channel
  7. GIF  — Pooling: Shrink It Down
  8. GIF  — Hierarchical Features
  9. GIF  — The Full CNN Pipeline
 10. PNG  — CNN Building Blocks
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Rectangle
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


def draw_info_panel(fig, lines, x0=0.02, y0=0.06, w=0.30, h=0.78):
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


def make_synthetic_digit(d, size=28):
    """Render digit d into a size x size numpy array."""
    fig_tmp = plt.figure(figsize=(1, 1), dpi=size)
    ax_tmp = fig_tmp.add_axes([0, 0, 1, 1])
    ax_tmp.set_xlim(0, 1); ax_tmp.set_ylim(0, 1)
    ax_tmp.axis("off")
    ax_tmp.set_facecolor("black")
    fig_tmp.patch.set_facecolor("black")
    ax_tmp.text(0.5, 0.38, str(d), fontsize=22, color="white",
                ha="center", va="center", fontweight="bold", fontfamily="monospace")
    fig_tmp.canvas.draw()
    w, h = fig_tmp.canvas.get_width_height()
    buf = np.frombuffer(fig_tmp.canvas.tostring_rgb(), dtype=np.uint8).reshape(h, w, 3)
    plt.close(fig_tmp)
    gray = buf[:, :, 0].astype(float) / 255.0
    img = Image.fromarray((gray * 255).astype(np.uint8), mode="L")
    img = img.resize((size, size), Image.LANCZOS)
    return np.array(img).astype(float) / 255.0


def _draw_grid(ax, data, x0, y0, cell_size, show_values=False, cmap="gray_r",
               vmin=0, vmax=1, highlight_rect=None, fontsize=8):
    """Draw a grid of cells with optional values and highlight rectangle."""
    rows, cols = data.shape
    for i in range(rows):
        for j in range(cols):
            val = data[i, j]
            norm_val = (val - vmin) / (vmax - vmin + 1e-9)
            norm_val = np.clip(norm_val, 0, 1)
            color = plt.cm.get_cmap(cmap)(norm_val)
            rect = FancyBboxPatch((x0 + j * cell_size, y0 + (rows - 1 - i) * cell_size),
                                   cell_size * 0.95, cell_size * 0.95,
                                   boxstyle="round,pad=0.01",
                                   facecolor=color, edgecolor=GRID_COLOR, lw=0.5)
            ax.add_patch(rect)
            if show_values:
                tc = "white" if norm_val > 0.6 else TEXT
                ax.text(x0 + j * cell_size + cell_size / 2,
                        y0 + (rows - 1 - i) * cell_size + cell_size / 2,
                        f"{val:.1f}", fontsize=fontsize, ha="center", va="center",
                        color=tc)

    if highlight_rect is not None:
        hi, hj, hh, hw = highlight_rect
        rect = Rectangle((x0 + hj * cell_size,
                           y0 + (rows - 1 - hi - hh + 1) * cell_size),
                          hw * cell_size, hh * cell_size,
                          linewidth=3, edgecolor=ACCENT2, facecolor="none", zorder=10)
        ax.add_patch(rect)


# =====================================================================
# SLIDE 1 — PNG: Why Do We Need CNNs?
# =====================================================================
def make_slide1():
    fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

    fig.text(0.5, 0.95, "Why Do We Need CNNs?",
             fontsize=32, fontweight="bold", color=TEXT, ha="center")
    fig.text(0.5, 0.895,
             "Fully-connected networks ignore spatial structure in images",
             fontsize=17, color=SUB, ha="center", style="italic")

    draw_info_panel(fig, [
        (9.0, "The Problem", 17, ACCENT, "bold"),
        (7.6, "FC nets treat every", 13, TEXT, "normal"),
        (6.9, "pixel independently", 13, TEXT, "normal"),
        (5.5, "No spatial awareness:", 13, ACCENT2, "bold"),
        (4.8, "shifted digit =", 13, TEXT, "normal"),
        (4.1, "totally different input", 13, TEXT, "normal"),
        (2.7, "CNNs look at local", 13, TEXT, "normal"),
        (2.0, "patches instead!", 14, GREEN, "bold"),
    ])

    # Right: original vs shifted digit
    digit = make_synthetic_digit(7)
    shifted = np.roll(digit, 4, axis=1)

    ax1 = fig.add_axes([0.36, 0.30, 0.12, 0.40])
    ax1.imshow(digit, cmap="gray_r", vmin=0, vmax=1)
    ax1.set_title("Original \"7\"", fontsize=12, color=TEXT, fontweight="bold")
    ax1.axis("off")

    ax2 = fig.add_axes([0.52, 0.30, 0.12, 0.40])
    ax2.imshow(shifted, cmap="gray_r", vmin=0, vmax=1)
    ax2.set_title("Shifted \"7\"", fontsize=12, color=TEXT, fontweight="bold")
    ax2.axis("off")

    # FC result
    fig.text(0.72, 0.65, "FC Network:", fontsize=14, ha="center",
             color=TEXT, fontweight="bold")
    fig.text(0.72, 0.55, "Original → \"7\"  ✓", fontsize=14, ha="center",
             color=GREEN, fontweight="bold")
    fig.text(0.72, 0.45, "Shifted → \"2\"  ✗", fontsize=14, ha="center",
             color=ACCENT2, fontweight="bold")

    fig.text(0.72, 0.28, "CNN:", fontsize=14, ha="center",
             color=TEXT, fontweight="bold")
    fig.text(0.72, 0.18, "Both → \"7\"  ✓", fontsize=14, ha="center",
             color=GREEN, fontweight="bold")

    save_png(fig, "cnn_slide01_title.png")


# =====================================================================
# SLIDE 2 — GIF: FC Networks: No Spatial Awareness
# =====================================================================
def make_slide2():
    digit = make_synthetic_digit(3)
    shifted = np.roll(digit, 3, axis=1)
    frames, durs = [], []
    phases = ["original", "shifted", "vectors", "fail"]

    for pi, phase_up_to in enumerate(phases):
        phases_done = phases[:pi + 1]
        fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

        fig.text(0.5, 0.95, "FC Networks: No Spatial Awareness",
                 fontsize=32, fontweight="bold", color=TEXT, ha="center")
        fig.text(0.5, 0.895,
                 "Flattening destroys spatial relationships between pixels",
                 fontsize=17, color=SUB, ha="center", style="italic")

        draw_info_panel(fig, [
            (9.0, "The Problem", 17, ACCENT, "bold"),
            (7.6, "Flatten image →", 13, TEXT, "normal"),
            (6.9, "long vector", 13, TEXT, "normal"),
            (5.5, "Shift image 3 pixels:", 13, TEXT, "normal"),
            (4.8, "MOST values in the", 13, ACCENT2, "bold"),
            (4.1, "vector change!", 13, ACCENT2, "bold"),
            (2.7, "FC network sees this", 13, TEXT, "normal"),
            (2.0, "as totally different", 14, ACCENT2, "bold"),
        ])

        if "original" in phases_done:
            ax1 = fig.add_axes([0.36, 0.30, 0.12, 0.40])
            ax1.imshow(digit, cmap="gray_r", vmin=0, vmax=1)
            ax1.set_title("Original", fontsize=12, color=TEXT, fontweight="bold")
            ax1.axis("off")

        if "shifted" in phases_done:
            ax2 = fig.add_axes([0.52, 0.30, 0.12, 0.40])
            ax2.imshow(shifted, cmap="gray_r", vmin=0, vmax=1)
            ax2.set_title("Shifted 3px", fontsize=12, color=TEXT, fontweight="bold")
            ax2.axis("off")

        if "vectors" in phases_done:
            # Show first 15 values side by side
            ax3 = fig.add_axes([0.68, 0.15, 0.28, 0.65])
            v_orig = digit.flatten()[:15]
            v_shift = shifted.flatten()[:15]
            x = np.arange(15)
            ax3.barh(x - 0.2, v_orig, height=0.35, color=ACCENT, alpha=0.7,
                     label="Original")
            ax3.barh(x + 0.2, v_shift, height=0.35, color=ACCENT2, alpha=0.7,
                     label="Shifted")
            ax3.set_yticks(x)
            ax3.set_yticklabels([f"px{i}" for i in x], fontsize=8)
            ax3.set_xlabel("Value", fontsize=10, color=SUB)
            ax3.set_title("First 15 pixels", fontsize=12, fontweight="bold", color=TEXT)
            ax3.legend(fontsize=9)
            ax3.invert_yaxis()

        if "fail" in phases_done:
            fig.text(0.65, 0.06,
                     "We need spatial structure! → Enter CNNs",
                     fontsize=16, ha="center", color=GREEN, fontweight="bold",
                     bbox=dict(boxstyle="round,pad=0.4", facecolor="lightyellow",
                               edgecolor=GREEN, lw=2))

        frames.append(fig_to_pil(fig))
        durs.append(2000)

    save_gif(frames, durs, "cnn_slide02_fc_problem.gif")


# =====================================================================
# SLIDE 3 — GIF: Local Connectivity
# =====================================================================
def make_slide3():
    frames, durs = [], []
    grid_size = 8
    kernel_size = 3
    grid = np.random.default_rng(42).random((grid_size, grid_size))

    # Positions to slide the box across
    positions = [(0, 0), (0, 1), (0, 2), (0, 3), (0, 4), (0, 5),
                 (1, 0), (2, 0), (3, 0), (4, 0), (5, 0)]

    for idx, (pi, pj) in enumerate(positions):
        fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

        fig.text(0.5, 0.95, "Local Connectivity: Looking at Patches",
                 fontsize=32, fontweight="bold", color=TEXT, ha="center")
        fig.text(0.5, 0.895,
                 "Instead of looking at all 784 pixels, look at small 3×3 patches",
                 fontsize=17, color=SUB, ha="center", style="italic")

        draw_info_panel(fig, [
            (9.0, "Key Insight", 17, ACCENT, "bold"),
            (7.6, "FC: each neuron sees", 13, TEXT, "normal"),
            (6.9, "ALL 784 pixels", 13, ACCENT2, "bold"),
            (5.5, "CNN: each neuron sees", 13, TEXT, "normal"),
            (4.8, "only 3×3 = 9 pixels", 13, GREEN, "bold"),
            (3.4, "Same 9 weights used", 13, TEXT, "normal"),
            (2.7, "at every position", 13, ORANGE, "bold"),
            (1.3, "= Weight sharing!", 14, GREEN, "bold"),
        ])

        ax = fig.add_axes([0.38, 0.14, 0.58, 0.72])
        ax.set_xlim(-0.5, 10)
        ax.set_ylim(-0.5, 9.5)
        ax.axis("off")

        # Draw grid
        cell = 0.9
        for i in range(grid_size):
            for j in range(grid_size):
                val = grid[i, j]
                color = plt.cm.gray_r(val)
                rect = FancyBboxPatch((j * cell + 0.3, (grid_size - 1 - i) * cell + 0.5),
                                       cell * 0.9, cell * 0.9,
                                       boxstyle="round,pad=0.02",
                                       facecolor=color, edgecolor=GRID_COLOR, lw=0.5)
                ax.add_patch(rect)

        # Highlight 3x3 box
        hx = pj * cell + 0.3
        hy = (grid_size - 1 - pi - kernel_size + 1) * cell + 0.5
        highlight = Rectangle((hx, hy), kernel_size * cell * 0.9 + (kernel_size - 1) * cell * 0.1,
                               kernel_size * cell * 0.9 + (kernel_size - 1) * cell * 0.1,
                               linewidth=3, edgecolor=ACCENT2, facecolor=ACCENT2,
                               alpha=0.15, zorder=8)
        ax.add_patch(highlight)
        border = Rectangle((hx, hy), kernel_size * cell * 0.9 + (kernel_size - 1) * cell * 0.1,
                             kernel_size * cell * 0.9 + (kernel_size - 1) * cell * 0.1,
                             linewidth=3, edgecolor=ACCENT2, facecolor="none", zorder=9)
        ax.add_patch(border)

        # Show filter weights
        ax.text(8.5, 7.5, "Same filter\nweights:", fontsize=12, ha="center",
                color=ORANGE, fontweight="bold")
        filter_w = np.array([[1, 0, -1], [2, 0, -2], [1, 0, -1]]) / 4
        for fi in range(3):
            for fj in range(3):
                fw = filter_w[fi, fj]
                fc = GREEN if fw > 0 else (ACCENT2 if fw < 0 else PANEL_BG)
                rect = FancyBboxPatch((7.5 + fj * 0.75, 5.8 - fi * 0.75),
                                       0.65, 0.65, boxstyle="round,pad=0.02",
                                       facecolor=fc, edgecolor=TEXT, lw=1, alpha=0.6)
                ax.add_patch(rect)
                ax.text(7.5 + fj * 0.75 + 0.32, 5.8 - fi * 0.75 + 0.32,
                        f"{fw:.1f}", fontsize=9, ha="center", va="center",
                        color="white" if fw != 0 else TEXT, fontweight="bold")

        ax.text(4, -0.3, f"Position ({pi}, {pj})", fontsize=13,
                ha="center", color=ACCENT2, fontweight="bold")

        frames.append(fig_to_pil(fig))
        durs.append(2000)

    save_gif(frames, durs, "cnn_slide03_local_connectivity.gif")


# =====================================================================
# SLIDE 4 — GIF: The Convolution Operation
# =====================================================================
def make_slide4():
    frames, durs = [], []

    # 6x6 input
    rng = np.random.default_rng(42)
    inp = np.round(rng.random((6, 6)), 1)
    # 3x3 filter
    filt = np.array([[1, 0, -1], [1, 0, -1], [1, 0, -1]], dtype=float)
    # 4x4 output
    out_size = 4
    output = np.zeros((out_size, out_size))
    for i in range(out_size):
        for j in range(out_size):
            patch = inp[i:i + 3, j:j + 3]
            output[i, j] = np.round(np.sum(patch * filt), 1)

    # Show a few key positions
    positions = [(0, 0), (0, 1), (0, 2), (0, 3),
                 (1, 0), (2, 0), (3, 3)]

    for idx, (pi, pj) in enumerate(positions):
        fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

        fig.text(0.5, 0.95, "The Convolution Operation",
                 fontsize=32, fontweight="bold", color=TEXT, ha="center")
        fig.text(0.5, 0.895,
                 "Slide the filter across the input, multiply and sum at each position",
                 fontsize=17, color=SUB, ha="center", style="italic")

        draw_info_panel(fig, [
            (9.0, "Convolution", 17, ACCENT, "bold"),
            (7.6, "At each position:", 13, TEXT, "normal"),
            (6.6, "1. Overlay 3×3 filter", 13, TEXT, "normal"),
            (5.6, "2. Multiply matching", 13, TEXT, "normal"),
            (4.9, "   cells together", 13, TEXT, "normal"),
            (3.8, "3. Sum all products", 13, TEXT, "normal"),
            (2.8, "4. Write to output", 13, GREEN, "bold"),
            (1.3, "Output = feature map", 13, ORANGE, "bold"),
        ])

        ax = fig.add_axes([0.35, 0.14, 0.62, 0.72])
        ax.set_xlim(0, 12)
        ax.set_ylim(-1, 9)
        ax.axis("off")

        # Draw input grid
        cell = 0.7
        ax.text(2.1, 8.2, "Input (6×6)", fontsize=12, ha="center",
                color=TEXT, fontweight="bold")
        for i in range(6):
            for j in range(6):
                val = inp[i, j]
                color = plt.cm.Blues(val)
                rect = FancyBboxPatch((j * cell + 0.3, (5 - i) * cell + 3.5),
                                       cell * 0.9, cell * 0.9,
                                       boxstyle="round,pad=0.01",
                                       facecolor=color, edgecolor=GRID_COLOR, lw=0.5)
                ax.add_patch(rect)
                tc = "white" if val > 0.6 else TEXT
                ax.text(j * cell + 0.3 + cell * 0.45, (5 - i) * cell + 3.5 + cell * 0.45,
                        f"{val}", fontsize=7, ha="center", va="center", color=tc)

        # Highlight current 3x3 region
        hx = pj * cell + 0.3
        hy = (5 - pi - 2) * cell + 3.5
        highlight = Rectangle((hx, hy), 3 * cell * 0.9 + 2 * cell * 0.1,
                               3 * cell * 0.9 + 2 * cell * 0.1,
                               linewidth=3, edgecolor=ACCENT2, facecolor="none", zorder=10)
        ax.add_patch(highlight)

        # Draw filter
        ax.text(6.5, 8.2, "Filter (3×3)", fontsize=12, ha="center",
                color=ORANGE, fontweight="bold")
        for fi in range(3):
            for fj in range(3):
                fw = filt[fi, fj]
                fc = GREEN if fw > 0 else (ACCENT2 if fw < 0 else PANEL_BG)
                rect = FancyBboxPatch((5.5 + fj * cell, (2 - fi) * cell + 5.5),
                                       cell * 0.9, cell * 0.9,
                                       boxstyle="round,pad=0.01",
                                       facecolor=fc, edgecolor=TEXT, lw=1, alpha=0.6)
                ax.add_patch(rect)
                ax.text(5.5 + fj * cell + cell * 0.45, (2 - fi) * cell + 5.5 + cell * 0.45,
                        f"{fw:.0f}", fontsize=9, ha="center", va="center",
                        color="white" if fw != 0 else TEXT, fontweight="bold")

        # Draw output grid (partially filled)
        ax.text(10.0, 8.2, "Output (4×4)", fontsize=12, ha="center",
                color=GREEN, fontweight="bold")
        for i in range(out_size):
            for j in range(out_size):
                filled = (i < pi) or (i == pi and j <= pj)
                val = output[i, j] if filled else 0
                if filled:
                    norm_v = (val - output.min()) / (output.max() - output.min() + 1e-9)
                    color = plt.cm.Greens(norm_v * 0.7 + 0.15)
                else:
                    color = PANEL_BG
                rect = FancyBboxPatch((8.8 + j * cell, (3 - i) * cell + 4.5),
                                       cell * 0.9, cell * 0.9,
                                       boxstyle="round,pad=0.01",
                                       facecolor=color, edgecolor=GRID_COLOR, lw=0.8)
                ax.add_patch(rect)
                if filled:
                    ax.text(8.8 + j * cell + cell * 0.45,
                            (3 - i) * cell + 4.5 + cell * 0.45,
                            f"{val:.1f}", fontsize=8, ha="center", va="center",
                            color=TEXT, fontweight="bold")

                # Highlight current output cell
                if i == pi and j == pj:
                    rect2 = Rectangle((8.8 + j * cell, (3 - i) * cell + 4.5),
                                       cell * 0.9, cell * 0.9,
                                       linewidth=3, edgecolor=ACCENT2, facecolor="none",
                                       zorder=10)
                    ax.add_patch(rect2)

        # Show computation
        patch = inp[pi:pi + 3, pj:pj + 3]
        result = np.sum(patch * filt)
        ax.text(6.0, 2.5, f"Σ(input × filter) = {result:.1f}",
                fontsize=13, ha="center", color=ACCENT2, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                          edgecolor=ACCENT2, lw=1.5))

        # Formula bar
        fig.text(0.65, 0.06,
                 "output[i,j] = Σ input[i+m, j+n] × filter[m, n]",
                 fontsize=14, color=TEXT, ha="center",
                 bbox=dict(boxstyle="round,pad=0.3", facecolor=PANEL_BG,
                           edgecolor=ACCENT))

        frames.append(fig_to_pil(fig))
        durs.append(2000)

    save_gif(frames, durs, "cnn_slide04_convolution.gif")


# =====================================================================
# SLIDE 5 — GIF: What Do Filters Detect?
# =====================================================================
def make_slide5():
    digit = make_synthetic_digit(5, size=28)
    frames, durs = [], []

    filters = {
        "Vertical edges": np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], dtype=float),
        "Horizontal edges": np.array([[-1, -1, -1], [0, 0, 0], [1, 1, 1]], dtype=float),
        "Diagonal edges": np.array([[0, -1, -1], [1, 0, -1], [1, 1, 0]], dtype=float),
        "Averaging (blur)": np.ones((3, 3), dtype=float) / 9.0,
    }

    for name, filt in filters.items():
        fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

        fig.text(0.5, 0.95, "What Do Filters Detect?",
                 fontsize=32, fontweight="bold", color=TEXT, ha="center")
        fig.text(0.5, 0.895,
                 "Different filters detect different features in the image",
                 fontsize=17, color=SUB, ha="center", style="italic")

        draw_info_panel(fig, [
            (9.0, "Filter Types", 17, ACCENT, "bold"),
            (7.6, "Different filters", 13, TEXT, "normal"),
            (6.9, "detect different", 13, TEXT, "normal"),
            (6.2, "features:", 13, TEXT, "normal"),
            (4.8, "• Vertical edges", 13, ACCENT, "bold"),
            (4.1, "• Horizontal edges", 13, PURPLE, "bold"),
            (3.4, "• Diagonal edges", 13, ORANGE, "bold"),
            (2.7, "• Blur/average", 13, GREEN, "bold"),
            (1.3, "The network learns", 12, SUB, "normal"),
            (0.6, "its own filters!", 13, ACCENT2, "bold"),
        ])

        # Input
        ax1 = fig.add_axes([0.36, 0.22, 0.14, 0.50])
        ax1.imshow(digit, cmap="gray_r", vmin=0, vmax=1)
        ax1.set_title("Input \"5\"", fontsize=12, color=TEXT, fontweight="bold")
        ax1.axis("off")

        # Filter visualization
        ax2 = fig.add_axes([0.54, 0.35, 0.10, 0.25])
        ax2.imshow(filt, cmap="RdBu_r", vmin=-1.5, vmax=1.5)
        ax2.set_title(name, fontsize=11, color=ORANGE, fontweight="bold")
        for fi in range(filt.shape[0]):
            for fj in range(filt.shape[1]):
                ax2.text(fj, fi, f"{filt[fi, fj]:.1f}", fontsize=9,
                         ha="center", va="center", color=TEXT)
        ax2.axis("off")

        # Arrow
        fig.text(0.52, 0.47, "×", fontsize=20, ha="center", va="center",
                 color=ORANGE, fontweight="bold")

        # Apply convolution
        h, w = digit.shape
        fh, fw = filt.shape
        out_h, out_w = h - fh + 1, w - fw + 1
        result = np.zeros((out_h, out_w))
        for i in range(out_h):
            for j in range(out_w):
                result[i, j] = np.sum(digit[i:i + fh, j:j + fw] * filt)

        ax3 = fig.add_axes([0.70, 0.22, 0.14, 0.50])
        ax3.imshow(np.abs(result), cmap="hot", vmin=0, vmax=result.max() + 0.1)
        ax3.set_title("Output", fontsize=12, color=GREEN, fontweight="bold")
        ax3.axis("off")

        fig.text(0.67, 0.47, "=", fontsize=20, ha="center", va="center",
                 color=TEXT, fontweight="bold")

        # Note
        fig.text(0.88, 0.45, f"Detects\n{name.lower()}!", fontsize=13,
                 ha="center", va="center", color=GREEN, fontweight="bold")

        frames.append(fig_to_pil(fig))
        durs.append(2000)

    save_gif(frames, durs, "cnn_slide05_filter_types.gif")


# =====================================================================
# SLIDE 6 — GIF: Feature Maps
# =====================================================================
def make_slide6():
    digit = make_synthetic_digit(5, size=28)
    frames, durs = [], []
    phases = ["one_filter", "two_filters", "four_filters", "six_filters"]

    # Pre-compute some different filter outputs
    filters = [
        np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]]),
        np.array([[-1, -1, -1], [0, 0, 0], [1, 1, 1]]),
        np.array([[0, -1, 0], [-1, 4, -1], [0, -1, 0]]),
        np.array([[1, 1, 1], [1, 1, 1], [1, 1, 1]]) / 9.0,
        np.array([[0, -1, -1], [1, 0, -1], [1, 1, 0]]),
        np.array([[-1, -1, 0], [-1, 0, 1], [0, 1, 1]]),
    ]

    feature_maps = []
    for f in filters:
        h, w = digit.shape
        oh, ow = h - 2, w - 2
        fm = np.zeros((oh, ow))
        for i in range(oh):
            for j in range(ow):
                fm[i, j] = np.sum(digit[i:i + 3, j:j + 3] * f)
        feature_maps.append(np.abs(fm))

    n_show = {"one_filter": 1, "two_filters": 2, "four_filters": 4, "six_filters": 6}

    for pi, phase_up_to in enumerate(phases):
        fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

        fig.text(0.5, 0.95, "Feature Maps: One Filter = One Channel",
                 fontsize=32, fontweight="bold", color=TEXT, ha="center")
        fig.text(0.5, 0.895,
                 "Each filter produces one feature map; stack them into a 3D volume",
                 fontsize=17, color=SUB, ha="center", style="italic")

        draw_info_panel(fig, [
            (9.0, "Feature Maps", 17, ACCENT, "bold"),
            (7.6, "1 filter → 1 map", 13, TEXT, "normal"),
            (6.6, "6 filters → 6 maps", 13, ACCENT, "bold"),
            (5.2, "Stack all maps into", 13, TEXT, "normal"),
            (4.5, "a 3D volume:", 13, TEXT, "normal"),
            (3.3, "26 × 26 × 6", 14, GREEN, "bold"),
            (2.0, "(height × width ×", 12, SUB, "normal"),
            (1.3, " channels)", 12, SUB, "normal"),
        ])

        n = n_show[phase_up_to]
        cols = min(n, 3)
        rows = (n + 2) // 3

        for idx in range(n):
            row = idx // 3
            col = idx % 3
            x0 = 0.36 + col * 0.21
            y0 = 0.48 - row * 0.35
            ax_fm = fig.add_axes([x0, y0, 0.18, 0.32])
            ax_fm.imshow(feature_maps[idx], cmap="hot")
            ax_fm.set_title(f"Filter {idx + 1}", fontsize=10,
                            color=ACCENT, fontweight="bold")
            ax_fm.axis("off")

        if n == 6:
            fig.text(0.65, 0.06,
                     "Output volume: 26×26×6  (one slice per filter)",
                     fontsize=14, color=GREEN, ha="center", fontweight="bold",
                     bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow",
                               edgecolor=GREEN))

        frames.append(fig_to_pil(fig))
        durs.append(2000)

    save_gif(frames, durs, "cnn_slide06_feature_maps.gif")


# =====================================================================
# SLIDE 7 — GIF: Pooling
# =====================================================================
def make_slide7():
    frames, durs = [], []
    inp = np.array([
        [1, 3, 2, 4],
        [5, 6, 1, 2],
        [3, 2, 8, 1],
        [4, 7, 3, 5]
    ], dtype=float)

    phases = ["input", "block1", "block2", "block3", "block4", "shift_demo"]

    blocks = [(0, 0), (0, 2), (2, 0), (2, 2)]

    for pi, phase_up_to in enumerate(phases):
        phases_done = phases[:pi + 1]
        fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

        fig.text(0.5, 0.95, "Pooling: Shrink It Down",
                 fontsize=32, fontweight="bold", color=TEXT, ha="center")
        fig.text(0.5, 0.895,
                 "Max pooling: take the maximum value in each 2×2 block",
                 fontsize=17, color=SUB, ha="center", style="italic")

        draw_info_panel(fig, [
            (9.0, "Max Pooling", 17, ACCENT, "bold"),
            (7.6, "Divide into 2×2 blocks", 13, TEXT, "normal"),
            (6.6, "Take the MAX of each", 13, ACCENT2, "bold"),
            (5.2, "4×4 → 2×2", 14, GREEN, "bold"),
            (4.2, "Benefits:", 14, TEXT, "bold"),
            (3.2, "• Reduces computation", 13, TEXT, "normal"),
            (2.4, "• Small shifts don't", 13, TEXT, "normal"),
            (1.7, "  change the output", 13, TEXT, "normal"),
        ])

        ax = fig.add_axes([0.36, 0.14, 0.60, 0.72])
        ax.set_xlim(0, 12)
        ax.set_ylim(-1, 8)
        ax.axis("off")

        if "shift_demo" not in phases_done:
            # Draw input 4x4
            cell = 1.0
            ax.text(2, 7.5, "Input (4×4)", fontsize=14, ha="center",
                    color=TEXT, fontweight="bold")
            for i in range(4):
                for j in range(4):
                    val = inp[i, j]
                    rect = FancyBboxPatch((j * cell + 0.3, (3 - i) * cell + 3),
                                           cell * 0.9, cell * 0.9,
                                           boxstyle="round,pad=0.02",
                                           facecolor=PANEL_BG, edgecolor=GRID_COLOR, lw=1)
                    ax.add_patch(rect)
                    ax.text(j * cell + 0.3 + cell * 0.45,
                            (3 - i) * cell + 3 + cell * 0.45,
                            f"{val:.0f}", fontsize=14, ha="center", va="center",
                            color=TEXT, fontweight="bold")

            # Highlight blocks done so far
            block_idx = 0
            if "block1" in phases_done: block_idx = 1
            if "block2" in phases_done: block_idx = 2
            if "block3" in phases_done: block_idx = 3
            if "block4" in phases_done: block_idx = 4

            block_colors = [ACCENT2, ACCENT, PURPLE, GREEN]
            for bi in range(min(block_idx, 4)):
                bi_r, bi_c = blocks[bi]
                rect = Rectangle((bi_c * cell + 0.3, (3 - bi_r - 1) * cell + 3),
                                   2 * cell * 0.9 + cell * 0.1,
                                   2 * cell * 0.9 + cell * 0.1,
                                   linewidth=3, edgecolor=block_colors[bi],
                                   facecolor=block_colors[bi], alpha=0.15, zorder=8)
                ax.add_patch(rect)

            # Arrow
            ax.text(5.5, 5, "→", fontsize=30, ha="center", va="center",
                    color=TEXT, fontweight="bold")
            ax.text(5.5, 4, "max", fontsize=13, ha="center", color=TEXT, fontweight="bold")

            # Draw output 2x2
            ax.text(8, 7.5, "Output (2×2)", fontsize=14, ha="center",
                    color=GREEN, fontweight="bold")
            output_vals = [[6, 4], [7, 8]]
            for i in range(2):
                for j in range(2):
                    filled = False
                    if i == 0 and j == 0 and block_idx >= 1: filled = True
                    if i == 0 and j == 1 and block_idx >= 2: filled = True
                    if i == 1 and j == 0 and block_idx >= 3: filled = True
                    if i == 1 and j == 1 and block_idx >= 4: filled = True

                    fc = block_colors[i * 2 + j] if filled else PANEL_BG
                    rect = FancyBboxPatch((j * cell * 1.5 + 6.5, (1 - i) * cell * 1.5 + 3.5),
                                           cell * 1.3, cell * 1.3,
                                           boxstyle="round,pad=0.02",
                                           facecolor=fc, edgecolor=GRID_COLOR, lw=1,
                                           alpha=0.3 if filled else 1.0)
                    ax.add_patch(rect)
                    if filled:
                        ax.text(j * cell * 1.5 + 6.5 + cell * 0.65,
                                (1 - i) * cell * 1.5 + 3.5 + cell * 0.65,
                                f"{output_vals[i][j]}", fontsize=18, ha="center",
                                va="center", color=TEXT, fontweight="bold")

        if "shift_demo" in phases_done:
            # Show shift invariance
            ax.text(6, 7, "Shift Invariance!", fontsize=18, ha="center",
                    color=GREEN, fontweight="bold")
            ax.text(3, 5.5, "Input:\n[5, 6, ...]\nmax = 6", fontsize=14,
                    ha="center", color=TEXT, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.3", facecolor=PANEL_BG,
                              edgecolor=ACCENT))
            ax.text(8, 5.5, "Shifted:\n[6, 5, ...]\nmax = 6", fontsize=14,
                    ha="center", color=TEXT, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.3", facecolor=PANEL_BG,
                              edgecolor=ACCENT))
            ax.text(5.5, 5.5, "≈", fontsize=30, ha="center", va="center",
                    color=GREEN, fontweight="bold")
            ax.text(6, 3, "Same max! Small shifts don't change the output.",
                    fontsize=14, ha="center", color=GREEN, fontweight="bold")

        fig.text(0.65, 0.06,
                 "output[i,j] = max(input[2i:2i+2, 2j:2j+2])",
                 fontsize=14, color=TEXT, ha="center",
                 bbox=dict(boxstyle="round,pad=0.3", facecolor=PANEL_BG,
                           edgecolor=ACCENT))

        frames.append(fig_to_pil(fig))
        durs.append(2000)

    save_gif(frames, durs, "cnn_slide07_pooling.gif")


# =====================================================================
# SLIDE 8 — GIF: Hierarchical Features
# =====================================================================
def make_slide8():
    frames, durs = [], []
    phases = ["edges", "textures", "parts", "digits"]

    layer_info = [
        ("Layer 1: Edges", ["—", "|", "/", "\\"], ACCENT),
        ("Layer 2: Textures & Corners", ["┘", "└", "┐", "┌"], PURPLE),
        ("Layer 3: Parts", ["O", "C", "T", "U"], ORANGE),
        ("Layer 4: Digit Parts", ["0-like", "1-like", "3-like", "7-like"], GREEN),
    ]

    for pi, phase_up_to in enumerate(phases):
        phases_done = phases[:pi + 1]
        fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

        fig.text(0.5, 0.95, "Hierarchical Features",
                 fontsize=32, fontweight="bold", color=TEXT, ha="center")
        fig.text(0.5, 0.895,
                 "Each layer builds on the previous: edges → textures → parts → digits",
                 fontsize=17, color=SUB, ha="center", style="italic")

        draw_info_panel(fig, [
            (9.0, "Hierarchy", 17, ACCENT, "bold"),
            (7.6, "Layer 1: simple edges", 13, ACCENT, "bold"),
            (6.6, "Layer 2: corners,", 13, PURPLE, "bold"),
            (5.9, "  textures", 13, PURPLE, "bold"),
            (4.6, "Layer 3: object parts", 13, ORANGE, "bold"),
            (3.6, "Layer 4: whole digits", 13, GREEN, "bold"),
            (2.0, "Each layer combines", 12, SUB, "normal"),
            (1.3, "features from previous", 12, SUB, "normal"),
        ])

        ax = fig.add_axes([0.35, 0.14, 0.62, 0.72])
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        ax.axis("off")

        n_show = {"edges": 1, "textures": 2, "parts": 3, "digits": 4}[phase_up_to]

        for li in range(n_show):
            name, symbols, color = layer_info[li]
            y = 8.0 - li * 2.0

            ax.text(0.5, y, name, fontsize=13, color=color, fontweight="bold",
                    va="center")

            for si, sym in enumerate(symbols):
                x = 4.5 + si * 1.5
                ax.add_patch(FancyBboxPatch((x - 0.4, y - 0.4), 0.8, 0.8,
                                            boxstyle="round,pad=0.1",
                                            facecolor="white", edgecolor=color, lw=2))
                ax.text(x, y, sym, fontsize=14, ha="center", va="center",
                        color=color, fontweight="bold")

            # Arrow to next row
            if li < n_show - 1:
                ax.annotate("", xy=(5.5, y - 1.2), xytext=(5.5, y - 0.6),
                            arrowprops=dict(arrowstyle="->", color=SUB, lw=1.5))

        # Summary text at bottom
        if n_show == 4:
            ax.text(5, 0.5, "Edges → Corners → Shapes → Digits",
                    fontsize=16, ha="center", color=TEXT, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.3", facecolor=PANEL_BG,
                              edgecolor=ACCENT))

        frames.append(fig_to_pil(fig))
        durs.append(2000)

    save_gif(frames, durs, "cnn_slide08_hierarchy.gif")


# =====================================================================
# SLIDE 9 — GIF: The Full CNN Pipeline
# =====================================================================
def make_slide9():
    frames, durs = [], []
    phases = ["input", "conv1", "pool1", "conv2", "pool2", "flatten", "fc", "output"]

    stages = [
        ("Input\n28×28×1", 0.8, 0.55, ACCENT),
        ("Conv+ReLU\n26×26×6", 1.8, 0.50, PURPLE),
        ("MaxPool\n13×13×6", 2.8, 0.40, ORANGE),
        ("Conv+ReLU\n11×11×16", 3.8, 0.45, PURPLE),
        ("MaxPool\n5×5×16", 4.8, 0.35, ORANGE),
        ("Flatten\n400×1", 5.8, 0.25, ACCENT),
        ("FC Layer\n120→10", 6.8, 0.30, GREEN),
        ("Output\n10 classes", 7.8, 0.35, GREEN),
    ]

    for pi, phase_up_to in enumerate(phases):
        phases_done = phases[:pi + 1]
        fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

        fig.text(0.5, 0.95, "The Full CNN Pipeline",
                 fontsize=32, fontweight="bold", color=TEXT, ha="center")
        fig.text(0.5, 0.895,
                 "From raw pixels to digit classification in one forward pass",
                 fontsize=17, color=SUB, ha="center", style="italic")

        draw_info_panel(fig, [
            (9.0, "Pipeline", 17, ACCENT, "bold"),
            (7.6, "1. Input image", 13, ACCENT, "bold"),
            (6.6, "2. Conv + ReLU", 13, PURPLE, "bold"),
            (5.6, "3. MaxPool (shrink)", 13, ORANGE, "bold"),
            (4.6, "4. Conv + ReLU again", 13, PURPLE, "bold"),
            (3.6, "5. MaxPool again", 13, ORANGE, "bold"),
            (2.6, "6. Flatten to vector", 13, ACCENT, "bold"),
            (1.6, "7. FC → 10 outputs", 13, GREEN, "bold"),
        ])

        ax = fig.add_axes([0.35, 0.14, 0.62, 0.72])
        ax.set_xlim(0, 9)
        ax.set_ylim(0, 10)
        ax.axis("off")

        n_show = pi + 1

        for si, (label, x, width, color) in enumerate(stages):
            if si < n_show:
                height = width * 3
                y_bot = 5 - height / 2

                # 3D block effect
                ax.add_patch(FancyBboxPatch((x, y_bot), width, height,
                                            boxstyle="round,pad=0.05",
                                            facecolor=color, edgecolor="white",
                                            lw=2, alpha=0.6))
                ax.text(x + width / 2, y_bot - 0.6, label, fontsize=9,
                        ha="center", va="top", color=color, fontweight="bold")

                # Arrow to next
                if si < n_show - 1 and si < len(stages) - 1:
                    next_x = stages[si + 1][1]
                    ax.annotate("", xy=(next_x, 5), xytext=(x + width, 5),
                                arrowprops=dict(arrowstyle="->", color=SUB,
                                                lw=1.5))

        # Output bar chart
        if "output" in phases_done:
            ax_bar = fig.add_axes([0.85, 0.25, 0.12, 0.45])
            probs = [0.01, 0.01, 0.02, 0.01, 0.02, 0.88, 0.02, 0.01, 0.01, 0.01]
            colors_bar = [GRID_COLOR] * 10
            colors_bar[5] = GREEN
            ax_bar.barh(range(10), probs, color=colors_bar)
            ax_bar.set_yticks(range(10))
            ax_bar.set_yticklabels([str(i) for i in range(10)], fontsize=8)
            ax_bar.invert_yaxis()
            ax_bar.set_xlim(0, 1)
            ax_bar.set_title("\"5!\"", fontsize=14, color=GREEN, fontweight="bold")

        frames.append(fig_to_pil(fig))
        durs.append(2000)

    save_gif(frames, durs, "cnn_slide09_full_pipeline.gif")


# =====================================================================
# SLIDE 10 — PNG: CNN Building Blocks
# =====================================================================
def make_slide10():
    fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

    fig.text(0.5, 0.95, "CNN Building Blocks",
             fontsize=32, fontweight="bold", color=TEXT, ha="center")
    fig.text(0.5, 0.895,
             "Six concepts that make CNNs work",
             fontsize=17, color=SUB, ha="center", style="italic")

    cards = [
        ("Convolution", "Slide a small filter across\nthe image, multiply and sum\nat each position", ACCENT),
        ("Filter / Kernel", "A small matrix of learned\nweights (e.g. 3×3) that\ndetects a specific pattern", ORANGE),
        ("Feature Map", "The output of applying one\nfilter — highlights where\nthat feature appears", PURPLE),
        ("ReLU", "Activation function that\nkeeps positives, zeros out\nnegatives: max(0, x)", GREEN),
        ("Max Pooling", "Shrink by taking the max\nin each 2×2 block.\nReduces size, adds invariance", ACCENT2),
        ("Hierarchical\nFeatures", "Early layers: edges.\nMiddle: textures, corners.\nDeep: shapes, objects", TEXT),
    ]

    for idx, (title, desc, color) in enumerate(cards):
        col = idx % 3
        row = idx // 3
        x = 0.04 + col * 0.33
        y = 0.45 - row * 0.38

        ax_card = fig.add_axes([x, y, 0.30, 0.34])
        ax_card.set_xlim(0, 10)
        ax_card.set_ylim(0, 10)
        ax_card.axis("off")
        ax_card.add_patch(FancyBboxPatch((0.2, 0.2), 9.6, 9.6,
                                         boxstyle="round,pad=0.5",
                                         facecolor=PANEL_BG,
                                         edgecolor=color, lw=2))
        ax_card.text(5, 8.0, title, fontsize=13, fontweight="bold",
                     color=color, ha="center", va="center")
        ax_card.text(5, 3.5, desc, fontsize=10, color=TEXT,
                     ha="center", va="center", linespacing=1.5)

    # Bottom: parameter comparison
    fig.text(0.5, 0.06,
             "FC: 28×28×10 = 7,840 params per layer    vs    "
             "CNN: 3×3×1 = 9 params per filter (shared everywhere!)",
             fontsize=13, color=TEXT, ha="center",
             bbox=dict(boxstyle="round,pad=0.3", facecolor=PANEL_BG,
                       edgecolor=GREEN, lw=2))

    save_png(fig, "cnn_slide10_summary.png")


# =====================================================================
# Main
# =====================================================================
if __name__ == "__main__":
    print("Generating CNN slides...")
    make_slide1()
    make_slide2()
    make_slide3()
    make_slide4()
    make_slide5()
    make_slide6()
    make_slide7()
    make_slide8()
    make_slide9()
    make_slide10()
    print("Done!")
