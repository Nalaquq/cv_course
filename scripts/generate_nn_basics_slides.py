"""
Generate slides + GIFs explaining Neural Network basics for non-experts.
MNIST is the running example. All math gets plain-English breakdowns.

Slides:
  1. PNG  — What is a Neural Network?
  2. GIF  — An Image Is a Grid of Numbers
  3. GIF  — What Is a Neuron?
  4. GIF  — Activation Functions: Squishing the Output
  5. GIF  — Layers: Organizing Neurons
  6. GIF  — MNIST: 784 Inputs, 10 Outputs
  7. GIF  — How a Neuron "Votes" on a Digit
  8. GIF  — Weights as a Template
  9. GIF  — The Forward Pass: Pixels to Prediction
 10. PNG  — Neural Network Vocabulary
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle
from matplotlib.lines import Line2D
from PIL import Image, ImageDraw, ImageFont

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
    """Render digit d into a size x size numpy array using matplotlib.
    The digit fills most of the canvas so pixel values are interesting."""
    render_size = 140  # render large then downscale for antialiasing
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
    # Resize to target size
    img = Image.fromarray((gray * 255).astype(np.uint8), mode="L")
    img = img.resize((size, size), Image.LANCZOS)
    return np.array(img).astype(float) / 255.0


def _draw_network(ax, layer_sizes, x_start=1.0, x_end=9.0,
                  y_start=1.0, y_end=9.0, node_radius=0.25,
                  highlight_path=None, colors=None, max_display=8):
    """Draw a simple feed-forward network diagram on the given axes."""
    n_layers = len(layer_sizes)
    x_positions = np.linspace(x_start, x_end, n_layers)

    if colors is None:
        colors = [ACCENT] * n_layers

    node_positions = []
    for li, (n_neurons, x) in enumerate(zip(layer_sizes, x_positions)):
        display_n = min(n_neurons, max_display)
        ys = np.linspace(y_start + 0.5, y_end - 0.5, display_n)
        positions = [(x, y) for y in ys]
        node_positions.append(positions)

        for xi, yi in positions:
            circ = Circle((xi, yi), node_radius, facecolor="white",
                          edgecolor=colors[li], lw=2, zorder=3)
            ax.add_patch(circ)

        if n_neurons > max_display:
            mid_y = (y_start + y_end) / 2
            ax.text(x, mid_y, "...", fontsize=14, ha="center", va="center",
                    color=SUB, zorder=4)

    # Draw connections
    for li in range(n_layers - 1):
        for x1, y1 in node_positions[li]:
            for x2, y2 in node_positions[li + 1]:
                is_highlight = False
                if highlight_path and li < len(highlight_path) - 1:
                    if (x1, y1) == highlight_path[li] and (x2, y2) == highlight_path[li + 1]:
                        is_highlight = True
                color = ACCENT2 if is_highlight else ACCENT
                lw = 2.5 if is_highlight else 1.2
                zorder = 2.5 if is_highlight else 1
                ax.plot([x1, x2], [y1, y2], color=color, lw=lw,
                        alpha=0.8 if is_highlight else 0.45, zorder=zorder)

    return node_positions


# =====================================================================
# SLIDE 1 — PNG: What is a Neural Network?
# =====================================================================
def make_slide1():
    fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

    fig.text(0.5, 0.95, "What is a Neural Network?",
             fontsize=32, fontweight="bold", color=TEXT, ha="center")
    fig.text(0.5, 0.895,
             "A system that learns patterns from data — inspired by the brain",
             fontsize=17, color=SUB, ha="center", style="italic")

    draw_info_panel(fig, [
        (9.0, "Key Ideas", 17, ACCENT, "bold"),
        (7.8, "Learns patterns from", 13, TEXT, "normal"),
        (7.1, "examples, not rules", 13, TEXT, "normal"),
        (5.9, "Inspired by biological", 13, TEXT, "normal"),
        (5.2, "neurons in the brain", 13, TEXT, "normal"),
        (4.0, "Made of layers of", 13, TEXT, "normal"),
        (3.3, "simple \"neurons\"", 13, TEXT, "normal"),
        (2.0, "Each neuron does a", 13, TEXT, "normal"),
        (1.3, "tiny calculation", 13, TEXT, "normal"),
    ])

    # Right: simple 3-layer network
    ax = fig.add_axes([0.35, 0.10, 0.62, 0.75])
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")

    _draw_network(ax, [3, 5, 4, 2], x_start=1, x_end=9,
                  y_start=1.5, y_end=8.5, node_radius=0.3,
                  colors=[ACCENT, PURPLE, PURPLE, GREEN])

    # Layer labels
    xs = np.linspace(1, 9, 4)
    labels = ["Input\nLayer", "Hidden\nLayer 1", "Hidden\nLayer 2", "Output\nLayer"]
    for x, lbl in zip(xs, labels):
        ax.text(x, 0.5, lbl, fontsize=11, ha="center", va="center",
                color=SUB, fontweight="bold")

    save_png(fig, "nn_basics_slide01_title.png")


# =====================================================================
# SLIDE 2 — GIF: An Image Is a Grid of Numbers
# =====================================================================
def make_slide2():
    digit_img = make_synthetic_digit(5)
    frames, durs = [], []

    phases = ["grid", "zoom", "flatten"]
    for pi, phase_up_to in enumerate(phases):
        phases_done = phases[:pi + 1]

        fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)
        fig.text(0.5, 0.95, "An Image Is a Grid of Numbers",
                 fontsize=32, fontweight="bold", color=TEXT, ha="center")
        fig.text(0.5, 0.895,
                 "Each pixel is a brightness value between 0 and 1",
                 fontsize=17, color=SUB, ha="center", style="italic")

        draw_info_panel(fig, [
            (9.0, "Key Insight", 17, ACCENT, "bold"),
            (7.6, "Each pixel = brightness", 13, TEXT, "normal"),
            (6.9, "value from 0 to 1", 13, TEXT, "normal"),
            (5.5, "28 × 28 image =", 13, TEXT, "normal"),
            (4.8, "784 numbers", 14, ACCENT2, "bold"),
            (3.4, "A neural network sees", 13, TEXT, "normal"),
            (2.7, "only these numbers,", 13, TEXT, "normal"),
            (2.0, "not a picture", 13, TEXT, "normal"),
        ])

        if "grid" in phases_done and "zoom" not in phases_done:
            # Show the full digit image
            ax = fig.add_axes([0.40, 0.15, 0.25, 0.65])
            ax.imshow(digit_img, cmap="gray_r", vmin=0, vmax=1)
            ax.set_title("Digit \"5\" (28×28)", fontsize=14, color=TEXT)
            ax.axis("off")

        if "zoom" in phases_done and "flatten" not in phases_done:
            # Show a 14x14 downsampled version with readable pixel values
            # Downsample 28x28 → 14x14 by averaging 2x2 blocks
            small = digit_img.reshape(14, 2, 14, 2).mean(axis=(1, 3))
            ax2 = fig.add_axes([0.37, 0.10, 0.58, 0.78])
            ax2.imshow(small, cmap="gray_r", vmin=0, vmax=1,
                       interpolation="nearest")
            # Overlay pixel values on every cell
            for i in range(14):
                for j in range(14):
                    val = small[i, j]
                    tc = "white" if val > 0.5 else TEXT
                    ax2.text(j, i, f"{val:.2f}", ha="center",
                             va="center", fontsize=7, color=tc,
                             fontweight="bold")
            ax2.set_title("Every pixel is a number (0 to 1)  —  shown at 14×14",
                          fontsize=14, color=ACCENT, fontweight="bold")
            ax2.axis("off")

        if "flatten" in phases_done:
            # Show image + arrow + flattened strip
            ax1 = fig.add_axes([0.36, 0.20, 0.15, 0.50])
            ax1.imshow(digit_img, cmap="gray_r", vmin=0, vmax=1)
            ax1.set_title("28×28", fontsize=12, color=TEXT)
            ax1.axis("off")

            # Arrow
            fig.text(0.54, 0.45, "→", fontsize=40, ha="center",
                     va="center", color=ACCENT)
            fig.text(0.54, 0.38, "flatten", fontsize=13, ha="center",
                     color=SUB)

            # Vertical strip (showing first ~20 values)
            ax2 = fig.add_axes([0.60, 0.12, 0.06, 0.70])
            strip = digit_img.flatten()[:20].reshape(-1, 1)
            ax2.imshow(strip, cmap="gray_r", vmin=0, vmax=1, aspect="auto")
            for i in range(len(strip)):
                val = strip[i, 0]
                tc = "white" if val > 0.5 else TEXT
                ax2.text(0, i, f"{val:.2f}", ha="center", va="center",
                         fontsize=8, color=tc)
            ax2.set_title("784×1", fontsize=12, color=TEXT)
            ax2.axis("off")

            fig.text(0.70, 0.45, "...", fontsize=24, color=SUB,
                     ha="center", va="center")
            fig.text(0.75, 0.45, "→  Input to\n    network!",
                     fontsize=14, color=GREEN, fontweight="bold",
                     ha="left", va="center")

        frames.append(fig_to_pil(fig))
        durs.append(2000)

    save_gif(frames, durs, "nn_basics_slide02_image_as_grid.gif")


# =====================================================================
# SLIDE 3 — GIF: What Is a Neuron?
# =====================================================================
def make_slide3():
    frames, durs = [], []
    phases = ["inputs", "weights", "sum", "output"]

    for pi, phase_up_to in enumerate(phases):
        phases_done = phases[:pi + 1]
        fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

        fig.text(0.5, 0.95, "What Is a Neuron?",
                 fontsize=32, fontweight="bold", color=TEXT, ha="center")
        fig.text(0.5, 0.895,
                 "A tiny function: multiply, add, squish",
                 fontsize=17, color=SUB, ha="center", style="italic")

        draw_info_panel(fig, [
            (9.0, "Recipe", 17, ACCENT, "bold"),
            (7.8, "1. Take inputs", 13, TEXT, "normal"),
            (7.0, "2. Multiply each by", 13, TEXT, "normal"),
            (6.3, "   its weight", 13, TEXT, "normal"),
            (5.2, "3. Add everything up", 13, TEXT, "normal"),
            (4.5, "   (plus a bias)", 13, TEXT, "normal"),
            (3.3, "4. Squish the result", 13, TEXT, "normal"),
            (2.6, "   through an", 13, TEXT, "normal"),
            (1.9, "   activation function", 13, TEXT, "normal"),
        ])

        ax = fig.add_axes([0.35, 0.14, 0.62, 0.72])
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        ax.axis("off")

        # Neuron circle
        neuron_x, neuron_y = 5.5, 5.0
        neuron = Circle((neuron_x, neuron_y), 1.0, facecolor="white",
                        edgecolor=ACCENT, lw=3, zorder=5)
        ax.add_patch(neuron)

        # Input values
        inputs = [("$x_1$ = 0.8", 8.0), ("$x_2$ = 0.3", 5.0), ("$x_3$ = 0.6", 2.0)]
        weights = [("$w_1$ = 0.5", 8.0), ("$w_2$ = -0.2", 5.0), ("$w_3$ = 0.7", 2.0)]

        if "inputs" in phases_done:
            for txt, y in inputs:
                ax.annotate("", xy=(neuron_x - 1.0, neuron_y + (y - 5.0) * 0.4),
                            xytext=(1.5, y),
                            arrowprops=dict(arrowstyle="->", color=ACCENT,
                                            lw=2, connectionstyle="arc3,rad=0.0"))
                ax.text(0.3, y, txt, fontsize=14, color=TEXT, va="center",
                        fontweight="bold")

        if "weights" in phases_done:
            for (wtxt, wy), (_, iy) in zip(weights, inputs):
                mid_x = 3.0
                mid_y = (neuron_y + (iy - 5.0) * 0.4 + iy) / 2
                ax.text(mid_x, mid_y + 0.35, wtxt, fontsize=12,
                        color=ORANGE, ha="center", fontweight="bold",
                        bbox=dict(boxstyle="round,pad=0.2", facecolor="lightyellow",
                                  edgecolor=ORANGE, alpha=0.9))

        if "sum" in phases_done:
            ax.text(neuron_x, neuron_y + 0.15, "Σ + b", fontsize=16,
                    ha="center", va="center", color=TEXT, fontweight="bold",
                    zorder=6)
            ax.text(neuron_x, neuron_y - 0.35, "b = 0.1", fontsize=11,
                    ha="center", va="center", color=PURPLE, zorder=6)

        if "output" in phases_done:
            # Output arrow
            ax.annotate("", xy=(8.5, neuron_y),
                        xytext=(neuron_x + 1.0, neuron_y),
                        arrowprops=dict(arrowstyle="->", color=GREEN,
                                        lw=3))
            ax.text(9.0, neuron_y + 0.5, "output", fontsize=13,
                    color=GREEN, fontweight="bold", ha="center")
            ax.text(9.0, neuron_y - 0.1, "= 0.72", fontsize=14,
                    color=GREEN, fontweight="bold", ha="center")

            # Sigmoid label
            ax.text(7.2, neuron_y + 0.5, "σ( )", fontsize=14,
                    color=PURPLE, ha="center", fontweight="bold")

        # Formula bar
        fig.text(0.65, 0.06,
                 r"output = $\sigma$($w_1 x_1$ + $w_2 x_2$ + $w_3 x_3$ + b)",
                 fontsize=15, color=TEXT, ha="center", fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.4", facecolor=PANEL_BG,
                           edgecolor=ACCENT, alpha=0.9))

        frames.append(fig_to_pil(fig))
        durs.append(2000)

    # English explanation frame
    fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)
    fig.text(0.5, 0.95, "What Is a Neuron?",
             fontsize=32, fontweight="bold", color=TEXT, ha="center")
    fig.text(0.5, 0.895,
             "A tiny function: multiply, add, squish",
             fontsize=17, color=SUB, ha="center", style="italic")
    draw_info_panel(fig, [
        (9.0, "Recipe", 17, ACCENT, "bold"),
        (7.8, "1. Take inputs", 13, TEXT, "normal"),
        (7.0, "2. Multiply each by", 13, TEXT, "normal"),
        (6.3, "   its weight", 13, TEXT, "normal"),
        (5.2, "3. Add everything up", 13, TEXT, "normal"),
        (4.5, "   (plus a bias)", 13, TEXT, "normal"),
        (3.3, "4. Squish the result", 13, TEXT, "normal"),
        (2.6, "   through an", 13, TEXT, "normal"),
        (1.9, "   activation function", 13, TEXT, "normal"),
    ])
    fig.text(0.65, 0.55,
             "\"Multiply each input by its weight,\n"
             "add them up, add the bias,\n"
             "then squish to 0–1.\"",
             fontsize=18, color=ACCENT, ha="center", va="center",
             fontweight="bold", style="italic",
             bbox=dict(boxstyle="round,pad=0.6", facecolor="white",
                       edgecolor=ACCENT, lw=2))
    fig.text(0.65, 0.30,
             "0.5×0.8 + (−0.2)×0.3 + 0.7×0.6 + 0.1\n"
             "= 0.40 − 0.06 + 0.42 + 0.1 = 0.86\n"
             "σ(0.86) ≈ 0.72",
             fontsize=15, color=TEXT, ha="center", va="center",
             fontfamily="monospace",
             bbox=dict(boxstyle="round,pad=0.4", facecolor=PANEL_BG,
                       edgecolor=GRID_COLOR))
    frames.append(fig_to_pil(fig))
    durs.append(2000)

    save_gif(frames, durs, "nn_basics_slide03_what_is_neuron.gif")


# =====================================================================
# SLIDE 4 — GIF: Activation Functions
# =====================================================================
def make_slide4():
    frames, durs = [], []
    phases = ["sigmoid", "relu", "compare"]

    z = np.linspace(-6, 6, 200)
    sigmoid = 1 / (1 + np.exp(-z))
    relu = np.maximum(0, z)

    for pi, phase_up_to in enumerate(phases):
        phases_done = phases[:pi + 1]
        fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

        fig.text(0.5, 0.95, "Activation Functions: Squishing the Output",
                 fontsize=32, fontweight="bold", color=TEXT, ha="center")
        fig.text(0.5, 0.895,
                 "Non-linear functions that keep values in a useful range",
                 fontsize=17, color=SUB, ha="center", style="italic")

        draw_info_panel(fig, [
            (9.0, "Why Activate?", 17, ACCENT, "bold"),
            (7.6, "Without activation,", 13, TEXT, "normal"),
            (6.9, "a network is just", 13, TEXT, "normal"),
            (6.2, "linear multiplication", 13, TEXT, "normal"),
            (5.0, "Sigmoid: squishes", 13, ACCENT, "bold"),
            (4.3, "any number to 0–1", 13, TEXT, "normal"),
            (3.1, "ReLU: passes positives,", 13, GREEN, "bold"),
            (2.4, "blocks negatives", 13, TEXT, "normal"),
        ])

        ax = fig.add_axes([0.38, 0.16, 0.58, 0.68])
        ax.set_xlim(-6, 6)
        ax.set_ylim(-1.5, 6.5)
        ax.axhline(0, color=GRID_COLOR, lw=1, ls="--")
        ax.axvline(0, color=GRID_COLOR, lw=1, ls="--")
        ax.set_xlabel("z (input)", fontsize=13, color=SUB)
        ax.set_ylabel("output", fontsize=13, color=SUB)
        ax.grid(True, alpha=0.2)

        if "sigmoid" in phases_done:
            ax.plot(z, sigmoid, color=ACCENT, lw=3, label="Sigmoid σ(z)")
            # Tracing dot at z=1
            zp = 1.0
            sp = 1 / (1 + np.exp(-zp))
            ax.plot(zp, sp, "o", color=ACCENT, markersize=10, zorder=5)
            ax.text(zp + 0.4, sp + 0.3, f"σ({zp}) = {sp:.2f}",
                    fontsize=12, color=ACCENT, fontweight="bold")

        if "relu" in phases_done:
            ax.plot(z, relu, color=GREEN, lw=3, label="ReLU(z)", ls="--")
            zp = 2.0
            rp = max(0, zp)
            ax.plot(zp, rp, "s", color=GREEN, markersize=10, zorder=5)
            ax.text(zp + 0.4, rp + 0.3, f"ReLU({zp}) = {rp:.0f}",
                    fontsize=12, color=GREEN, fontweight="bold")

        if "compare" in phases_done:
            ax.text(-0.5, 4.5,
                    "Sigmoid = confidence 0 to 1\n"
                    "ReLU = ignore negatives,\n"
                    "          pass positives",
                    fontsize=13, color=TEXT, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.4", facecolor="lightyellow",
                              edgecolor=ORANGE, alpha=0.9),
                    va="top")

        ax.legend(fontsize=13, loc="upper left")

        # Formula bar
        fig.text(0.65, 0.06,
                 "σ(z) = 1/(1+e⁻ᶻ)          ReLU(z) = max(0, z)",
                 fontsize=14, color=TEXT, ha="center",
                 bbox=dict(boxstyle="round,pad=0.3", facecolor=PANEL_BG,
                           edgecolor=ACCENT))

        frames.append(fig_to_pil(fig))
        durs.append(2000)

    save_gif(frames, durs, "nn_basics_slide04_activation.gif")


# =====================================================================
# SLIDE 5 — GIF: Layers: Organizing Neurons
# =====================================================================
def make_slide5():
    frames, durs = [], []
    phases = ["input", "hidden", "output", "connections", "highlight"]

    for pi, phase_up_to in enumerate(phases):
        phases_done = phases[:pi + 1]
        fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

        fig.text(0.5, 0.95, "Layers: Organizing Neurons",
                 fontsize=32, fontweight="bold", color=TEXT, ha="center")
        fig.text(0.5, 0.895,
                 "Neurons are grouped into layers that process information step by step",
                 fontsize=17, color=SUB, ha="center", style="italic")

        draw_info_panel(fig, [
            (9.0, "Layer Types", 17, ACCENT, "bold"),
            (7.8, "Input layer:", 14, ACCENT, "bold"),
            (7.0, "receives raw data", 13, TEXT, "normal"),
            (5.7, "Hidden layers:", 14, PURPLE, "bold"),
            (4.9, "learn patterns", 13, TEXT, "normal"),
            (3.6, "Output layer:", 14, GREEN, "bold"),
            (2.8, "gives the answer", 13, TEXT, "normal"),
            (1.5, "More layers = deeper", 12, SUB, "normal"),
            (0.8, "= more complex patterns", 12, SUB, "normal"),
        ])

        ax = fig.add_axes([0.35, 0.12, 0.62, 0.74])
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        ax.axis("off")

        layer_sizes = [4, 6, 6, 3]
        n_layers = len(layer_sizes)
        x_positions = np.linspace(1.5, 8.5, n_layers)

        # Compute all node positions
        all_positions = []
        for li, (ns, x) in enumerate(zip(layer_sizes, x_positions)):
            ys = np.linspace(2.0, 8.5, ns)
            all_positions.append([(x, y) for y in ys])

        show_layers = {"input": 1, "hidden": 3, "output": 4,
                       "connections": 4, "highlight": 4}
        n_show = show_layers[phase_up_to]

        # Draw connections first
        if "connections" in phases_done:
            for li in range(min(n_show, n_layers) - 1):
                for x1, y1 in all_positions[li]:
                    for x2, y2 in all_positions[li + 1]:
                        ax.plot([x1, x2], [y1, y2], color=GRID_COLOR,
                                lw=0.5, alpha=0.3, zorder=1)

        # Highlight path
        if "highlight" in phases_done:
            path = [all_positions[0][1], all_positions[1][3],
                    all_positions[2][2], all_positions[3][1]]
            for i in range(len(path) - 1):
                ax.plot([path[i][0], path[i + 1][0]],
                        [path[i][1], path[i + 1][1]],
                        color=ACCENT2, lw=3, alpha=0.9, zorder=2)
            for px, py in path:
                ax.plot(px, py, "o", color=ACCENT2, markersize=14, zorder=6)

        # Draw nodes
        colors_list = [ACCENT, PURPLE, PURPLE, GREEN]
        labels = ["Input", "Hidden 1", "Hidden 2", "Output"]
        for li in range(min(n_show, n_layers)):
            for x, y in all_positions[li]:
                circ = Circle((x, y), 0.28, facecolor="white",
                              edgecolor=colors_list[li], lw=2, zorder=4)
                ax.add_patch(circ)
            ax.text(x_positions[li], 1.0, labels[li], fontsize=12,
                    ha="center", color=colors_list[li], fontweight="bold")

        if "highlight" in phases_done:
            ax.text(5.0, 0.3, "One path through the network (highlighted in red)",
                    fontsize=12, ha="center", color=ACCENT2, fontweight="bold")

        frames.append(fig_to_pil(fig))
        durs.append(2000)

    save_gif(frames, durs, "nn_basics_slide05_layers.gif")


# =====================================================================
# SLIDE 6 — GIF: MNIST: 784 Inputs, 10 Outputs
# =====================================================================
def make_slide6():
    digit_img = make_synthetic_digit(5)
    frames, durs = [], []
    phases = ["digit", "flatten", "network", "output"]

    for pi, phase_up_to in enumerate(phases):
        phases_done = phases[:pi + 1]
        fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

        fig.text(0.5, 0.95, "MNIST: 784 Inputs, 10 Outputs",
                 fontsize=32, fontweight="bold", color=TEXT, ha="center")
        fig.text(0.5, 0.895,
                 "How a neural network reads and classifies handwritten digits",
                 fontsize=17, color=SUB, ha="center", style="italic")

        draw_info_panel(fig, [
            (9.0, "The Setup", 17, ACCENT, "bold"),
            (7.6, "Input: 28×28 image", 13, TEXT, "normal"),
            (6.9, "= 784 pixel values", 13, TEXT, "normal"),
            (5.5, "Output: 10 neurons,", 13, TEXT, "normal"),
            (4.8, "one per digit (0–9)", 13, TEXT, "normal"),
            (3.4, "Highest activation", 13, TEXT, "normal"),
            (2.7, "= network's guess", 13, GREEN, "bold"),
        ])

        ax = fig.add_axes([0.35, 0.12, 0.62, 0.74])
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        ax.axis("off")

        if "digit" in phases_done and "flatten" not in phases_done:
            # Just show the digit image centered
            ax_img = fig.add_axes([0.50, 0.25, 0.25, 0.55])
            ax_img.imshow(digit_img, cmap="gray_r", vmin=0, vmax=1)
            ax_img.set_title("Digit \"5\"", fontsize=16, color=TEXT,
                             fontweight="bold")
            ax_img.axis("off")

        if "flatten" in phases_done and "network" not in phases_done:
            # Digit + arrow + flattened strip
            ax_img = fig.add_axes([0.36, 0.25, 0.12, 0.45])
            ax_img.imshow(digit_img, cmap="gray_r", vmin=0, vmax=1)
            ax_img.set_title("28×28", fontsize=11, color=TEXT)
            ax_img.axis("off")

            ax.annotate("", xy=(4.5, 5.0), xytext=(3.0, 5.0),
                        arrowprops=dict(arrowstyle="->", color=ACCENT, lw=2))
            ax.text(3.75, 5.6, "flatten", fontsize=12, color=SUB, ha="center")

            # Vertical bar representing 784 values
            ax.add_patch(FancyBboxPatch((4.8, 1.5), 0.6, 7.0,
                                        boxstyle="round,pad=0.1",
                                        facecolor=PANEL_BG, edgecolor=ACCENT, lw=1.5))
            ax.text(5.1, 8.8, "784", fontsize=12, ha="center", color=ACCENT,
                    fontweight="bold")
            for i, v in enumerate([0.0, 0.1, 0.8, 0.9, 0.7]):
                y = 7.5 - i * 1.2
                ax.text(5.1, y, f"{v:.1f}", fontsize=10, ha="center",
                        color=TEXT, fontfamily="monospace")
            ax.text(5.1, 2.0, "...", fontsize=14, ha="center", color=SUB)

        if "network" in phases_done and "output" not in phases_done:
            # Compact network representation
            ax_img = fig.add_axes([0.35, 0.30, 0.08, 0.35])
            ax_img.imshow(digit_img, cmap="gray_r", vmin=0, vmax=1)
            ax_img.axis("off")

            # Draw compact network
            layers_x = [3.0, 5.0, 7.0]
            layers_n = [6, 5, 5]
            for li, (lx, ln) in enumerate(zip(layers_x, layers_n)):
                ys = np.linspace(2.5, 7.5, ln)
                col = [ACCENT, PURPLE, GREEN][li]
                for y in ys:
                    circ = Circle((lx, y), 0.2, facecolor="white",
                                  edgecolor=col, lw=1.5, zorder=3)
                    ax.add_patch(circ)
                ax.text(lx, 7.5 + 0.8, ["784\ninput", "hidden", "10\noutput"][li],
                        fontsize=10, ha="center", color=col, fontweight="bold")

            # Connections
            for li in range(len(layers_x) - 1):
                ys1 = np.linspace(2.5, 7.5, layers_n[li])
                ys2 = np.linspace(2.5, 7.5, layers_n[li + 1])
                for y1 in ys1:
                    for y2 in ys2:
                        ax.plot([layers_x[li], layers_x[li + 1]], [y1, y2],
                                color=GRID_COLOR, lw=0.3, alpha=0.3)

        if "output" in phases_done:
            # Full pipeline with output bar chart
            ax_img = fig.add_axes([0.35, 0.32, 0.06, 0.30])
            ax_img.imshow(digit_img, cmap="gray_r", vmin=0, vmax=1)
            ax_img.axis("off")

            # Mini network
            layers_x = [2.5, 4.5]
            for li, lx in enumerate(layers_x):
                ys = np.linspace(3.5, 7.0, 4)
                col = [ACCENT, PURPLE][li]
                for y in ys:
                    circ = Circle((lx, y), 0.18, facecolor="white",
                                  edgecolor=col, lw=1, zorder=3)
                    ax.add_patch(circ)

            # Output bar chart
            ax_bar = fig.add_axes([0.68, 0.18, 0.28, 0.60])
            probs = [0.01, 0.02, 0.03, 0.01, 0.05, 0.82, 0.02, 0.01, 0.02, 0.01]
            colors_bar = [GRID_COLOR] * 10
            colors_bar[5] = GREEN
            ax_bar.barh(range(10), probs, color=colors_bar, edgecolor="white")
            ax_bar.set_yticks(range(10))
            ax_bar.set_yticklabels([str(i) for i in range(10)], fontsize=12)
            ax_bar.set_xlabel("Confidence", fontsize=12, color=SUB)
            ax_bar.set_title("Network says: 5!", fontsize=14,
                             color=GREEN, fontweight="bold")
            ax_bar.invert_yaxis()
            ax_bar.set_xlim(0, 1.0)

            ax.annotate("", xy=(6.0, 5.0), xytext=(5.0, 5.0),
                        arrowprops=dict(arrowstyle="->", color=GREEN, lw=2))

        frames.append(fig_to_pil(fig))
        durs.append(2000)

    save_gif(frames, durs, "nn_basics_slide06_mnist_setup.gif")


# =====================================================================
# SLIDE 7 — GIF: How a Neuron "Votes" on a Digit
# =====================================================================
def make_slide7():
    digit_img = make_synthetic_digit(3)
    frames, durs = [], []
    phases = ["input", "weights", "product", "result"]

    # Create a synthetic weight heatmap that looks like "3"
    weight_template = make_synthetic_digit(3)
    # Make weights: positive where digit is, negative elsewhere
    weights = weight_template * 2.0 - 0.5  # range: -0.5 to 1.5

    for pi, phase_up_to in enumerate(phases):
        phases_done = phases[:pi + 1]
        fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

        fig.text(0.5, 0.95, "How a Neuron \"Votes\" on a Digit",
                 fontsize=32, fontweight="bold", color=TEXT, ha="center")
        fig.text(0.5, 0.895,
                 "Each output neuron has learned a \"template\" for its digit",
                 fontsize=17, color=SUB, ha="center", style="italic")

        draw_info_panel(fig, [
            (9.0, "The Process", 17, ACCENT, "bold"),
            (7.6, "1. Input digit image", 13, TEXT, "normal"),
            (6.5, "2. Weight heatmap:", 13, TEXT, "normal"),
            (5.8, "   red=positive (match)", 12, ACCENT2, "normal"),
            (5.1, "   blue=negative (no)", 12, ACCENT, "normal"),
            (3.8, "3. Multiply pixel by", 13, TEXT, "normal"),
            (3.1, "   weight, sum up", 13, TEXT, "normal"),
            (1.8, "4. High sum = match!", 13, GREEN, "bold"),
        ])

        if "input" in phases_done:
            ax1 = fig.add_axes([0.36, 0.25, 0.14, 0.45])
            ax1.imshow(digit_img, cmap="gray_r", vmin=0, vmax=1)
            ax1.set_title("Input: \"3\"", fontsize=12, color=TEXT, fontweight="bold")
            ax1.axis("off")

        if "weights" in phases_done:
            ax2 = fig.add_axes([0.53, 0.25, 0.14, 0.45])
            ax2.imshow(weights, cmap="RdBu_r", vmin=-1, vmax=1.5)
            ax2.set_title("Weights for \"3\"", fontsize=12, color=TEXT, fontweight="bold")
            ax2.axis("off")

            if "product" not in phases_done:
                fig.text(0.51, 0.48, "×", fontsize=24, ha="center",
                         va="center", color=ORANGE, fontweight="bold")

        if "product" in phases_done:
            fig.text(0.51, 0.48, "×", fontsize=24, ha="center",
                     va="center", color=ORANGE, fontweight="bold")

            product = digit_img * weights
            ax3 = fig.add_axes([0.70, 0.25, 0.14, 0.45])
            ax3.imshow(product, cmap="RdBu_r", vmin=-0.5, vmax=1.0)
            ax3.set_title("Product", fontsize=12, color=TEXT, fontweight="bold")
            ax3.axis("off")

            fig.text(0.68, 0.48, "=", fontsize=24, ha="center",
                     va="center", color=TEXT, fontweight="bold")

        if "result" in phases_done:
            product = digit_img * weights
            total = product.sum()
            sig = 1 / (1 + np.exp(-total / 50))  # Scale for sigmoid

            fig.text(0.88, 0.45,
                     f"Sum = {total:.1f}\nσ → {sig:.2f}",
                     fontsize=16, ha="center", va="center",
                     color=GREEN, fontweight="bold",
                     bbox=dict(boxstyle="round,pad=0.4", facecolor="lightyellow",
                               edgecolor=GREEN, lw=2))
            fig.text(0.88, 0.30,
                     "Probably\na 3!",
                     fontsize=18, ha="center", va="center",
                     color=GREEN, fontweight="bold")

        frames.append(fig_to_pil(fig))
        durs.append(2000)

    save_gif(frames, durs, "nn_basics_slide07_neuron_votes.gif")


# =====================================================================
# SLIDE 8 — GIF: Weights as a Template
# =====================================================================
def make_slide8():
    frames, durs = [], []
    phases = ["templates", "highlight"]

    # Generate templates for all 10 digits
    templates = [make_synthetic_digit(d) for d in range(10)]
    digit_7 = make_synthetic_digit(7)

    for pi, phase_up_to in enumerate(phases):
        phases_done = phases[:pi + 1]
        fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

        fig.text(0.5, 0.95, "Weights as a Template",
                 fontsize=32, fontweight="bold", color=TEXT, ha="center")
        fig.text(0.5, 0.895,
                 "Each output neuron's weights form a pattern — a template for its digit",
                 fontsize=17, color=SUB, ha="center", style="italic")

        draw_info_panel(fig, [
            (9.0, "Template Matching", 17, ACCENT, "bold"),
            (7.6, "Each output neuron", 13, TEXT, "normal"),
            (6.9, "has 784 weights", 13, TEXT, "normal"),
            (5.5, "These weights form", 13, TEXT, "normal"),
            (4.8, "a \"template\" that", 13, TEXT, "normal"),
            (4.1, "looks like its digit", 13, TEXT, "normal"),
            (2.7, "Best match wins!", 14, GREEN, "bold"),
        ])

        if "templates" in phases_done:
            # Show 2x5 grid of templates
            for i in range(10):
                row, col = i // 5, i % 5
                x0 = 0.36 + col * 0.12
                y0 = 0.48 - row * 0.32
                ax_t = fig.add_axes([x0, y0, 0.10, 0.28])
                # Convert to "weight" look
                wt = templates[i] * 2.0 - 0.5
                ax_t.imshow(wt, cmap="RdBu_r", vmin=-1, vmax=1.5)
                ax_t.set_title(f"Digit {i}", fontsize=10, color=TEXT)
                ax_t.axis("off")

                if "highlight" in phases_done and i == 7:
                    for spine in ax_t.spines.values():
                        spine.set_visible(True)
                        spine.set_color(GREEN)
                        spine.set_linewidth(4)
                    ax_t.set_title(f"Digit 7 ✓", fontsize=11,
                                   color=GREEN, fontweight="bold")

        if "highlight" in phases_done:
            # Show input digit 7
            fig.text(0.65, 0.06,
                     "Input \"7\" matches template for digit 7 best → Network says 7!",
                     fontsize=14, color=GREEN, ha="center", fontweight="bold",
                     bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow",
                               edgecolor=GREEN))

        frames.append(fig_to_pil(fig))
        durs.append(2000)

    save_gif(frames, durs, "nn_basics_slide08_weights_template.gif")


# =====================================================================
# SLIDE 9 — GIF: The Forward Pass
# =====================================================================
def make_slide9():
    frames, durs = [], []
    phases = ["input_light", "hidden1", "hidden2", "output"]

    for pi, phase_up_to in enumerate(phases):
        phases_done = phases[:pi + 1]
        fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

        fig.text(0.5, 0.95, "The Forward Pass: Pixels to Prediction",
                 fontsize=32, fontweight="bold", color=TEXT, ha="center")
        fig.text(0.5, 0.895,
                 "Data flows left to right through the network, layer by layer",
                 fontsize=17, color=SUB, ha="center", style="italic")

        draw_info_panel(fig, [
            (9.0, "At Each Layer", 17, ACCENT, "bold"),
            (7.6, "1. Multiply inputs", 13, TEXT, "normal"),
            (6.9, "   by weights", 13, TEXT, "normal"),
            (5.7, "2. Add bias", 13, TEXT, "normal"),
            (4.5, "3. Apply activation", 13, TEXT, "normal"),
            (3.3, "4. Pass to next layer", 13, TEXT, "normal"),
            (1.8, "Repeat until output!", 14, GREEN, "bold"),
        ])

        ax = fig.add_axes([0.35, 0.14, 0.62, 0.70])
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        ax.axis("off")

        layer_sizes = [5, 6, 6, 4]
        layer_labels = ["Input\n(784)", "Hidden 1\n(128)", "Hidden 2\n(64)", "Output\n(10)"]
        x_positions = np.linspace(1.5, 8.5, 4)
        layer_colors = [ACCENT, PURPLE, PURPLE, GREEN]

        phase_to_layer = {"input_light": 0, "hidden1": 1, "hidden2": 2, "output": 3}
        active_up_to = phase_to_layer[phase_up_to]

        all_positions = []
        for li, (ns, x) in enumerate(zip(layer_sizes, x_positions)):
            ys = np.linspace(2.0, 8.5, ns)
            all_positions.append([(x, y) for y in ys])

        # Draw connections
        for li in range(3):
            for x1, y1 in all_positions[li]:
                for x2, y2 in all_positions[li + 1]:
                    alpha = 0.4 if li < active_up_to else 0.1
                    color = ORANGE if li < active_up_to else GRID_COLOR
                    ax.plot([x1, x2], [y1, y2], color=color,
                            lw=0.5, alpha=alpha, zorder=1)

        # Draw nodes
        for li in range(4):
            for x, y in all_positions[li]:
                is_active = li <= active_up_to
                fc = layer_colors[li] if is_active else "white"
                ec = layer_colors[li]
                alpha = 1.0 if is_active else 0.3
                circ = Circle((x, y), 0.25, facecolor=fc if is_active else "white",
                              edgecolor=ec, lw=2, alpha=alpha, zorder=4)
                ax.add_patch(circ)
            ax.text(x_positions[li], 1.0, layer_labels[li], fontsize=10,
                    ha="center", color=layer_colors[li], fontweight="bold",
                    alpha=1.0 if li <= active_up_to else 0.3)

        # Pulse arrow
        if active_up_to > 0:
            ax.annotate("", xy=(x_positions[active_up_to] - 0.3, 9.3),
                        xytext=(x_positions[active_up_to - 1] + 0.3, 9.3),
                        arrowprops=dict(arrowstyle="->", color=ORANGE,
                                        lw=3, connectionstyle="arc3,rad=0"))
            ax.text((x_positions[active_up_to] + x_positions[active_up_to - 1]) / 2,
                    9.7, "multiply, add bias, squish",
                    fontsize=10, ha="center", color=ORANGE, fontweight="bold")

        if "output" in phases_done:
            # Mini bar chart
            ax_bar = fig.add_axes([0.88, 0.25, 0.08, 0.45])
            probs = [0.01, 0.02, 0.03, 0.01, 0.05, 0.82, 0.02, 0.01, 0.02, 0.01]
            colors_bar = [GRID_COLOR] * 10
            colors_bar[5] = GREEN
            ax_bar.barh(range(10), probs, color=colors_bar)
            ax_bar.set_yticks(range(10))
            ax_bar.set_yticklabels([str(i) for i in range(10)], fontsize=8)
            ax_bar.invert_yaxis()
            ax_bar.set_xlim(0, 1)
            ax_bar.set_title("Prediction", fontsize=10, color=GREEN, fontweight="bold")

        # Formula bar
        formula = r"$a^{(L)}$ = σ( $W^{(L)}$ $a^{(L-1)}$ + $b^{(L)}$ )"
        english = "At each layer: multiply, add bias, squish. Repeat."
        fig.text(0.65, 0.06, f"{formula}     {english}",
                 fontsize=13, color=TEXT, ha="center",
                 bbox=dict(boxstyle="round,pad=0.3", facecolor=PANEL_BG,
                           edgecolor=ACCENT))

        frames.append(fig_to_pil(fig))
        durs.append(2000)

    save_gif(frames, durs, "nn_basics_slide09_forward_pass.gif")


# =====================================================================
# SLIDE 10 — PNG: Neural Network Vocabulary
# =====================================================================
def make_slide10():
    fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

    fig.text(0.5, 0.95, "Neural Network Vocabulary",
             fontsize=32, fontweight="bold", color=TEXT, ha="center")
    fig.text(0.5, 0.895,
             "Key terms you need to know",
             fontsize=17, color=SUB, ha="center", style="italic")

    terms = [
        ("Neuron", "A tiny function that multiplies,\nadds, and squishes"),
        ("Weight", "How much each input matters\n(learned during training)"),
        ("Bias", "An extra knob the neuron can\nadjust (also learned)"),
        ("Activation", "The squishing function\n(sigmoid or ReLU)"),
        ("Layer", "A group of neurons that\nprocess data together"),
        ("Forward Pass", "Data flowing left→right\nthrough all layers"),
        ("Parameter", "Any weight or bias the\nnetwork learns"),
        ("MNIST", "Classic dataset: 70,000\nhandwritten digit images"),
    ]

    cols, rows = 4, 2
    for idx, (term, defn) in enumerate(terms):
        col = idx % cols
        row = idx // cols
        x = 0.04 + col * 0.24
        y = 0.55 - row * 0.38

        # Card background
        ax_card = fig.add_axes([x, y, 0.22, 0.32])
        ax_card.set_xlim(0, 10)
        ax_card.set_ylim(0, 10)
        ax_card.axis("off")
        ax_card.add_patch(FancyBboxPatch((0.2, 0.2), 9.6, 9.6,
                                         boxstyle="round,pad=0.5",
                                         facecolor=PANEL_BG,
                                         edgecolor=ACCENT, lw=1.5))
        ax_card.text(5, 8.0, term, fontsize=14, fontweight="bold",
                     color=ACCENT, ha="center", va="center")
        ax_card.text(5, 4.0, defn, fontsize=10, color=TEXT,
                     ha="center", va="center", linespacing=1.4)

    save_png(fig, "nn_basics_slide10_summary.png")


# =====================================================================
# Main
# =====================================================================
if __name__ == "__main__":
    print("Generating Neural Network Basics slides...")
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
