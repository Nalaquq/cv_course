"""
Generate slides + GIFs explaining Backpropagation for non-experts.
Uses chain rule with plain-English breakdowns. MNIST running example.

Slides:
  1. PNG  — Backpropagation: Which Way to Nudge
  2. GIF  — Three Ways to Change a Neuron's Output
  3. GIF  — A Simple Chain: One Neuron Per Layer
  4. GIF  — The Chain Rule: Multiply the Steps
  5. GIF  — Computing Each Piece
  6. GIF  — Forward Pass: Values Left to Right
  7. GIF  — Backward Pass: Blame Flows Right to Left
  8. GIF  — Multiple Neurons: Same Idea, More Paths
  9. GIF  — One Training Step on MNIST
 10. PNG  — Backpropagation Demystified
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle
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
    """Render digit d into a 28x28 numpy array."""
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


def _draw_chain_node(ax, x, y, label, color=ACCENT, r=0.45):
    circ = Circle((x, y), r, facecolor="white", edgecolor=color, lw=2.5, zorder=4)
    ax.add_patch(circ)
    ax.text(x, y, label, fontsize=13, ha="center", va="center",
            color=color, fontweight="bold", zorder=5)


# =====================================================================
# SLIDE 1 — PNG: Backpropagation Title
# =====================================================================
def make_slide1():
    fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

    fig.text(0.5, 0.95, "Backpropagation: Which Way to Nudge",
             fontsize=32, fontweight="bold", color=TEXT, ha="center")
    fig.text(0.5, 0.895,
             "We can measure error and go downhill — but HOW do we compute the gradient?",
             fontsize=17, color=SUB, ha="center", style="italic")

    draw_info_panel(fig, [
        (9.0, "The Challenge", 17, ACCENT, "bold"),
        (7.6, "We know:", 14, TEXT, "bold"),
        (6.6, "• How to measure error", 13, TEXT, "normal"),
        (5.9, "• Go downhill = good", 13, TEXT, "normal"),
        (4.5, "We need:", 14, ACCENT2, "bold"),
        (3.5, "• The gradient for", 13, TEXT, "normal"),
        (2.8, "  EVERY weight", 13, ACCENT2, "bold"),
        (1.5, "Answer: backprop!", 14, GREEN, "bold"),
    ])

    # Right: network with backward arrows
    ax = fig.add_axes([0.35, 0.12, 0.62, 0.74])
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")

    # Simple 3-layer network
    layers_x = [2, 5, 8]
    layers_n = [3, 4, 2]
    layer_labels = ["Input", "Hidden", "Output"]
    layer_colors = [ACCENT, PURPLE, GREEN]

    all_pos = []
    for li, (lx, ln) in enumerate(zip(layers_x, layers_n)):
        ys = np.linspace(3, 8, ln)
        all_pos.append([(lx, y) for y in ys])
        for y in ys:
            circ = Circle((lx, y), 0.3, facecolor="white",
                          edgecolor=layer_colors[li], lw=2, zorder=4)
            ax.add_patch(circ)
        ax.text(lx, 2.0, layer_labels[li], fontsize=12, ha="center",
                color=layer_colors[li], fontweight="bold")

    # Forward connections
    for li in range(2):
        for x1, y1 in all_pos[li]:
            for x2, y2 in all_pos[li + 1]:
                ax.plot([x1, x2], [y1, y2], color=GRID_COLOR, lw=0.5, alpha=0.3)

    # Backward red arrows
    for li in range(1, 3):
        x_from = layers_x[li]
        x_to = layers_x[li - 1]
        y_mid = 5.5
        ax.annotate("", xy=(x_to + 0.4, y_mid + 1.5),
                    xytext=(x_from - 0.4, y_mid + 1.5),
                    arrowprops=dict(arrowstyle="->", color=ACCENT2,
                                    lw=3, connectionstyle="arc3,rad=0.15"))

    ax.text(5, 8.5, "\"Blame flows backward\"", fontsize=16, ha="center",
            color=ACCENT2, fontweight="bold", style="italic",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                      edgecolor=ACCENT2, lw=1.5))

    save_png(fig, "backprop_slide01_title.png")


# =====================================================================
# SLIDE 2 — GIF: Three Ways to Change a Neuron's Output
# =====================================================================
def make_slide2():
    frames, durs = [], []
    phases = ["neuron", "nudge_bias", "nudge_weight", "nudge_input"]

    for pi, phase_up_to in enumerate(phases):
        phases_done = phases[:pi + 1]
        fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

        fig.text(0.5, 0.95, "Three Ways to Change a Neuron's Output",
                 fontsize=32, fontweight="bold", color=TEXT, ha="center")
        fig.text(0.5, 0.895,
                 "Understanding what levers we can pull",
                 fontsize=17, color=SUB, ha="center", style="italic")

        draw_info_panel(fig, [
            (9.0, "Three Levers", 17, ACCENT, "bold"),
            (7.6, "1. Change the bias", 13, PURPLE, "bold"),
            (6.9, "   (direct knob)", 13, TEXT, "normal"),
            (5.5, "2. Change a weight", 13, ORANGE, "bold"),
            (4.8, "   (proportional to", 13, TEXT, "normal"),
            (4.1, "   its input)", 13, TEXT, "normal"),
            (2.7, "3. Change the input", 13, ACCENT2, "bold"),
            (2.0, "   (= send signal", 13, TEXT, "normal"),
            (1.3, "   backward!)", 13, ACCENT2, "bold"),
        ])

        ax = fig.add_axes([0.35, 0.14, 0.62, 0.72])
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        ax.axis("off")

        # Draw neuron
        nx, ny = 5.5, 5.0
        circ = Circle((nx, ny), 1.0, facecolor="white",
                       edgecolor=ACCENT, lw=3, zorder=4)
        ax.add_patch(circ)
        ax.text(nx, ny, "σ(z)", fontsize=16, ha="center", va="center",
                color=ACCENT, fontweight="bold", zorder=5)

        # Inputs
        for i, (y, lbl) in enumerate([(7.5, "$x_1$"), (5.0, "$x_2$"), (2.5, "$x_3$")]):
            ax.annotate("", xy=(nx - 1.0, ny + (y - ny) * 0.3),
                        xytext=(2.0, y),
                        arrowprops=dict(arrowstyle="->", color=ACCENT, lw=1.5))
            ax.text(1.3, y, lbl, fontsize=14, ha="center", va="center",
                    color=TEXT, fontweight="bold")

        # Output
        ax.annotate("", xy=(8.5, ny), xytext=(nx + 1.0, ny),
                    arrowprops=dict(arrowstyle="->", color=GREEN, lw=2))
        ax.text(9.0, ny, "output", fontsize=13, ha="center", color=GREEN,
                fontweight="bold")

        if "nudge_bias" in phases_done:
            ax.text(nx, ny - 1.8, "Bias ↑ → Output ↑", fontsize=14,
                    ha="center", color=PURPLE, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                              edgecolor=PURPLE, lw=2))

        if "nudge_weight" in phases_done:
            ax.text(3.5, 8.5, "Weight ↑ → Output ↑\n(by amount × input)",
                    fontsize=13, ha="center", color=ORANGE, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow",
                              edgecolor=ORANGE, lw=2))

        if "nudge_input" in phases_done:
            ax.annotate("", xy=(2.5, 1.5), xytext=(nx - 0.8, ny - 0.8),
                        arrowprops=dict(arrowstyle="->", color=ACCENT2,
                                        lw=3, connectionstyle="arc3,rad=0.2"))
            ax.text(3.5, 1.0,
                    "Change input = send signal backward!\n"
                    "(This is the key to backprop)",
                    fontsize=13, ha="center", color=ACCENT2, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                              edgecolor=ACCENT2, lw=2))

        frames.append(fig_to_pil(fig))
        durs.append(2000)

    save_gif(frames, durs, "backprop_slide02_nudge_intuition.gif")


# =====================================================================
# SLIDE 3 — GIF: A Simple Chain
# =====================================================================
def make_slide3():
    frames, durs = [], []
    phases = ["chain", "labels", "highlight"]

    for pi, phase_up_to in enumerate(phases):
        phases_done = phases[:pi + 1]
        fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

        fig.text(0.5, 0.95, "A Simple Chain: One Neuron Per Layer",
                 fontsize=32, fontweight="bold", color=TEXT, ha="center")
        fig.text(0.5, 0.895,
                 "The simplest network to understand backpropagation",
                 fontsize=17, color=SUB, ha="center", style="italic")

        draw_info_panel(fig, [
            (9.0, "Simplified Network", 17, ACCENT, "bold"),
            (7.6, "3 neurons in a chain:", 13, TEXT, "normal"),
            (6.6, "a⁰ → a¹ → a²", 14, ACCENT, "bold"),
            (5.2, "Each arrow has:", 13, TEXT, "normal"),
            (4.5, "z = w·a + b", 14, ORANGE, "bold"),
            (3.5, "a = σ(z)", 14, PURPLE, "bold"),
            (2.0, "How does changing", 13, TEXT, "normal"),
            (1.3, "w¹ affect the cost?", 13, ACCENT2, "bold"),
        ])

        ax = fig.add_axes([0.35, 0.14, 0.62, 0.72])
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        ax.axis("off")

        # Three nodes
        nodes = [(2, 5, "a⁰"), (5, 5, "a¹"), (8, 5, "a²")]
        node_colors = [ACCENT, PURPLE, GREEN]

        for (x, y, lbl), col in zip(nodes, node_colors):
            _draw_chain_node(ax, x, y, lbl, col, r=0.6)

        # Arrows between nodes
        for i in range(2):
            x1, y1 = nodes[i][0], nodes[i][1]
            x2, y2 = nodes[i + 1][0], nodes[i + 1][1]
            ax.annotate("", xy=(x2 - 0.6, y2), xytext=(x1 + 0.6, y1),
                        arrowprops=dict(arrowstyle="->", color=TEXT, lw=2.5))

        if "labels" in phases_done:
            # Labels on arrows
            ax.text(3.5, 6.2, "z¹ = w¹·a⁰ + b¹", fontsize=13,
                    ha="center", color=ORANGE, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.2", facecolor="lightyellow",
                              edgecolor=ORANGE))
            ax.text(3.5, 3.5, "a¹ = σ(z¹)", fontsize=13,
                    ha="center", color=PURPLE, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.2", facecolor="white",
                              edgecolor=PURPLE))

            ax.text(6.5, 6.2, "z² = w²·a¹ + b²", fontsize=13,
                    ha="center", color=ORANGE, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.2", facecolor="lightyellow",
                              edgecolor=ORANGE))
            ax.text(6.5, 3.5, "a² = σ(z²)", fontsize=13,
                    ha="center", color=PURPLE, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.2", facecolor="white",
                              edgecolor=PURPLE))

        if "highlight" in phases_done:
            # Cost node
            ax.add_patch(FancyBboxPatch((8.8, 7.5), 1.0, 0.8,
                                        boxstyle="round,pad=0.1",
                                        facecolor="white", edgecolor=ACCENT2, lw=2))
            ax.text(9.3, 7.9, "Cost C", fontsize=12, ha="center",
                    color=ACCENT2, fontweight="bold")
            ax.annotate("", xy=(9.3, 7.5), xytext=(8.3, 5.6),
                        arrowprops=dict(arrowstyle="->", color=ACCENT2, lw=2))

            # Highlight dependency path
            ax.text(5, 2.0,
                    "w¹ affects z¹ → affects a¹ → affects z² → affects a² → affects C",
                    fontsize=13, ha="center", color=ACCENT2, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                              edgecolor=ACCENT2, lw=1.5))

        frames.append(fig_to_pil(fig))
        durs.append(2000)

    save_gif(frames, durs, "backprop_slide03_simple_chain.gif")


# =====================================================================
# SLIDE 4 — GIF: The Chain Rule
# =====================================================================
def make_slide4():
    frames, durs = [], []
    phases = ["gears", "formula", "english"]

    for pi, phase_up_to in enumerate(phases):
        phases_done = phases[:pi + 1]
        fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

        fig.text(0.5, 0.95, "The Chain Rule: Multiply the Steps",
                 fontsize=32, fontweight="bold", color=TEXT, ha="center")
        fig.text(0.5, 0.895,
                 "Each link in the chain contributes a factor",
                 fontsize=17, color=SUB, ha="center", style="italic")

        draw_info_panel(fig, [
            (9.0, "Gear Analogy", 17, ACCENT, "bold"),
            (7.6, "Gear A turns 3× for", 13, TEXT, "normal"),
            (6.9, "every turn of B", 13, TEXT, "normal"),
            (5.7, "Gear B turns 2× for", 13, TEXT, "normal"),
            (5.0, "every turn of C", 13, TEXT, "normal"),
            (3.6, "A turns 3×2 = 6×", 13, GREEN, "bold"),
            (2.9, "for every turn of C", 13, TEXT, "normal"),
            (1.5, "= Multiply the ratios!", 14, ACCENT2, "bold"),
        ])

        ax = fig.add_axes([0.35, 0.14, 0.62, 0.72])
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        ax.axis("off")

        if "gears" in phases_done:
            # Gear circles
            gears = [(2.0, 7.5, "3×", ACCENT), (5.0, 7.5, "2×", PURPLE),
                     (8.0, 7.5, "= 6×", GREEN)]
            for gx, gy, gtxt, gc in gears:
                circ = Circle((gx, gy), 0.7, facecolor="white",
                              edgecolor=gc, lw=3, zorder=3)
                ax.add_patch(circ)
                ax.text(gx, gy, gtxt, fontsize=16, ha="center", va="center",
                        color=gc, fontweight="bold", zorder=4)

            # Arrows between gears
            for i in range(2):
                ax.annotate("", xy=(gears[i + 1][0] - 0.7, 7.5),
                            xytext=(gears[i][0] + 0.7, 7.5),
                            arrowprops=dict(arrowstyle="->", color=TEXT, lw=2))

        if "formula" in phases_done:
            # Chain rule formula
            parts = [
                ("∂C/∂w¹", ACCENT2),
                (" = ", TEXT),
                ("∂z¹/∂w¹", ACCENT),
                (" × ", TEXT),
                ("∂a¹/∂z¹", PURPLE),
                (" × ", TEXT),
                ("∂z²/∂a¹", ORANGE),
                (" × ", TEXT),
                ("∂a²/∂z²", PURPLE),
                (" × ", TEXT),
                ("∂C/∂a²", ACCENT2),
            ]
            x_pos = 0.8
            for txt, col in parts:
                ax.text(x_pos, 4.5, txt, fontsize=14, ha="left", va="center",
                        color=col, fontweight="bold")
                x_pos += len(txt) * 0.28

        if "english" in phases_done:
            # English labels
            labels = [
                (1.3, "input\nvalue"),
                (3.3, "sigmoid\nslope"),
                (5.3, "next\nweight"),
                (7.0, "sigmoid\nslope"),
                (8.7, "cost\nslope"),
            ]
            for lx, ltxt in labels:
                ax.text(lx, 2.5, ltxt, fontsize=11, ha="center", va="center",
                        color=SUB, fontweight="bold",
                        bbox=dict(boxstyle="round,pad=0.2", facecolor=PANEL_BG,
                                  edgecolor=GRID_COLOR))
                ax.annotate("", xy=(lx, 3.8), xytext=(lx, 3.2),
                            arrowprops=dict(arrowstyle="->", color=GRID_COLOR, lw=1))

        frames.append(fig_to_pil(fig))
        durs.append(2000)

    save_gif(frames, durs, "backprop_slide04_chain_rule.gif")


# =====================================================================
# SLIDE 5 — GIF: Computing Each Piece
# =====================================================================
def make_slide5():
    frames, durs = [], []
    phases = ["given", "forward", "factors", "multiply"]

    # Given values
    a0 = 0.8
    w1, b1 = 0.5, 0.1
    w2, b2 = -0.3, 0.2

    # Forward computations
    z1 = w1 * a0 + b1  # 0.5
    a1 = 1 / (1 + np.exp(-z1))  # ~0.622
    z2 = w2 * a1 + b2  # ~0.013
    a2 = 1 / (1 + np.exp(-z2))  # ~0.503
    target = 1.0
    cost = (a2 - target) ** 2  # ~0.247

    # Chain rule factors
    dC_da2 = 2 * (a2 - target)  # ~-0.994
    da2_dz2 = a2 * (1 - a2)  # ~0.250
    dz2_da1 = w2  # -0.3
    da1_dz1 = a1 * (1 - a1)  # ~0.235
    dz1_dw1 = a0  # 0.8
    gradient = dz1_dw1 * da1_dz1 * dz2_da1 * da2_dz2 * dC_da2

    for pi, phase_up_to in enumerate(phases):
        phases_done = phases[:pi + 1]
        fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

        fig.text(0.5, 0.95, "Computing Each Piece",
                 fontsize=32, fontweight="bold", color=TEXT, ha="center")
        fig.text(0.5, 0.895,
                 "A worked numerical example with actual numbers",
                 fontsize=17, color=SUB, ha="center", style="italic")

        draw_info_panel(fig, [
            (9.0, "Given Values", 17, ACCENT, "bold"),
            (7.8, f"a⁰ = {a0}", 13, TEXT, "normal"),
            (7.0, f"w¹ = {w1}, b¹ = {b1}", 13, TEXT, "normal"),
            (6.2, f"w² = {w2}, b² = {b2}", 13, TEXT, "normal"),
            (5.0, f"target = {target}", 13, GREEN, "bold"),
            (3.5, "Question:", 14, ACCENT2, "bold"),
            (2.7, "∂C/∂w¹ = ?", 14, ACCENT2, "bold"),
        ])

        ax = fig.add_axes([0.35, 0.14, 0.62, 0.72])
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        ax.axis("off")

        if "given" in phases_done and "forward" not in phases_done:
            ax.text(5, 7, "Given:\n"
                    f"a⁰ = {a0},  w¹ = {w1},  b¹ = {b1}\n"
                    f"w² = {w2},  b² = {b2},  target = {target}",
                    fontsize=16, ha="center", va="center", color=TEXT,
                    fontweight="bold", linespacing=1.8,
                    bbox=dict(boxstyle="round,pad=0.5", facecolor=PANEL_BG,
                              edgecolor=ACCENT))

        if "forward" in phases_done:
            computations = [
                f"z¹ = w¹·a⁰ + b¹ = {w1}×{a0} + {b1} = {z1:.2f}",
                f"a¹ = σ(z¹) = σ({z1:.2f}) = {a1:.3f}",
                f"z² = w²·a¹ + b² = {w2}×{a1:.3f} + {b2} = {z2:.3f}",
                f"a² = σ(z²) = σ({z2:.3f}) = {a2:.3f}",
                f"C = (a² − target)² = ({a2:.3f} − 1)² = {cost:.3f}",
            ]
            for i, comp in enumerate(computations):
                y = 8.5 - i * 1.3
                col = [ORANGE, PURPLE, ORANGE, PURPLE, ACCENT2][i]
                ax.text(5, y, comp, fontsize=13, ha="center", va="center",
                        color=col, fontweight="bold",
                        bbox=dict(boxstyle="round,pad=0.2", facecolor="white",
                                  edgecolor=col, alpha=0.8))

        if "factors" in phases_done:
            factors = [
                (f"∂z¹/∂w¹ = a⁰ = {dz1_dw1:.1f}", ACCENT, "input value"),
                (f"∂a¹/∂z¹ = σ'(z¹) = {da1_dz1:.3f}", PURPLE, "sigmoid slope"),
                (f"∂z²/∂a¹ = w² = {dz2_da1:.1f}", ORANGE, "next weight"),
                (f"∂a²/∂z² = σ'(z²) = {da2_dz2:.3f}", PURPLE, "sigmoid slope"),
                (f"∂C/∂a² = 2(a²−y) = {dC_da2:.3f}", ACCENT2, "cost slope"),
            ]
            for i, (ftxt, col, eng) in enumerate(factors):
                y = 8.5 - i * 1.3
                ax.text(3.5, y, ftxt, fontsize=12, ha="center", va="center",
                        color=col, fontweight="bold")
                ax.text(7.5, y, eng, fontsize=11, ha="center", va="center",
                        color=SUB, fontweight="bold",
                        bbox=dict(boxstyle="round,pad=0.15", facecolor=PANEL_BG,
                                  edgecolor=GRID_COLOR))

        if "multiply" in phases_done:
            ax.text(5, 1.5,
                    f"∂C/∂w¹ = {dz1_dw1:.1f} × {da1_dz1:.3f} × {dz2_da1:.1f} "
                    f"× {da2_dz2:.3f} × {dC_da2:.3f} = {gradient:.4f}",
                    fontsize=14, ha="center", va="center",
                    color=GREEN, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.4", facecolor="lightyellow",
                              edgecolor=GREEN, lw=2))
            nudge_dir = "+" if gradient < 0 else "−"
            ax.text(5, 0.5, f"Nudge w¹ by {nudge_dir}{abs(gradient):.4f}",
                    fontsize=14, ha="center", color=GREEN, fontweight="bold")

        frames.append(fig_to_pil(fig))
        durs.append(2000)

    save_gif(frames, durs, "backprop_slide05_chain_pieces.gif")


# =====================================================================
# SLIDE 6 — GIF: Forward Pass: Values Left to Right
# =====================================================================
def make_slide6():
    frames, durs = [], []
    a0 = 0.8
    w1, b1 = 0.5, 0.1
    w2, b2 = -0.3, 0.2

    z1 = w1 * a0 + b1
    a1 = 1 / (1 + np.exp(-z1))
    z2 = w2 * a1 + b2
    a2 = 1 / (1 + np.exp(-z2))
    cost = (a2 - 1.0) ** 2

    phases = ["a0", "z1", "a1", "z2", "a2", "cost"]
    values = {
        "a0": ("a⁰", a0), "z1": ("z¹", z1), "a1": ("a¹", a1),
        "z2": ("z²", z2), "a2": ("a²", a2), "cost": ("C", cost)
    }
    positions = {"a0": 1.5, "z1": 3.0, "a1": 4.5, "z2": 6.0, "a2": 7.5, "cost": 9.0}
    colors = {"a0": ACCENT, "z1": ORANGE, "a1": PURPLE,
              "z2": ORANGE, "a2": PURPLE, "cost": ACCENT2}

    for pi, phase_up_to in enumerate(phases):
        phases_done = phases[:pi + 1]
        fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

        fig.text(0.5, 0.95, "Forward Pass: Values Left to Right",
                 fontsize=32, fontweight="bold", color=TEXT, ha="center")
        fig.text(0.5, 0.895,
                 "Computing each value one step at a time",
                 fontsize=17, color=SUB, ha="center", style="italic")

        draw_info_panel(fig, [
            (9.0, "Forward Pass", 17, ACCENT, "bold"),
            (7.6, "Compute values", 13, TEXT, "normal"),
            (6.9, "left to right:", 13, TEXT, "normal"),
            (5.5, "a⁰ → z¹ → a¹", 14, ACCENT, "bold"),
            (4.5, "→ z² → a² → C", 14, ACCENT, "bold"),
            (3.0, "Each step uses the", 13, TEXT, "normal"),
            (2.3, "previous value", 13, TEXT, "normal"),
        ])

        ax = fig.add_axes([0.35, 0.14, 0.62, 0.72])
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        ax.axis("off")

        for p in phases:
            x = positions[p]
            col = colors[p]
            lbl, val = values[p]

            if p in phases_done:
                _draw_chain_node(ax, x, 5.5, lbl, col, r=0.5)
                ax.text(x, 4.2, f"{val:.3f}", fontsize=12, ha="center",
                        color=col, fontweight="bold")
            else:
                _draw_chain_node(ax, x, 5.5, lbl, GRID_COLOR, r=0.5)

        # Arrows
        pos_list = list(positions.values())
        for i in range(len(pos_list) - 1):
            ax.annotate("", xy=(pos_list[i + 1] - 0.5, 5.5),
                        xytext=(pos_list[i] + 0.5, 5.5),
                        arrowprops=dict(arrowstyle="->", color=TEXT, lw=1.5))

        # Current computation label
        if phase_up_to == "z1":
            ax.text(3.0, 7.5, f"z¹ = w¹·a⁰ + b¹ = {w1}×{a0} + {b1} = {z1:.2f}",
                    fontsize=13, ha="center", color=ORANGE, fontweight="bold")
        elif phase_up_to == "a1":
            ax.text(4.5, 7.5, f"a¹ = σ({z1:.2f}) = {a1:.3f}",
                    fontsize=13, ha="center", color=PURPLE, fontweight="bold")
        elif phase_up_to == "z2":
            ax.text(6.0, 7.5, f"z² = {w2}×{a1:.3f} + {b2} = {z2:.3f}",
                    fontsize=13, ha="center", color=ORANGE, fontweight="bold")
        elif phase_up_to == "a2":
            ax.text(7.5, 7.5, f"a² = σ({z2:.3f}) = {a2:.3f}",
                    fontsize=13, ha="center", color=PURPLE, fontweight="bold")
        elif phase_up_to == "cost":
            ax.text(9.0, 7.5, f"C = ({a2:.3f} − 1)² = {cost:.3f}",
                    fontsize=13, ha="center", color=ACCENT2, fontweight="bold")

        frames.append(fig_to_pil(fig))
        durs.append(2000)

    save_gif(frames, durs, "backprop_slide06_forward_pass.gif")


# =====================================================================
# SLIDE 7 — GIF: Backward Pass
# =====================================================================
def make_slide7():
    frames, durs = [], []
    a0 = 0.8
    w1, b1 = 0.5, 0.1
    w2, b2 = -0.3, 0.2

    z1 = w1 * a0 + b1
    a1 = 1 / (1 + np.exp(-z1))
    z2 = w2 * a1 + b2
    a2 = 1 / (1 + np.exp(-z2))

    dC_da2 = 2 * (a2 - 1.0)
    da2_dz2 = a2 * (1 - a2)
    dC_dz2 = dC_da2 * da2_dz2
    dC_dw2 = dC_dz2 * a1
    dC_da1 = dC_dz2 * w2
    da1_dz1 = a1 * (1 - a1)
    dC_dz1 = dC_da1 * da1_dz1
    dC_dw1 = dC_dz1 * a0

    phases = ["start_cost", "to_z2", "branch_w2", "to_a1", "to_z1", "branch_w1"]

    for pi, phase_up_to in enumerate(phases):
        phases_done = phases[:pi + 1]
        fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

        fig.text(0.5, 0.95, "Backward Pass: Blame Flows Right to Left",
                 fontsize=32, fontweight="bold", color=TEXT, ha="center")
        fig.text(0.5, 0.895,
                 "Computing gradients by propagating backward through the chain",
                 fontsize=17, color=SUB, ha="center", style="italic")

        draw_info_panel(fig, [
            (9.0, "Backward Pass", 17, ACCENT2, "bold"),
            (7.6, "Start at Cost →", 13, TEXT, "normal"),
            (6.9, "work backward", 13, TEXT, "normal"),
            (5.5, "At each step:", 13, TEXT, "normal"),
            (4.8, "multiply by local", 13, TEXT, "normal"),
            (4.1, "derivative", 13, TEXT, "normal"),
            (2.7, "Branch: update the", 13, TEXT, "normal"),
            (2.0, "weight at each layer", 13, GREEN, "bold"),
        ])

        ax = fig.add_axes([0.35, 0.14, 0.62, 0.72])
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        ax.axis("off")

        # Chain nodes
        nodes = [("a⁰", 1.5, ACCENT), ("z¹", 3.0, ORANGE), ("a¹", 4.5, PURPLE),
                 ("z²", 6.0, ORANGE), ("a²", 7.5, PURPLE), ("C", 9.0, ACCENT2)]

        for lbl, x, col in nodes:
            is_active = False
            if "start_cost" in phases_done and x >= 9.0:
                is_active = True
            if "to_z2" in phases_done and x >= 6.0:
                is_active = True
            if "to_a1" in phases_done and x >= 4.5:
                is_active = True
            if "to_z1" in phases_done and x >= 3.0:
                is_active = True
            if "branch_w1" in phases_done and x >= 1.5:
                is_active = True

            node_col = ACCENT2 if is_active else GRID_COLOR
            _draw_chain_node(ax, x, 5.5, lbl, node_col, r=0.5)

        # Backward arrows (red)
        backward_arrows = [
            ("to_z2", 9.0, 7.5),
            ("to_a1", 7.5, 6.0),   # via z2
            ("to_a1", 6.0, 4.5),
            ("to_z1", 4.5, 3.0),
            ("branch_w1", 3.0, 1.5),
        ]
        for phase, x_from, x_to in backward_arrows:
            if phase in phases_done:
                ax.annotate("", xy=(x_to + 0.5, 5.5), xytext=(x_from - 0.5, 5.5),
                            arrowprops=dict(arrowstyle="<-", color=ACCENT2,
                                            lw=2.5))

        # Numerical values
        if "start_cost" in phases_done:
            ax.text(9.0, 7.2, f"∂C/∂a² = {dC_da2:.3f}", fontsize=11,
                    ha="center", color=ACCENT2, fontweight="bold")

        if "to_z2" in phases_done:
            ax.text(6.8, 7.2, f"×σ' = ×{da2_dz2:.3f}", fontsize=10,
                    ha="center", color=PURPLE, fontweight="bold")

        if "branch_w2" in phases_done:
            ax.text(6.0, 3.2, f"Update w²!\n∂C/∂w² = {dC_dw2:.4f}",
                    fontsize=11, ha="center", color=GREEN, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.2", facecolor="lightyellow",
                              edgecolor=GREEN, lw=1.5))
            ax.annotate("", xy=(6.0, 3.8), xytext=(6.0, 5.0),
                        arrowprops=dict(arrowstyle="->", color=GREEN, lw=2))

        if "to_a1" in phases_done:
            ax.text(5.2, 7.2, f"×w² = ×{w2}", fontsize=10,
                    ha="center", color=ORANGE, fontweight="bold")

        if "branch_w1" in phases_done:
            ax.text(3.0, 3.2, f"Update w¹!\n∂C/∂w¹ = {dC_dw1:.4f}",
                    fontsize=11, ha="center", color=GREEN, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.2", facecolor="lightyellow",
                              edgecolor=GREEN, lw=1.5))
            ax.annotate("", xy=(3.0, 3.8), xytext=(3.0, 5.0),
                        arrowprops=dict(arrowstyle="->", color=GREEN, lw=2))

        frames.append(fig_to_pil(fig))
        durs.append(2000)

    save_gif(frames, durs, "backprop_slide07_backward_pass.gif")


# =====================================================================
# SLIDE 8 — GIF: Multiple Neurons
# =====================================================================
def make_slide8():
    frames, durs = [], []
    phases = ["network", "single_path", "multi_path", "sum"]

    for pi, phase_up_to in enumerate(phases):
        phases_done = phases[:pi + 1]
        fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

        fig.text(0.5, 0.95, "Multiple Neurons: Same Idea, More Paths",
                 fontsize=32, fontweight="bold", color=TEXT, ha="center")
        fig.text(0.5, 0.895,
                 "When one activation feeds into multiple neurons, sum the blame",
                 fontsize=17, color=SUB, ha="center", style="italic")

        draw_info_panel(fig, [
            (9.0, "Multiple Paths", 17, ACCENT, "bold"),
            (7.6, "One weight has", 13, TEXT, "normal"),
            (6.9, "ONE path to cost", 13, TEXT, "normal"),
            (5.5, "One activation feeds", 13, TEXT, "normal"),
            (4.8, "MULTIPLE neurons", 13, ACCENT2, "bold"),
            (3.4, "Sum blame from", 13, TEXT, "normal"),
            (2.7, "all paths!", 14, GREEN, "bold"),
        ])

        ax = fig.add_axes([0.35, 0.14, 0.62, 0.72])
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        ax.axis("off")

        # 2-3-2 network
        l0 = [(2, 4), (2, 7)]
        l1 = [(5, 2.5), (5, 5.0), (5, 7.5)]
        l2 = [(8, 3.5), (8, 6.5)]

        all_layers = [l0, l1, l2]
        layer_colors = [ACCENT, PURPLE, GREEN]

        # Draw connections
        for li in range(2):
            for x1, y1 in all_layers[li]:
                for x2, y2 in all_layers[li + 1]:
                    ax.plot([x1, x2], [y1, y2], color=GRID_COLOR, lw=0.8, alpha=0.3)

        # Draw nodes
        for li, layer in enumerate(all_layers):
            for x, y in layer:
                circ = Circle((x, y), 0.35, facecolor="white",
                              edgecolor=layer_colors[li], lw=2.5, zorder=4)
                ax.add_patch(circ)

        if "single_path" in phases_done and "multi_path" not in phases_done:
            # Highlight single weight's path
            path = [(2, 7), (5, 7.5), (8, 6.5)]
            for i in range(len(path) - 1):
                ax.plot([path[i][0], path[i + 1][0]],
                        [path[i][1], path[i + 1][1]],
                        color=ORANGE, lw=4, alpha=0.8, zorder=3)
            ax.text(3.5, 8.8, "One weight → one path", fontsize=14,
                    ha="center", color=ORANGE, fontweight="bold")

        if "multi_path" in phases_done:
            # Highlight one activation going to all next-layer neurons
            src = l0[0]  # (2, 4)
            for dst in l1:
                ax.plot([src[0], dst[0]], [src[1], dst[1]],
                        color=ACCENT2, lw=3, alpha=0.8, zorder=3)
            ax.text(3.5, 1.0, "One activation → multiple paths", fontsize=14,
                    ha="center", color=ACCENT2, fontweight="bold")

        if "sum" in phases_done:
            fig.text(0.65, 0.06,
                     r"∂C/∂$a_j$ = Σ$_k$ $w_{jk}$ · ∂C/∂$z_k$"
                     "     \"Sum blame from all receiving neurons\"",
                     fontsize=14, color=TEXT, ha="center",
                     bbox=dict(boxstyle="round,pad=0.3", facecolor=PANEL_BG,
                               edgecolor=ACCENT))

        frames.append(fig_to_pil(fig))
        durs.append(2000)

    save_gif(frames, durs, "backprop_slide08_multi_neuron.gif")


# =====================================================================
# SLIDE 9 — GIF: One Training Step on MNIST
# =====================================================================
def make_slide9():
    digit_img = make_synthetic_digit(3)
    frames, durs = [], []
    phases = ["input", "forward", "cost", "backward", "update", "improved"]

    for pi, phase_up_to in enumerate(phases):
        phases_done = phases[:pi + 1]
        fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

        fig.text(0.5, 0.95, "One Training Step on MNIST",
                 fontsize=32, fontweight="bold", color=TEXT, ha="center")
        fig.text(0.5, 0.895,
                 "Watch one complete forward + backward + update cycle",
                 fontsize=17, color=SUB, ha="center", style="italic")

        draw_info_panel(fig, [
            (9.0, "One Step", 17, ACCENT, "bold"),
            (7.6, "1. Feed digit \"3\"", 13, TEXT, "normal"),
            (6.6, "2. Get prediction", 13, TEXT, "normal"),
            (5.6, "3. Measure cost", 13, ACCENT2, "bold"),
            (4.6, "4. Backpropagate", 13, ACCENT2, "bold"),
            (3.6, "5. Update weights", 13, GREEN, "bold"),
            (2.2, "After 1000 more", 12, SUB, "normal"),
            (1.5, "steps → accurate!", 13, GREEN, "bold"),
        ])

        ax = fig.add_axes([0.35, 0.14, 0.62, 0.72])
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        ax.axis("off")

        # Input digit
        ax_img = fig.add_axes([0.35, 0.42, 0.08, 0.25])
        ax_img.imshow(digit_img, cmap="gray_r", vmin=0, vmax=1)
        ax_img.set_title("\"3\"", fontsize=11, color=TEXT, fontweight="bold")
        ax_img.axis("off")

        # Mini network
        layers_x = [3, 5]
        for lx in layers_x:
            ys = np.linspace(3.5, 7, 3)
            col = PURPLE
            for y in ys:
                circ = Circle((lx, y), 0.2, facecolor="white",
                              edgecolor=col, lw=1, zorder=3)
                ax.add_patch(circ)

        if "forward" in phases_done and "backward" not in phases_done:
            ax.annotate("", xy=(5.5, 5.2), xytext=(3.5, 5.2),
                        arrowprops=dict(arrowstyle="->", color=ACCENT, lw=2))
            ax.text(4.5, 6.0, "Forward", fontsize=12, ha="center",
                    color=ACCENT, fontweight="bold")

            # Wrong output
            ax.text(6.5, 6.5, "Network says: 8", fontsize=14,
                    ha="center", color=ACCENT2, fontweight="bold")
            ax.text(6.5, 5.5, "Wrong!", fontsize=16,
                    ha="center", color=ACCENT2, fontweight="bold")

        if "cost" in phases_done and "backward" not in phases_done:
            ax.text(6.5, 4.0, "Cost = 1.42", fontsize=16,
                    ha="center", color=ACCENT2, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                              edgecolor=ACCENT2, lw=2))

        if "backward" in phases_done and "update" not in phases_done:
            ax.annotate("", xy=(3.0, 4.0), xytext=(5.5, 4.0),
                        arrowprops=dict(arrowstyle="->", color=ACCENT2, lw=3))
            ax.text(4.3, 3.2, "Backward\n(blame flows back)", fontsize=12,
                    ha="center", color=ACCENT2, fontweight="bold")

        if "update" in phases_done and "improved" not in phases_done:
            ax.text(4.0, 2.0, "Weights updated! Cost drops to 1.15",
                    fontsize=14, ha="center", color=GREEN, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow",
                              edgecolor=GREEN, lw=2))

        if "improved" in phases_done:
            ax.text(4.0, 8.5, "After 1000 more steps...", fontsize=14,
                    ha="center", color=SUB, fontweight="bold")

            # Correct output
            ax.text(6.5, 6.5, "Network says: 3", fontsize=14,
                    ha="center", color=GREEN, fontweight="bold")
            ax.text(6.5, 5.5, "Correct!", fontsize=16,
                    ha="center", color=GREEN, fontweight="bold")
            ax.text(6.5, 4.0, "Cost = 0.02", fontsize=16,
                    ha="center", color=GREEN, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow",
                              edgecolor=GREEN, lw=2))

        frames.append(fig_to_pil(fig))
        durs.append(2000)

    save_gif(frames, durs, "backprop_slide09_mnist_step.gif")


# =====================================================================
# SLIDE 10 — PNG: Backpropagation Demystified
# =====================================================================
def make_slide10():
    fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

    fig.text(0.5, 0.95, "Backpropagation Demystified",
             fontsize=32, fontweight="bold", color=TEXT, ha="center")
    fig.text(0.5, 0.895,
             "Four steps, repeated for every training example",
             fontsize=17, color=SUB, ha="center", style="italic")

    # 4 columns
    columns = [
        ("Forward Pass", "Feed input through\nall layers to get\nprediction", ACCENT, "→"),
        ("Compute Cost", "Compare output to\ncorrect answer.\nSquare the gaps.", ACCENT2, "→"),
        ("Backward Pass", "Use chain rule to\nfind gradient for\nevery weight", ORANGE, "→"),
        ("Update Weights", "Nudge each weight\nopposite to its\ngradient", GREEN, ""),
    ]

    for i, (title, desc, color, arrow) in enumerate(columns):
        x = 0.03 + i * 0.245
        ax = fig.add_axes([x, 0.35, 0.22, 0.45])
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        ax.axis("off")
        ax.add_patch(FancyBboxPatch((0.2, 0.2), 9.6, 9.6,
                                     boxstyle="round,pad=0.5",
                                     facecolor=PANEL_BG, edgecolor=color, lw=2))
        ax.text(5, 8.5, title, fontsize=14, ha="center", va="center",
                color=color, fontweight="bold")
        ax.text(5, 4.5, desc, fontsize=11, ha="center", va="center",
                color=TEXT, linespacing=1.5)

        if arrow and i < 3:
            fig.text(0.03 + (i + 1) * 0.245 - 0.01, 0.57, "→",
                     fontsize=30, ha="center", va="center", color=SUB)

    # Bottom: chain rule with English labels
    fig.text(0.5, 0.22,
             "Chain Rule: ∂C/∂w = ∂z/∂w × ∂a/∂z × ∂C/∂a",
             fontsize=16, ha="center", color=TEXT, fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.4", facecolor=PANEL_BG,
                       edgecolor=ACCENT))
    labels = ["input value", "activation slope", "cost sensitivity"]
    x_positions = [0.33, 0.50, 0.67]
    for x, lbl in zip(x_positions, labels):
        fig.text(x, 0.13, lbl, fontsize=12, ha="center", color=SUB,
                 fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.2", facecolor="white",
                           edgecolor=GRID_COLOR))
        fig.text(x, 0.17, "↑", fontsize=16, ha="center", color=GRID_COLOR)

    save_png(fig, "backprop_slide10_summary.png")


# =====================================================================
# Main
# =====================================================================
if __name__ == "__main__":
    print("Generating Backpropagation slides...")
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
