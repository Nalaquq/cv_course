"""
Generate a GIF slide explaining Softmax for neural networks.
Matches the style of generate_nn_basics_slides.py (slide 4 – activation functions).

Output: demo_photos/nn_basics_slide_softmax.gif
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

# ── Style (same as nn_basics slides) ────────────────────────────────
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

CLASS_COLORS = [ACCENT, GREEN, ACCENT2, ORANGE, PURPLE]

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


def softmax(z):
    e = np.exp(z - np.max(z))
    return e / e.sum()


# =====================================================================
# SOFTMAX SLIDE — GIF
# =====================================================================
def make_softmax_slide():
    frames, durs = [], []
    phases = ["raw_scores", "exp", "normalize", "bar_chart",
               "sigmoid_link", "plotted"]

    # Example: output-layer logits for 5 classes
    class_names = ["Cat", "Dog", "Bird", "Fish", "Frog"]
    raw_scores = np.array([2.0, 1.0, 0.1, -1.0, 3.0])
    probs = softmax(raw_scores)
    exp_vals = np.exp(raw_scores - np.max(raw_scores))
    exp_sum = exp_vals.sum()

    # Row spacing for 5 classes
    row_gap = 1.3
    top_y = 7.8

    for pi, phase_up_to in enumerate(phases):
        phases_done = phases[:pi + 1]
        fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

        # ── Title ──
        fig.text(0.5, 0.95, "Softmax: Turning Scores into Probabilities",
                 fontsize=32, fontweight="bold", color=TEXT, ha="center")
        fig.text(0.5, 0.895,
                 "The final activation that makes outputs sum to 1",
                 fontsize=17, color=SUB, ha="center", style="italic")

        # ── Info panel ──
        draw_info_panel(fig, [
            (9.0, "Why Softmax?", 17, ACCENT, "bold"),
            (7.8, "Raw output scores", 13, TEXT, "normal"),
            (7.1, "can be any number", 13, TEXT, "normal"),
            (5.9, "Softmax converts", 13, ACCENT, "bold"),
            (5.2, "them to probabilities", 13, TEXT, "normal"),
            (4.5, "(all positive, sum = 1)", 13, TEXT, "normal"),
            (3.3, "Bigger score →", 13, GREEN, "bold"),
            (2.6, "bigger probability", 13, TEXT, "normal"),
            (1.4, "Used in the output", 12, SUB, "normal"),
            (0.7, "layer for classification", 12, SUB, "normal"),
        ])

        # ── Main content area ──
        ax = fig.add_axes([0.36, 0.14, 0.60, 0.72])
        ax.set_xlim(0, 12)
        ax.set_ylim(0, 10)
        ax.axis("off")

        n = len(class_names)

        # ── Phases 1-3: Table build-up (raw → exp → probabilities) ──
        if "raw_scores" in phases_done and "bar_chart" not in phases_done:

            # Column headers — single row, well-separated
            ax.text(2.0, 9.4, "Logits",
                    fontsize=14, ha="center", color=TEXT, fontweight="bold")
            if "exp" in phases_done:
                ax.text(6.2, 9.4, "Exponentiate",
                        fontsize=14, ha="center", color=ACCENT, fontweight="bold")
            if "normalize" in phases_done:
                ax.text(10.2, 9.4, "Probability",
                        fontsize=14, ha="center", color=GREEN, fontweight="bold")

            for i in range(n):
                y = top_y - i * row_gap
                c = CLASS_COLORS[i]

                # Column 1: raw scores
                ax.add_patch(FancyBboxPatch((0.5, y - 0.35), 3.0, 0.7,
                             boxstyle="round,pad=0.15",
                             facecolor="white", edgecolor=c, lw=2))
                ax.text(2.0, y, f"{class_names[i]}: {raw_scores[i]:+.1f}",
                        fontsize=13, ha="center", va="center",
                        color=c, fontweight="bold")

                # Column 2: e^z values
                if "exp" in phases_done:
                    ax.annotate("", xy=(4.6, y), xytext=(3.7, y),
                                arrowprops=dict(arrowstyle="->",
                                                color=GRID_COLOR, lw=1.5))
                    ax.add_patch(FancyBboxPatch((4.6, y - 0.35), 3.2, 0.7,
                                 boxstyle="round,pad=0.15",
                                 facecolor="white", edgecolor=c, lw=2))
                    ax.text(6.2, y,
                            f"e^{raw_scores[i]:+.1f} = {exp_vals[i]:.2f}",
                            fontsize=12, ha="center", va="center",
                            color=c, fontweight="bold", fontfamily="monospace")

                # Column 3: probabilities
                if "normalize" in phases_done:
                    ax.annotate("", xy=(9.0, y), xytext=(8.0, y),
                                arrowprops=dict(arrowstyle="->",
                                                color=GRID_COLOR, lw=1.5))
                    ax.add_patch(FancyBboxPatch((9.0, y - 0.35), 2.4, 0.7,
                                 boxstyle="round,pad=0.15",
                                 facecolor="white", edgecolor=c, lw=2))
                    ax.text(10.2, y, f"{probs[i]:.1%}",
                            fontsize=13, ha="center", va="center",
                            color=c, fontweight="bold")

            # Sum box below exp column
            if "exp" in phases_done:
                sum_y = top_y - n * row_gap + 0.2
                ax.text(6.2, sum_y, f"Sum = {exp_sum:.2f}",
                        fontsize=13, ha="center", color=TEXT, fontweight="bold",
                        bbox=dict(boxstyle="round,pad=0.3",
                                  facecolor="lightyellow", edgecolor=ORANGE))

        # ── Phase 4: Bar chart ──
        if "bar_chart" in phases_done and "sigmoid_link" not in phases_done:
            ax.text(6.0, 9.4, "Probability distribution (sums to 100%)",
                    fontsize=15, ha="center", color=TEXT, fontweight="bold")

            bar_max_w = 7.0
            for i in range(n):
                y = top_y - i * row_gap
                c = CLASS_COLORS[i]
                w = probs[i] * bar_max_w
                ax.add_patch(FancyBboxPatch((2.0, y - 0.3), max(w, 0.15), 0.6,
                             boxstyle="round,pad=0.1",
                             facecolor=c, edgecolor=c, alpha=0.75))
                ax.text(1.7, y, class_names[i], fontsize=13, ha="right",
                        va="center", color=c, fontweight="bold")
                ax.text(2.0 + w + 0.3, y, f"{probs[i]:.1%}",
                        fontsize=13, ha="left", va="center",
                        color=c, fontweight="bold")

            # Checkmark on winner
            winner = np.argmax(probs)
            yw = top_y - winner * row_gap
            ax.text(10.5, yw, "predicted!",
                    fontsize=15, ha="center", va="center",
                    color=CLASS_COLORS[winner], fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.3",
                              facecolor="lightyellow", edgecolor=CLASS_COLORS[winner]))

            ax.text(6.0, 0.5,
                    "The network picks the class with the highest probability",
                    fontsize=13, ha="center", color=SUB, style="italic")

        # ── Phase 5: Sigmoid ↔ Softmax connection ──
        if "sigmoid_link" in phases_done and "plotted" not in phases_done:
            ax.text(6.0, 9.4, "Sigmoid and Softmax: Same idea!",
                    fontsize=16, ha="center", color=TEXT, fontweight="bold")

            # --- Left side: Sigmoid (2-class) ---
            ax.text(3.0, 8.6, "Sigmoid (2 classes)",
                    fontsize=14, ha="center", color=ACCENT, fontweight="bold")

            ax.text(3.0, 7.7,
                    "σ(z) =   e^z\n       --------\n       e^z + e^0",
                    fontsize=12, ha="center", va="center", color=TEXT,
                    fontfamily="monospace",
                    bbox=dict(boxstyle="round,pad=0.5", facecolor=PANEL_BG,
                              edgecolor=ACCENT, lw=1.5))

            sig_names = ["Cat", "Not Cat"]
            sig_colors = [ACCENT, ACCENT2]
            z_val = 1.5
            sig_p = 1.0 / (1.0 + np.exp(-z_val))
            sig_probs = [sig_p, 1.0 - sig_p]

            ax.text(3.0, 6.4, f"z = {z_val}", fontsize=12, ha="center",
                    color=SUB, fontfamily="monospace")
            for j in range(2):
                y = 5.7 - j * 0.7
                w = sig_probs[j] * 4.0
                ax.add_patch(FancyBboxPatch((1.0, y - 0.22), max(w, 0.1), 0.44,
                             boxstyle="round,pad=0.08",
                             facecolor=sig_colors[j], edgecolor=sig_colors[j],
                             alpha=0.75))
                ax.text(0.7, y, sig_names[j], fontsize=11, ha="right",
                        va="center", color=sig_colors[j], fontweight="bold")
                ax.text(1.0 + w + 0.2, y, f"{sig_probs[j]:.1%}",
                        fontsize=11, ha="left", va="center",
                        color=sig_colors[j], fontweight="bold")

            ax.text(3.0, 4.0, "Binary: Yes or No",
                    fontsize=11, ha="center", color=SUB, style="italic")

            # --- Divider ---
            ax.plot([6.0, 6.0], [3.5, 8.8], color=GRID_COLOR, lw=2, ls="--")
            ax.text(6.0, 2.8, "=", fontsize=28, ha="center", va="center",
                    color=ORANGE, fontweight="bold")
            ax.text(6.0, 2.1, "Same idea,\nmore classes!",
                    fontsize=11, ha="center", va="center",
                    color=ORANGE, fontweight="bold")

            # --- Right side: Softmax (5-class) ---
            ax.text(9.0, 8.6, "Softmax (many classes)",
                    fontsize=14, ha="center", color=GREEN, fontweight="bold")

            ax.text(9.0, 7.7,
                    "s(zᵢ) =    e^zᵢ\n        ----------\n        Σⱼ e^zʲ",
                    fontsize=12, ha="center", va="center", color=TEXT,
                    fontfamily="monospace",
                    bbox=dict(boxstyle="round,pad=0.5", facecolor=PANEL_BG,
                              edgecolor=GREEN, lw=1.5))

            ax.text(9.0, 6.4, "z = [2, 1, 0.1, -1, 3]", fontsize=11,
                    ha="center", color=SUB, fontfamily="monospace")
            bar_w = 3.5
            for j in range(n):
                y = 5.8 - j * 0.48
                c = CLASS_COLORS[j]
                w = probs[j] * bar_w
                ax.add_patch(FancyBboxPatch((7.3, y - 0.15), max(w, 0.08), 0.30,
                             boxstyle="round,pad=0.06",
                             facecolor=c, edgecolor=c, alpha=0.75))
                ax.text(7.0, y, class_names[j], fontsize=10, ha="right",
                        va="center", color=c, fontweight="bold")
                ax.text(7.3 + w + 0.15, y, f"{probs[j]:.1%}",
                        fontsize=10, ha="left", va="center",
                        color=c, fontweight="bold")

            ax.text(9.0, 3.2, "Multi-class: pick one of many",
                    fontsize=11, ha="center", color=SUB, style="italic")

            # Bottom takeaway
            ax.text(6.0, 1.2,
                    "Both exponentiate & normalize — "
                    "sigmoid is just softmax with 2 choices!",
                    fontsize=13, ha="center", va="center",
                    color=TEXT, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.4",
                              facecolor="lightyellow", edgecolor=ORANGE,
                              alpha=0.9))

        # ── Phase 6: Classes plotted on the eˆz curve ──
        if "plotted" in phases_done:
            # Remove the box-diagram axes, use a real plot axes instead
            ax.set_visible(False)

            # Left plot: e^z curve with class scores as dots
            ax_curve = fig.add_axes([0.37, 0.22, 0.28, 0.60])
            z_line = np.linspace(-2.0, 4.0, 200)
            ez_line = np.exp(z_line)
            ax_curve.plot(z_line, ez_line, color=GRID_COLOR, lw=2.5,
                          zorder=1, label="e$^z$")
            ax_curve.fill_between(z_line, ez_line, alpha=0.05, color=ACCENT)

            # Plot each class as a dot on the curve
            ez_vals = np.exp(raw_scores)
            # Sort by score for clean label placement
            order = np.argsort(raw_scores)
            label_offsets = {
                "Fish": (-0.3, 2.5),
                "Bird": (-0.3, 2.0),
                "Dog":  (-0.3, 2.0),
                "Cat":  (-0.3, 2.5),
                "Frog": (-0.8, -3.0),
            }
            for j in order:
                c = CLASS_COLORS[j]
                ax_curve.plot(raw_scores[j], ez_vals[j], "o",
                              color=c, markersize=12, zorder=5,
                              markeredgecolor="white", markeredgewidth=1.5)
                # Dashed line from x-axis up to dot
                ax_curve.plot([raw_scores[j], raw_scores[j]],
                              [0, ez_vals[j]],
                              color=c, lw=1.2, ls="--", alpha=0.5, zorder=2)
                dx, dy = label_offsets[class_names[j]]
                ax_curve.annotate(
                    f"{class_names[j]}\nz={raw_scores[j]:+.1f}",
                    xy=(raw_scores[j], ez_vals[j]),
                    xytext=(raw_scores[j] + dx, ez_vals[j] + dy),
                    fontsize=9, fontweight="bold", color=c,
                    ha="center", va="bottom",
                    arrowprops=dict(arrowstyle="->", color=c, lw=1.2),
                    zorder=6)

            ax_curve.set_xlabel("Score (z)", fontsize=12, color=SUB)
            ax_curve.set_ylabel("e$^z$  (before normalizing)", fontsize=12,
                                color=SUB)
            ax_curve.set_title("Step 1: Exponentiate scores",
                               fontsize=13, fontweight="bold", color=TEXT,
                               pad=8)
            ax_curve.set_xlim(-2.0, 4.0)
            ax_curve.set_ylim(-1, 25)
            ax_curve.grid(True, alpha=0.2)
            ax_curve.axhline(0, color=GRID_COLOR, lw=0.8)
            ax_curve.axvline(0, color=GRID_COLOR, lw=0.8)

            # Arrow between the two plots
            fig.text(0.665, 0.50, "÷ sum\n=",
                     fontsize=16, ha="center", va="center",
                     color=ORANGE, fontweight="bold")

            # Right plot: probability bar chart
            ax_bar = fig.add_axes([0.72, 0.22, 0.24, 0.60])
            bar_order = np.arange(n)
            bar_heights = probs
            bars = ax_bar.barh(bar_order, bar_heights, color=CLASS_COLORS,
                               edgecolor="white", linewidth=1.5, height=0.6,
                               alpha=0.8)
            ax_bar.set_yticks(bar_order)
            ax_bar.set_yticklabels(class_names, fontsize=11, fontweight="bold")
            for j in range(n):
                ax_bar.get_yticklabels()[j].set_color(CLASS_COLORS[j])
            ax_bar.set_xlabel("Probability", fontsize=12, color=SUB)
            ax_bar.set_title("Step 2: Normalize to %",
                             fontsize=13, fontweight="bold", color=TEXT,
                             pad=8)
            ax_bar.set_xlim(0, 0.8)
            ax_bar.grid(True, axis="x", alpha=0.2)
            # Probability labels on bars
            for j in range(n):
                ax_bar.text(probs[j] + 0.02, j, f"{probs[j]:.1%}",
                            fontsize=11, va="center", color=CLASS_COLORS[j],
                            fontweight="bold")
            ax_bar.invert_yaxis()

        # ── Formula bar ──
        fig.text(0.65, 0.05,
                 "softmax(zᵢ) = eᶻⁱ / Σⱼ eᶻʲ          "
                 "All outputs ∈ (0,1) and sum to 1",
                 fontsize=14, color=TEXT, ha="center",
                 bbox=dict(boxstyle="round,pad=0.3", facecolor=PANEL_BG,
                           edgecolor=ACCENT))

        frames.append(fig_to_pil(fig))
        durs.append(4000)

    save_gif(frames, durs, "nn_basics_slide_softmax.gif")


# =====================================================================
# Main
# =====================================================================
if __name__ == "__main__":
    print("Generating Softmax slide...")
    make_softmax_slide()
    print("Done!")
