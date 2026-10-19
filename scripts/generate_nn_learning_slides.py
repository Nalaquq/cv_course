"""
Generate slides + GIFs explaining how neural networks learn.
Covers cost functions, gradient descent, SGD, and the training loop.

Slides:
  1. PNG  — How Does a Neural Network Learn?
  2. GIF  — The Cost Function: Measuring Mistakes
  3. GIF  — The Cost Landscape
  4. GIF  — Gradient Descent: Rolling Downhill
  5. GIF  — The Update Rule in Action
  6. GIF  — Learning Rate: Step Size Matters
  7. GIF  — Stochastic Gradient Descent
  8. GIF  — SGD in Action: Noisy but Fast
  9. GIF  — The Training Loop
 10. PNG  — The Learning Recipe
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle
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


# =====================================================================
# SLIDE 1 — PNG: How Does a Neural Network Learn?
# =====================================================================
def make_slide1():
    fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

    fig.text(0.5, 0.95, "How Does a Neural Network Learn?",
             fontsize=32, fontweight="bold", color=TEXT, ha="center")
    fig.text(0.5, 0.895,
             "Start random, measure error, adjust weights, repeat",
             fontsize=17, color=SUB, ha="center", style="italic")

    draw_info_panel(fig, [
        (9.0, "The Learning Loop", 17, ACCENT, "bold"),
        (7.6, "1. Start with random", 13, TEXT, "normal"),
        (6.9, "   weights", 13, TEXT, "normal"),
        (5.7, "2. Measure how wrong", 13, TEXT, "normal"),
        (5.0, "   the output is", 13, TEXT, "normal"),
        (3.8, "3. Adjust weights to", 13, TEXT, "normal"),
        (3.1, "   reduce error", 13, TEXT, "normal"),
        (1.8, "4. Repeat!", 14, GREEN, "bold"),
    ])

    # Before/after bar charts
    ax1 = fig.add_axes([0.36, 0.18, 0.28, 0.60])
    random_probs = [0.12, 0.08, 0.09, 0.11, 0.10, 0.10, 0.09, 0.11, 0.10, 0.10]
    ax1.barh(range(10), random_probs, color=ACCENT2, alpha=0.7)
    ax1.set_yticks(range(10))
    ax1.set_yticklabels([str(i) for i in range(10)], fontsize=11)
    ax1.set_title("Before Training (random)", fontsize=14,
                  color=ACCENT2, fontweight="bold")
    ax1.invert_yaxis()
    ax1.set_xlim(0, 1)
    ax1.set_xlabel("Confidence", fontsize=11, color=SUB)

    ax2 = fig.add_axes([0.68, 0.18, 0.28, 0.60])
    trained_probs = [0.01, 0.01, 0.02, 0.01, 0.02, 0.88, 0.02, 0.01, 0.01, 0.01]
    colors_bar = [GRID_COLOR] * 10
    colors_bar[5] = GREEN
    ax2.barh(range(10), trained_probs, color=colors_bar)
    ax2.set_yticks(range(10))
    ax2.set_yticklabels([str(i) for i in range(10)], fontsize=11)
    ax2.set_title("After Training", fontsize=14,
                  color=GREEN, fontweight="bold")
    ax2.invert_yaxis()
    ax2.set_xlim(0, 1)
    ax2.set_xlabel("Confidence", fontsize=11, color=SUB)

    fig.text(0.65, 0.82, "Input: digit \"5\"", fontsize=14, ha="center",
             color=TEXT, fontweight="bold")

    save_png(fig, "nn_learn_slide01_title.png")


# =====================================================================
# SLIDE 2 — GIF: The Cost Function
# =====================================================================
def make_slide2():
    frames, durs = [], []
    phases = ["bars", "target", "gaps", "squares"]

    output_vals = [0.1, 0.05, 0.15, 0.1, 0.05, 0.2, 0.1, 0.1, 0.1, 0.05]
    target_vals = [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]

    for pi, phase_up_to in enumerate(phases):
        phases_done = phases[:pi + 1]
        fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

        fig.text(0.5, 0.95, "The Cost Function: Measuring Mistakes",
                 fontsize=32, fontweight="bold", color=TEXT, ha="center")
        fig.text(0.5, 0.895,
                 "A single number that says how wrong the network is",
                 fontsize=17, color=SUB, ha="center", style="italic")

        draw_info_panel(fig, [
            (9.0, "Measuring Error", 17, ACCENT, "bold"),
            (7.6, "For each output:", 13, TEXT, "normal"),
            (6.6, "1. Compare to target", 13, TEXT, "normal"),
            (5.6, "2. Find the gap", 13, ACCENT2, "bold"),
            (4.6, "3. Square the gap", 13, TEXT, "normal"),
            (3.6, "4. Add all squares", 13, TEXT, "normal"),
            (2.2, "Smaller cost =", 13, TEXT, "normal"),
            (1.5, "better network!", 14, GREEN, "bold"),
        ])

        ax = fig.add_axes([0.38, 0.16, 0.58, 0.68])
        ax.set_xlim(-0.5, 9.5)

        if "bars" in phases_done:
            ax.bar(range(10), output_vals, color=ACCENT, alpha=0.7,
                   label="Network output")
            ax.set_xticks(range(10))
            ax.set_ylabel("Value", fontsize=12, color=SUB)
            ax.set_xlabel("Digit class", fontsize=12, color=SUB)

        if "target" in phases_done:
            ax.bar(range(10), target_vals, color=GREEN, alpha=0.3,
                   label="Target", width=0.4, align="edge")
            ax.legend(fontsize=11)

        if "gaps" in phases_done:
            for i in range(10):
                gap = abs(output_vals[i] - target_vals[i])
                if gap > 0.01:
                    y_bot = min(output_vals[i], target_vals[i])
                    ax.plot([i, i], [y_bot, y_bot + gap], color=ACCENT2,
                            lw=3, zorder=5)
                    ax.text(i + 0.15, y_bot + gap / 2, f"{gap:.2f}",
                            fontsize=9, color=ACCENT2, va="center")

        if "squares" in phases_done:
            squared_sum = sum((o - t) ** 2 for o, t in zip(output_vals, target_vals))
            ax.text(7, 0.8, f"C = Σ(gap²)\n= {squared_sum:.3f}",
                    fontsize=16, color=ACCENT2, fontweight="bold",
                    ha="center", va="center",
                    bbox=dict(boxstyle="round,pad=0.5", facecolor="white",
                              edgecolor=ACCENT2, lw=2))

        ax.set_ylim(0, 1.1)
        ax.grid(True, alpha=0.2)

        fig.text(0.65, 0.06,
                 r"C = Σ($a_i$ − $y_i$)²     \"Measure gaps, square them, add up.\"",
                 fontsize=14, color=TEXT, ha="center",
                 bbox=dict(boxstyle="round,pad=0.3", facecolor=PANEL_BG,
                           edgecolor=ACCENT))

        frames.append(fig_to_pil(fig))
        durs.append(2000)

    save_gif(frames, durs, "nn_learn_slide02_cost_function.gif")


# =====================================================================
# SLIDE 3 — GIF: The Cost Landscape
# =====================================================================
def make_slide3():
    frames, durs = [], []
    phases = ["surface", "ball", "arrow"]

    for pi, phase_up_to in enumerate(phases):
        phases_done = phases[:pi + 1]
        fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

        fig.text(0.5, 0.97, "The Cost Landscape",
                 fontsize=32, fontweight="bold", color=TEXT, ha="center")
        fig.text(0.5, 0.92,
                 "Imagine cost as a hilly surface — we want the lowest valley",
                 fontsize=17, color=SUB, ha="center", style="italic")

        draw_info_panel(fig, [
            (9.0, "The Landscape", 17, ACCENT, "bold"),
            (7.6, "Each point =", 13, TEXT, "normal"),
            (6.9, "a set of weights", 13, TEXT, "normal"),
            (5.7, "Height = cost", 13, ACCENT2, "bold"),
            (4.8, "(how wrong)", 13, TEXT, "normal"),
            (3.4, "Goal: find the", 13, TEXT, "normal"),
            (2.7, "lowest valley", 14, GREEN, "bold"),
        ])

        ax = fig.add_axes([0.38, 0.08, 0.58, 0.78], projection="3d")
        x = np.linspace(-3, 3, 50)
        y = np.linspace(-3, 3, 50)
        X, Y = np.meshgrid(x, y)
        Z = X ** 2 + Y ** 2

        if "surface" in phases_done:
            ax.plot_surface(X, Y, Z, cmap="coolwarm", alpha=0.7,
                            edgecolor="none")
            ax.set_xlabel("Weight 1", fontsize=10, color=SUB)
            ax.set_ylabel("Weight 2", fontsize=10, color=SUB)
            ax.set_zlabel("Cost", fontsize=10, color=SUB)

        if "ball" in phases_done:
            bx, by = 2.0, 2.0
            bz = bx ** 2 + by ** 2
            ax.scatter([bx], [by], [bz], color=ACCENT2, s=200, zorder=10,
                       depthshade=False)
            ax.text(bx, by, bz + 2, "Start here\n(high cost!)",
                    fontsize=11, color=ACCENT2, ha="center", fontweight="bold")

        if "arrow" in phases_done:
            # Draw arrow pointing downhill
            ax.quiver(2.0, 2.0, 8.5, -1.5, -1.5, -5.5,
                      color=GREEN, arrow_length_ratio=0.15, lw=2.5)
            ax.text(0.5, 0.5, 2, "Go downhill!",
                    fontsize=12, color=GREEN, ha="center", fontweight="bold")

        ax.view_init(elev=30, azim=-60)

        frames.append(fig_to_pil(fig))
        durs.append(2000)

    save_gif(frames, durs, "nn_learn_slide03_cost_landscape.gif")


# =====================================================================
# SLIDE 4 — GIF: Gradient Descent
# =====================================================================
def make_slide4():
    frames, durs = [], []

    def cost(w):
        return 0.5 * (w - 3.0) ** 2 + 0.3

    def grad(w):
        return w - 3.0

    w_vals = np.linspace(-1, 7, 200)
    c_vals = cost(w_vals)

    # GD steps
    w_start = 6.5
    lr = 0.3
    positions = [w_start]
    for _ in range(5):
        w_new = positions[-1] - lr * grad(positions[-1])
        positions.append(w_new)

    phases = ["curve", "ball", "step1", "step2", "step3"]

    for pi, phase_up_to in enumerate(phases):
        phases_done = phases[:pi + 1]
        fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

        fig.text(0.5, 0.95, "Gradient Descent: Rolling Downhill",
                 fontsize=32, fontweight="bold", color=TEXT, ha="center")
        fig.text(0.5, 0.895,
                 "Follow the slope to find the minimum",
                 fontsize=17, color=SUB, ha="center", style="italic")

        draw_info_panel(fig, [
            (9.0, "The Algorithm", 17, ACCENT, "bold"),
            (7.6, "1. Look at the slope", 13, TEXT, "normal"),
            (6.6, "2. Step opposite to", 13, TEXT, "normal"),
            (5.9, "   the slope", 13, TEXT, "normal"),
            (4.7, "3. Repeat until you", 13, TEXT, "normal"),
            (4.0, "   reach bottom", 13, TEXT, "normal"),
            (2.5, "Steep slope →", 13, ACCENT2, "bold"),
            (1.8, "big step", 13, ACCENT2, "bold"),
            (0.8, "Flat slope → tiny step", 12, SUB, "normal"),
        ])

        ax = fig.add_axes([0.38, 0.16, 0.58, 0.68])

        if "curve" in phases_done:
            ax.plot(w_vals, c_vals, color=ACCENT, lw=3)
            ax.set_xlabel("Weight value", fontsize=13, color=SUB)
            ax.set_ylabel("Cost", fontsize=13, color=SUB)
            ax.grid(True, alpha=0.2)

        n_steps = 0
        if "step1" in phases_done:
            n_steps = 2
        if "step2" in phases_done:
            n_steps = 4
        if "step3" in phases_done:
            n_steps = 5

        if "ball" in phases_done:
            # Show ball at current position
            step_idx = min(n_steps, len(positions) - 1)
            w_cur = positions[step_idx]
            c_cur = cost(w_cur)
            ax.plot(w_cur, c_cur, "o", color=ACCENT2, markersize=15, zorder=5)

            # Show tangent line
            g = grad(w_cur)
            w_tang = np.linspace(w_cur - 1, w_cur + 1, 50)
            c_tang = c_cur + g * (w_tang - w_cur)
            ax.plot(w_tang, c_tang, "--", color=ORANGE, lw=2, alpha=0.7)

            # Show previous steps
            for i in range(min(n_steps, len(positions) - 1)):
                w_a = positions[i]
                w_b = positions[i + 1]
                ax.annotate("", xy=(w_b, cost(w_b)),
                            xytext=(w_a, cost(w_a)),
                            arrowprops=dict(arrowstyle="->", color=GREEN,
                                            lw=2, connectionstyle="arc3,rad=0.2"))

            ax.text(w_cur + 0.3, c_cur + 0.5,
                    f"w = {w_cur:.2f}\nC = {c_cur:.2f}",
                    fontsize=11, color=TEXT, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                              edgecolor=GRID_COLOR))

        fig.text(0.65, 0.06,
                 r"$w_{new}$ = $w_{old}$ − η · ∂C/∂w"
                 "     \"New = old − step × slope\"",
                 fontsize=14, color=TEXT, ha="center",
                 bbox=dict(boxstyle="round,pad=0.3", facecolor=PANEL_BG,
                           edgecolor=ACCENT))

        frames.append(fig_to_pil(fig))
        durs.append(2000)

    save_gif(frames, durs, "nn_learn_slide04_gradient_descent.gif")


# =====================================================================
# SLIDE 5 — GIF: The Update Rule in Action
# =====================================================================
def make_slide5():
    frames, durs = [], []
    phases = ["weights", "gradients", "compute", "update"]

    old_w = [2.0, -1.5, 0.8]
    grads = [-0.4, 0.6, -0.2]
    eta = 0.1
    new_w = [w - eta * g for w, g in zip(old_w, grads)]

    for pi, phase_up_to in enumerate(phases):
        phases_done = phases[:pi + 1]
        fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

        fig.text(0.5, 0.95, "The Update Rule in Action",
                 fontsize=32, fontweight="bold", color=TEXT, ha="center")
        fig.text(0.5, 0.895,
                 "A worked example with three weights and η = 0.1",
                 fontsize=17, color=SUB, ha="center", style="italic")

        draw_info_panel(fig, [
            (9.0, "Update Rule", 17, ACCENT, "bold"),
            (7.6, r"$w_{new}$ = $w_{old}$ − η·∂C/∂w", 14, TEXT, "bold"),
            (6.0, "η (eta) = learning", 13, TEXT, "normal"),
            (5.3, "rate = step size", 13, TEXT, "normal"),
            (3.8, "∂C/∂w = gradient =", 13, TEXT, "normal"),
            (3.1, "which direction to go", 13, TEXT, "normal"),
            (1.6, "η = 0.1 in this", 13, ORANGE, "bold"),
            (0.9, "example", 13, ORANGE, "bold"),
        ])

        ax = fig.add_axes([0.35, 0.14, 0.62, 0.72])
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        ax.axis("off")

        names = [r"$w_1$", r"$w_2$", r"$w_3$"]
        for i in range(3):
            y = 7.5 - i * 2.8
            # Weight box
            if "weights" in phases_done:
                ax.add_patch(FancyBboxPatch((0.5, y - 0.5), 2.0, 1.0,
                                            boxstyle="round,pad=0.2",
                                            facecolor=PANEL_BG, edgecolor=ACCENT, lw=1.5))
                ax.text(1.5, y, f"{names[i]} = {old_w[i]:.1f}",
                        fontsize=14, ha="center", va="center",
                        color=TEXT, fontweight="bold")

            if "gradients" in phases_done:
                # Gradient arrow
                g = grads[i]
                color = ACCENT2 if g > 0 else GREEN
                ax.annotate("", xy=(4.5, y), xytext=(3.0, y),
                            arrowprops=dict(arrowstyle="->", color=color,
                                            lw=2.5))
                ax.text(3.75, y + 0.5, f"∂C/∂w = {g:.1f}",
                        fontsize=12, ha="center", color=color, fontweight="bold")

            if "compute" in phases_done:
                step = eta * grads[i]
                ax.text(5.5, y, f"step = 0.1 × {grads[i]:.1f} = {step:.2f}",
                        fontsize=12, ha="center", va="center", color=ORANGE,
                        fontweight="bold")

            if "update" in phases_done:
                ax.add_patch(FancyBboxPatch((7.0, y - 0.5), 2.5, 1.0,
                                            boxstyle="round,pad=0.2",
                                            facecolor="lightyellow",
                                            edgecolor=GREEN, lw=2))
                ax.text(8.25, y, f"{names[i]} = {new_w[i]:.2f}",
                        fontsize=14, ha="center", va="center",
                        color=GREEN, fontweight="bold")
                # Strikethrough old
                ax.plot([0.6, 2.4], [y, y], color=ACCENT2, lw=2, alpha=0.5)

        frames.append(fig_to_pil(fig))
        durs.append(2000)

    save_gif(frames, durs, "nn_learn_slide05_update_rule.gif")


# =====================================================================
# SLIDE 6 — GIF: Learning Rate: Step Size Matters
# =====================================================================
def make_slide6():
    def cost(w):
        return 0.5 * (w - 3.0) ** 2 + 0.3

    def grad(w):
        return w - 3.0

    w_vals = np.linspace(-1, 8, 200)
    c_vals = cost(w_vals)

    rates = [0.001, 0.1, 1.5]
    labels = ["η = 0.001\n(Too slow!)", "η = 0.1\n(Just right)", "η = 1.5\n(Too big!)"]
    title_colors = [ACCENT2, GREEN, ACCENT2]

    frames, durs = [], []
    n_steps_list = [1, 3, 6, 10]

    for n_steps in n_steps_list:
        fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

        fig.text(0.5, 0.95, "Learning Rate: Step Size Matters",
                 fontsize=32, fontweight="bold", color=TEXT, ha="center")
        fig.text(0.5, 0.895,
                 "Too small = slow. Too big = overshoot. Just right = converge.",
                 fontsize=17, color=SUB, ha="center", style="italic")

        for pi, (lr, lbl, tcol) in enumerate(zip(rates, labels, title_colors)):
            ax = fig.add_axes([0.06 + pi * 0.32, 0.14, 0.28, 0.68])
            ax.plot(w_vals, c_vals, color=ACCENT, lw=2)
            ax.set_title(lbl, fontsize=14, color=tcol, fontweight="bold")
            ax.grid(True, alpha=0.2)
            ax.set_ylim(-0.5, 10)

            w = 6.5
            for s in range(n_steps):
                w_new = w - lr * grad(w)
                w_new = np.clip(w_new, -1, 8)
                ax.plot(w, cost(w), "o", color=ACCENT2, markersize=8, zorder=5)
                if abs(w_new - w) > 0.01:
                    ax.annotate("", xy=(w_new, cost(w_new)),
                                xytext=(w, cost(w)),
                                arrowprops=dict(arrowstyle="->", color=ORANGE,
                                                lw=1.5, connectionstyle="arc3,rad=0.15"))
                w = w_new

            ax.plot(w, cost(w), "o", color=ACCENT2, markersize=10, zorder=5)

        frames.append(fig_to_pil(fig))
        durs.append(2000)

    save_gif(frames, durs, "nn_learn_slide06_learning_rate.gif")


# =====================================================================
# SLIDE 7 — GIF: Stochastic Gradient Descent
# =====================================================================
def make_slide7():
    frames, durs = [], []
    phases = ["all_data", "mini_batch1", "gradient1", "mini_batch2", "mini_batch3"]
    rng = np.random.default_rng(42)

    for pi, phase_up_to in enumerate(phases):
        phases_done = phases[:pi + 1]
        fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

        fig.text(0.5, 0.95, "Stochastic Gradient Descent",
                 fontsize=32, fontweight="bold", color=TEXT, ha="center")
        fig.text(0.5, 0.895,
                 "Use a random subset each step — noisier but much faster",
                 fontsize=17, color=SUB, ha="center", style="italic")

        draw_info_panel(fig, [
            (9.0, "Why Mini-Batches?", 17, ACCENT, "bold"),
            (7.6, "Full dataset: 60,000", 13, TEXT, "normal"),
            (6.9, "images per step — slow!", 13, TEXT, "normal"),
            (5.5, "Mini-batch: use 32-128", 13, TEXT, "normal"),
            (4.8, "random samples instead", 13, TEXT, "normal"),
            (3.4, "Noisier gradient, but", 13, TEXT, "normal"),
            (2.7, "much faster per step", 13, GREEN, "bold"),
            (1.3, "One pass through all", 12, SUB, "normal"),
            (0.6, "data = 1 epoch", 12, SUB, "normal"),
        ])

        ax = fig.add_axes([0.38, 0.16, 0.58, 0.68])
        ax.set_xlim(-0.5, 9.5)
        ax.set_ylim(-0.5, 5.5)
        ax.axis("off")

        # Grid of 60 squares (6x10)
        batch_indices = {
            "mini_batch1": rng.choice(60, 6, replace=False),
            "mini_batch2": rng.choice(60, 6, replace=False),
            "mini_batch3": rng.choice(60, 6, replace=False),
        }

        # Determine which batch to highlight
        active_batch = None
        if "mini_batch3" in phases_done:
            active_batch = batch_indices["mini_batch3"]
        elif "mini_batch2" in phases_done:
            active_batch = batch_indices["mini_batch2"]
        elif "mini_batch1" in phases_done:
            active_batch = batch_indices["mini_batch1"]

        for i in range(60):
            row = i // 10
            col = i % 10
            x = col * 0.95 + 0.2
            y = 4.8 - row * 0.95

            is_selected = active_batch is not None and i in active_batch
            fc = ORANGE if is_selected else PANEL_BG
            ec = ACCENT2 if is_selected else GRID_COLOR
            lw = 2 if is_selected else 0.5

            ax.add_patch(FancyBboxPatch((x, y), 0.7, 0.7,
                                        boxstyle="round,pad=0.05",
                                        facecolor=fc, edgecolor=ec, lw=lw))

        # Label
        if active_batch is not None:
            batch_num = 1
            if "mini_batch3" in phases_done:
                batch_num = 3
            elif "mini_batch2" in phases_done:
                batch_num = 2
            ax.text(4.75, -0.3, f"Mini-batch {batch_num}: 6 random samples",
                    fontsize=14, ha="center", color=ORANGE, fontweight="bold")

        if "gradient1" in phases_done or "mini_batch2" in phases_done or "mini_batch3" in phases_done:
            ax.annotate("", xy=(8.5, -0.3), xytext=(7.0, -0.3),
                        arrowprops=dict(arrowstyle="->", color=GREEN, lw=3))
            ax.text(9.0, -0.3, "Update\nweights!", fontsize=12, ha="center",
                    color=GREEN, fontweight="bold", va="center")

        frames.append(fig_to_pil(fig))
        durs.append(2000)

    save_gif(frames, durs, "nn_learn_slide07_sgd_concept.gif")


# =====================================================================
# SLIDE 8 — GIF: SGD in Action: Noisy but Fast
# =====================================================================
def make_slide8():
    frames, durs = [], []
    rng = np.random.default_rng(42)

    # 2D cost function
    def cost_2d(x, y):
        return (x - 2) ** 2 + 3 * (y - 1) ** 2

    x_range = np.linspace(-2, 6, 100)
    y_range = np.linspace(-2, 4, 100)
    X, Y = np.meshgrid(x_range, y_range)
    Z = cost_2d(X, Y)

    # GD path (smooth)
    gd_x, gd_y = [5.0], [3.5]
    lr = 0.08
    for _ in range(30):
        dx = 2 * (gd_x[-1] - 2)
        dy = 6 * (gd_y[-1] - 1)
        gd_x.append(gd_x[-1] - lr * dx)
        gd_y.append(gd_y[-1] - lr * dy)

    # SGD path (noisy)
    sgd_x, sgd_y = [5.0], [3.5]
    for _ in range(30):
        dx = 2 * (sgd_x[-1] - 2) + rng.normal(0, 1.5)
        dy = 6 * (sgd_y[-1] - 1) + rng.normal(0, 1.5)
        sgd_x.append(sgd_x[-1] - lr * dx)
        sgd_y.append(sgd_y[-1] - lr * dy)

    phases = ["contours", "gd_path", "sgd_path", "both"]

    for pi, phase_up_to in enumerate(phases):
        phases_done = phases[:pi + 1]
        fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

        fig.text(0.5, 0.95, "SGD in Action: Noisy but Fast",
                 fontsize=32, fontweight="bold", color=TEXT, ha="center")
        fig.text(0.5, 0.895,
                 "Comparing smooth GD path vs. zigzag SGD path",
                 fontsize=17, color=SUB, ha="center", style="italic")

        draw_info_panel(fig, [
            (9.0, "Two Paths", 17, ACCENT, "bold"),
            (7.6, "Blue: Full Gradient", 13, ACCENT, "bold"),
            (6.9, "Smooth, but each step", 13, TEXT, "normal"),
            (6.2, "uses ALL data (slow)", 13, TEXT, "normal"),
            (4.8, "Red: SGD", 13, ACCENT2, "bold"),
            (4.1, "Zigzag, but each step", 13, TEXT, "normal"),
            (3.4, "uses mini-batch (fast)", 13, TEXT, "normal"),
            (1.8, "Both reach the", 13, TEXT, "normal"),
            (1.1, "minimum!", 14, GREEN, "bold"),
        ])

        ax = fig.add_axes([0.38, 0.14, 0.58, 0.72])
        ax.contour(X, Y, Z, levels=15, colors=GRID_COLOR, alpha=0.5)
        ax.contourf(X, Y, Z, levels=15, cmap="Blues", alpha=0.2)
        ax.set_xlabel("Weight 1", fontsize=12, color=SUB)
        ax.set_ylabel("Weight 2", fontsize=12, color=SUB)

        # Minimum marker
        ax.plot(2, 1, "*", color=GREEN, markersize=20, zorder=10)
        ax.text(2.3, 0.5, "Minimum", fontsize=11, color=GREEN, fontweight="bold")

        if "gd_path" in phases_done or "both" in phases_done:
            ax.plot(gd_x, gd_y, "o-", color=ACCENT, lw=2, markersize=3,
                    label="Full GD (smooth)", alpha=0.8)
            ax.plot(gd_x[0], gd_y[0], "o", color=ACCENT, markersize=10)

        if "sgd_path" in phases_done or "both" in phases_done:
            ax.plot(sgd_x, sgd_y, "o-", color=ACCENT2, lw=1.5, markersize=2,
                    label="SGD (noisy)", alpha=0.7)

        ax.legend(fontsize=12, loc="upper left")
        ax.set_xlim(-2, 6)
        ax.set_ylim(-2, 4)

        frames.append(fig_to_pil(fig))
        durs.append(2000)

    save_gif(frames, durs, "nn_learn_slide08_sgd_path.gif")


# =====================================================================
# SLIDE 9 — GIF: The Training Loop
# =====================================================================
def make_slide9():
    frames, durs = [], []

    box_labels = ["Shuffle\nData", "Pick\nBatch", "Forward\nPass",
                  "Compute\nCost", "Backward\nPass", "Update\nWeights"]
    box_colors = [PURPLE, ORANGE, ACCENT, ACCENT2, ACCENT2, GREEN]

    phases = ["boxes", "loop1", "loop2", "loop3", "cost_plot"]

    for pi, phase_up_to in enumerate(phases):
        phases_done = phases[:pi + 1]
        fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

        fig.text(0.5, 0.95, "The Training Loop",
                 fontsize=32, fontweight="bold", color=TEXT, ha="center")
        fig.text(0.5, 0.895,
                 "Repeat: shuffle, pick batch, forward, cost, backward, update",
                 fontsize=17, color=SUB, ha="center", style="italic")

        ax = fig.add_axes([0.05, 0.20, 0.65, 0.60])
        ax.set_xlim(0, 12)
        ax.set_ylim(0, 6)
        ax.axis("off")

        # Determine which box to highlight
        loop_num = 0
        active_box = -1
        if "loop3" in phases_done:
            loop_num = 3
            active_box = 5
        elif "loop2" in phases_done:
            loop_num = 2
            active_box = 3
        elif "loop1" in phases_done:
            loop_num = 1
            active_box = 1

        for i, (lbl, col) in enumerate(zip(box_labels, box_colors)):
            x = 0.5 + i * 1.9
            y = 3.0
            is_active = (i <= active_box) if active_box >= 0 else False
            fc = col if is_active else PANEL_BG
            tc = "white" if is_active else TEXT
            ec = col

            ax.add_patch(FancyBboxPatch((x, y - 0.8), 1.5, 1.6,
                                        boxstyle="round,pad=0.15",
                                        facecolor=fc, edgecolor=ec, lw=2))
            ax.text(x + 0.75, y, lbl, fontsize=10, ha="center", va="center",
                    color=tc, fontweight="bold")

            if i < len(box_labels) - 1:
                ax.annotate("", xy=(x + 1.9, y), xytext=(x + 1.5, y),
                            arrowprops=dict(arrowstyle="->", color=SUB, lw=1.5))

        # Loop arrow
        ax.annotate("", xy=(0.5, 2.0), xytext=(11.5, 2.0),
                    arrowprops=dict(arrowstyle="->", color=PURPLE,
                                    lw=2, connectionstyle="arc3,rad=-0.3"))
        ax.text(6, 1.2, "Repeat (next epoch/batch)", fontsize=12,
                ha="center", color=PURPLE, fontweight="bold")

        # Epoch/batch counter
        if loop_num > 0:
            ax.text(6, 5.2, f"Epoch 1, Batch {loop_num}",
                    fontsize=16, ha="center", color=ACCENT, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                              edgecolor=ACCENT))

        # Cost vs epoch mini-plot
        if "cost_plot" in phases_done:
            ax_cost = fig.add_axes([0.72, 0.22, 0.25, 0.55])
            epochs = np.arange(1, 21)
            cost_curve = 2.5 * np.exp(-0.2 * epochs) + 0.3 + \
                         np.random.default_rng(42).normal(0, 0.05, len(epochs))
            ax_cost.plot(epochs, cost_curve, "o-", color=ACCENT2, lw=2, markersize=4)
            ax_cost.set_xlabel("Epoch", fontsize=11, color=SUB)
            ax_cost.set_ylabel("Cost", fontsize=11, color=SUB)
            ax_cost.set_title("Cost Drops!", fontsize=13, color=GREEN,
                              fontweight="bold")
            ax_cost.grid(True, alpha=0.2)
            ax_cost.set_ylim(0, 3)

        frames.append(fig_to_pil(fig))
        durs.append(2000)

    save_gif(frames, durs, "nn_learn_slide09_training_loop.gif")


# =====================================================================
# SLIDE 10 — PNG: The Learning Recipe
# =====================================================================
def make_slide10():
    fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

    fig.text(0.5, 0.95, "The Learning Recipe",
             fontsize=32, fontweight="bold", color=TEXT, ha="center")
    fig.text(0.5, 0.895,
             "Six steps the network repeats thousands of times",
             fontsize=17, color=SUB, ha="center", style="italic")

    steps = [
        ("1", "Initialize\nRandom Weights", "Start with random\nnumbers for all\nweights and biases", PURPLE),
        ("2", "Forward Pass", "Feed input through\nthe network to get\na prediction", ACCENT),
        ("3", "Measure Cost", "Compare prediction\nto correct answer\nusing cost function", ACCENT2),
        ("4", "Compute\nGradient", "Calculate which\ndirection to nudge\neach weight", ORANGE),
        ("5", "Step Downhill", "Update each weight\nby a small amount\nopposite to gradient", GREEN),
        ("6", "Repeat on\nMini-Batches", "Shuffle data, pick\nrandom batches,\nrepeat many times", PURPLE),
    ]

    for i, (num, title, desc, color) in enumerate(steps):
        col = i % 3
        row = i // 3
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
        # Number circle
        circ = Circle((1.5, 8.0), 0.8, facecolor=color, edgecolor="white",
                       lw=2, zorder=3)
        ax_card.add_patch(circ)
        ax_card.text(1.5, 8.0, num, fontsize=16, fontweight="bold",
                     color="white", ha="center", va="center", zorder=4)
        ax_card.text(5.5, 8.0, title, fontsize=13, fontweight="bold",
                     color=color, ha="center", va="center")
        ax_card.text(5.0, 3.5, desc, fontsize=11, color=TEXT,
                     ha="center", va="center", linespacing=1.5)

    save_png(fig, "nn_learn_slide10_summary.png")


# =====================================================================
# Main
# =====================================================================
if __name__ == "__main__":
    print("Generating Neural Network Learning slides...")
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
