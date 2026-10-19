"""
Generate Batch Size & SGD Training slides (separate GIFs).

Outputs:
  batch_slide01_why_minibatches.gif   — The problem + soup analogy
  batch_slide02_tradeoffs.gif         — Batch size spectrum & tradeoffs
  batch_slide03_epochs_math.gif       — Concrete MNIST walkthrough
  batch_slide04_why_sgd_works.gif     — Noisy but useful gradient estimates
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


def draw_rounded_box(ax, x, y, w, h, text, fontsize=11,
                     facecolor=PANEL_BG, edgecolor=ACCENT,
                     textcolor=TEXT, fontweight="normal", lw=2, alpha=1.0):
    box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.15",
                         facecolor=facecolor, edgecolor=edgecolor,
                         lw=lw, alpha=alpha, zorder=3)
    ax.add_patch(box)
    ax.text(x + w / 2, y + h / 2, text, fontsize=fontsize,
            ha="center", va="center", color=textcolor,
            fontweight=fontweight, zorder=4)
    return box


# =====================================================================
# SLIDE 1 — Why Mini-Batches?
# =====================================================================

def make_slide1():
    frames, durs = [], []
    phases = ["problem", "analogy", "solution"]

    for pi in range(len(phases)):
        phases_done = phases[:pi + 1]
        fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

        fig.text(0.5, 0.93, "Why Mini-Batches?",
                 fontsize=32, fontweight="bold", color=TEXT, ha="center")
        fig.text(0.5, 0.88,
                 "You don't need to eat the whole pot to know if the soup is good",
                 fontsize=17, color=SUB, ha="center", style="italic")

        ax = fig.add_axes([0.05, 0.08, 0.90, 0.75])
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        ax.axis("off")

        # ── The problem (always shown) ──
        if "problem" in phases_done:
            # Dataset box
            draw_rounded_box(ax, 0.3, 5.5, 4.0, 3.5, "",
                             facecolor="#FFF3E0", edgecolor=ORANGE, lw=2)
            ax.text(2.3, 8.5, "Full Dataset: 60,000 images",
                    fontsize=14, ha="center", color=ORANGE, fontweight="bold")

            # Grid of image squares — darker so they're visible
            for row in range(5):
                for col in range(8):
                    cx = 0.6 + col * 0.45
                    cy = 5.8 + row * 0.5
                    rect = Rectangle((cx, cy), 0.35, 0.4,
                                     facecolor="#BBBBBB", edgecolor="#888888",
                                     lw=0.8, alpha=0.7)
                    ax.add_patch(rect)

            # Arrow pointing to the right box
            ax.annotate("", xy=(5.5, 7.2), xytext=(4.5, 7.2),
                        arrowprops=dict(arrowstyle="->,head_width=0.3",
                                        color=ACCENT2, lw=2))

            # Right-side box: depends on whether we've reached "solution"
            if "solution" not in phases_done:
                # Full-batch is slow
                draw_rounded_box(ax, 5.5, 6.0, 4.0, 2.5, "",
                                 facecolor="#FFEBEE", edgecolor=ACCENT2, lw=2)
                ax.text(7.5, 8.0, "One gradient step:", fontsize=13,
                        ha="center", color=ACCENT2, fontweight="bold")
                ax.text(7.5, 7.1, "Process ALL 60,000\nimages, then update\nweights ONCE",
                        fontsize=12, ha="center", color=TEXT)
                ax.text(7.5, 6.2, "Very slow!", fontsize=14,
                        ha="center", color=ACCENT2, fontweight="bold")

        # ── Solution: highlight mini-batch + update right box ──
        if "solution" in phases_done:
            # Highlight 8 random cells in orange
            for row in range(5):
                for col in range(8):
                    idx = row * 8 + col
                    if idx in [3, 7, 12, 18, 22, 27, 31, 35]:
                        cx = 0.6 + col * 0.45
                        cy = 5.8 + row * 0.5
                        hl = Rectangle((cx, cy), 0.35, 0.4,
                                       facecolor=ORANGE, edgecolor=ORANGE,
                                       lw=1.5, alpha=0.85, zorder=5)
                        ax.add_patch(hl)

            ax.text(2.3, 5.4, "Pick 32 random samples = 1 mini-batch",
                    fontsize=11, ha="center", color=ORANGE, fontweight="bold")

            # Replace red box with blue "fast" box
            draw_rounded_box(ax, 5.5, 6.0, 4.0, 2.5, "",
                             facecolor="#E3F2FD", edgecolor=ACCENT, lw=2)
            ax.text(7.5, 8.0, "One gradient step:", fontsize=13,
                    ha="center", color=ACCENT, fontweight="bold")
            ax.text(7.5, 7.1, "Process 32 images,\nthen update weights.\nRepeat 1,875 times!",
                    fontsize=12, ha="center", color=TEXT)
            ax.text(7.5, 6.2, "1,875x more updates per epoch!",
                    fontsize=13, ha="center", color=GREEN, fontweight="bold")

        # ── Soup analogy ──
        if "analogy" in phases_done:
            draw_rounded_box(ax, 0.3, 0.5, 9.2, 4.2, "",
                             facecolor="#E8F5E9", edgecolor=GREEN, lw=2)
            ax.text(4.9, 4.2, 'Think of it like tasting soup',
                    fontsize=16, ha="center", color=GREEN, fontweight="bold")

            ax.text(2.5, 3.0, "To check if the soup\nis seasoned right...",
                    fontsize=13, ha="center", color=TEXT)
            ax.text(2.5, 1.6, "You taste a spoonful,\nnot the whole pot!",
                    fontsize=14, ha="center", color=GREEN, fontweight="bold")

            ax.text(7.2, 3.0, "To compute a gradient\nfor updating weights...",
                    fontsize=13, ha="center", color=TEXT)
            ax.text(7.2, 1.6, "Use a mini-batch,\nnot the whole dataset!",
                    fontsize=14, ha="center", color=GREEN, fontweight="bold")

            ax.plot([4.9, 4.9], [0.8, 3.8], color=GREEN, lw=1.5,
                    alpha=0.4, ls="--")

        frames.append(fig_to_pil(fig))
        durs.append(4000)

    save_gif(frames, durs, "batch_slide01_why_minibatches.gif")


# =====================================================================
# SLIDE 2 — Batch Size Spectrum & Tradeoffs
# =====================================================================

def make_slide2():
    frames, durs = [], []
    phases = ["sizes", "tradeoffs", "sweet_spot"]

    for pi in range(len(phases)):
        phases_done = phases[:pi + 1]
        fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

        fig.text(0.5, 0.93, "Batch Size: The Tradeoff",
                 fontsize=32, fontweight="bold", color=TEXT, ha="center")
        fig.text(0.5, 0.88,
                 "Smaller batches = noisier but more updates; larger = smoother but fewer",
                 fontsize=16, color=SUB, ha="center", style="italic")

        ax = fig.add_axes([0.05, 0.08, 0.90, 0.75])
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        ax.axis("off")

        # ── Spectrum bar (always) ──
        bar_y = 7.5
        bar_h = 1.0
        n_seg = 100
        for i in range(n_seg):
            frac = i / n_seg
            x_start = 0.5 + frac * 9.0
            r = max(0, 1.0 - frac * 1.5)
            g = max(0, 0.3 + frac * 0.4 - abs(frac - 0.5) * 0.8)
            b = min(1.0, frac * 1.5)
            rect = Rectangle((x_start, bar_y), 9.0 / n_seg, bar_h,
                              facecolor=(r, g, b, 0.6), edgecolor="none")
            ax.add_patch(rect)

        sizes = [("1", 0.8), ("32", 3.2), ("128", 5.5),
                 ("512", 7.2), ("60,000\n(full)", 9.0)]
        for label, xpos in sizes:
            ax.plot([xpos, xpos], [bar_y - 0.1, bar_y + bar_h + 0.1],
                    color=TEXT, lw=1.5, zorder=5)
            ax.text(xpos, bar_y - 0.4, label, fontsize=12,
                    ha="center", va="top", color=TEXT, fontweight="bold")

        ax.text(0.5, bar_y + bar_h + 0.3, "SGD", fontsize=11,
                ha="left", color=ACCENT2, fontweight="bold")
        ax.text(9.2, bar_y + bar_h + 0.3, "Full GD", fontsize=11,
                ha="right", color=ACCENT, fontweight="bold")
        ax.text(5.0, bar_y + bar_h + 0.3, "Mini-batch SGD", fontsize=11,
                ha="center", color=PURPLE, fontweight="bold")

        # ── Tradeoff table ──
        if "tradeoffs" in phases_done:
            col_x = [1.5, 5.0, 8.2]
            col_labels = ["Small Batch (1-16)", "Medium Batch (32-128)",
                          "Large Batch (256+)"]
            col_colors = [ACCENT2, PURPLE, ACCENT]

            for cx, label, color in zip(col_x, col_labels, col_colors):
                ax.text(cx, 6.3, label, fontsize=12, ha="center",
                        color=color, fontweight="bold")

            props = [
                ("Noise",           ["Very noisy", "Moderate noise", "Smooth"],        5.5),
                ("Updates/epoch",   ["Many (60K)", "Medium (469-1875)", "Few (1-234)"], 4.7),
                ("Speed/step",      ["Fast", "Fast", "Slow (more compute)"],            3.9),
                ("GPU usage",       ["Wastes GPU", "Good GPU use", "Maxes out GPU"],    3.1),
                ("Generalization",  ["Often better!", "Sweet spot", "Can overfit"],      2.3),
            ]

            for prop_name, values, yy in props:
                ax.text(0.1, yy, prop_name + ":", fontsize=10,
                        color=SUB, fontweight="bold", va="center")
                for ci, val in enumerate(values):
                    ax.text(col_x[ci], yy, val, fontsize=10,
                            ha="center", color=TEXT, va="center")

            for yy in [5.9, 5.1, 4.3, 3.5, 2.7]:
                ax.plot([0.1, 9.8], [yy, yy], color=GRID_COLOR, lw=0.5, alpha=0.5)

        # ── Sweet spot callout ──
        if "sweet_spot" in phases_done:
            draw_rounded_box(ax, 1.5, 0.3, 7.0, 1.5, "",
                             facecolor="#F3E5F5", edgecolor=PURPLE, lw=2.5)
            ax.text(5.0, 1.3, "Common choice: batch size 32 or 64",
                    fontsize=15, ha="center", color=PURPLE, fontweight="bold")
            ax.text(5.0, 0.7,
                    "Good balance of noise (helps generalization), speed, and GPU efficiency",
                    fontsize=12, ha="center", color=TEXT)

        frames.append(fig_to_pil(fig))
        durs.append(4500)

    save_gif(frames, durs, "batch_slide02_tradeoffs.gif")


# =====================================================================
# SLIDE 3 — Batches & Epochs: The Math
# =====================================================================

def make_slide3():
    frames, durs = [], []
    phases = ["setup", "epoch1", "many_epochs", "cost_curve"]

    for pi in range(len(phases)):
        phases_done = phases[:pi + 1]
        fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

        fig.text(0.5, 0.93, "Batches & Epochs: The Math",
                 fontsize=32, fontweight="bold", color=TEXT, ha="center")
        fig.text(0.5, 0.88,
                 "A concrete example with MNIST (60,000 training images, batch size = 32)",
                 fontsize=16, color=SUB, ha="center", style="italic")

        # Use left half for text/boxes, right half for cost curve when it appears
        if "cost_curve" in phases_done:
            ax = fig.add_axes([0.03, 0.06, 0.54, 0.78])
        else:
            ax = fig.add_axes([0.05, 0.06, 0.90, 0.78])
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        ax.axis("off")

        # ── Top row: Dataset / Batch Size / Steps ──
        y_top = 9.2
        draw_rounded_box(ax, 0.2, y_top - 1.2, 2.8, 1.1, "",
                         facecolor="#E3F2FD", edgecolor=ACCENT, lw=2)
        ax.text(1.6, y_top - 0.35, "Dataset", fontsize=12,
                ha="center", color=ACCENT, fontweight="bold")
        ax.text(1.6, y_top - 0.85, "60,000 images", fontsize=13,
                ha="center", color=TEXT, fontweight="bold")

        draw_rounded_box(ax, 3.6, y_top - 1.2, 2.8, 1.1, "",
                         facecolor="#FFF3E0", edgecolor=ORANGE, lw=2)
        ax.text(5.0, y_top - 0.35, "Batch Size", fontsize=12,
                ha="center", color=ORANGE, fontweight="bold")
        ax.text(5.0, y_top - 0.85, "32", fontsize=18,
                ha="center", color=ORANGE, fontweight="bold")

        draw_rounded_box(ax, 7.0, y_top - 1.2, 2.8, 1.1, "",
                         facecolor="#E8F5E9", edgecolor=GREEN, lw=2)
        ax.text(8.4, y_top - 0.35, "Steps per Epoch", fontsize=12,
                ha="center", color=GREEN, fontweight="bold")
        ax.text(8.4, y_top - 0.85, "60,000 / 32 = 1,875", fontsize=12,
                ha="center", color=GREEN, fontweight="bold")

        # Formula
        ax.text(5.0, 7.3,
                "Steps per epoch  =  dataset size / batch size  =  60,000 / 32  =  1,875",
                fontsize=13, ha="center", color=TEXT,
                bbox=dict(boxstyle="round,pad=0.3", facecolor=PANEL_BG,
                          edgecolor=ACCENT, lw=1.5))

        # ── Epoch 1: batch sequence ──
        if "epoch1" in phases_done:
            ax.text(0.5, 6.3, "Epoch 1:", fontsize=15,
                    color=PURPLE, fontweight="bold")

            batch_info = [
                ("Batch 1\n1-32",   0.3, 1.3, True),
                ("Batch 2\n33-64",  1.9, 1.3, False),
                ("Batch 3\n65-96",  3.5, 1.3, False),
                ("...",             5.0, 0.5, None),
                ("Batch 1,875",    5.8, 1.8, False),
            ]
            for label, bx, bw, is_first in batch_info:
                if is_first is None:
                    ax.text(bx + bw / 2, 5.3, "...", fontsize=20,
                            ha="center", va="center", color=SUB)
                else:
                    ec = ORANGE if is_first else SUB
                    fc = "#FFF8E1" if is_first else PANEL_BG
                    draw_rounded_box(ax, bx, 4.8, bw, 1.2, label,
                                     fontsize=9, facecolor=fc,
                                     edgecolor=ec, textcolor=TEXT)

            # Arrows between adjacent boxes
            arrow_pairs = [(1.6, 1.9), (3.2, 3.5), (5.55, 5.8)]
            for x_from, x_to in arrow_pairs:
                ax.annotate("", xy=(x_to, 5.4), xytext=(x_from, 5.4),
                            arrowprops=dict(arrowstyle="->", color=SUB, lw=1.2))

            ax.text(3.8, 4.4,
                    "Each batch: forward → loss → backward → update weights",
                    fontsize=10, ha="center", color=SUB, style="italic")

        # ── Multiple epochs ──
        if "many_epochs" in phases_done:
            ax.text(0.3, 3.5, "Training = many epochs:", fontsize=14,
                    color=TEXT, fontweight="bold")

            epoch_data = [
                ("Epoch 1",  "1,875 steps", "Shuffle, batch through all data"),
                ("Epoch 2",  "1,875 steps", "Re-shuffle, repeat"),
                ("Epoch 3",  "1,875 steps", "Different order each time!"),
                ("...",       "",            ""),
                ("Epoch 20", "1,875 steps", "Total: 37,500 updates"),
            ]
            for i, (ep, steps, desc) in enumerate(epoch_data):
                yy = 2.9 - i * 0.5
                if ep == "...":
                    ax.text(1.5, yy, "...", fontsize=14, color=SUB,
                            ha="center", va="center")
                    continue
                color = PURPLE if i < 3 else GREEN
                ax.text(0.5, yy, ep, fontsize=11, color=color,
                        fontweight="bold", va="center")
                ax.text(2.3, yy, steps, fontsize=10, color=TEXT, va="center")
                ax.text(3.8, yy, desc, fontsize=10, color=SUB, va="center")

        # ── Cost curve (right side, no overlap) ──
        if "cost_curve" in phases_done:
            ax_cost = fig.add_axes([0.62, 0.12, 0.34, 0.55])
            epochs = np.arange(1, 21)
            cost = 2.3 * np.exp(-0.18 * epochs) + 0.08 + \
                   np.random.RandomState(7).normal(0, 0.03, len(epochs))
            cost = np.clip(cost, 0.05, 3.0)

            ax_cost.plot(epochs, cost, color=ACCENT, lw=2.5, marker="o",
                         markersize=4)
            ax_cost.set_xlabel("Epoch", fontsize=11, color=SUB)
            ax_cost.set_ylabel("Cost", fontsize=11, color=SUB)
            ax_cost.set_title("Cost drops each epoch", fontsize=13,
                              color=GREEN, fontweight="bold", pad=10)
            ax_cost.grid(True, alpha=0.2)
            ax_cost.spines["top"].set_visible(False)
            ax_cost.spines["right"].set_visible(False)

            ax_cost.annotate("Each epoch = 1,875\nbatch updates",
                             xy=(5, cost[4]), xytext=(12, 1.6),
                             fontsize=9, color=PURPLE,
                             arrowprops=dict(arrowstyle="->", color=PURPLE,
                                             lw=1.2),
                             fontweight="bold")

        frames.append(fig_to_pil(fig))
        durs.append(4500)

    save_gif(frames, durs, "batch_slide03_epochs_math.gif")


# =====================================================================
# SLIDE 4 — Why Does SGD Work?
# =====================================================================

def make_slide4():
    frames, durs = [], []
    phases = ["true_gradient", "batch_estimates", "averaging", "takeaway"]

    rng = np.random.RandomState(42)

    # Pre-generate random batch gradients so they're consistent across phases
    true_gx, true_gy = -1.5, -1.0
    batch_grads = [(true_gx + rng.normal(0, 0.5),
                    true_gy + rng.normal(0, 0.5)) for _ in range(12)]
    avg_gx = true_gx + rng.normal(0, 0.15)
    avg_gy = true_gy + rng.normal(0, 0.15)

    for pi in range(len(phases)):
        phases_done = phases[:pi + 1]
        fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

        fig.text(0.5, 0.93, "Why Does SGD Work?",
                 fontsize=32, fontweight="bold", color=TEXT, ha="center")
        fig.text(0.5, 0.88,
                 "Each mini-batch gives a noisy estimate of the true gradient",
                 fontsize=16, color=SUB, ha="center", style="italic")

        # Plot area — wider when no info panel yet
        if "takeaway" in phases_done:
            ax = fig.add_axes([0.08, 0.10, 0.52, 0.72])
        else:
            ax = fig.add_axes([0.10, 0.10, 0.80, 0.72])

        ax.set_xlim(-3, 3)
        ax.set_ylim(-3, 3)
        ax.set_aspect("equal")
        ax.grid(True, alpha=0.15)
        ax.set_xlabel("Gradient direction 1", fontsize=11, color=SUB)
        ax.set_ylabel("Gradient direction 2", fontsize=11, color=SUB)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        # Origin marker
        ax.plot(0, 0, "ko", markersize=5, zorder=5)
        ax.text(0.15, 0.15, "origin", fontsize=8, color=SUB)

        # True gradient (blue arrow)
        if "true_gradient" in phases_done:
            ax.annotate("", xy=(true_gx, true_gy), xytext=(0, 0),
                        arrowprops=dict(arrowstyle="->,head_width=0.25",
                                        color=ACCENT, lw=3.5))
            # Place label well below the arrow tip to avoid overlap
            ax.text(true_gx, true_gy - 0.55,
                    "True gradient\n(full dataset)", fontsize=10,
                    color=ACCENT, fontweight="bold", ha="center")

        # Mini-batch estimates (orange arrows)
        if "batch_estimates" in phases_done:
            for gx, gy in batch_grads:
                ax.annotate("", xy=(gx, gy), xytext=(0, 0),
                            arrowprops=dict(arrowstyle="->",
                                            color=ORANGE, lw=1.2, alpha=0.5))
            ax.text(1.5, 2.5, "Each orange arrow =\none mini-batch\ngradient",
                    fontsize=10, color=ORANGE, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="#FFF8E1",
                              edgecolor=ORANGE, lw=1))

        # Average arrow (green) — placed with label offset to avoid "True gradient"
        if "averaging" in phases_done:
            ax.annotate("", xy=(avg_gx, avg_gy), xytext=(0, 0),
                        arrowprops=dict(arrowstyle="->,head_width=0.25",
                                        color=GREEN, lw=3.5))
            # Offset label above and to the right to avoid blue label
            ax.text(avg_gx + 0.8, avg_gy + 0.6,
                    "Average of batches\n≈ true gradient!", fontsize=10,
                    color=GREEN, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.2", facecolor="#E8F5E9",
                              edgecolor=GREEN, lw=1, alpha=0.9))

        # ── Right info panel ──
        if "takeaway" in phases_done:
            ax_info = fig.add_axes([0.65, 0.12, 0.32, 0.70])
            ax_info.set_xlim(0, 10)
            ax_info.set_ylim(0, 10)
            ax_info.axis("off")
            ax_info.add_patch(FancyBboxPatch(
                (0.1, 0.1), 9.8, 9.8, boxstyle="round,pad=0.4",
                facecolor=PANEL_BG, edgecolor=GREEN, lw=2))

            lines = [
                (9.0, "Key Insight", 16, GREEN, "bold"),
                (7.6, "Each batch gradient", 12, TEXT, "normal"),
                (6.9, "points roughly the", 12, TEXT, "normal"),
                (6.2, "right direction", 13, GREEN, "bold"),
                (4.8, "Noise actually helps!", 13, PURPLE, "bold"),
                (3.8, "It prevents getting", 11, TEXT, "normal"),
                (3.1, "stuck in bad local", 11, TEXT, "normal"),
                (2.4, "minima", 11, TEXT, "normal"),
                (1.0, "More batches =\nmore updates =\nfaster learning", 11, ACCENT, "bold"),
            ]
            for yp, txt, fs, col, fw in lines:
                ax_info.text(5, yp, txt, fontsize=fs, color=col,
                             ha="center", fontweight=fw)

        frames.append(fig_to_pil(fig))
        durs.append(4000)

    save_gif(frames, durs, "batch_slide04_why_sgd_works.gif")


# ── Main ────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("Generating batch size & SGD training slides...")
    print("  Slide 1: Why mini-batches...")
    make_slide1()
    print("  Slide 2: Batch size tradeoffs...")
    make_slide2()
    print("  Slide 3: Epochs & math...")
    make_slide3()
    print("  Slide 4: Why SGD works...")
    make_slide4()
    print("Done.")
