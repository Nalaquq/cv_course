"""
Generate slides + GIFs explaining the Perceptron for non-experts.

Static text is always visible (never fades); only charts/diagrams animate.
Output mixes PNGs (text-heavy) and GIFs (animated charts).

Slides:
  1. PNG  — Biological neuron vs perceptron diagram
  2. PNG  — Weights, bias, and activation
  2b.GIF  — The activation function in depth (step function math)
  2c.GIF  — Scalars vs vectors, and vector magnitude
  2d.GIF  — Vectors as arrays: add element-by-element, no arrows needed
  3a.GIF  — Dot product: the element-by-element computation (progressive reveal)
  3b.GIF  — Dot product as projection: what the sign means geometrically
  3c.GIF  — Connecting w, the boundary line, and bias
  4. GIF  — Orthogonality & the decision boundary
  5. GIF  — Perceptron learning (boundary adjusts over iterations)
  6. GIF  — Full 2D classification demo
  6b.GIF  — No unique solution: different runs find different boundaries
  7. GIF  — Limitations: the XOR problem
  8. GIF  — An image is a grid of numbers
  9. GIF  — Flattening: from grid to vector (row-by-row unrolling)
 10. GIF  — Putting it together: perceptron classifies an image
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import (FancyBboxPatch, FancyArrowPatch, Circle,
                                Ellipse, Wedge, Arc)
from matplotlib.lines import Line2D
from PIL import Image

# ── Paths ────────────────────────────────────────────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(SCRIPT_DIR, "demo_photos")

# ── Style (matches existing course slides) ───────────────────────────
BG = "white"
TEXT = "#222222"
SUB = "#555555"
ACCENT = "#3498db"      # blue
ACCENT2 = "#e74c3c"     # red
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


def save_png(fig, name):
    out = os.path.join(OUT_DIR, name)
    fig.savefig(out, dpi=DPI, facecolor=BG, bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)
    print(f"  Saved: {out}")


def save_gif(frames, durations, name):
    target = frames[0].size
    frames = [f.resize(target, Image.LANCZOS) if f.size != target else f
              for f in frames]
    # Hold on the last frame for 60 seconds so the slide stays visible
    # while lecturing, then set loop=1 so it only plays once.
    durations[-1] = 60_000
    out = os.path.join(OUT_DIR, name)
    frames[0].save(out, save_all=True, append_images=frames[1:],
                   duration=durations, loop=1, optimize=True)
    print(f"  Saved: {out}")


# =====================================================================
# SLIDE 0 — PNG: ML is about finding patterns in data
# =====================================================================
def make_slide0():
    """
    Static PNG slide.  Left panel explains the core idea of ML.
    Right side shows a simple table where y = x1 + 2*x2 and invites
    the student to spot the pattern.
    """
    fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

    # --- Title ---
    fig.text(0.5, 0.95,
             "Machine Learning: Finding Patterns in Data",
             fontsize=30, fontweight="bold", color=TEXT, ha="center")
    fig.text(0.5, 0.895,
             "At its core, ML is about discovering the relationship "
             "between inputs and outputs.",
             fontsize=16, color=SUB, ha="center")

    # --- Left panel ---
    ax_t = fig.add_axes([0.02, 0.04, 0.30, 0.78])
    ax_t.set_xlim(0, 10)
    ax_t.set_ylim(0, 10)
    ax_t.axis("off")
    bg_box = FancyBboxPatch((0.1, 0.1), 9.8, 9.8,
                             boxstyle="round,pad=0.4",
                             facecolor="#f8f9fa", edgecolor=ACCENT,
                             lw=2)
    ax_t.add_patch(bg_box)

    info = [
        (9.3, "The Big Idea", 17, ACCENT, "bold"),
        (8.2, "We have data with", 13, TEXT, "normal"),
        (7.5, "inputs (x) and an", 13, TEXT, "normal"),
        (6.8, "output (y).", 13, TEXT, "normal"),
        (5.6, "The goal:", 14, ACCENT2, "bold"),
        (4.8, "Find the rule that", 13, TEXT, "normal"),
        (4.1, "turns x into y.", 13, TEXT, "normal"),
        (2.9, "If we find the pattern,", 13, GREEN, "bold"),
        (2.2, "we can predict y for", 13, GREEN, "bold"),
        (1.5, "new, unseen inputs.", 13, GREEN, "bold"),
        (0.4, "Can you spot the\npattern in this table?", 12, PURPLE, "bold"),
    ]
    for yp, txt, fs, col, fw in info:
        ax_t.text(5, yp, txt, fontsize=fs, color=col, ha="center",
                  fontweight=fw)

    # --- Right side: data table ---
    # y = x1 + 2*x2
    data = [
        (1, 2, 5),
        (3, 1, 5),
        (2, 4, 10),
        (5, 3, 11),
        (0, 6, 12),
        (4, 0, 4),
        (1, 5, 11),
        (6, 2, 10),
    ]

    # Table position in figure coords
    table_left = 0.38
    table_right = 0.92
    table_top = 0.80
    row_h = 0.065
    col_w = (table_right - table_left) / 3
    col_centers = [table_left + col_w * (i + 0.5) for i in range(3)]

    # Header background
    header_bg = FancyBboxPatch(
        (table_left, table_top - row_h), table_right - table_left, row_h,
        boxstyle="round,pad=0.005",
        facecolor=ACCENT, alpha=0.12,
        edgecolor=ACCENT, lw=2,
        transform=fig.transFigure)
    fig.patches.append(header_bg)

    # Header labels
    headers = [("x\u2081", ACCENT), ("x\u2082", ACCENT), ("y", GREEN)]
    for ci, (hdr, col) in enumerate(headers):
        fig.text(col_centers[ci], table_top - row_h / 2,
                 hdr, fontsize=20, color=col, fontweight="bold",
                 ha="center", va="center", fontfamily="monospace")

    # Data rows
    for ri, (x1, x2, y) in enumerate(data):
        ry = table_top - (ri + 1.5) * row_h

        # Alternating row background
        if ri % 2 == 0:
            row_bg = FancyBboxPatch(
                (table_left, ry - row_h / 2),
                table_right - table_left, row_h,
                boxstyle="square,pad=0",
                facecolor="#f0f0f0", alpha=0.5,
                edgecolor="none",
                transform=fig.transFigure)
            fig.patches.append(row_bg)

        fig.text(col_centers[0], ry, str(x1),
                 fontsize=18, color=TEXT, fontweight="bold",
                 ha="center", va="center", fontfamily="monospace")
        fig.text(col_centers[1], ry, str(x2),
                 fontsize=18, color=TEXT, fontweight="bold",
                 ha="center", va="center", fontfamily="monospace")
        fig.text(col_centers[2], ry, str(y),
                 fontsize=18, color=GREEN, fontweight="bold",
                 ha="center", va="center", fontfamily="monospace")

    # Horizontal line under header
    fig.lines.append(plt.Line2D(
        [table_left, table_right], [table_top - row_h, table_top - row_h],
        color=ACCENT, lw=2, transform=fig.transFigure, clip_on=False))

    # Question mark / prompt at bottom
    question_y = table_top - (len(data) + 2) * row_h
    fig.text(col_centers[0], question_y, "7",
             fontsize=18, color=TEXT, fontweight="bold",
             ha="center", va="center", fontfamily="monospace")
    fig.text(col_centers[1], question_y, "3",
             fontsize=18, color=TEXT, fontweight="bold",
             ha="center", va="center", fontfamily="monospace")
    fig.text(col_centers[2], question_y, "?",
             fontsize=22, color=ACCENT2, fontweight="bold",
             ha="center", va="center", fontfamily="monospace")

    # Arrow pointing to the question mark
    fig.text((col_centers[2] + table_right) / 2 + 0.02, question_y,
             "\u2190  What goes here?",
             fontsize=14, color=ACCENT2, fontweight="bold",
             ha="left", va="center",
             transform=fig.transFigure)

    # Bottom hint
    fig.text(0.65, 0.05,
             "Hint: y  =  x\u2081  +  2 \u00d7 x\u2082",
             fontsize=18, color=PURPLE, fontweight="bold",
             ha="center", fontfamily="monospace")
    fig.text(0.65, 0.02,
             "The answer is 7 + 2(3) = 13.   "
             "ML finds rules like this automatically!",
             fontsize=14, color=SUB, ha="center")

    out = os.path.join(OUT_DIR, "perceptron_slide00_ml_patterns.png")
    fig.savefig(out, dpi=DPI, facecolor=BG,
                bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)
    print(f"  Saved: {out}")


# =====================================================================
# SLIDE 0b — PNG: Algebraic notation — drop the × sign
# =====================================================================
def make_slide0b():
    """
    Static PNG.  Same table as slide 0 (y = x1 + 2*x2) but now teaches
    the algebraic convention: we drop the multiplication sign between
    a constant and a variable, writing 2x₂ instead of 2 × x₂.
    Uses mathtext ($x_1$) for proper subscript rendering.
    """
    fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

    # --- Title ---
    fig.text(0.5, 0.95,
             "Algebraic Notation: Dropping the \u00d7 Sign",
             fontsize=30, fontweight="bold", color=TEXT, ha="center")
    fig.text(0.5, 0.895,
             "In algebra, we leave out the multiplication sign "
             "when it\u2019s between a number and a variable.",
             fontsize=16, color=SUB, ha="center")

    # --- Left panel ---
    ax_t = fig.add_axes([0.02, 0.04, 0.30, 0.78])
    ax_t.set_xlim(0, 10)
    ax_t.set_ylim(0, 10)
    ax_t.axis("off")
    bg_box = FancyBboxPatch((0.1, 0.1), 9.8, 9.8,
                             boxstyle="round,pad=0.4",
                             facecolor="#f8f9fa", edgecolor=ACCENT,
                             lw=2)
    ax_t.add_patch(bg_box)

    info = [
        (9.3, "The Convention", 17, ACCENT, "bold"),
        (8.2, "In arithmetic we write", 14, TEXT, "normal"),
        (7.3, "2 \u00d7 3 = 6", 16, ORANGE, "bold"),
        (6.1, "In algebra, when a", 14, TEXT, "normal"),
        (5.3, "number sits next to a", 14, TEXT, "normal"),
        (4.5, "variable, the \u00d7 is implied.", 14, TEXT, "normal"),
        (3.2, "We use subscripts to", 14, TEXT, "normal"),
        (2.4, "label different inputs.", 14, TEXT, "normal"),
        (1.2, "Fewer symbols = cleaner!", 13, PURPLE, "bold"),
    ]
    for yp, txt, fs, col, fw in info:
        ax_t.text(5, yp, txt, fontsize=fs, color=col, ha="center",
                  fontweight=fw)

    # --- Right side: table (upper portion) ---
    data = [
        (1, 2, 5),
        (3, 1, 5),
        (2, 4, 10),
        (5, 3, 11),
        (0, 6, 12),
    ]

    table_left = 0.38
    table_right = 0.72
    table_top = 0.82
    row_h = 0.065
    col_w = (table_right - table_left) / 3
    col_centers = [table_left + col_w * (i + 0.5) for i in range(3)]

    # Header background
    header_bg = FancyBboxPatch(
        (table_left, table_top - row_h), table_right - table_left, row_h,
        boxstyle="round,pad=0.005",
        facecolor=ACCENT, alpha=0.12,
        edgecolor=ACCENT, lw=2,
        transform=fig.transFigure)
    fig.patches.append(header_bg)

    # Header labels — use mathtext for subscripts
    headers = [(r"$x_1$", ACCENT), (r"$x_2$", ACCENT), (r"$y$", GREEN)]
    for ci, (hdr, col) in enumerate(headers):
        fig.text(col_centers[ci], table_top - row_h / 2,
                 hdr, fontsize=22, color=col, fontweight="bold",
                 ha="center", va="center")

    fig.lines.append(plt.Line2D(
        [table_left, table_right], [table_top - row_h, table_top - row_h],
        color=ACCENT, lw=2, transform=fig.transFigure, clip_on=False))

    # Data rows
    for ri, (x1, x2, y) in enumerate(data):
        ry = table_top - (ri + 1.5) * row_h

        if ri % 2 == 0:
            row_bg = FancyBboxPatch(
                (table_left, ry - row_h / 2),
                table_right - table_left, row_h,
                boxstyle="square,pad=0",
                facecolor="#f0f0f0", alpha=0.5,
                edgecolor="none",
                transform=fig.transFigure)
            fig.patches.append(row_bg)

        fig.text(col_centers[0], ry, str(x1),
                 fontsize=18, color=TEXT, fontweight="bold",
                 ha="center", va="center", fontfamily="monospace")
        fig.text(col_centers[1], ry, str(x2),
                 fontsize=18, color=TEXT, fontweight="bold",
                 ha="center", va="center", fontfamily="monospace")
        fig.text(col_centers[2], ry, str(y),
                 fontsize=18, color=GREEN, fontweight="bold",
                 ha="center", va="center", fontfamily="monospace")

    # --- Notation transformation (below table, spread evenly) ---
    # Available vertical space: table bottom ~0.43 down to bottom bar ~0.08
    # Elements: before_label, before_box, arrow, after_label, after_box

    # "Before" label
    fig.text(0.39, 0.40,
             "What we wrote before:",
             fontsize=14, color=SUB, ha="left")

    # "Before" box
    before_bg = FancyBboxPatch(
        (0.38, 0.30), 0.36, 0.07,
        boxstyle="round,pad=0.008",
        facecolor=ORANGE, alpha=0.08,
        edgecolor=ORANGE, lw=2,
        transform=fig.transFigure)
    fig.patches.append(before_bg)
    fig.text(0.56, 0.335,
             r"$y \;=\; x_1 \;+\; 2 \times x_2$",
             fontsize=24, color=ORANGE, fontweight="bold",
             ha="center", va="center")

    # Arrow
    fig.text(0.56, 0.255,
             "\u2193   drop the \u00d7 sign   \u2193",
             fontsize=15, color=PURPLE, fontweight="bold",
             ha="center", va="center")

    # "After" label
    fig.text(0.39, 0.215,
             "How we write it in algebra:",
             fontsize=14, color=SUB, ha="left")

    # "After" box
    after_bg = FancyBboxPatch(
        (0.38, 0.12), 0.36, 0.07,
        boxstyle="round,pad=0.008",
        facecolor=GREEN, alpha=0.10,
        edgecolor=GREEN, lw=2,
        transform=fig.transFigure)
    fig.patches.append(after_bg)
    fig.text(0.56, 0.155,
             r"$y \;=\; x_1 \;+\; 2x_2$",
             fontsize=26, color=GREEN, fontweight="bold",
             ha="center", va="center")

    # --- More examples (far right, well spaced) ---
    ex_x = 0.88
    fig.text(ex_x, 0.80,
             "More Examples", fontsize=15, color=ACCENT,
             fontweight="bold", ha="center")

    examples = [
        (r"$3 \times a$",     r"$3a$",     0.72),
        (r"$5 \times x_1$",   r"$5x_1$",   0.63),
        (r"$a \times b$",     r"$ab$",      0.54),
        (r"$1 \times x$",     r"$x$",       0.45),
    ]
    for before, after, ey in examples:
        fig.text(ex_x - 0.05, ey,
                 before, fontsize=16, color=ORANGE,
                 ha="right", va="center")
        fig.text(ex_x, ey,
                 "\u2192", fontsize=16, color=TEXT,
                 ha="center", va="center")
        fig.text(ex_x + 0.05, ey,
                 after, fontsize=16, color=GREEN, fontweight="bold",
                 ha="left", va="center")

    fig.text(ex_x, 0.36,
             "The \u00d7 is still there \u2014\njust invisible!",
             fontsize=12, color=SUB, ha="center")

    # --- Bottom bar ---
    fig.text(0.5, 0.04,
             r"From now on:   $y = x_1 + 2x_2$",
             fontsize=18, color=ACCENT, fontweight="bold",
             ha="center", fontstyle="italic")

    out = os.path.join(OUT_DIR, "perceptron_slide00b_notation.png")
    fig.savefig(out, dpi=DPI, facecolor=BG,
                bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)
    print(f"  Saved: {out}")


# =====================================================================
# SLIDE 0c — PNG: ML finds the weights — summation notation
# =====================================================================
def make_slide0c():
    """
    Static PNG.  Explains that ML is about finding the right weights (w)
    for each feature (x).  Builds from the simple y = w1*x1 + w2*x2
    to the general summation notation y = Σ wi*xi.
    """
    fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

    # --- Title ---
    fig.text(0.5, 0.95,
             "Machine Learning Finds the Weights",
             fontsize=30, fontweight="bold", color=TEXT, ha="center")
    fig.text(0.5, 0.895,
             "We know the inputs (features) and the output \u2014 "
             "the machine learns the coefficients.",
             fontsize=16, color=SUB, ha="center")

    # --- Left panel ---
    ax_t = fig.add_axes([0.02, 0.04, 0.30, 0.78])
    ax_t.set_xlim(0, 10)
    ax_t.set_ylim(0, 10)
    ax_t.axis("off")
    bg_box = FancyBboxPatch((0.1, 0.1), 9.8, 9.8,
                             boxstyle="round,pad=0.4",
                             facecolor="#f8f9fa", edgecolor=ACCENT,
                             lw=2)
    ax_t.add_patch(bg_box)

    info = [
        (9.3, "The Key Question", 17, ACCENT, "bold"),
        (8.1, "We have features", 14, TEXT, "normal"),
        (7.3, r"($x_1, x_2, \ldots, x_n$)", 14, ACCENT, "bold"),
        (6.3, "and an output  y.", 14, TEXT, "normal"),
        (5.1, "What coefficient (weight)", 14, TEXT, "normal"),
        (4.3, "goes in front of each", 14, TEXT, "normal"),
        (3.5, "feature?", 14, TEXT, "normal"),
        (2.2, "With 2 features, you", 13, SUB, "normal"),
        (1.5, "might guess. With 1000", 13, SUB, "normal"),
        (0.8, "features, you can\u2019t.", 13, SUB, "normal"),
    ]
    for yp, txt, fs, col, fw in info:
        ax_t.text(5, yp, txt, fontsize=fs, color=col, ha="center",
                  fontweight=fw)

    # --- Right side: build up from simple to general ---
    # Usable vertical range: ~0.82 (below subtitle) to ~0.08 (above footer)
    # 5 elements, spread evenly

    # 1. The simple case we already know
    fig.text(0.65, 0.80,
             "Our example (2 features):",
             fontsize=15, color=SUB, ha="center")

    simple_bg = FancyBboxPatch(
        (0.42, 0.70), 0.46, 0.07,
        boxstyle="round,pad=0.008",
        facecolor=ORANGE, alpha=0.08,
        edgecolor=ORANGE, lw=2,
        transform=fig.transFigure)
    fig.patches.append(simple_bg)
    fig.text(0.65, 0.735,
             r"$y \;=\; w_1 x_1 \;+\; w_2 x_2$",
             fontsize=26, color=ORANGE, fontweight="bold",
             ha="center", va="center")

    # Color-coded labels
    fig.text(0.50, 0.67,
             r"$w$ = weights (what ML learns)",
             fontsize=13, color=ACCENT2, ha="left")
    fig.text(0.50, 0.635,
             r"$x$ = features (what we measure)",
             fontsize=13, color=ACCENT, ha="left")

    # 2. Expand to more features
    fig.text(0.65, 0.58,
             "But what if we have many features?",
             fontsize=15, color=PURPLE, fontweight="bold",
             ha="center")

    expand_bg = FancyBboxPatch(
        (0.38, 0.48), 0.54, 0.07,
        boxstyle="round,pad=0.008",
        facecolor=ACCENT, alpha=0.06,
        edgecolor=ACCENT, lw=2,
        transform=fig.transFigure)
    fig.patches.append(expand_bg)
    fig.text(0.65, 0.515,
             r"$y \;=\; w_1 x_1 + w_2 x_2 + w_3 x_3 "
             r"+ \;\cdots\; + w_n x_n$",
             fontsize=20, color=TEXT, fontweight="bold",
             ha="center", va="center")

    # 3. Arrow to compact notation
    fig.text(0.65, 0.43,
             "\u2193   we write this compactly as   \u2193",
             fontsize=15, color=PURPLE, fontweight="bold",
             ha="center")

    # 4. Summation notation — the big reveal
    sigma_bg = FancyBboxPatch(
        (0.42, 0.28), 0.46, 0.11,
        boxstyle="round,pad=0.012",
        facecolor=GREEN, alpha=0.08,
        edgecolor=GREEN, lw=3,
        transform=fig.transFigure)
    fig.patches.append(sigma_bg)
    fig.text(0.65, 0.34,
             r"$y \;=\; \sum_{i=1}^{n} w_i \, x_i$",
             fontsize=36, color=GREEN, fontweight="bold",
             ha="center", va="center")

    # 5. Explain the sigma parts
    fig.text(0.42, 0.23,
             r"$\sum$  = sum up everything",
             fontsize=14, color=TEXT, ha="left")
    fig.text(0.42, 0.19,
             r"$i = 1$  to  $n$  = from the first feature to the last",
             fontsize=14, color=TEXT, ha="left")
    fig.text(0.42, 0.15,
             r"$w_i x_i$  = each weight times its feature",
             fontsize=14, color=TEXT, ha="left")
    fig.text(0.42, 0.11,
             r"$n$  = total number of features",
             fontsize=14, color=TEXT, ha="left")

    # --- Bottom bar ---
    fig.text(0.5, 0.04,
             "ML\u2019s job: find the best values for  "
             r"$w_1, w_2, \ldots, w_n$"
             "  so the predictions match the data.",
             fontsize=15, color=ACCENT, fontweight="bold",
             ha="center", fontstyle="italic")

    out = os.path.join(OUT_DIR, "perceptron_slide00c_weights.png")
    fig.savefig(out, dpi=DPI, facecolor=BG,
                bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)
    print(f"  Saved: {out}")


# =====================================================================
# SLIDE 0d — PNG: Reveal the weights from our table
# =====================================================================
def make_slide0d():
    """
    Static PNG.  Shows the original table from slide 0, reveals that
    w1 = 1 and w2 = 2, and writes the formal equation.  Verifies with
    a couple of rows from the table.
    """
    fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

    # --- Title ---
    fig.text(0.5, 0.95,
             "Revealing the Weights",
             fontsize=30, fontweight="bold", color=TEXT, ha="center")
    fig.text(0.5, 0.895,
             "The pattern in our data was hiding two weights: "
             r"$w_1 = 1$  and  $w_2 = 2$",
             fontsize=16, color=SUB, ha="center")

    # --- Left panel ---
    ax_t = fig.add_axes([0.02, 0.04, 0.28, 0.78])
    ax_t.set_xlim(0, 10)
    ax_t.set_ylim(0, 10)
    ax_t.axis("off")
    bg_box = FancyBboxPatch((0.1, 0.1), 9.8, 9.8,
                             boxstyle="round,pad=0.4",
                             facecolor="#f8f9fa", edgecolor=ACCENT,
                             lw=2)
    ax_t.add_patch(bg_box)

    info = [
        (9.3, "What ML Discovered", 16, ACCENT, "bold"),
        (8.1, "The rule is:", 14, TEXT, "normal"),
        (7.0, r"$y = 1 \cdot x_1 + 2 \cdot x_2$", 15, GREEN, "bold"),
        (5.7, "Or in algebraic form:", 14, TEXT, "normal"),
        (4.6, r"$y = x_1 + 2x_2$", 16, GREEN, "bold"),
        (3.3, "The weights are the", 14, TEXT, "normal"),
        (2.5, "numbers that multiply", 14, TEXT, "normal"),
        (1.7, "each feature.", 14, TEXT, "normal"),
        (0.5, "ML finds these for us!", 13, PURPLE, "bold"),
    ]
    for yp, txt, fs, col, fw in info:
        ax_t.text(5, yp, txt, fontsize=fs, color=col, ha="center",
                  fontweight=fw)

    # --- Table (centre-right, upper portion) ---
    data = [
        (1, 2, 5),
        (3, 1, 5),
        (2, 4, 10),
        (5, 3, 11),
        (0, 6, 12),
        (4, 0, 4),
    ]

    table_left = 0.33
    table_right = 0.68
    table_top = 0.82
    row_h = 0.055
    col_w = (table_right - table_left) / 3
    col_centers = [table_left + col_w * (i + 0.5) for i in range(3)]

    # Header
    header_bg = FancyBboxPatch(
        (table_left, table_top - row_h), table_right - table_left, row_h,
        boxstyle="round,pad=0.005",
        facecolor=ACCENT, alpha=0.12,
        edgecolor=ACCENT, lw=2,
        transform=fig.transFigure)
    fig.patches.append(header_bg)

    headers = [(r"$x_1$", ACCENT), (r"$x_2$", ACCENT), (r"$y$", GREEN)]
    for ci, (hdr, col) in enumerate(headers):
        fig.text(col_centers[ci], table_top - row_h / 2,
                 hdr, fontsize=20, color=col, fontweight="bold",
                 ha="center", va="center")

    fig.lines.append(plt.Line2D(
        [table_left, table_right], [table_top - row_h, table_top - row_h],
        color=ACCENT, lw=2, transform=fig.transFigure, clip_on=False))

    for ri, (x1, x2, y) in enumerate(data):
        ry = table_top - (ri + 1.5) * row_h

        if ri % 2 == 0:
            row_bg = FancyBboxPatch(
                (table_left, ry - row_h / 2),
                table_right - table_left, row_h,
                boxstyle="square,pad=0",
                facecolor="#f0f0f0", alpha=0.5,
                edgecolor="none",
                transform=fig.transFigure)
            fig.patches.append(row_bg)

        fig.text(col_centers[0], ry, str(x1),
                 fontsize=17, color=TEXT, fontweight="bold",
                 ha="center", va="center", fontfamily="monospace")
        fig.text(col_centers[1], ry, str(x2),
                 fontsize=17, color=TEXT, fontweight="bold",
                 ha="center", va="center", fontfamily="monospace")
        fig.text(col_centers[2], ry, str(y),
                 fontsize=17, color=GREEN, fontweight="bold",
                 ha="center", va="center", fontfamily="monospace")

    # --- Weight reveal (right of table) ---
    fig.text(0.82, 0.80,
             "The Weights", fontsize=16, color=ACCENT2,
             fontweight="bold", ha="center")

    w1_bg = FancyBboxPatch(
        (0.72, 0.70), 0.20, 0.06,
        boxstyle="round,pad=0.008",
        facecolor=ACCENT2, alpha=0.08,
        edgecolor=ACCENT2, lw=2,
        transform=fig.transFigure)
    fig.patches.append(w1_bg)
    fig.text(0.82, 0.73,
             r"$w_1 = 1$", fontsize=22, color=ACCENT2,
             fontweight="bold", ha="center", va="center")

    w2_bg = FancyBboxPatch(
        (0.72, 0.61), 0.20, 0.06,
        boxstyle="round,pad=0.008",
        facecolor=ORANGE, alpha=0.08,
        edgecolor=ORANGE, lw=2,
        transform=fig.transFigure)
    fig.patches.append(w2_bg)
    fig.text(0.82, 0.64,
             r"$w_2 = 2$", fontsize=22, color=ORANGE,
             fontweight="bold", ha="center", va="center")

    # --- Formal equation (below table, centred) ---
    table_bottom = table_top - (len(data) + 1.5) * row_h

    eq_label_y = table_bottom - 0.04
    fig.text(0.50, eq_label_y,
             "The formal equation:",
             fontsize=15, color=SUB, ha="center")

    eq_y = eq_label_y - 0.06
    eq_bg = FancyBboxPatch(
        (0.33, eq_y - 0.02), 0.56, 0.07,
        boxstyle="round,pad=0.008",
        facecolor=GREEN, alpha=0.08,
        edgecolor=GREEN, lw=3,
        transform=fig.transFigure)
    fig.patches.append(eq_bg)
    fig.text(0.61, eq_y + 0.015,
             r"$y \;=\; \sum_{i=1}^{n} w_i \, x_i"
             r" \;=\; w_1 x_1 + w_2 x_2"
             r" \;=\; 1 \cdot x_1 + 2 \cdot x_2$",
             fontsize=20, color=GREEN, fontweight="bold",
             ha="center", va="center")

    # --- Verification rows ---
    verify_y = eq_y - 0.07
    fig.text(0.50, verify_y,
             "Verify with the table:",
             fontsize=14, color=SUB, ha="center")

    checks = [
        (1, 2, 5,  "1(1) + 2(2) = 1 + 4 = 5"),
        (5, 3, 11, "1(5) + 2(3) = 5 + 6 = 11"),
        (4, 0, 4,  "1(4) + 2(0) = 4 + 0 = 4"),
    ]
    for ci, (x1, x2, y, calc) in enumerate(checks):
        cy = verify_y - 0.04 - ci * 0.035
        fig.text(0.38, cy,
                 r"$x_1=" + str(x1) + r",\; x_2=" + str(x2) + r"$:",
                 fontsize=13, color=TEXT, ha="left", va="center")
        fig.text(0.56, cy,
                 calc, fontsize=13, color=ORANGE, fontweight="bold",
                 ha="left", va="center", fontfamily="monospace")
        fig.text(0.84, cy,
                 r"$y = " + str(y) + r"$ \checkmark",
                 fontsize=13, color=GREEN, fontweight="bold",
                 ha="left", va="center")

    # --- Bottom bar ---
    fig.text(0.5, 0.04,
             "The machine learned that "
             r"$w_1 = 1$  and  $w_2 = 2$"
             "  \u2014 exactly the pattern in the data.",
             fontsize=15, color=ACCENT, fontweight="bold",
             ha="center", fontstyle="italic")

    out = os.path.join(OUT_DIR, "perceptron_slide00d_reveal_weights.png")
    fig.savefig(out, dpi=DPI, facecolor=BG,
                bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)
    print(f"  Saved: {out}")


# =====================================================================
# SLIDE 0e — PNG: Predicting Housing Prices (introduce the problem)
# =====================================================================
def make_slide0e():
    """
    Static PNG.  Introduces the housing price prediction problem.
    Left panel explains supervised learning / labeled data.
    Right side shows a data table with realistic housing data.
    """
    fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

    # --- Title ---
    fig.text(0.5, 0.95,
             "Predicting Housing Prices: A Real-World Example",
             fontsize=28, fontweight="bold", color=TEXT, ha="center")
    fig.text(0.5, 0.895,
             "Applying linear regression to predict home values from features",
             fontsize=16, color=SUB, ha="center")

    # --- Left panel ---
    ax_t = fig.add_axes([0.02, 0.04, 0.30, 0.78])
    ax_t.set_xlim(0, 10)
    ax_t.set_ylim(0, 10)
    ax_t.axis("off")
    bg_box = FancyBboxPatch((0.1, 0.1), 9.8, 9.8,
                             boxstyle="round,pad=0.4",
                             facecolor="#f8f9fa", edgecolor=ACCENT,
                             lw=2)
    ax_t.add_patch(bg_box)

    info = [
        (9.3, "Supervised Learning", 16, ACCENT, "bold"),
        (8.3, "We have labeled data:", 14, TEXT, "normal"),
        (7.5, "inputs (features) and a", 14, TEXT, "normal"),
        (6.7, "known output (label).", 14, TEXT, "normal"),
        (5.5, "Features:", 14, TEXT, "bold"),
        (4.7, r"$x_1$ = bedrooms", 14, ORANGE, "bold"),
        (3.9, r"$x_2$ = square feet", 14, ORANGE, "bold"),
        (2.7, "Label:", 14, TEXT, "bold"),
        (1.9, r"$y$ = sale price", 14, GREEN, "bold"),
        (0.6, "Goal: learn the pattern!", 13, PURPLE, "bold"),
    ]
    for yp, txt, fs, col, fw in info:
        ax_t.text(5, yp, txt, fontsize=fs, color=col, ha="center",
                  fontweight=fw)

    # --- Data table (centre-right) ---
    data = [
        (2, "1,200", "$220,000"),
        (3, "1,500", "$300,000"),
        (4, "1,800", "$380,000"),
        (3, "2,000", "$350,000"),
        (5, "2,200", "$470,000"),
        (2, "1,600", "$260,000"),
    ]

    table_left = 0.36
    table_right = 0.92
    table_top = 0.82
    row_h = 0.06
    col_w = (table_right - table_left) / 3
    col_centers = [table_left + col_w * (i + 0.5) for i in range(3)]

    # Header
    header_bg = FancyBboxPatch(
        (table_left, table_top - row_h), table_right - table_left, row_h,
        boxstyle="round,pad=0.005",
        facecolor=ACCENT, alpha=0.12,
        edgecolor=ACCENT, lw=2,
        transform=fig.transFigure)
    fig.patches.append(header_bg)

    headers = [
        (r"Bedrooms ($x_1$)", ACCENT),
        (r"Sq Ft ($x_2$)", ACCENT),
        (r"Price ($y$)", GREEN),
    ]
    for ci, (hdr, col) in enumerate(headers):
        fig.text(col_centers[ci], table_top - row_h / 2,
                 hdr, fontsize=17, color=col, fontweight="bold",
                 ha="center", va="center")

    fig.lines.append(plt.Line2D(
        [table_left, table_right], [table_top - row_h, table_top - row_h],
        color=ACCENT, lw=2, transform=fig.transFigure, clip_on=False))

    for ri, (beds, sqft, price) in enumerate(data):
        ry = table_top - (ri + 1.5) * row_h

        if ri % 2 == 0:
            row_bg = FancyBboxPatch(
                (table_left, ry - row_h / 2),
                table_right - table_left, row_h,
                boxstyle="square,pad=0",
                facecolor="#f0f0f0", alpha=0.5,
                edgecolor="none",
                transform=fig.transFigure)
            fig.patches.append(row_bg)

        fig.text(col_centers[0], ry, str(beds),
                 fontsize=17, color=TEXT, fontweight="bold",
                 ha="center", va="center", fontfamily="monospace")
        fig.text(col_centers[1], ry, sqft,
                 fontsize=17, color=TEXT, fontweight="bold",
                 ha="center", va="center", fontfamily="monospace")
        fig.text(col_centers[2], ry, price,
                 fontsize=17, color=GREEN, fontweight="bold",
                 ha="center", va="center", fontfamily="monospace")

    # --- Formula below table ---
    table_bottom = table_top - (len(data) + 1.5) * row_h

    eq_label_y = table_bottom - 0.03
    fig.text(0.64, eq_label_y,
             "The model we want to learn:",
             fontsize=15, color=SUB, ha="center")

    eq_y = eq_label_y - 0.055
    eq_bg = FancyBboxPatch(
        (0.38, eq_y - 0.02), 0.52, 0.06,
        boxstyle="round,pad=0.008",
        facecolor=GREEN, alpha=0.08,
        edgecolor=GREEN, lw=3,
        transform=fig.transFigure)
    fig.patches.append(eq_bg)
    fig.text(0.64, eq_y + 0.01,
             r"$y \;=\; \sum_{i=1}^{n} w_i \, x_i"
             r" \;=\; w_1 x_1 + w_2 x_2$",
             fontsize=20, color=GREEN, fontweight="bold",
             ha="center", va="center")

    # Weight meanings
    w_y = eq_y - 0.06
    fig.text(0.50, w_y,
             r"$w_1$ = ?  (weight for bedrooms)",
             fontsize=14, color=ACCENT2, fontweight="bold",
             ha="left", va="center")
    fig.text(0.50, w_y - 0.035,
             r"$w_2$ = ?  (weight for sq ft)",
             fontsize=14, color=ORANGE, fontweight="bold",
             ha="left", va="center")

    # --- Bottom bar ---
    fig.text(0.5, 0.04,
             "If we can find the right weights, "
             "we can predict the price of any house.",
             fontsize=15, color=ACCENT, fontweight="bold",
             ha="center", fontstyle="italic")

    out = os.path.join(OUT_DIR, "perceptron_slide00e_housing_intro.png")
    fig.savefig(out, dpi=DPI, facecolor=BG,
                bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)
    print(f"  Saved: {out}")


# =====================================================================
# SLIDE 0f — PNG: The Linear Regression Model
# =====================================================================
def make_slide0f():
    """
    Static PNG.  Shows the linear regression equation with learned weights,
    and verifies against rows from the housing data table.
    """
    fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

    # --- Title ---
    fig.text(0.5, 0.95,
             "The Linear Regression Model",
             fontsize=30, fontweight="bold", color=TEXT, ha="center")
    fig.text(0.5, 0.895,
             "Finding weights that minimize prediction error",
             fontsize=16, color=SUB, ha="center")

    # --- Left panel ---
    ax_t = fig.add_axes([0.02, 0.04, 0.30, 0.78])
    ax_t.set_xlim(0, 10)
    ax_t.set_ylim(0, 10)
    ax_t.axis("off")
    bg_box = FancyBboxPatch((0.1, 0.1), 9.8, 9.8,
                             boxstyle="round,pad=0.4",
                             facecolor="#f8f9fa", edgecolor=ACCENT,
                             lw=2)
    ax_t.add_patch(bg_box)

    info = [
        (9.3, "Linear Regression", 16, ACCENT, "bold"),
        (8.3, "A supervised learning", 14, TEXT, "normal"),
        (7.5, "model that finds weights", 14, TEXT, "normal"),
        (6.7, "to minimize prediction", 14, TEXT, "normal"),
        (5.9, "error.", 14, TEXT, "normal"),
        (4.7, "It assumes a linear", 14, TEXT, "normal"),
        (3.9, "relationship between", 14, TEXT, "normal"),
        (3.1, "inputs and output:", 14, TEXT, "normal"),
        (1.9, r"$y = w_1 x_1 + w_2 x_2$", 16, GREEN, "bold"),
        (0.6, "ML finds the best weights!", 13, PURPLE, "bold"),
    ]
    for yp, txt, fs, col, fw in info:
        ax_t.text(5, yp, txt, fontsize=fs, color=col, ha="center",
                  fontweight=fw)

    # --- Weights reveal (upper right) ---
    fig.text(0.64, 0.82,
             "The Learned Weights", fontsize=18, color=ACCENT2,
             fontweight="bold", ha="center")

    w1_bg = FancyBboxPatch(
        (0.47, 0.72), 0.34, 0.06,
        boxstyle="round,pad=0.008",
        facecolor=ACCENT2, alpha=0.08,
        edgecolor=ACCENT2, lw=2,
        transform=fig.transFigure)
    fig.patches.append(w1_bg)
    fig.text(0.64, 0.75,
             r"$w_1 = 50{,}000$  (per bedroom)",
             fontsize=18, color=ACCENT2,
             fontweight="bold", ha="center", va="center")

    w2_bg = FancyBboxPatch(
        (0.47, 0.63), 0.34, 0.06,
        boxstyle="round,pad=0.008",
        facecolor=ORANGE, alpha=0.08,
        edgecolor=ORANGE, lw=2,
        transform=fig.transFigure)
    fig.patches.append(w2_bg)
    fig.text(0.64, 0.66,
             r"$w_2 = 100$  (per sq ft)",
             fontsize=18, color=ORANGE,
             fontweight="bold", ha="center", va="center")

    # --- Formal equation (middle right) ---
    eq_y = 0.54
    fig.text(0.64, eq_y + 0.04,
             "The trained model:", fontsize=15, color=SUB, ha="center")

    eq_bg = FancyBboxPatch(
        (0.37, eq_y - 0.025), 0.54, 0.06,
        boxstyle="round,pad=0.008",
        facecolor=GREEN, alpha=0.08,
        edgecolor=GREEN, lw=3,
        transform=fig.transFigure)
    fig.patches.append(eq_bg)
    fig.text(0.64, eq_y + 0.005,
             r"$y \;=\; \sum_{i=1}^{2} w_i x_i"
             r" \;=\; 50{,}000 \cdot x_1 + 100 \cdot x_2$",
             fontsize=19, color=GREEN, fontweight="bold",
             ha="center", va="center")

    # --- Verification rows (lower right) ---
    verify_y = 0.42
    fig.text(0.64, verify_y,
             "Verify against the data:", fontsize=15, color=SUB,
             ha="center")

    checks = [
        (2, "1,200", "$220,000",
         "50,000(2) + 100(1,200) = 100,000 + 120,000 = $220,000"),
        (3, "1,500", "$300,000",
         "50,000(3) + 100(1,500) = 150,000 + 150,000 = $300,000"),
        (5, "2,200", "$470,000",
         "50,000(5) + 100(2,200) = 250,000 + 220,000 = $470,000"),
    ]

    for ci, (beds, sqft, price, calc) in enumerate(checks):
        cy = verify_y - 0.05 - ci * 0.07

        # Input line
        fig.text(0.37, cy + 0.015,
                 r"$x_1=" + str(beds) + r",\; x_2=" + sqft.replace(",", "{,}") + r"$",
                 fontsize=13, color=TEXT, ha="left", va="center")

        # Calculation line
        fig.text(0.37, cy - 0.015,
                 calc, fontsize=12, color=ORANGE, fontweight="bold",
                 ha="left", va="center", fontfamily="monospace")

        # Checkmark
        fig.text(0.89, cy,
                 r"$\checkmark$", fontsize=16, color=GREEN,
                 fontweight="bold", ha="center", va="center")

    # --- Bottom bar ---
    fig.text(0.5, 0.04,
             "The model perfectly fits our training data "
             "\u2014 but can it predict new, unseen houses?",
             fontsize=15, color=ACCENT, fontweight="bold",
             ha="center", fontstyle="italic")

    out = os.path.join(OUT_DIR, "perceptron_slide00f_linear_regression.png")
    fig.savefig(out, dpi=DPI, facecolor=BG,
                bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)
    print(f"  Saved: {out}")


# =====================================================================
# SLIDE 0g — PNG: Predicting Unknown Prices
# =====================================================================
def make_slide0g():
    """
    Static PNG.  Shows the payoff — using the trained model to predict
    a new, unseen house's price.
    """
    fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

    # --- Title ---
    fig.text(0.5, 0.95,
             "Predicting Unknown Prices",
             fontsize=30, fontweight="bold", color=TEXT, ha="center")
    fig.text(0.5, 0.895,
             "Using the trained model on a house it has never seen",
             fontsize=16, color=SUB, ha="center")

    # --- Left panel ---
    ax_t = fig.add_axes([0.02, 0.10, 0.30, 0.72])
    ax_t.set_xlim(0, 10)
    ax_t.set_ylim(0, 10)
    ax_t.axis("off")
    bg_box = FancyBboxPatch((0.1, 0.1), 9.8, 9.8,
                             boxstyle="round,pad=0.4",
                             facecolor="#f8f9fa", edgecolor=ACCENT,
                             lw=2)
    ax_t.add_patch(bg_box)

    info = [
        (9.3, "Generalization", 16, ACCENT, "bold"),
        (8.3, "The 6 houses we used", 14, TEXT, "normal"),
        (7.5, "to find the weights are", 14, TEXT, "normal"),
        (6.7, "called the training set.", 14, TEXT, "normal"),
        (5.5, "The real power of ML:", 14, TEXT, "bold"),
        (4.7, "once we have the weights,", 14, TEXT, "normal"),
        (3.9, "we can predict prices for", 14, TEXT, "normal"),
        (3.1, "houses we've never seen.", 14, TEXT, "normal"),
        (1.7, "This is called", 14, TEXT, "normal"),
        (0.8, "generalization.", 15, PURPLE, "bold"),
    ]
    for yp, txt, fs, col, fw in info:
        ax_t.text(5, yp, txt, fontsize=fs, color=col, ha="center",
                  fontweight=fw)

    # --- Trained equation (upper right) ---
    fig.text(0.64, 0.82,
             "Our Trained Model", fontsize=18, color=GREEN,
             fontweight="bold", ha="center")

    eq_bg = FancyBboxPatch(
        (0.37, 0.73), 0.54, 0.06,
        boxstyle="round,pad=0.008",
        facecolor=GREEN, alpha=0.08,
        edgecolor=GREEN, lw=3,
        transform=fig.transFigure)
    fig.patches.append(eq_bg)
    fig.text(0.64, 0.76,
             r"$y \;=\; 50{,}000 \cdot x_1 + 100 \cdot x_2$",
             fontsize=22, color=GREEN, fontweight="bold",
             ha="center", va="center")

    # --- New house prediction (middle right) ---
    fig.text(0.64, 0.66,
             "A new house comes on the market:", fontsize=16,
             color=TEXT, ha="center")

    new_bg = FancyBboxPatch(
        (0.40, 0.56), 0.48, 0.07,
        boxstyle="round,pad=0.01",
        facecolor=ORANGE, alpha=0.08,
        edgecolor=ORANGE, lw=2,
        transform=fig.transFigure)
    fig.patches.append(new_bg)
    fig.text(0.64, 0.595,
             r"$x_1 = 4$ bedrooms,  $x_2 = 2{,}000$ sq ft",
             fontsize=18, color=ORANGE, fontweight="bold",
             ha="center", va="center")

    # --- Calculation ---
    fig.text(0.64, 0.49,
             "Plug into the model:", fontsize=15, color=SUB, ha="center")

    calc_bg = FancyBboxPatch(
        (0.37, 0.39), 0.54, 0.08,
        boxstyle="round,pad=0.008",
        facecolor=ACCENT, alpha=0.06,
        edgecolor=ACCENT, lw=2,
        transform=fig.transFigure)
    fig.patches.append(calc_bg)

    fig.text(0.64, 0.445,
             r"$y = 50{,}000 \times 4 \;+\; 100 \times 2{,}000$",
             fontsize=17, color=TEXT, fontweight="bold",
             ha="center", va="center")
    fig.text(0.64, 0.41,
             r"$y = 200{,}000 \;+\; 200{,}000$",
             fontsize=17, color=TEXT, fontweight="bold",
             ha="center", va="center")

    # --- Result ---
    result_bg = FancyBboxPatch(
        (0.40, 0.28), 0.48, 0.08,
        boxstyle="round,pad=0.01",
        facecolor=GREEN, alpha=0.12,
        edgecolor=GREEN, lw=3,
        transform=fig.transFigure)
    fig.patches.append(result_bg)
    fig.text(0.64, 0.32,
             r"Predicted price: $\mathbf{\$400{,}000}$",
             fontsize=22, color=GREEN, fontweight="bold",
             ha="center", va="center")

    # --- Key takeaway (lower right) ---
    takeaway_bg = FancyBboxPatch(
        (0.37, 0.13), 0.54, 0.10,
        boxstyle="round,pad=0.01",
        facecolor=PURPLE, alpha=0.06,
        edgecolor=PURPLE, lw=2,
        transform=fig.transFigure)
    fig.patches.append(takeaway_bg)

    fig.text(0.64, 0.20,
             "Key Insight", fontsize=15, color=PURPLE,
             fontweight="bold", ha="center")
    fig.text(0.64, 0.16,
             "Given any inputs, the trained model predicts",
             fontsize=14, color=TEXT, ha="center")
    fig.text(0.64, 0.145,
             "the output \u2014 even for houses it has never seen.",
             fontsize=14, color=TEXT, ha="center")

    # --- Bottom bar ---
    fig.text(0.5, 0.04,
             "This is the core idea of machine learning: "
             "learn from data, then generalize to new examples.",
             fontsize=15, color=ACCENT, fontweight="bold",
             ha="center", fontstyle="italic")

    out = os.path.join(OUT_DIR, "perceptron_slide00g_predict_new.png")
    fig.savefig(out, dpi=DPI, facecolor=BG,
                bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)
    print(f"  Saved: {out}")


# =====================================================================
# SLIDE 0h — PNG: From Prediction to Decision: The Perceptron
# =====================================================================

def make_slide0h():
    """
    Static PNG.  Bridges linear regression to the perceptron by showing
    how adding a bias and activation function turns prediction into
    binary classification.
    """
    fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

    # --- Title ---
    fig.text(0.5, 0.95,
             "From Prediction to Decision: The Perceptron",
             fontsize=30, fontweight="bold", color=TEXT, ha="center")
    fig.text(0.5, 0.895,
             "Adding a bias and activation function turns regression into classification",
             fontsize=16, color=SUB, ha="center")

    # --- Left panel (info box) ---
    ax_t = fig.add_axes([0.02, 0.10, 0.30, 0.72])
    ax_t.set_xlim(0, 10)
    ax_t.set_ylim(0, 10)
    ax_t.axis("off")
    bg_box = FancyBboxPatch((0.1, 0.1), 9.8, 9.8,
                             boxstyle="round,pad=0.4",
                             facecolor="#f8f9fa", edgecolor=ACCENT,
                             lw=2)
    ax_t.add_patch(bg_box)

    info = [
        (9.3, "The Perceptron", 16, ACCENT, "bold"),
        (8.3, "Extends linear regression", 13, TEXT, "normal"),
        (7.5, "by adding two things:", 13, TEXT, "normal"),
        (6.4, "1. A bias term (b)", 14, PURPLE, "bold"),
        (5.5, "   shifts the decision", 12, TEXT, "normal"),
        (4.7, "   boundary, like a", 12, TEXT, "normal"),
        (3.9, "   y-intercept.", 12, TEXT, "normal"),
        (2.8, "2. An activation g(x)", 14, ACCENT2, "bold"),
        (1.9, "   outputs 1 if sum \u2265 0,", 12, TEXT, "normal"),
        (1.1, "   else 0. Classification!", 12, TEXT, "normal"),
    ]
    for yp, txt, fs, col, fw in info:
        ax_t.text(5, yp, txt, fontsize=fs, color=col, ha="center",
                  fontweight=fw)

    # --- Right side: perceptron diagram ---
    ax_p = fig.add_axes([0.36, 0.18, 0.60, 0.62])
    ax_p.set_xlim(-1, 12)
    ax_p.set_ylim(-2.5, 7)
    ax_p.set_aspect("equal")
    ax_p.axis("off")

    # Input arrows with weight labels (x1, x2)
    cx, cy = 4.5, 3.0  # summation node center
    input_ys = [5.5, 0.5]
    input_labels = [r"$x_1$", r"$x_2$"]
    weight_labels = [r"$w_1$", r"$w_2$"]
    for iy, il, wl in zip(input_ys, input_labels, weight_labels):
        target_y = cy + (iy - cy) * 0.25
        ax_p.annotate("", xy=(cx - 1.3, target_y),
                      xytext=(0, iy),
                      arrowprops=dict(arrowstyle="-|>", color=GREEN,
                                      lw=2.5, connectionstyle="arc3,rad=0.05"))
        ax_p.text(-0.4, iy, il, fontsize=15, color=GREEN,
                  ha="right", va="center", fontweight="bold")
        # Weight label on arrow
        mid_x = 1.4
        mid_y = (iy + target_y) / 2
        ax_p.text(mid_x, mid_y + 0.3, wl, fontsize=12, color=ORANGE,
                  ha="center", fontweight="bold",
                  bbox=dict(boxstyle="round,pad=0.15", facecolor="white",
                            edgecolor=ORANGE, alpha=0.9))

    # Summation node
    node = Circle((cx, cy), 1.2, facecolor="#ffeedd",
                  edgecolor=ACCENT2, linewidth=3)
    ax_p.add_patch(node)
    ax_p.text(cx, cy + 0.05, r"$\Sigma$", fontsize=30, ha="center",
              va="center", fontweight="bold", color=ACCENT2)
    ax_p.text(cx, cy - 0.7, r"$\sum w_i x_i + b$", fontsize=9,
              ha="center", color=SUB)

    # Bias arrow from below (purple, dashed)
    ax_p.annotate("", xy=(cx, cy - 1.2), xytext=(cx, -1.5),
                  arrowprops=dict(arrowstyle="-|>", color=PURPLE,
                                  lw=2, linestyle="--"))
    ax_p.text(cx, -2.0, "bias (b)", fontsize=12, color=PURPLE,
              ha="center", fontweight="bold")

    # Arrow from sum node to activation box
    act_x = 7.2
    ax_p.annotate("", xy=(act_x, cy), xytext=(cx + 1.2, cy),
                  arrowprops=dict(arrowstyle="-|>", color=TEXT, lw=2))

    # Activation function box with step function inside
    box_w, box_h = 1.8, 2.0
    step_box = FancyBboxPatch((act_x, cy - box_h / 2), box_w, box_h,
                               boxstyle="round,pad=0.15",
                               facecolor="#f0f0f0", edgecolor=TEXT, lw=2)
    ax_p.add_patch(step_box)
    # Miniature step function
    sx = act_x + 0.25
    ax_p.plot([sx, sx + 0.65, sx + 0.65, sx + 1.3],
              [cy - 0.4, cy - 0.4, cy + 0.6, cy + 0.6],
              color=ACCENT2, lw=2.5)
    ax_p.text(act_x + box_w / 2, cy - box_h / 2 - 0.3, "g(x)",
              fontsize=11, ha="center", color=TEXT, fontweight="bold")

    # Output arrow
    out_x = act_x + box_w
    ax_p.annotate("", xy=(out_x + 1.8, cy), xytext=(out_x, cy),
                  arrowprops=dict(arrowstyle="-|>", color=ACCENT2, lw=3))
    ax_p.text(out_x + 2.0, cy, "0 or 1", fontsize=14, color=ACCENT2,
              ha="left", va="center", fontweight="bold")

    # --- Equation box below diagram ---
    eq_bg = FancyBboxPatch(
        (0.36, 0.08), 0.58, 0.08,
        boxstyle="round,pad=0.008",
        facecolor=GREEN, alpha=0.08,
        edgecolor=GREEN, lw=3,
        transform=fig.transFigure)
    fig.patches.append(eq_bg)
    fig.text(0.65, 0.13,
             r"$g(x) = 1$  if  $\sum w_i x_i + b \geq 0$"
             r"  ,     $g(x) = 0$  otherwise",
             fontsize=17, color=GREEN, fontweight="bold",
             ha="center", va="center")

    # --- Bottom bar ---
    fig.text(0.5, 0.02,
             "The perceptron classifies \u2014 it decides yes or no, "
             "not just a number.",
             fontsize=15, color=ACCENT, fontweight="bold",
             ha="center", fontstyle="italic")

    out = os.path.join(OUT_DIR, "perceptron_slide00h_perceptron_intro.png")
    fig.savefig(out, dpi=DPI, facecolor=BG,
                bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)
    print(f"  Saved: {out}")


# =====================================================================
# SLIDE 0i — GIF: The Perceptron Computes a Dot Product (progressive)
# =====================================================================
def make_slide0i():
    """
    6-phase progressive-reveal GIF.  Each phase adds one more piece of
    the dot-product computation so the student can follow step by step.
    Step 1 multiplications are stacked vertically to avoid right-edge
    cramping.
    """
    frames, durations = [], []

    for phase in range(1, 7):
        fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

        # --- Title ---
        fig.text(0.5, 0.95,
                 "The Perceptron Computes a Dot Product",
                 fontsize=30, fontweight="bold", color=TEXT, ha="center")
        fig.text(0.5, 0.895,
                 "The summation step is just w \u00b7 x + b \u2014 multiply, sum, add bias",
                 fontsize=16, color=SUB, ha="center")

        # --- Left panel (info box) ---
        ax_t = fig.add_axes([0.02, 0.10, 0.30, 0.72])
        ax_t.set_xlim(0, 10)
        ax_t.set_ylim(0, 10)
        ax_t.axis("off")
        bg_box = FancyBboxPatch((0.1, 0.1), 9.8, 9.8,
                                 boxstyle="round,pad=0.4",
                                 facecolor="#f8f9fa", edgecolor=ACCENT,
                                 lw=2)
        ax_t.add_patch(bg_box)

        info = [
            (9.3, "It\u2019s a Dot Product!", 16, ACCENT, "bold"),
            (8.3, "The perceptron\u2019s core", 13, TEXT, "normal"),
            (7.5, "operation is simple:", 13, TEXT, "normal"),
            (6.4, "1. Line up each weight", 13, TEXT, "normal"),
            (5.7, "   with its input", 13, TEXT, "normal"),
            (4.7, "2. Multiply each pair", 13, TEXT, "normal"),
            (3.7, "3. Sum all products,", 13, TEXT, "normal"),
            (3.0, "   then add bias", 13, TEXT, "normal"),
            (1.9, "This is exactly the", 13, TEXT, "normal"),
            (1.1, "dot product  w \u00b7 x + b", 14, ACCENT, "bold"),
        ]
        for yp, txt, fs, col, fw in info:
            ax_t.text(5, yp, txt, fontsize=fs, color=col, ha="center",
                      fontweight=fw)

        # --- Right side: worked example ---
        ax_r = fig.add_axes([0.36, 0.18, 0.60, 0.62])
        ax_r.set_xlim(0, 20)
        ax_r.set_ylim(0, 16)
        ax_r.axis("off")

        # ── Phase 1+: top boxes (w, x, b) ──────────────────────────
        # w vector box
        w_box = FancyBboxPatch((0.5, 13), 5.5, 2.4,
                                boxstyle="round,pad=0.3",
                                facecolor="#fff5e6", edgecolor=ORANGE, lw=2)
        ax_r.add_patch(w_box)
        ax_r.text(3.25, 14.8, "w = [0.5, \u22120.3]", fontsize=14,
                  color=ORANGE, ha="center", fontweight="bold")
        ax_r.text(3.25, 13.5, "weights", fontsize=11, color=ORANGE,
                  ha="center")

        # x vector box
        x_box = FancyBboxPatch((7, 13), 5.5, 2.4,
                                boxstyle="round,pad=0.3",
                                facecolor="#e8f5e9", edgecolor=GREEN, lw=2)
        ax_r.add_patch(x_box)
        ax_r.text(9.75, 14.8, "x = [4, 6]", fontsize=14, color=GREEN,
                  ha="center", fontweight="bold")
        ax_r.text(9.75, 13.5, "inputs", fontsize=11, color=GREEN,
                  ha="center")

        # b bias box
        b_box = FancyBboxPatch((13.5, 13), 5.5, 2.4,
                                boxstyle="round,pad=0.3",
                                facecolor="#f3e5f5", edgecolor=PURPLE, lw=2)
        ax_r.add_patch(b_box)
        ax_r.text(16.25, 14.8, "b = 0.1", fontsize=14, color=PURPLE,
                  ha="center", fontweight="bold")
        ax_r.text(16.25, 13.5, "bias", fontsize=11, color=PURPLE,
                  ha="center")

        # ── Phase 2+: Step 1 — multiply pairs (stacked vertically) ─
        if phase >= 2:
            step_bg1 = FancyBboxPatch((0.5, 9.5), 18.5, 3.0,
                                       boxstyle="round,pad=0.2",
                                       facecolor="#fafafa", edgecolor="#cccccc",
                                       lw=1.5)
            ax_r.add_patch(step_bg1)
            ax_r.text(1.2, 11.8, "Step 1:", fontsize=12, color=TEXT,
                      fontweight="bold")
            ax_r.text(4.0, 11.8, "Multiply pairs", fontsize=12, color=SUB)
            # Line 1
            ax_r.text(2.0, 10.9,
                      r"$w_1 \times x_1 = 0.5 \times 4 = $",
                      fontsize=13, color=TEXT)
            ax_r.text(10.0, 10.9, "2.0", fontsize=13, color=ACCENT,
                      fontweight="bold")
            # Line 2
            ax_r.text(2.0, 10.0,
                      r"$w_2 \times x_2 = (-0.3) \times 6 = $",
                      fontsize=13, color=TEXT)
            ax_r.text(11.2, 10.0, "\u22121.8", fontsize=13, color=ACCENT,
                      fontweight="bold")

        # ── Phase 3+: Step 2 — sum products ────────────────────────
        if phase >= 3:
            step_bg2 = FancyBboxPatch((0.5, 7.0), 18.5, 2.0,
                                       boxstyle="round,pad=0.2",
                                       facecolor="#fafafa", edgecolor="#cccccc",
                                       lw=1.5)
            ax_r.add_patch(step_bg2)
            ax_r.text(1.2, 8.3, "Step 2:", fontsize=12, color=TEXT,
                      fontweight="bold")
            ax_r.text(4.0, 8.3, "Sum products", fontsize=12, color=SUB)
            ax_r.text(2.0, 7.4,
                      r"$2.0 + (-1.8) = $",
                      fontsize=14, color=TEXT)
            ax_r.text(7.0, 7.4, "0.2", fontsize=14, color=ACCENT,
                      fontweight="bold")

        # ── Phase 4+: Step 3 — add bias + result ───────────────────
        if phase >= 4:
            step_bg3 = FancyBboxPatch((0.5, 4.5), 9.0, 2.0,
                                       boxstyle="round,pad=0.2",
                                       facecolor="#fafafa", edgecolor="#cccccc",
                                       lw=1.5)
            ax_r.add_patch(step_bg3)
            ax_r.text(1.2, 5.8, "Step 3:", fontsize=12, color=TEXT,
                      fontweight="bold")
            ax_r.text(4.0, 5.8, "Add bias", fontsize=12, color=SUB)
            ax_r.text(2.0, 4.9,
                      r"$0.2 + 0.1 = $",
                      fontsize=14, color=TEXT)
            ax_r.text(5.8, 4.9, "0.3", fontsize=14, color=ACCENT,
                      fontweight="bold")

            # Result box
            res_box = FancyBboxPatch((10.5, 4.5), 8.5, 2.0,
                                      boxstyle="round,pad=0.3",
                                      facecolor="#e8f5e9", edgecolor=GREEN,
                                      lw=2.5)
            ax_r.add_patch(res_box)
            ax_r.text(14.75, 5.5, "w \u00b7 x + b = 0.3", fontsize=16,
                      color=GREEN, ha="center", fontweight="bold")

        # ── Phase 5+: activation row ───────────────────────────────
        if phase >= 5:
            act_box = FancyBboxPatch((0.5, 2.0), 18.5, 2.1,
                                      boxstyle="round,pad=0.3",
                                      facecolor="#ffeef0", edgecolor=ACCENT2,
                                      lw=2)
            ax_r.add_patch(act_box)
            ax_r.text(5.0, 3.3, "Apply activation:", fontsize=13,
                      color=TEXT, fontweight="bold")
            ax_r.text(9.8, 3.3, r"$0.3 \geq 0$", fontsize=14, color=TEXT)
            ax_r.text(12.5, 3.3, r"$\rightarrow$", fontsize=14, color=TEXT)
            ax_r.text(13.8, 3.3, r"$g(x) =$", fontsize=14, color=TEXT)
            fire_box = FancyBboxPatch((15.5, 2.6), 3.2, 1.5,
                                       boxstyle="round,pad=0.2",
                                       facecolor=ACCENT2, edgecolor=ACCENT2,
                                       lw=2, alpha=0.15)
            ax_r.add_patch(fire_box)
            ax_r.text(17.1, 3.3, "1  (fires!)", fontsize=15, color=ACCENT2,
                      ha="center", fontweight="bold")

        # ── Phase 6: equation box + bottom bar ─────────────────────
        if phase >= 6:
            eq_bg = FancyBboxPatch(
                (0.36, 0.08), 0.58, 0.08,
                boxstyle="round,pad=0.008",
                facecolor=ACCENT, alpha=0.08,
                edgecolor=ACCENT, lw=3,
                transform=fig.transFigure)
            fig.patches.append(eq_bg)
            fig.text(0.65, 0.13,
                     r"w · x + b  =  $\sum_i w_i x_i + b$"
                     r"     (dot product = element-wise multiply then sum)",
                     fontsize=16, color=ACCENT, fontweight="bold",
                     ha="center", va="center")

            fig.text(0.5, 0.02,
                     "The perceptron\u2019s decision comes down to one dot "
                     "product and a threshold check.",
                     fontsize=15, color=ACCENT, fontweight="bold",
                     ha="center", fontstyle="italic")

        frames.append(fig_to_pil(fig))
        durations.append(2500)

    save_gif(frames, durations, "perceptron_slide00i_dot_product.gif")


# =====================================================================
# SLIDE 1 — PNG: Biological Neuron vs Perceptron
# =====================================================================
def make_slide1():
    fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

    # Title
    fig.text(0.5, 0.94, "The Perceptron: Inspired by a Neuron",
             fontsize=34, fontweight="bold", color=TEXT, ha="center")
    fig.text(0.5, 0.88,
             "A simple mathematical model of how a brain cell decides to fire",
             fontsize=16, color=SUB, ha="center", style="italic")

    # ---- Left: biological neuron ----
    ax_bio = fig.add_axes([0.02, 0.12, 0.45, 0.68])
    ax_bio.set_xlim(-1, 10)
    ax_bio.set_ylim(-2, 8)
    ax_bio.set_aspect("equal")
    ax_bio.axis("off")
    ax_bio.set_title("Biological Neuron", fontsize=20, fontweight="bold",
                     color=ACCENT, pad=12)

    # Cell body
    cell = Ellipse((4, 3.5), 2.8, 2.2, facecolor="#ddeeff",
                   edgecolor=ACCENT, linewidth=3)
    ax_bio.add_patch(cell)
    ax_bio.text(4, 3.5, "Cell\nBody", fontsize=12, ha="center", va="center",
                fontweight="bold", color=ACCENT)

    # Dendrites (inputs)
    dendrite_tips = [(-0.5, 6), (-0.8, 4.5), (-0.5, 2), (-0.3, 0.5)]
    labels = ["Input 1", "Input 2", "Input 3", "Input 4"]
    for (dx, dy), lbl in zip(dendrite_tips, labels):
        ax_bio.annotate("", xy=(2.6, 3.5 + (dy - 3.5) * 0.3),
                        xytext=(dx, dy),
                        arrowprops=dict(arrowstyle="-|>", color=GREEN,
                                        lw=2, connectionstyle="arc3,rad=0.1"))
        ax_bio.text(dx - 0.3, dy, lbl, fontsize=9, color=GREEN,
                    ha="right", va="center")

    # Axon (output)
    ax_bio.annotate("", xy=(9, 3.5), xytext=(5.4, 3.5),
                    arrowprops=dict(arrowstyle="-|>", color=ACCENT2,
                                    lw=3, connectionstyle="arc3,rad=0"))
    ax_bio.text(7.2, 4.2, "Axon\n(output)", fontsize=11, color=ACCENT2,
                ha="center", fontweight="bold")
    ax_bio.text(9.2, 3.5, "Fire /\nDon't fire", fontsize=10, color=ACCENT2,
                ha="left", va="center")

    # Nucleus label
    ax_bio.text(4, 2.0, '"Sum inputs,\nthen decide"', fontsize=10,
                color=SUB, ha="center", style="italic")

    # ---- Right: perceptron diagram ----
    ax_p = fig.add_axes([0.52, 0.12, 0.45, 0.68])
    ax_p.set_xlim(-1, 10)
    ax_p.set_ylim(-2, 8)
    ax_p.set_aspect("equal")
    ax_p.axis("off")
    ax_p.set_title("Perceptron", fontsize=20, fontweight="bold",
                   color=ACCENT2, pad=12)

    # Summation node
    node = Circle((4.5, 3.5), 1.3, facecolor="#ffeedd",
                  edgecolor=ACCENT2, linewidth=3)
    ax_p.add_patch(node)
    ax_p.text(4.5, 3.5, "Σ", fontsize=30, ha="center", va="center",
              fontweight="bold", color=ACCENT2)

    # Inputs with weights
    input_ys = [6.5, 4.8, 2.2, 0.5]
    weights = ["w₁", "w₂", "w₃", "w₄"]
    input_labels = ["x₁", "x₂", "x₃", "x₄"]
    for iy, wt, il in zip(input_ys, weights, input_labels):
        ax_p.annotate("", xy=(3.2, 3.5 + (iy - 3.5) * 0.25),
                      xytext=(0, iy),
                      arrowprops=dict(arrowstyle="-|>", color=GREEN,
                                      lw=2, connectionstyle="arc3,rad=0.05"))
        ax_p.text(-0.3, iy, il, fontsize=12, color=GREEN,
                  ha="right", va="center", fontweight="bold")
        # Weight label on arrow
        mid_x = 1.4
        mid_y = (iy + 3.5 + (iy - 3.5) * 0.25) / 2
        ax_p.text(mid_x, mid_y + 0.3, wt, fontsize=10, color=ORANGE,
                  ha="center", fontweight="bold",
                  bbox=dict(boxstyle="round,pad=0.15", facecolor="white",
                            edgecolor=ORANGE, alpha=0.9))

    # Bias arrow from below
    ax_p.annotate("", xy=(4.5, 2.2), xytext=(4.5, -0.5),
                  arrowprops=dict(arrowstyle="-|>", color=PURPLE,
                                  lw=2, linestyle="--"))
    ax_p.text(4.5, -1.0, "bias (b)", fontsize=11, color=PURPLE,
              ha="center", fontweight="bold")

    # Activation / output
    # Step function box
    step_box = FancyBboxPatch((6.5, 2.7), 1.4, 1.6,
                               boxstyle="round,pad=0.15",
                               facecolor="#f0f0f0", edgecolor=TEXT, lw=2)
    ax_p.add_patch(step_box)
    # Draw tiny step function
    ax_p.plot([6.7, 7.2, 7.2, 7.7], [3.0, 3.0, 4.0, 4.0],
              color=ACCENT2, lw=2.5)
    ax_p.text(7.2, 2.4, "Step\nfunction", fontsize=8, ha="center",
              color=SUB)

    ax_p.annotate("", xy=(6.5, 3.5), xytext=(5.8, 3.5),
                  arrowprops=dict(arrowstyle="-|>", color=TEXT, lw=2))
    ax_p.annotate("", xy=(9.5, 3.5), xytext=(7.9, 3.5),
                  arrowprops=dict(arrowstyle="-|>", color=ACCENT2, lw=3))
    ax_p.text(9.7, 3.5, "0 or 1", fontsize=12, color=ACCENT2,
              ha="left", va="center", fontweight="bold")

    # Formula below perceptron
    ax_p.text(4.5, -1.8, "output  =  step( w₁x₁ + w₂x₂ + ... + b )",
              fontsize=13, color=TEXT, ha="center", fontweight="bold",
              bbox=dict(boxstyle="round,pad=0.4", facecolor=ACCENT2,
                        alpha=0.1))

    # Bottom comparison
    fig.text(0.5, 0.04,
             "Just like a neuron sums its inputs and fires (or not), "
             "a perceptron computes a weighted sum and thresholds.",
             fontsize=15, color=TEXT, ha="center", fontweight="bold")

    save_png(fig, "perceptron_slide01_neuron.png")


# =====================================================================
# SLIDE 2 — PNG: Weights, Bias, and Activation explained
# =====================================================================
def make_slide2():
    fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

    fig.text(0.5, 0.94, "Weights, Bias & Activation",
             fontsize=34, fontweight="bold", color=TEXT, ha="center")
    fig.text(0.5, 0.88,
             "How the perceptron turns inputs into a decision",
             fontsize=16, color=SUB, ha="center", style="italic")

    ax = fig.add_axes([0.05, 0.08, 0.90, 0.74])
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 7)
    ax.axis("off")

    # --- Weights box ---
    box_w = FancyBboxPatch((0.2, 4.2), 2.8, 2.4, boxstyle="round,pad=0.3",
                            facecolor=ORANGE, alpha=0.15, edgecolor=ORANGE, lw=2)
    ax.add_patch(box_w)
    ax.text(1.6, 6.2, "Weights (w)", fontsize=18, fontweight="bold",
            color=ORANGE, ha="center")
    ax.text(1.6, 5.5, "Each input gets a weight\nthat controls its importance.",
            fontsize=12, color=TEXT, ha="center", linespacing=1.4)
    ax.text(1.6, 4.6, "Large |w| = important\nSmall |w| = less important",
            fontsize=11, color=SUB, ha="center", linespacing=1.4,
            style="italic")

    # --- Bias box ---
    box_b = FancyBboxPatch((3.6, 4.2), 2.8, 2.4, boxstyle="round,pad=0.3",
                            facecolor=PURPLE, alpha=0.15, edgecolor=PURPLE, lw=2)
    ax.add_patch(box_b)
    ax.text(5.0, 6.2, "Bias (b)", fontsize=18, fontweight="bold",
            color=PURPLE, ha="center")
    ax.text(5.0, 5.5, "A constant that shifts the\ndecision threshold.",
            fontsize=12, color=TEXT, ha="center", linespacing=1.4)
    ax.text(5.0, 4.6, 'Like a "baseline mood":\nhow easy is it to fire?',
            fontsize=11, color=SUB, ha="center", linespacing=1.4,
            style="italic")

    # --- Activation box ---
    box_a = FancyBboxPatch((7.0, 4.2), 2.8, 2.4, boxstyle="round,pad=0.3",
                            facecolor=ACCENT2, alpha=0.15, edgecolor=ACCENT2, lw=2)
    ax.add_patch(box_a)
    ax.text(8.4, 6.2, "Activation", fontsize=18, fontweight="bold",
            color=ACCENT2, ha="center")
    ax.text(8.4, 5.5, "The step function makes\nthe final yes/no call.",
            fontsize=12, color=TEXT, ha="center", linespacing=1.4)
    ax.text(8.4, 4.6, "sum > 0 → output 1\nsum ≤ 0 → output 0",
            fontsize=11, color=SUB, ha="center", linespacing=1.4,
            style="italic")

    # --- Worked example ---
    box_ex = FancyBboxPatch((0.5, 0.4), 9.0, 3.2, boxstyle="round,pad=0.3",
                             facecolor="#f8f9fa", edgecolor=ACCENT, lw=2)
    ax.add_patch(box_ex)

    ax.text(5.0, 3.3, "Worked Example", fontsize=18, fontweight="bold",
            color=ACCENT, ha="center")

    ax.text(1.0, 2.5, "Inputs:", fontsize=13, color=TEXT, fontweight="bold")
    ax.text(1.0, 2.0, "x₁ = 3,  x₂ = 1", fontsize=13, color=GREEN)

    ax.text(3.5, 2.5, "Weights:", fontsize=13, color=TEXT, fontweight="bold")
    ax.text(3.5, 2.0, "w₁ = 0.5,  w₂ = −0.8", fontsize=13, color=ORANGE)

    ax.text(6.2, 2.5, "Bias:", fontsize=13, color=TEXT, fontweight="bold")
    ax.text(6.2, 2.0, "b = 0.1", fontsize=13, color=PURPLE)

    # Calculation
    ax.text(1.0, 1.1,
            "sum = (0.5)(3) + (−0.8)(1) + 0.1  =  1.5 − 0.8 + 0.1  =  0.8",
            fontsize=14, color=TEXT, fontweight="bold")
    ax.text(1.0, 0.5,
            "0.8 > 0  →  step(0.8) = 1   →   output = 1  (fire!)",
            fontsize=14, color=ACCENT2, fontweight="bold")

    save_png(fig, "perceptron_slide02_weights_bias.png")


# =====================================================================
# SLIDE 2b — GIF: The Activation Function in Depth
# =====================================================================
def make_slide2b():
    """
    Two-part animation:
      Left  – math pipeline: inputs → weighted sum z → activation → output.
      Right – step function graph with a probe point sliding along the z
              axis from -3 to +3, showing how every z value maps to 0 or 1.
    Then shows the full equation:  y = step(z) = step(w·x + b).
    """
    n_anim = 60
    n_hold = 18
    frames, durations = [], []

    z_range = np.linspace(-3, 3, n_anim)

    for i in range(n_anim):
        z = z_range[i]
        output = 1 if z > 0 else 0

        fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

        # --- Static titles ---
        fig.text(0.5, 0.95,
                 "The Activation Function: From Score to Decision",
                 fontsize=30, fontweight="bold", color=TEXT, ha="center")
        fig.text(0.5, 0.89,
                 "The weighted sum (z) can be any number — "
                 "the activation function snaps it to 0 or 1",
                 fontsize=14, color=SUB, ha="center", style="italic")

        # ======== LEFT: Math pipeline ========
        ax_m = fig.add_axes([0.02, 0.06, 0.38, 0.76])
        ax_m.set_xlim(0, 10)
        ax_m.set_ylim(0, 10)
        ax_m.axis("off")

        bg = FancyBboxPatch((0.1, 0.1), 9.8, 9.8,
                             boxstyle="round,pad=0.4",
                             facecolor="#f8f9fa", edgecolor=ACCENT, lw=2)
        ax_m.add_patch(bg)

        # Step 1: Weighted sum
        ax_m.text(5, 9.3, "Step 1: Compute the score",
                  fontsize=15, fontweight="bold", color=ACCENT, ha="center")
        ax_m.text(5, 8.4, "z  =  w · x + b", fontsize=18,
                  fontweight="bold", color=TEXT, ha="center",
                  bbox=dict(boxstyle="round,pad=0.3", facecolor=ACCENT,
                            alpha=0.1))
        ax_m.text(5, 7.5,
                  "z  =  w₁x₁ + w₂x₂ + ... + wₙxₙ + b",
                  fontsize=12, color=SUB, ha="center")
        ax_m.text(5, 6.8,
                  "z can be any real number:\n"
                  "−∞  ...  −2  ...  0  ...  +2  ...  +∞",
                  fontsize=11, color=SUB, ha="center", linespacing=1.4)

        # Arrow
        ax_m.annotate("", xy=(5, 5.7), xytext=(5, 6.1),
                      arrowprops=dict(arrowstyle="-|>", color=ORANGE,
                                      lw=2.5, mutation_scale=18))

        # Step 2: Activation
        ax_m.text(5, 5.3, "Step 2: Apply activation",
                  fontsize=15, fontweight="bold", color=ACCENT2, ha="center")

        # Step function definition
        step_box = FancyBboxPatch((1.0, 3.0), 8.0, 2.0,
                                   boxstyle="round,pad=0.3",
                                   facecolor=ACCENT2, alpha=0.08,
                                   edgecolor=ACCENT2, lw=2)
        ax_m.add_patch(step_box)

        ax_m.text(5, 4.6, "y  =  step( z )", fontsize=18,
                  fontweight="bold", color=ACCENT2, ha="center")
        ax_m.text(5, 3.8,
                  "step(z)  =    1   if z > 0\n"
                  "                       0   if z ≤ 0",
                  fontsize=13, color=TEXT, ha="center",
                  fontfamily="monospace", linespacing=1.5)

        # Big curly brace would be nice but let's use simple formatting
        ax_m.plot([2.8, 2.8], [3.45, 4.15], color=TEXT, lw=2)
        ax_m.plot([2.8, 3.0], [4.15, 4.15], color=TEXT, lw=2)
        ax_m.plot([2.8, 3.0], [3.45, 3.45], color=TEXT, lw=2)

        # Arrow down
        ax_m.annotate("", xy=(5, 2.3), xytext=(5, 2.8),
                      arrowprops=dict(arrowstyle="-|>", color=GREEN,
                                      lw=2.5, mutation_scale=18))

        # Step 3: Final output
        ax_m.text(5, 1.8, "Step 3: Output", fontsize=15,
                  fontweight="bold", color=GREEN, ha="center")

        out_color = GREEN if output == 1 else ACCENT2
        ax_m.text(5, 1.0,
                  f"z = {z:+.1f}  →  step({z:+.1f}) = {output}",
                  fontsize=14, fontweight="bold", color=out_color,
                  ha="center",
                  bbox=dict(boxstyle="round,pad=0.3", facecolor=out_color,
                            alpha=0.12))

        # ======== RIGHT: Step function graph with probe ========
        ax_g = fig.add_axes([0.46, 0.14, 0.50, 0.60])
        ax_g.set_xlim(-3.5, 3.5)
        ax_g.set_ylim(-0.3, 1.5)
        ax_g.set_xlabel("z  =  w · x + b", fontsize=14, fontweight="bold")
        ax_g.set_ylabel("output  y", fontsize=14, fontweight="bold")
        ax_g.set_title("The Step Function", fontsize=16, fontweight="bold",
                       color=ACCENT2, pad=10)
        ax_g.set_yticks([0, 1])
        ax_g.set_yticklabels(["0  (don't fire)", "1  (fire!)"],
                             fontsize=11)
        ax_g.grid(True, color="#eee", lw=0.5)
        ax_g.axhline(0, color="#ccc", lw=0.5)
        ax_g.axvline(0, color="#ccc", lw=1, ls="--")

        # Step function curve
        z_left = np.linspace(-3.5, 0, 200)
        z_right = np.linspace(0, 3.5, 200)
        ax_g.plot(z_left, np.zeros_like(z_left), color=ACCENT2, lw=4,
                  solid_capstyle="round")
        ax_g.plot(z_right, np.ones_like(z_right), color=GREEN, lw=4,
                  solid_capstyle="round")

        # Open/closed circles at the jump
        ax_g.plot(0, 0, 'o', color=ACCENT2, markersize=10, zorder=5)
        ax_g.plot(0, 1, 'o', color=GREEN, markersize=10, zorder=5,
                  markerfacecolor="white", markeredgewidth=2.5)

        # Labels on the curve
        ax_g.text(-2.0, 0.15, "output = 0", fontsize=12, color=ACCENT2,
                  fontweight="bold", ha="center")
        ax_g.text(2.0, 1.15, "output = 1", fontsize=12, color=GREEN,
                  fontweight="bold", ha="center")
        ax_g.text(0.15, 0.5, "z = 0\n(threshold)", fontsize=10,
                  color=SUB, ha="left", va="center", style="italic")

        # Shade regions
        ax_g.axvspan(-3.5, 0, alpha=0.04, color=ACCENT2)
        ax_g.axvspan(0, 3.5, alpha=0.04, color=GREEN)

        # ---- Animated probe point ----
        probe_color = GREEN if z > 0 else ACCENT2
        probe_y = output

        # Vertical dashed line from z-axis up to the function value
        ax_g.plot([z, z], [-0.15, probe_y], '--', color=probe_color,
                  lw=2, alpha=0.7)
        # Horizontal dashed line from function value to y-axis
        ax_g.plot([-3.5, z], [probe_y, probe_y], '--', color=probe_color,
                  lw=1.5, alpha=0.4)
        # The probe point on the curve
        ax_g.plot(z, probe_y, 'o', color=probe_color, markersize=14,
                  zorder=6, markeredgecolor="white", markeredgewidth=2)

        # z value label below the probe
        ax_g.text(z, -0.22, f"z={z:+.1f}", fontsize=11,
                  fontweight="bold", color=probe_color, ha="center")

        # ======== BOTTOM: full equation summary ========
        fig.text(0.5, 0.03,
                 "y  =  step( w · x + b )     ← the complete perceptron "
                 "equation: weighted sum, then threshold",
                 fontsize=15, fontweight="bold", color=TEXT, ha="center",
                 bbox=dict(boxstyle="round,pad=0.3", facecolor=ACCENT,
                           alpha=0.08))

        frames.append(fig_to_pil(fig))
        durations.append(80)

    # Hold
    for _ in range(n_hold):
        frames.append(frames[-1].copy())
        durations.append(150)

    save_gif(frames, durations, "perceptron_slide02b_activation.gif")


# =====================================================================
# SLIDE 2c — GIF: Scalars vs Vectors and Vector Magnitude
# =====================================================================
def make_slide2c():
    """
    Animate the "walk 4 miles east, 3 miles north" example:
      Phase 1 – Show the two component walks as arrows on a grid.
      Phase 2 – Draw the diagonal vector from (0,0) to (4,3).
      Phase 3 – Grow the right triangle and show the Pythagorean
                calculation:  ||v|| = sqrt(4² + 3²) = 5.
    Static text on the left explains scalar vs vector the whole time.
    """
    n_hold = 20
    frames, durations = [], []

    # Phases and frame counts
    phase_spec = [
        ("intro",      10),   # show grid + labels
        ("east",       12),   # animate 4-mile east walk
        ("north",      12),   # animate 3-mile north walk
        ("diagonal",   12),   # draw the resultant vector
        ("triangle",   10),   # show the right triangle
        ("magnitude",  14),   # animate the magnitude calculation
    ]

    def make_base():
        fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

        fig.text(0.5, 0.95, "Scalars, Vectors & Magnitude",
                 fontsize=32, fontweight="bold", color=TEXT, ha="center")
        fig.text(0.5, 0.89,
                 "A scalar is just a number — a vector is a number "
                 "with a direction",
                 fontsize=15, color=SUB, ha="center", style="italic")

        # --- Static text panel (left) ---
        ax_t = fig.add_axes([0.02, 0.04, 0.30, 0.78])
        ax_t.set_xlim(0, 10)
        ax_t.set_ylim(0, 10)
        ax_t.axis("off")

        bg_box = FancyBboxPatch((0.1, 0.1), 9.8, 9.8,
                                 boxstyle="round,pad=0.4",
                                 facecolor="#f8f9fa", edgecolor=ACCENT,
                                 lw=2)
        ax_t.add_patch(bg_box)

        info = [
            (9.4, "Scalar", 17, ACCENT, "bold"),
            (8.5, "A single number.", 13, TEXT, "normal"),
            (7.8, 'e.g. temperature = 72°F', 11, SUB, "normal"),
            (7.1, "No direction, just size.", 12, TEXT, "normal"),
            (6.0, "Vector", 17, ACCENT2, "bold"),
            (5.1, "A list of numbers that", 13, TEXT, "normal"),
            (4.4, "describes size + direction.", 13, TEXT, "normal"),
            (3.5, 'e.g. "walk 4 east, 3 north"', 11, SUB, "normal"),
            (2.7, "→  v = [4, 3]", 14, ACCENT2, "bold"),
            (1.6, "Magnitude (length):", 13, ORANGE, "bold"),
            (0.7, "||v|| = sqrt(v₁² + v₂²)", 12, ORANGE, "bold"),
        ]
        for yp, txt, fs, col, fw in info:
            ax_t.text(5, yp, txt, fontsize=fs, color=col, ha="center",
                      fontweight=fw)
        return fig

    def make_plot(fig):
        ax = fig.add_axes([0.37, 0.14, 0.60, 0.68])
        ax.set_xlim(-0.5, 6.5)
        ax.set_ylim(-0.8, 5.5)
        ax.set_aspect("equal")
        ax.grid(True, color="#ddd", ls="--", lw=0.5)
        ax.set_xlabel("East (miles)", fontsize=13, fontweight="bold")
        ax.set_ylabel("North (miles)", fontsize=13, fontweight="bold")
        ax.set_xticks(range(7))
        ax.set_yticks(range(6))
        # Origin marker
        ax.plot(0, 0, 'o', color=TEXT, markersize=8, zorder=5)
        ax.text(-0.3, 0.2, "Start\n(0, 0)", fontsize=9, color=SUB,
                ha="center")
        return ax

    # --- Accumulate phases ---
    phases_done = set()
    for phase_name, n_fr in phase_spec:
        phases_done.add(phase_name)
        for fi in range(n_fr):
            t = fi / max(n_fr - 1, 1)  # 0→1 within this phase

            fig = make_base()
            ax = make_plot(fig)

            # ---- EAST walk (blue arrow) ----
            if "east" in phases_done:
                if phase_name == "east":
                    ex = 4.0 * t  # animate
                else:
                    ex = 4.0
                ax.annotate("",
                            xy=(ex, 0), xytext=(0, 0),
                            arrowprops=dict(arrowstyle="-|>", color=ACCENT,
                                            lw=4, mutation_scale=20))
                if ex > 0.5 and "triangle" not in phases_done:
                    ax.text(ex / 2, 0.35,
                            f"{ex:.1f} miles east" if phase_name == "east"
                            else "4 miles east",
                            fontsize=12, color=ACCENT, ha="center",
                            fontweight="bold")

            # ---- NORTH walk (red arrow) ----
            if "north" in phases_done:
                if phase_name == "north":
                    ny = 3.0 * t
                else:
                    ny = 3.0
                ax.annotate("",
                            xy=(4, ny), xytext=(4, 0),
                            arrowprops=dict(arrowstyle="-|>", color=ACCENT2,
                                            lw=4, mutation_scale=20))
                if ny > 0.5 and "triangle" not in phases_done:
                    ax.text(4.55, ny / 2,
                            f"{ny:.1f} mi\nnorth" if phase_name == "north"
                            else "3 mi\nnorth",
                            fontsize=11, color=ACCENT2, ha="left",
                            fontweight="bold")

            # ---- DIAGONAL vector (green arrow) ----
            if "diagonal" in phases_done:
                if phase_name == "diagonal":
                    dx = 4.0 * t
                    dy = 3.0 * t
                else:
                    dx, dy = 4.0, 3.0
                ax.annotate("",
                            xy=(dx, dy), xytext=(0, 0),
                            arrowprops=dict(arrowstyle="-|>", color=GREEN,
                                            lw=5, mutation_scale=22))
                if phase_name != "diagonal":
                    ax.text(dx / 2 + 0.4, dy / 2 - 0.5,
                            "v = [4, 3]",
                            fontsize=14, color=GREEN, fontweight="bold",
                            rotation=37)

                # End point label
                if phase_name != "diagonal" or t > 0.8:
                    ax.plot(4, 3, 'o', color=GREEN, markersize=10, zorder=5)
                    ax.text(4.2, 3.25, "(4, 3)", fontsize=12, color=GREEN,
                            fontweight="bold")

            # ---- RIGHT TRIANGLE ----
            if "triangle" in phases_done:
                alpha_tri = min(1.0, t * 2) if phase_name == "triangle" else 1.0
                # Horizontal leg
                ax.plot([0, 4], [0, 0], '-', color=ACCENT, lw=2.5,
                        alpha=alpha_tri * 0.7)
                # Vertical leg
                ax.plot([4, 4], [0, 3], '-', color=ACCENT2, lw=2.5,
                        alpha=alpha_tri * 0.7)
                # Right-angle mark
                sq = 0.25
                ax.plot([4 - sq, 4 - sq, 4], [0, sq, sq],
                        color=ORANGE, lw=2, alpha=alpha_tri)
                # Leg labels
                ax.text(2.0, -0.45, "4", fontsize=16, color=ACCENT,
                        fontweight="bold", ha="center", alpha=alpha_tri)
                ax.text(4.9, 1.5, "3", fontsize=16, color=ACCENT2,
                        fontweight="bold", ha="center", alpha=alpha_tri)

            # ---- MAGNITUDE calculation ----
            if "magnitude" in phases_done:
                alpha_m = min(1.0, t / 0.3) if phase_name == "magnitude" else 1.0

                # Calculation box at top-right
                calc_box = FancyBboxPatch(
                    (0.3, 4.2), 4.5, 1.0,
                    boxstyle="round,pad=0.2",
                    facecolor=ORANGE, alpha=0.08 * alpha_m,
                    edgecolor=ORANGE, lw=2,
                    transform=ax.transData)
                ax.add_patch(calc_box)

                # Progressive reveal of the calculation
                if phase_name == "magnitude":
                    if t < 0.25:
                        calc_txt = "||v|| = ?"
                    elif t < 0.45:
                        calc_txt = "||v|| = sqrt(4² + 3²)"
                    elif t < 0.65:
                        calc_txt = "||v|| = sqrt(16 + 9)"
                    elif t < 0.80:
                        calc_txt = "||v|| = sqrt(25)"
                    else:
                        calc_txt = "||v|| = sqrt(25) = 5"
                else:
                    calc_txt = "||v|| = sqrt(4² + 3²) = 5"

                ax.text(2.55, 4.7, calc_txt,
                        fontsize=16, color=ORANGE, fontweight="bold",
                        ha="center", va="center", alpha=alpha_m)

                # Final: label the diagonal with length 5
                if (phase_name == "magnitude" and t > 0.85) or \
                   phase_name not in ("magnitude",):
                    ax.text(0.7, 2.5, "length = 5 miles",
                            fontsize=13, color=GREEN, fontweight="bold",
                            rotation=37, alpha=alpha_m,
                            bbox=dict(boxstyle="round,pad=0.2",
                                      facecolor="white", alpha=0.8 * alpha_m,
                                      edgecolor=GREEN))

            # Bottom formula bar
            if "magnitude" in phases_done:
                fig.text(0.66, 0.05,
                         "||v||  =  sqrt( v₁² + v₂² )  =  "
                         "sqrt( 4² + 3² )  =  5",
                         fontsize=14, fontweight="bold", color=TEXT,
                         ha="center",
                         bbox=dict(boxstyle="round,pad=0.3",
                                   facecolor=ORANGE, alpha=0.08))

            frames.append(fig_to_pil(fig))
            durations.append(100)

    # Hold
    for _ in range(n_hold):
        frames.append(frames[-1].copy())
        durations.append(150)

    save_gif(frames, durations, "perceptron_slide02c_scalar_vector.gif")


# ── Helper: draw a column vector with brackets ──────────────────────
def _draw_col_vector(ax, cx, top_y, values, color, alpha=1.0,
                     fontsize=28, row_gap=1.3, bracket_width=0.3):
    """Draw a column vector with tall brackets at (cx, top_y)."""
    n = len(values)
    total_h = (n - 1) * row_gap
    bw = bracket_width
    lx, rx = cx - 0.75, cx + 0.75
    top, bot = top_y + 0.35, top_y - total_h - 0.35

    for bx, sd in [(lx, 1), (rx, -1)]:
        ax.plot([bx, bx], [bot, top], color=color, lw=2.5,
                alpha=alpha, clip_on=False)
        ax.plot([bx, bx + sd * bw], [top, top], color=color, lw=2.5,
                alpha=alpha, clip_on=False)
        ax.plot([bx, bx + sd * bw], [bot, bot], color=color, lw=2.5,
                alpha=alpha, clip_on=False)

    for i, v in enumerate(values):
        y = top_y - i * row_gap
        ax.text(cx, y, str(v), fontsize=fontsize, color=color,
                fontweight="bold", ha="center", va="center", alpha=alpha)


# =====================================================================
# SLIDE 2d — GIF: Vectors as arrays — addition without arrows
# =====================================================================


def make_slide2d():
    """
    Show that vectors are just arrays of numbers.
    Add them element-by-element: [4,3] + [2,6] = [6,9].
    No geometric arrows — purely array-based with horizontal cell boxes.
    """
    frames, durations = [], []

    a = np.array([4, 3])
    b = np.array([2, 6])
    c = a + b  # [6, 9]

    phase_spec = [
        ("show_a",       6),
        ("show_b",       6),
        ("show_add",     6),
        ("show_result",  8),
    ]

    def make_base():
        fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)
        fig.text(0.5, 0.95,
                 "Vectors Are Just Arrays of Numbers",
                 fontsize=32, fontweight="bold", color=TEXT, ha="center")
        fig.text(0.5, 0.89,
                 "You don't need arrows — just add matching elements",
                 fontsize=15, color=SUB, ha="center", style="italic")

        # --- Static text panel (left) ---
        ax_t = fig.add_axes([0.02, 0.04, 0.28, 0.78])
        ax_t.set_xlim(0, 10)
        ax_t.set_ylim(0, 10)
        ax_t.axis("off")
        bg_box = FancyBboxPatch((0.1, 0.1), 9.8, 9.8,
                                 boxstyle="round,pad=0.4",
                                 facecolor="#f8f9fa", edgecolor=ACCENT,
                                 lw=2)
        ax_t.add_patch(bg_box)

        info = [
            (9.3, "Key Idea", 17, ACCENT, "bold"),
            (8.2, "A vector is a list:", 13, TEXT, "normal"),
            (7.4, "[4, 3]  or  [2, 6]", 14, ACCENT2, "bold"),
            (6.3, "To add two vectors:", 13, TEXT, "bold"),
            (5.4, "Just add each slot:", 13, TEXT, "normal"),
            (4.5, "[4, 3] + [2, 6]", 13, ORANGE, "bold"),
            (3.7, "= [4+2, 3+6]", 13, ORANGE, "bold"),
            (2.9, "= [6, 9]", 14, GREEN, "bold"),
            (1.6, "No geometry needed!", 14, PURPLE, "bold"),
            (0.7, "This works for any\nnumber of dimensions.", 11, SUB, "normal"),
        ]
        for yp, txt, fs, col, fw in info:
            ax_t.text(5, yp, txt, fontsize=fs, color=col, ha="center",
                      fontweight=fw)
        return fig

    phases_done = set()
    for phase_name, n_fr in phase_spec:
        phases_done.add(phase_name)
        for fi in range(n_fr):
            t = fi / max(n_fr - 1, 1)
            fig = make_base()

            # ===== Right side: array computation =====
            ax_c = fig.add_axes([0.33, 0.06, 0.64, 0.76])
            ax_c.set_xlim(0, 10)
            ax_c.set_ylim(0, 10)
            ax_c.axis("off")

            # --- Vector a ---
            if "show_a" in phases_done:
                alpha_a = min(1.0, t * 3) if phase_name == "show_a" else 1.0

                ax_c.text(1.0, 9.0, "a  =", fontsize=22,
                          color=ACCENT, fontweight="bold", va="center",
                          alpha=alpha_a)

                for ci, val in enumerate(a):
                    bx = 2.8 + ci * 2.2
                    cell = FancyBboxPatch(
                        (bx - 0.7, 8.3), 1.4, 1.4,
                        boxstyle="round,pad=0.1",
                        facecolor=ACCENT, alpha=0.12 * alpha_a,
                        edgecolor=ACCENT, lw=2)
                    ax_c.add_patch(cell)
                    ax_c.text(bx, 9.0, str(val), fontsize=26,
                              color=ACCENT, fontweight="bold",
                              ha="center", va="center", alpha=alpha_a)
                    ax_c.text(bx, 8.1, f"slot {ci+1}", fontsize=9,
                              color=SUB, ha="center", alpha=alpha_a)

            # --- Vector b ---
            if "show_b" in phases_done:
                alpha_b = min(1.0, t * 3) if phase_name == "show_b" else 1.0

                ax_c.text(1.0, 6.8, "b  =", fontsize=22,
                          color=ACCENT2, fontweight="bold", va="center",
                          alpha=alpha_b)

                for ci, val in enumerate(b):
                    bx = 2.8 + ci * 2.2
                    cell = FancyBboxPatch(
                        (bx - 0.7, 6.1), 1.4, 1.4,
                        boxstyle="round,pad=0.1",
                        facecolor=ACCENT2, alpha=0.12 * alpha_b,
                        edgecolor=ACCENT2, lw=2)
                    ax_c.add_patch(cell)
                    ax_c.text(bx, 6.8, str(val), fontsize=26,
                              color=ACCENT2, fontweight="bold",
                              ha="center", va="center", alpha=alpha_b)
                    ax_c.text(bx, 5.9, f"slot {ci+1}", fontsize=9,
                              color=SUB, ha="center", alpha=alpha_b)

            # --- Addition arrows + operator ---
            if "show_add" in phases_done:
                alpha_add = (min(1.0, t * 3)
                             if phase_name == "show_add" else 1.0)

                ax_c.text(1.0, 5.0, "+", fontsize=30, color=TEXT,
                          fontweight="bold", ha="center", va="center",
                          alpha=alpha_add)

                for ci in range(2):
                    bx = 2.8 + ci * 2.2
                    ax_c.text(bx, 5.0,
                              f"{a[ci]} + {b[ci]}", fontsize=14,
                              color=ORANGE, fontweight="bold",
                              ha="center", va="center", alpha=alpha_add)

            # --- Result ---
            if "show_result" in phases_done:
                alpha_r = (min(1.0, t * 3)
                           if phase_name == "show_result" else 1.0)

                ax_c.text(0.5, 3.3, "a + b  =", fontsize=22,
                          color=GREEN, fontweight="bold", va="center",
                          alpha=alpha_r)

                for ci, val in enumerate(c):
                    bx = 2.8 + ci * 2.2
                    cell = FancyBboxPatch(
                        (bx - 0.7, 2.6), 1.4, 1.4,
                        boxstyle="round,pad=0.1",
                        facecolor=GREEN, alpha=0.15 * alpha_r,
                        edgecolor=GREEN, lw=3)
                    ax_c.add_patch(cell)
                    ax_c.text(bx, 3.3, str(val), fontsize=28,
                              color=GREEN, fontweight="bold",
                              ha="center", va="center", alpha=alpha_r)

                ax_c.text(2.8 + 0.5 * 2.2, 1.8,
                          "[6, 9]", fontsize=20, color=GREEN,
                          fontweight="bold", ha="center", alpha=alpha_r)

            frames.append(fig_to_pil(fig))
            durations.append(500)

    # Hold
    for _ in range(10):
        frames.append(frames[-1].copy())
        durations.append(800)

    save_gif(frames, durations, "perceptron_slide02d_vectors_as_arrays.gif")


# =====================================================================
# SLIDE 2d2 — GIF: Geometric vector addition [4,3]+[2,6]=[6,9]
# =====================================================================
def make_slide2d2():
    """
    Show how vector addition works geometrically (tip-to-tail) using
    the same values from slide 2d: a=[4,3], b=[2,6], result=[6,9].

    Phase 1 (vec_a)    — Draw vector a from origin.
    Phase 2 (vec_b)    — Draw vector b from origin (same start).
    Phase 3 (tip_tail) — Move b so its tail sits on a's tip (tip-to-tail).
    Phase 4 (result)   — Draw the result vector from origin to b's new tip.
    Phase 5 (labels)   — Label everything and show the array equation.
    """
    frames, durations = [], []

    a = np.array([4.0, 3.0])
    b = np.array([2.0, 6.0])
    c = a + b  # [6, 9]

    phase_spec = [
        ("vec_a",     6),
        ("tip_tail",  8),
        ("result",    7),
        ("labels",    8),
    ]

    def make_base():
        fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)
        fig.text(0.5, 0.95,
                 "Vector Addition: The Geometric View",
                 fontsize=30, fontweight="bold", color=TEXT, ha="center")
        fig.text(0.5, 0.895,
                 "Place the second vector\u2019s tail on the first vector\u2019s "
                 "tip \u2014 the result goes from start to finish.",
                 fontsize=16, color=SUB, ha="center")

        # --- Static text panel (left) ---
        ax_t = fig.add_axes([0.02, 0.04, 0.30, 0.78])
        ax_t.set_xlim(0, 10)
        ax_t.set_ylim(0, 10)
        ax_t.axis("off")
        bg_box = FancyBboxPatch((0.1, 0.1), 9.8, 9.8,
                                 boxstyle="round,pad=0.4",
                                 facecolor="#f8f9fa", edgecolor=ACCENT,
                                 lw=2)
        ax_t.add_patch(bg_box)

        info = [
            (9.3, "Tip-to-Tail Rule", 17, ACCENT, "bold"),
            (8.2, "To add a + b:", 14, TEXT, "bold"),
            (7.3, "1. Draw vector a", 13, ACCENT, "normal"),
            (6.5, "2. Place b\u2019s tail", 13, ACCENT2, "normal"),
            (5.8, "   at a\u2019s tip", 13, ACCENT2, "normal"),
            (4.8, "3. The result goes", 13, GREEN, "normal"),
            (4.1, "   from the origin", 13, GREEN, "normal"),
            (3.4, "   to b\u2019s new tip", 13, GREEN, "normal"),
            (2.0, "Array version:", 14, ORANGE, "bold"),
            (1.2, "[4, 3] + [2, 6]", 13, TEXT, "bold"),
            (0.5, "= [6, 9]", 14, GREEN, "bold"),
        ]
        for yp, txt, fs, col, fw in info:
            ax_t.text(5, yp, txt, fontsize=fs, color=col, ha="center",
                      fontweight=fw)
        return fig

    phases_done = set()
    for phase_name, n_fr in phase_spec:
        phases_done.add(phase_name)
        for fi in range(n_fr):
            t = fi / max(n_fr - 1, 1)
            fig = make_base()

            # --- Cartesian plot (right side) ---
            ax_p = fig.add_axes([0.38, 0.10, 0.58, 0.72])
            ax_p.set_xlim(-0.8, 8.5)
            ax_p.set_ylim(-0.8, 11)
            ax_p.set_aspect("equal")
            ax_p.grid(True, color="#eee", ls="--", lw=0.5)
            ax_p.set_xlabel("x", fontsize=12, color=SUB)
            ax_p.set_ylabel("y", fontsize=12, color=SUB)
            ax_p.set_xticks(range(0, 9))
            ax_p.set_yticks(range(0, 11))
            for sp in ax_p.spines.values():
                sp.set_edgecolor("#ccc")

            # Origin dot
            ax_p.plot(0, 0, 'o', color=TEXT, ms=6, zorder=5)
            ax_p.text(-0.4, -0.4, "O", fontsize=11, color=SUB,
                      ha="center", va="center")

            # --- Phase 1: Vector a from origin ---
            if "vec_a" in phases_done:
                al = min(1.0, t * 3) if phase_name == "vec_a" else 1.0

                ax_p.annotate("",
                              xy=(a[0], a[1]), xytext=(0, 0),
                              arrowprops=dict(arrowstyle="-|>",
                                              color=ACCENT, lw=3.5,
                                              mutation_scale=18,
                                              alpha=al))
                ax_p.text(a[0] / 2 + 0.3, a[1] / 2 - 0.5,
                          "a = [4, 3]",
                          fontsize=14, color=ACCENT, fontweight="bold",
                          ha="center", alpha=al)
                # Tip dot
                ax_p.plot(a[0], a[1], 'o', color=ACCENT, ms=7,
                          alpha=al, zorder=5)

            # --- Phase 2: Vector b placed at tip of a (tip-to-tail) ---
            if "tip_tail" in phases_done:
                al = min(1.0, t * 3) if phase_name == "tip_tail" else 1.0

                # b placed at tip of a
                b_start = a
                b_end = a + b  # = c = [6, 9]
                ax_p.annotate("",
                              xy=(b_end[0], b_end[1]),
                              xytext=(b_start[0], b_start[1]),
                              arrowprops=dict(arrowstyle="-|>",
                                              color=ACCENT2, lw=3.5,
                                              mutation_scale=18,
                                              alpha=al))

                # Label the moved b
                mid_b = b_start + b / 2
                ax_p.text(mid_b[0] + 0.5, mid_b[1],
                          "b = [2, 6]",
                          fontsize=13, color=ACCENT2, fontweight="bold",
                          ha="left", alpha=al)

                # Tip dot
                ax_p.plot(b_end[0], b_end[1], 'o', color=ACCENT2,
                          ms=7, alpha=al, zorder=5)

                # Dashed lines showing the shift
                ax_p.plot([a[0], a[0]], [a[1], a[1]], 'o',
                          color=ORANGE, ms=5, alpha=0.6 * al, zorder=4)

            # --- Phase 4: Result vector from origin to c ---
            if "result" in phases_done:
                al = min(1.0, t * 3) if phase_name == "result" else 1.0

                ax_p.annotate("",
                              xy=(c[0], c[1]), xytext=(0, 0),
                              arrowprops=dict(arrowstyle="-|>",
                                              color=GREEN, lw=4,
                                              mutation_scale=20,
                                              alpha=al))
                ax_p.text(c[0] / 2 - 0.8, c[1] / 2 + 1.2,
                          "a + b = [6, 9]",
                          fontsize=15, color=GREEN, fontweight="bold",
                          ha="center", alpha=al)
                ax_p.plot(c[0], c[1], 'o', color=GREEN, ms=8,
                          alpha=al, zorder=5)

            # --- Phase 5: Coordinate labels and equation ---
            if "labels" in phases_done:
                al = min(1.0, t * 3) if phase_name == "labels" else 1.0

                # Coordinate labels at the tips
                ax_p.text(a[0] + 0.3, a[1] + 0.3,
                          f"({a[0]:.0f}, {a[1]:.0f})",
                          fontsize=11, color=ACCENT, alpha=al)
                ax_p.text(c[0] + 0.3, c[1] + 0.3,
                          f"({c[0]:.0f}, {c[1]:.0f})",
                          fontsize=11, color=GREEN, fontweight="bold",
                          alpha=al)

                # Equation at bottom
                fig.text(0.65, 0.04,
                         "[4, 3]  +  [2, 6]  =  [4+2, 3+6]  =  [6, 9]",
                         fontsize=16, color=TEXT, fontweight="bold",
                         ha="center", alpha=al, fontfamily="monospace")

                fig.text(0.65, 0.008,
                         "Array addition and geometric tip-to-tail "
                         "give the same answer!",
                         fontsize=13, color=PURPLE, fontweight="bold",
                         ha="center", alpha=al)

            frames.append(fig_to_pil(fig))
            durations.append(700)

    # Hold
    for _ in range(6):
        frames.append(frames[-1].copy())
        durations.append(1000)

    save_gif(frames, durations, "perceptron_slide02d2_vector_add_geometric.gif")


# =====================================================================
# SLIDE 2e — GIF: Scalar × Vector & Magnitude (no geometry)
# =====================================================================
def make_slide2e():
    """
    Phase 1 — Notation: scalar (italic k) vs vector (bold v with arrow).
    Phase 2 — Scalar multiplication: 5 × [4,3] = [20,15] in column form.
    Phase 3 — Magnitude formula and step-by-step calculation for [20,15].
    All purely array-based — no Cartesian plots.
    """
    frames, durations = [], []

    v = [4, 3]
    k = 5
    kv = [k * v[0], k * v[1]]  # [20, 15]

    phase_spec = [
        ("notation",    6),
        ("scalar_mul",  6),
        ("magnitude",   8),
    ]

    def make_base():
        fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)
        fig.text(0.5, 0.95,
                 "Scalar Multiplication & Vector Magnitude",
                 fontsize=30, fontweight="bold", color=TEXT, ha="center")
        fig.text(0.5, 0.895,
                 "Multiplying every element by a number, and measuring "
                 "the length of the result",
                 fontsize=14, color=SUB, ha="center", style="italic")

        # --- Static text panel (left) ---
        ax_t = fig.add_axes([0.02, 0.04, 0.30, 0.80])
        ax_t.set_xlim(0, 10)
        ax_t.set_ylim(0, 10)
        ax_t.axis("off")
        bg_box = FancyBboxPatch((0.1, 0.1), 9.8, 9.8,
                                 boxstyle="round,pad=0.4",
                                 facecolor="#f8f9fa", edgecolor=ACCENT,
                                 lw=2)
        ax_t.add_patch(bg_box)

        info = [
            (9.3, "Notation", 17, ACCENT, "bold"),
            (8.4, "Scalar = one number", 13, TEXT, "bold"),
            (7.7, "Written in italic:", 12, SUB, "normal"),
            (7.0, "k = 5", 15, ORANGE, "bold"),
            (5.9, "Vector = list of numbers", 13, TEXT, "bold"),
            (5.2, "Written in bold or", 12, SUB, "normal"),
            (4.6, "with an arrow:", 12, SUB, "normal"),
            (3.8, "v   or   v\u20d7", 15, ACCENT, "bold"),
            (2.6, "Scalar \u00d7 Vector:", 13, TEXT, "bold"),
            (1.9, "Multiply every", 12, SUB, "normal"),
            (1.3, "element by the scalar.", 12, SUB, "normal"),
            (0.4, "Magnitude = length\nof the vector.", 11, PURPLE, "bold"),
        ]
        for yp, txt, fs, col, fw in info:
            ax_t.text(5, yp, txt, fontsize=fs, color=col, ha="center",
                      fontweight=fw)
        return fig

    phases_done = set()
    for phase_name, n_fr in phase_spec:
        phases_done.add(phase_name)
        for fi in range(n_fr):
            t = fi / max(n_fr - 1, 1)
            fig = make_base()

            # ===== Right panel =====
            ax_r = fig.add_axes([0.35, 0.04, 0.62, 0.80])
            ax_r.set_xlim(0, 10)
            ax_r.set_ylim(0, 10)
            ax_r.axis("off")

            # --- Phase 1: notation boxes ---
            if "notation" in phases_done:
                al = min(1.0, t * 3) if phase_name == "notation" else 1.0

                ax_r.text(5.0, 9.5, "Notation Conventions",
                          fontsize=20, fontweight="bold", color=ACCENT,
                          ha="center", alpha=al)

                # Scalar box
                sc = FancyBboxPatch(
                    (0.3, 7.8), 4.2, 1.4,
                    boxstyle="round,pad=0.2",
                    facecolor=ORANGE, alpha=0.08 * al,
                    edgecolor=ORANGE, lw=2)
                ax_r.add_patch(sc)
                ax_r.text(2.4, 8.85, "Scalar", fontsize=15,
                          color=ORANGE, fontweight="bold", ha="center",
                          alpha=al)
                ax_r.text(2.4, 8.3, "k = 5", fontsize=24,
                          color=ORANGE, fontweight="bold", ha="center",
                          va="center", alpha=al, style="italic")
                ax_r.text(2.4, 7.65, "a single number",
                          fontsize=11, color=SUB, ha="center", alpha=al)

                # Vector box
                vc = FancyBboxPatch(
                    (5.5, 7.8), 4.2, 1.4,
                    boxstyle="round,pad=0.2",
                    facecolor=ACCENT, alpha=0.08 * al,
                    edgecolor=ACCENT, lw=2)
                ax_r.add_patch(vc)
                ax_r.text(7.6, 8.85, "Vector", fontsize=15,
                          color=ACCENT, fontweight="bold", ha="center",
                          alpha=al)
                ax_r.text(6.5, 8.3, "v =", fontsize=18,
                          color=ACCENT, fontweight="bold", ha="center",
                          va="center", alpha=al)
                _draw_col_vector(ax_r, 7.9, 8.6, v, ACCENT, alpha=al,
                                 fontsize=20, row_gap=0.65,
                                 bracket_width=0.2)
                ax_r.text(7.6, 7.65, "a column of numbers",
                          fontsize=11, color=SUB, ha="center", alpha=al)

            # --- Phase 2: scalar multiplication ---
            if "scalar_mul" in phases_done:
                al = min(1.0, t * 3) if phase_name == "scalar_mul" else 1.0

                # Title
                mul_bg = FancyBboxPatch(
                    (0.2, 4.3), 9.6, 3.0,
                    boxstyle="round,pad=0.3",
                    facecolor=GREEN, alpha=0.06 * al,
                    edgecolor=GREEN, lw=2)
                ax_r.add_patch(mul_bg)

                ax_r.text(5.0, 7.0, "Scalar Multiplication",
                          fontsize=18, fontweight="bold", color=GREEN,
                          ha="center", alpha=al)

                # k × v = [k×v1, k×v2] = kv
                # Scalar k
                ax_r.text(0.7, 5.7, "5", fontsize=28,
                          color=ORANGE, fontweight="bold", ha="center",
                          va="center", alpha=al, style="italic")
                ax_r.text(1.3, 5.7, "\u00d7", fontsize=22,
                          color=TEXT, ha="center", va="center", alpha=al)

                # Column vector v
                _draw_col_vector(ax_r, 2.2, 6.1, v, ACCENT, alpha=al,
                                 fontsize=22, row_gap=0.9,
                                 bracket_width=0.2)

                ax_r.text(3.2, 5.7, "=", fontsize=24,
                          color=TEXT, fontweight="bold", ha="center",
                          va="center", alpha=al)

                # Intermediate: [5×4, 5×3]
                _draw_col_vector(ax_r, 4.7, 6.1,
                                 ["5\u00d74", "5\u00d73"], ORANGE,
                                 alpha=al, fontsize=18, row_gap=0.9,
                                 bracket_width=0.2)

                ax_r.text(5.8, 5.7, "=", fontsize=24,
                          color=TEXT, fontweight="bold", ha="center",
                          va="center", alpha=al)

                # Result: [20, 15]
                _draw_col_vector(ax_r, 7.0, 6.1, kv, GREEN, alpha=al,
                                 fontsize=22, row_gap=0.9,
                                 bracket_width=0.2)

                # Label
                ax_r.text(8.5, 6.1, "= 5v", fontsize=20,
                          color=GREEN, fontweight="bold", ha="center",
                          va="center", alpha=al)

                ax_r.text(5.0, 4.6,
                          "Every element is multiplied by the scalar",
                          fontsize=13, color=SUB, ha="center", alpha=al)

            # --- Phase 3: magnitude ---
            if "magnitude" in phases_done:
                al = min(1.0, t * 3) if phase_name == "magnitude" else 1.0

                mag_bg = FancyBboxPatch(
                    (0.2, 0.3), 9.6, 3.7,
                    boxstyle="round,pad=0.3",
                    facecolor=PURPLE, alpha=0.06 * al,
                    edgecolor=PURPLE, lw=2)
                ax_r.add_patch(mag_bg)

                ax_r.text(5.0, 3.7,
                          "Magnitude (Length) of a Vector",
                          fontsize=18, fontweight="bold", color=PURPLE,
                          ha="center", alpha=al)

                # General formula
                ax_r.text(5.0, 2.9,
                          "||v||  =  \u221a( v\u2081\u00b2 + v\u2082\u00b2 )",
                          fontsize=18, color=TEXT, ha="center",
                          va="center", alpha=al, fontfamily="monospace")

                # Specific calculation
                ax_r.text(5.0, 2.1,
                          "||5v||  =  \u221a( 20\u00b2 + 15\u00b2 )",
                          fontsize=17, color=PURPLE, ha="center",
                          va="center", alpha=al, fontfamily="monospace",
                          fontweight="bold")

                ax_r.text(5.0, 1.4,
                          "=  \u221a( 400 + 225 )  =  \u221a 625",
                          fontsize=17, color=PURPLE, ha="center",
                          va="center", alpha=al, fontfamily="monospace",
                          fontweight="bold")

                # Final answer
                ans = FancyBboxPatch(
                    (3.5, 0.4), 3.0, 0.7,
                    boxstyle="round,pad=0.15",
                    facecolor=PURPLE, alpha=0.12 * al,
                    edgecolor=PURPLE, lw=2)
                ax_r.add_patch(ans)
                ax_r.text(5.0, 0.75, "= 25", fontsize=24,
                          color=PURPLE, fontweight="bold", ha="center",
                          va="center", alpha=al)

            frames.append(fig_to_pil(fig))
            durations.append(500)

    # Hold
    for _ in range(10):
        frames.append(frames[-1].copy())
        durations.append(800)

    save_gif(frames, durations, "perceptron_slide02e_scalar_multiply.gif")


# =====================================================================
# SLIDE 2e_geo — GIF: Geometric scalar multiplication (walking analogy)
# =====================================================================
def make_slide2e_geo():
    """
    Show scalar multiplication geometrically using the walking/miles
    analogy from slide 2c.  Start with the [4,3] walk (4 east, 3 north)
    and scale it by 5 so someone decides to walk 5× further in the same
    direction: [20, 15].

    Phase 1 (original)  — Draw the original vector [4,3] with grid walk.
    Phase 2 (why_scale)  — "What if you want to walk 5× further?"
    Phase 3 (animate)   — Animate the vector growing from [4,3] to [20,15].
    Phase 4 (result)    — Show the final scaled vector labelled [20,15].
    Phase 5 (key_idea)  — Same direction, different magnitude.  ||5v|| = 5 × ||v||.
    """
    frames, durations = [], []

    v = np.array([4.0, 3.0])
    k = 5
    kv = k * v   # [20, 15]
    mag_v = np.linalg.norm(v)     # 5
    mag_kv = np.linalg.norm(kv)   # 25

    phase_spec = [
        ("original",   7),
        ("why_scale",  7),
        ("animate",    12),
        ("result",     7),
        ("key_idea",   8),
    ]

    def make_base():
        fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)
        fig.text(0.5, 0.95,
                 "Scaling a Vector: Walking Further in the Same Direction",
                 fontsize=28, fontweight="bold", color=TEXT, ha="center")
        fig.text(0.5, 0.895,
                 "Multiplying by a scalar stretches (or shrinks) the vector "
                 "without changing its direction.",
                 fontsize=16, color=SUB, ha="center")

        # --- Static text panel (left) ---
        ax_t = fig.add_axes([0.02, 0.04, 0.30, 0.78])
        ax_t.set_xlim(0, 10)
        ax_t.set_ylim(0, 10)
        ax_t.axis("off")
        bg_box = FancyBboxPatch((0.1, 0.1), 9.8, 9.8,
                                 boxstyle="round,pad=0.4",
                                 facecolor="#f8f9fa", edgecolor=ACCENT,
                                 lw=2)
        ax_t.add_patch(bg_box)

        info = [
            (9.3, "The Walking Analogy", 16, ACCENT, "bold"),
            (8.3, "Remember the walk:", 13, TEXT, "normal"),
            (7.6, "4 miles east, 3 north", 13, ACCENT, "bold"),
            (6.8, "That\u2019s the vector [4, 3].", 13, TEXT, "normal"),
            (5.6, "Now multiply by 5:", 14, ORANGE, "bold"),
            (4.8, "Same direction, but", 13, TEXT, "normal"),
            (4.1, "5\u00d7 the distance.", 13, TEXT, "normal"),
            (2.9, "5 \u00d7 [4, 3] = [20, 15]", 13, GREEN, "bold"),
            (2.0, "20 miles east,", 12, SUB, "normal"),
            (1.4, "15 miles north.", 12, SUB, "normal"),
            (0.4, "Direction unchanged!", 13, PURPLE, "bold"),
        ]
        for yp, txt, fs, col, fw in info:
            ax_t.text(5, yp, txt, fontsize=fs, color=col, ha="center",
                      fontweight=fw)
        return fig

    phases_done = set()
    for phase_name, n_fr in phase_spec:
        phases_done.add(phase_name)
        for fi in range(n_fr):
            t = fi / max(n_fr - 1, 1)
            fig = make_base()

            # --- Cartesian plot (right side) ---
            ax_p = fig.add_axes([0.38, 0.18, 0.58, 0.64])
            ax_p.set_xlim(-1, 24)
            ax_p.set_ylim(-1, 18)
            ax_p.set_aspect("equal")
            ax_p.grid(True, color="#eee", ls="--", lw=0.5)
            ax_p.set_xlabel("miles east", fontsize=12, color=SUB)
            ax_p.set_ylabel("miles north", fontsize=12, color=SUB)
            ax_p.set_xticks(range(0, 24, 4))
            ax_p.set_yticks(range(0, 19, 3))
            for sp in ax_p.spines.values():
                sp.set_edgecolor("#ccc")

            # Origin
            ax_p.plot(0, 0, 'o', color=TEXT, ms=6, zorder=5)
            ax_p.text(-0.6, -0.6, "Start", fontsize=10, color=SUB)

            # --- Phase 1: Original vector [4,3] ---
            if "original" in phases_done:
                al = min(1.0, t * 3) if phase_name == "original" else 1.0

                # Only show component walk labels before animate phase
                if "animate" not in phases_done:
                    # East walk (dashed)
                    ax_p.annotate("",
                                  xy=(v[0], 0), xytext=(0, 0),
                                  arrowprops=dict(arrowstyle="-|>",
                                                  color=ACCENT, lw=2,
                                                  ls="--",
                                                  mutation_scale=12,
                                                  alpha=0.5 * al))
                    ax_p.text(v[0] / 2, -0.7, "4 mi east", fontsize=10,
                              color=ACCENT, ha="center", alpha=0.7 * al)

                    # North walk (dashed)
                    ax_p.annotate("",
                                  xy=(v[0], v[1]), xytext=(v[0], 0),
                                  arrowprops=dict(arrowstyle="-|>",
                                                  color=ACCENT, lw=2,
                                                  ls="--",
                                                  mutation_scale=12,
                                                  alpha=0.5 * al))
                    ax_p.text(v[0] + 0.8, v[1] / 2, "3 mi\nnorth",
                              fontsize=10, color=ACCENT, ha="left",
                              alpha=0.7 * al)

                    # Point coordinate label
                    ax_p.text(v[0] + 0.5, v[1] + 0.5,
                              f"({v[0]:.0f}, {v[1]:.0f})",
                              fontsize=10, color=ACCENT, alpha=al)

                # Diagonal vector (always shown)
                ax_p.annotate("",
                              xy=(v[0], v[1]), xytext=(0, 0),
                              arrowprops=dict(arrowstyle="-|>",
                                              color=ACCENT, lw=3.5,
                                              mutation_scale=18,
                                              alpha=al))
                ax_p.text(v[0] / 2 - 1.5, v[1] / 2 + 1.2,
                          "v = [4, 3]", fontsize=14,
                          color=ACCENT, fontweight="bold",
                          ha="center", alpha=al)
                ax_p.plot(v[0], v[1], 'o', color=ACCENT, ms=7,
                          alpha=al, zorder=5)

            # --- Phase 2: "What if you walk 5× further?" ---
            if "why_scale" in phases_done:
                al = min(1.0, t * 3) if phase_name == "why_scale" else 1.0

                ax_p.text(12, 17, '"What if you walk 5\u00d7 further '
                          'in the same direction?"',
                          fontsize=14, color=ORANGE, fontweight="bold",
                          ha="center", va="top", alpha=al)
                ax_p.text(12, 15.5,
                          "5 \u00d7 [4, 3] = [5\u00d74, 5\u00d73] = [20, 15]",
                          fontsize=13, color=TEXT, fontweight="bold",
                          ha="center", alpha=al, fontfamily="monospace")

            # --- Phase 3: Animate the vector growing ---
            if "animate" in phases_done:
                if phase_name == "animate":
                    grow = t
                else:
                    grow = 1.0
                al = min(1.0, t * 3) if phase_name == "animate" else 1.0

                # Current scaled vector
                cur = v + grow * (kv - v)   # lerp from v to kv
                scale_now = 1 + grow * (k - 1)

                # Hide orange arrow once green result arrow takes over
                if "result" not in phases_done:
                    ax_p.annotate("",
                                  xy=(cur[0], cur[1]), xytext=(0, 0),
                                  arrowprops=dict(arrowstyle="-|>",
                                                  color=ORANGE, lw=4,
                                                  mutation_scale=20,
                                                  alpha=al))

                    # Scale label that updates
                    ax_p.text(cur[0] / 2 - 1.5, cur[1] / 2 + 1.0,
                              f"{scale_now:.1f}\u00d7 v",
                              fontsize=15, color=ORANGE, fontweight="bold",
                              ha="center", alpha=al)

                # Dashed extension showing direction line
                dir_vec = v / np.linalg.norm(v)
                far = dir_vec * 28
                ax_p.plot([0, far[0]], [0, far[1]], '--', color="#ddd",
                          lw=1.5, alpha=0.4 * al, zorder=0)

            # --- Phase 4: Final scaled vector ---
            if "result" in phases_done:
                al = min(1.0, t * 3) if phase_name == "result" else 1.0

                ax_p.annotate("",
                              xy=(kv[0], kv[1]), xytext=(0, 0),
                              arrowprops=dict(arrowstyle="-|>",
                                              color=GREEN, lw=4.5,
                                              mutation_scale=22,
                                              alpha=al))
                ax_p.plot(kv[0], kv[1], 'o', color=GREEN, ms=8,
                          alpha=al, zorder=5)
                ax_p.text(kv[0] / 2 - 2.5, kv[1] / 2 + 2.0,
                          "5v = [20, 15]", fontsize=16,
                          color=GREEN, fontweight="bold",
                          ha="center", alpha=al)
                ax_p.text(kv[0] + 1.0, kv[1] - 1.5,
                          f"({kv[0]:.0f}, {kv[1]:.0f})",
                          fontsize=11, color=GREEN, fontweight="bold",
                          alpha=al)

            # --- Phase 5: Key idea — magnitude scales too ---
            if "key_idea" in phases_done:
                al = min(1.0, t * 3) if phase_name == "key_idea" else 1.0

                fig.text(0.62, 0.09,
                         f"||v|| = {mag_v:.0f} miles"
                         f"       ||5v|| = {mag_kv:.0f} miles"
                         f"       (5 \u00d7 {mag_v:.0f} = {mag_kv:.0f})",
                         fontsize=13, color=PURPLE, fontweight="bold",
                         ha="center", alpha=al, fontfamily="monospace")

                fig.text(0.62, 0.04,
                         "Scaling multiplies the magnitude "
                         "but keeps the direction the same.",
                         fontsize=12, color=TEXT, fontweight="bold",
                         ha="center", alpha=al)

            frames.append(fig_to_pil(fig))
            durations.append(700)

    # Hold
    for _ in range(6):
        frames.append(frames[-1].copy())
        durations.append(1000)

    save_gif(frames, durations,
             "perceptron_slide02e_geo_scalar_multiply.gif")


# =====================================================================
# SLIDE 2e2 — GIF: Magnitude IS the Pythagorean theorem
# =====================================================================
def make_slide2e2():
    """
    Phase 1 — Recall the Pythagorean theorem: a² + b² = c².
    Phase 2 — Draw the right triangle for vector (4,3): legs 4, 3.
    Phase 3 — Show that c (hypotenuse) = the vector itself.
    Phase 4 — Rewrite: c = √(a² + b²) is the same as ||v|| = √(v₁²+v₂²).
    Phase 5 — Apply to the scaled vector [20,15]: same formula, bigger triangle.
    """
    frames, durations = [], []

    phase_spec = [
        ("theorem",    6),
        ("triangle",   6),
        ("hyp_is_vec", 6),
        ("rewrite",    6),
        ("scaled",     8),
    ]

    def make_base():
        fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)
        fig.text(0.5, 0.95,
                 "Magnitude IS the Pythagorean Theorem",
                 fontsize=30, fontweight="bold", color=TEXT, ha="center")
        fig.text(0.5, 0.895,
                 "The formula you already know — just applied to vectors",
                 fontsize=14, color=SUB, ha="center", style="italic")

        # --- Static text panel (left) ---
        ax_t = fig.add_axes([0.02, 0.04, 0.30, 0.80])
        ax_t.set_xlim(0, 10)
        ax_t.set_ylim(0, 10)
        ax_t.axis("off")
        bg_box = FancyBboxPatch((0.1, 0.1), 9.8, 9.8,
                                 boxstyle="round,pad=0.4",
                                 facecolor="#f8f9fa", edgecolor=ACCENT,
                                 lw=2)
        ax_t.add_patch(bg_box)

        info = [
            (9.3, "The Connection", 17, ACCENT, "bold"),
            (8.3, "Pythagorean theorem:", 13, TEXT, "bold"),
            (7.5, "a\u00b2 + b\u00b2 = c\u00b2", 16, ACCENT2, "bold"),
            (6.3, "Vector magnitude:", 13, TEXT, "bold"),
            (5.5, "||v|| = \u221a(v\u2081\u00b2 + v\u2082\u00b2)", 14, PURPLE, "bold"),
            (4.2, "They are the", 14, GREEN, "bold"),
            (3.5, "same formula!", 14, GREEN, "bold"),
            (2.3, "The hypotenuse of", 12, SUB, "normal"),
            (1.6, "the right triangle IS", 12, SUB, "normal"),
            (0.9, "the vector's length.", 12, SUB, "normal"),
        ]
        for yp, txt, fs, col, fw in info:
            ax_t.text(5, yp, txt, fontsize=fs, color=col, ha="center",
                      fontweight=fw)
        return fig

    phases_done = set()
    for phase_name, n_fr in phase_spec:
        phases_done.add(phase_name)
        for fi in range(n_fr):
            t = fi / max(n_fr - 1, 1)
            fig = make_base()

            # --- Phase 1: Pythagorean theorem recall ---
            if "theorem" in phases_done:
                al = min(1.0, t * 3) if phase_name == "theorem" else 1.0

                # Box with the classic theorem
                th_bg = FancyBboxPatch(
                    (0.35, 0.75), 0.60, 0.10,
                    boxstyle="round,pad=0.01",
                    facecolor=ACCENT2, alpha=0.06 * al,
                    edgecolor=ACCENT2, lw=2,
                    transform=fig.transFigure)
                fig.patches.append(th_bg)

                fig.text(0.65, 0.81,
                         "Pythagorean Theorem",
                         fontsize=18, fontweight="bold", color=ACCENT2,
                         ha="center", alpha=al)
                fig.text(0.65, 0.77,
                         "a\u00b2  +  b\u00b2  =  c\u00b2",
                         fontsize=24, fontweight="bold", color=ACCENT2,
                         ha="center", alpha=al, fontfamily="monospace")

            # --- Phase 2: draw the right triangle ---
            show_tri = "triangle" in phases_done
            if show_tri:
                al = min(1.0, t * 3) if phase_name == "triangle" else 1.0

                ax_tri = fig.add_axes([0.37, 0.22, 0.28, 0.48])
                ax_tri.set_xlim(-0.8, 5.5)
                ax_tri.set_ylim(-0.8, 4.5)
                ax_tri.set_aspect("equal")
                ax_tri.grid(True, color="#eee", ls="--", lw=0.5)
                ax_tri.set_xticks(range(0, 6))
                ax_tri.set_yticks(range(0, 5))
                for sp in ax_tri.spines.values():
                    sp.set_edgecolor("#ccc")

                # Horizontal leg (a = 4)
                ax_tri.plot([0, 4], [0, 0], color=ACCENT, lw=3,
                            alpha=al, solid_capstyle="round")
                ax_tri.text(2, -0.5, "a = 4", fontsize=14,
                            color=ACCENT, fontweight="bold",
                            ha="center", alpha=al)

                # Vertical leg (b = 3)
                ax_tri.plot([4, 4], [0, 3], color=GREEN, lw=3,
                            alpha=al, solid_capstyle="round")
                ax_tri.text(4.6, 1.5, "b = 3", fontsize=14,
                            color=GREEN, fontweight="bold",
                            ha="center", alpha=al)

                # Right angle marker
                sq = 0.35
                ax_tri.plot([4 - sq, 4 - sq, 4], [0, sq, sq],
                            color=SUB, lw=1.5, alpha=0.6 * al)

                # Hypotenuse — draw dimly at first, highlight in next phase
                hyp_al = al if "hyp_is_vec" in phases_done else 0.3 * al
                hyp_col = PURPLE if "hyp_is_vec" in phases_done else SUB
                ax_tri.plot([0, 4], [0, 3], color=hyp_col, lw=3,
                            alpha=hyp_al, solid_capstyle="round")

                # Corner dots
                ax_tri.plot(0, 0, 'o', color=TEXT, ms=5, alpha=al)
                ax_tri.plot(4, 0, 'o', color=TEXT, ms=5, alpha=al)
                ax_tri.plot(4, 3, 'o', color=TEXT, ms=5, alpha=al)

            # --- Phase 3: hypotenuse IS the vector ---
            if "hyp_is_vec" in phases_done and show_tri:
                al = min(1.0, t * 3) if phase_name == "hyp_is_vec" else 1.0

                # Redraw hypotenuse as a bold vector arrow
                ax_tri.annotate("",
                                xy=(4, 3), xytext=(0, 0),
                                arrowprops=dict(arrowstyle="-|>",
                                                color=PURPLE, lw=3.5,
                                                mutation_scale=16,
                                                alpha=al))
                ax_tri.text(1.2, 2.2, "c = ||v||", fontsize=14,
                            color=PURPLE, fontweight="bold",
                            rotation=37, alpha=al)
                ax_tri.text(4.2, 3.3, "(4, 3)", fontsize=12,
                            color=PURPLE, fontweight="bold", alpha=al)

                # Label
                fig.text(0.51, 0.18,
                         "The hypotenuse c is the vector!",
                         fontsize=15, color=PURPLE, fontweight="bold",
                         ha="center", alpha=al)
                fig.text(0.51, 0.14,
                         "Its length is the magnitude.",
                         fontsize=13, color=SUB, ha="center", alpha=al)

            # --- Phase 4: rewrite side by side ---
            if "rewrite" in phases_done:
                al = min(1.0, t * 3) if phase_name == "rewrite" else 1.0

                # Right side: show both formulas
                rw_bg = FancyBboxPatch(
                    (0.68, 0.22), 0.30, 0.48,
                    boxstyle="round,pad=0.02",
                    facecolor=GREEN, alpha=0.05 * al,
                    edgecolor=GREEN, lw=2,
                    transform=fig.transFigure)
                fig.patches.append(rw_bg)

                fig.text(0.83, 0.66, "Same formula!",
                         fontsize=16, fontweight="bold", color=GREEN,
                         ha="center", alpha=al)

                # Pythagoras
                fig.text(0.83, 0.58, "Pythagoras:",
                         fontsize=12, color=SUB, ha="center", alpha=al)
                fig.text(0.83, 0.54,
                         "c = \u221a( a\u00b2 + b\u00b2 )",
                         fontsize=16, color=ACCENT2, fontweight="bold",
                         ha="center", alpha=al, fontfamily="monospace")

                # Arrow
                fig.text(0.83, 0.48, "\u2195", fontsize=20,
                         color=GREEN, ha="center", alpha=al)

                # Magnitude
                fig.text(0.83, 0.42, "Magnitude:",
                         fontsize=12, color=SUB, ha="center", alpha=al)
                fig.text(0.83, 0.38,
                         "||v|| = \u221a( v\u2081\u00b2 + v\u2082\u00b2 )",
                         fontsize=16, color=PURPLE, fontweight="bold",
                         ha="center", alpha=al, fontfamily="monospace")

                # Substitution
                fig.text(0.83, 0.30,
                         "a \u2192 v\u2081     b \u2192 v\u2082     c \u2192 ||v||",
                         fontsize=12, color=TEXT, ha="center",
                         alpha=al, fontfamily="monospace")

            # --- Phase 5: apply to [20,15] ---
            if "scaled" in phases_done:
                al = min(1.0, t * 3) if phase_name == "scaled" else 1.0

                sc_bg = FancyBboxPatch(
                    (0.35, 0.04), 0.62, 0.10,
                    boxstyle="round,pad=0.01",
                    facecolor=ORANGE, alpha=0.07 * al,
                    edgecolor=ORANGE, lw=2,
                    transform=fig.transFigure)
                fig.patches.append(sc_bg)

                fig.text(0.66, 0.11,
                         "For 5v = [20, 15]:",
                         fontsize=14, color=ORANGE, fontweight="bold",
                         ha="center", alpha=al)
                fig.text(0.66, 0.065,
                         "||5v|| = \u221a( 20\u00b2 + 15\u00b2 )"
                         "  =  \u221a( 400 + 225 )  =  \u221a 625  =  25",
                         fontsize=14, color=ORANGE, fontweight="bold",
                         ha="center", alpha=al, fontfamily="monospace")

            frames.append(fig_to_pil(fig))
            durations.append(500)

    # Hold
    for _ in range(6):
        frames.append(frames[-1].copy())
        durations.append(800)

    save_gif(frames, durations, "perceptron_slide02e2_pythagoras.gif")


# =====================================================================
# SLIDE 2f — GIF: Unit vectors i, j and notation equivalence
# =====================================================================
def make_slide2f():
    """
    Redesigned: Unit vectors on a Cartesian grid with 4-phase reveal.
    Phase 1 — Unit vectors i and j drawn on the grid.
    Phase 2 — Vector (4,3) decomposed into 4i + 3j with component arrows.
    Phase 3 — Notation equivalence row below the grid.
    Phase 4 — Summary bar.
    """
    frames, durations = [], []

    phase_spec = [
        ("unit_def",  1),
        ("decomp",    1),
        ("notation",  1),
        ("summary",   1),
    ]

    arrow_kw = dict(arrowstyle="->,head_width=0.35,head_length=0.25",
                    lw=2.5)

    def make_base():
        fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)
        fig.text(0.5, 0.95,
                 "Unit Vectors: The Building Blocks",
                 fontsize=30, fontweight="bold", color=TEXT, ha="center")
        fig.text(0.5, 0.895,
                 "Every vector can be written as a combination of unit "
                 "vectors  \u00ee  and  \u0135",
                 fontsize=14, color=SUB, ha="center", style="italic")

        # --- Left info panel ---
        ax_t = fig.add_axes([0.02, 0.04, 0.30, 0.80])
        ax_t.set_xlim(0, 10)
        ax_t.set_ylim(0, 10)
        ax_t.axis("off")
        bg_box = FancyBboxPatch((0.1, 0.1), 9.8, 9.8,
                                 boxstyle="round,pad=0.4",
                                 facecolor="#f8f9fa", edgecolor=ACCENT,
                                 lw=2)
        ax_t.add_patch(bg_box)

        info = [
            (9.3, "Unit Vector", 17, ACCENT, "bold"),
            (8.4, "A vector with", 13, TEXT, "normal"),
            (7.8, "magnitude = 1", 14, ACCENT2, "bold"),
            (6.8, "Convention:", 13, TEXT, "bold"),
            (6.1, "Written in bold:", 12, SUB, "normal"),
            (5.4, "i  and  j", 16, ACCENT, "bold"),
            (4.3, "i  points along x", 13, TEXT, "normal"),
            (3.6, "j  points along y", 13, TEXT, "normal"),
            (2.4, "Any 2D vector can", 12, TEXT, "bold"),
            (1.7, "be written as a sum", 12, TEXT, "bold"),
            (1.0, "of scaled i and j.", 12, TEXT, "bold"),
        ]
        for yp, txt, fs, col, fw in info:
            ax_t.text(5, yp, txt, fontsize=fs, color=col, ha="center",
                      fontweight=fw)
        return fig

    phases_done = set()
    for phase_name, n_fr in phase_spec:
        phases_done.add(phase_name)
        for fi in range(n_fr):
            fig = make_base()

            # --- Cartesian grid (upper right) ---
            ax_g = fig.add_axes([0.37, 0.30, 0.58, 0.50])
            ax_g.set_xlim(-0.5, 5.5)
            ax_g.set_ylim(-0.5, 4.5)
            ax_g.set_aspect("equal")
            ax_g.set_xlabel("x", fontsize=14, color=TEXT)
            ax_g.set_ylabel("y", fontsize=14, color=TEXT)
            ax_g.grid(True, alpha=0.3)
            ax_g.set_xticks(range(6))
            ax_g.set_yticks(range(5))

            # --- Phase 1: unit vectors i and j on the grid ---
            if "unit_def" in phases_done:
                # i arrow: (0,0) -> (1,0), blue
                ax_g.annotate("", xy=(1, 0), xytext=(0, 0),
                              arrowprops=dict(**arrow_kw, color=ACCENT))
                # j arrow: (0,0) -> (0,1), green
                ax_g.annotate("", xy=(0, 1), xytext=(0, 0),
                              arrowprops=dict(**arrow_kw, color=GREEN))

                # Labels — hide once decomp phase shows to avoid clutter
                if "decomp" not in phases_done:
                    ax_g.text(1.15, 0.15, "i = [1, 0]", fontsize=13,
                              color=ACCENT, fontweight="bold", ha="left")
                    ax_g.text(0.15, 1.15, "j = [0, 1]", fontsize=13,
                              color=GREEN, fontweight="bold", ha="left")

            # --- Phase 2: vector (4,3) decomposed ---
            if "decomp" in phases_done:
                # Full vector (4,3) — orange
                ax_g.annotate("", xy=(4, 3), xytext=(0, 0),
                              arrowprops=dict(arrowstyle=arrow_kw["arrowstyle"],
                                              lw=3, color=ORANGE))
                ax_g.text(1.5, 2.2, "v = (4, 3)", fontsize=14,
                          color=ORANGE, fontweight="bold",
                          rotation=36.87)

                # x-component: 4i — blue dashed
                ax_g.annotate("", xy=(4, 0), xytext=(0, 0),
                              arrowprops=dict(**arrow_kw, color=ACCENT,
                                              linestyle="dashed",
                                              alpha=0.7))
                ax_g.text(2.0, -0.35, "4i", fontsize=13,
                          color=ACCENT, fontweight="bold", ha="center",
                          alpha=0.8)

                # y-component: 3j — green dashed
                ax_g.annotate("", xy=(4, 3), xytext=(4, 0),
                              arrowprops=dict(**arrow_kw, color=GREEN,
                                              linestyle="dashed",
                                              alpha=0.7))
                ax_g.text(4.4, 1.5, "3j", fontsize=13,
                          color=GREEN, fontweight="bold", ha="left",
                          alpha=0.8)

                # Point label at (4,3)
                ax_g.plot(4, 3, "o", color=ORANGE, ms=6)
                ax_g.text(4.15, 3.25, "(4, 3)", fontsize=11,
                          color=ORANGE, fontweight="bold")

            # --- Notation equivalence row (below grid) ---
            ax_n = fig.add_axes([0.35, 0.06, 0.62, 0.20])
            ax_n.set_xlim(0, 10)
            ax_n.set_ylim(0, 10)
            ax_n.axis("off")

            if "notation" in phases_done:
                eq_bg = FancyBboxPatch(
                    (0.2, 1.0), 9.6, 8.0,
                    boxstyle="round,pad=0.25",
                    facecolor=ORANGE, alpha=0.06,
                    edgecolor=ORANGE, lw=2)
                ax_n.add_patch(eq_bg)

                # (4, 3)
                ax_n.text(1.5, 5.5, "(4, 3)", fontsize=22,
                          color=TEXT, fontweight="bold", ha="center",
                          va="center")
                ax_n.text(1.5, 2.5, "pair", fontsize=11, color=SUB,
                          ha="center")

                # =
                ax_n.text(2.8, 5.5, "=", fontsize=22,
                          color=TEXT, fontweight="bold", ha="center",
                          va="center")

                # column [4, 3]
                _draw_col_vector(ax_n, 4.0, 6.5, [4, 3], ACCENT,
                                 fontsize=20, row_gap=2.0,
                                 bracket_width=0.25)
                ax_n.text(4.0, 2.5, "column", fontsize=11, color=SUB,
                          ha="center")

                # =
                ax_n.text(5.3, 5.5, "=", fontsize=22,
                          color=TEXT, fontweight="bold", ha="center",
                          va="center")

                # 4i + 3j
                ax_n.text(7.2, 5.5, "4i  +  3j", fontsize=24,
                          color=ACCENT, fontweight="bold", ha="center",
                          va="center")
                ax_n.text(7.2, 2.5, "unit-vector form", fontsize=11,
                          color=SUB, ha="center")

            # --- Phase 4: summary bar ---
            if "summary" in phases_done:
                sum_bg = FancyBboxPatch(
                    (0.2, 0.1), 9.6, 1.8,
                    boxstyle="round,pad=0.15",
                    facecolor=GREEN, alpha=0.1,
                    edgecolor=GREEN, lw=2)
                ax_n.add_patch(sum_bg)
                ax_n.text(5.0, 1.0,
                          "All three notations mean the exact same "
                          "thing \u2014 pick whichever is clearest",
                          fontsize=13, color=GREEN, fontweight="bold",
                          ha="center", va="center")

            frames.append(fig_to_pil(fig))
            durations.append(2500)
            plt.close(fig)

    save_gif(frames, durations, "perceptron_slide02f_unit_vectors.gif")


# =====================================================================
# SLIDE 2g — GIF: Unit vectors define the coordinate space
# =====================================================================
def make_slide2g():
    """
    Phase 1 — Unit vectors define the axes of your coordinate space.
    Phase 2 — Example: miles east (i) and miles north (j).
    Phase 3 — Example: hours (i) and dollars (j).
    Phase 4 — Example: pixel intensity (i) and pixel intensity (j).
    Phase 5 — Takeaway: the math is the same regardless of units.
    """
    frames, durations = [], []

    phase_spec = [
        ("axes_idea",   6),
        ("miles",       6),
        ("hours",       6),
        ("pixels",      6),
        ("takeaway",    8),
    ]

    def make_base():
        fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)
        fig.text(0.5, 0.95,
                 "Unit Vectors Define the Coordinate Space",
                 fontsize=30, fontweight="bold", color=TEXT, ha="center")
        fig.text(0.5, 0.895,
                 "i and j can represent anything — the math stays the same",
                 fontsize=14, color=SUB, ha="center", style="italic")

        # --- Static text panel (left) ---
        ax_t = fig.add_axes([0.02, 0.04, 0.30, 0.80])
        ax_t.set_xlim(0, 10)
        ax_t.set_ylim(0, 10)
        ax_t.axis("off")
        bg_box = FancyBboxPatch((0.1, 0.1), 9.8, 9.8,
                                 boxstyle="round,pad=0.4",
                                 facecolor="#f8f9fa", edgecolor=ACCENT,
                                 lw=2)
        ax_t.add_patch(bg_box)

        info = [
            (9.3, "Key Idea", 17, ACCENT, "bold"),
            (8.3, "i and j are just", 13, TEXT, "normal"),
            (7.6, "\"one unit\" along", 13, TEXT, "normal"),
            (6.9, "each axis.", 13, TEXT, "normal"),
            (5.7, "What counts as", 13, TEXT, "bold"),
            (5.0, "\"one unit\" depends", 13, TEXT, "bold"),
            (4.3, "on the problem.", 13, TEXT, "bold"),
            (3.0, "The axes can mean:", 13, ACCENT, "bold"),
            (2.2, "miles, hours, dollars,", 12, SUB, "normal"),
            (1.5, "pixels, test scores,", 12, SUB, "normal"),
            (0.8, "anything measurable.", 12, SUB, "normal"),
        ]
        for yp, txt, fs, col, fw in info:
            ax_t.text(5, yp, txt, fontsize=fs, color=col, ha="center",
                      fontweight=fw)
        return fig

    phases_done = set()
    for phase_name, n_fr in phase_spec:
        phases_done.add(phase_name)
        for fi in range(n_fr):
            t = fi / max(n_fr - 1, 1)
            fig = make_base()

            ax_r = fig.add_axes([0.35, 0.04, 0.62, 0.80])
            ax_r.set_xlim(0, 10)
            ax_r.set_ylim(0, 10)
            ax_r.axis("off")

            # --- Phase 1: the concept ---
            if "axes_idea" in phases_done:
                al = min(1.0, t * 3) if phase_name == "axes_idea" else 1.0

                ax_r.text(5.0, 9.5,
                          "What Do the Axes Mean?",
                          fontsize=20, fontweight="bold", color=ACCENT,
                          ha="center", alpha=al)

                idea_bg = FancyBboxPatch(
                    (0.3, 7.5), 9.4, 1.6,
                    boxstyle="round,pad=0.25",
                    facecolor=ACCENT, alpha=0.06 * al,
                    edgecolor=ACCENT, lw=2)
                ax_r.add_patch(idea_bg)

                ax_r.text(5.0, 8.6,
                          "i = \"one step along the first axis\"",
                          fontsize=16, color=ACCENT, fontweight="bold",
                          ha="center", alpha=al)
                ax_r.text(5.0, 7.9,
                          "j = \"one step along the second axis\"",
                          fontsize=16, color=GREEN, fontweight="bold",
                          ha="center", alpha=al)

            # --- Phase 2: miles example ---
            if "miles" in phases_done:
                al = min(1.0, t * 3) if phase_name == "miles" else 1.0

                m_bg = FancyBboxPatch(
                    (0.3, 5.7), 9.4, 1.5,
                    boxstyle="round,pad=0.2",
                    facecolor=ORANGE, alpha=0.06 * al,
                    edgecolor=ORANGE, lw=2)
                ax_r.add_patch(m_bg)

                ax_r.text(0.6, 6.85, "Navigation",
                          fontsize=14, color=ORANGE, fontweight="bold",
                          alpha=al)
                ax_r.text(0.6, 6.2,
                          "i = 1 mile east",
                          fontsize=14, color=ACCENT, fontweight="bold",
                          alpha=al)
                ax_r.text(0.6, 5.7,
                          "j = 1 mile north",
                          fontsize=14, color=GREEN, fontweight="bold",
                          alpha=al)

                ax_r.text(6.5, 6.5,
                          "(4, 3)  =  4 miles east  +  3 miles north",
                          fontsize=13, color=TEXT, ha="center",
                          va="center", alpha=al)

            # --- Phase 3: hours/dollars example ---
            if "hours" in phases_done:
                al = min(1.0, t * 3) if phase_name == "hours" else 1.0

                h_bg = FancyBboxPatch(
                    (0.3, 3.8), 9.4, 1.5,
                    boxstyle="round,pad=0.2",
                    facecolor=PURPLE, alpha=0.06 * al,
                    edgecolor=PURPLE, lw=2)
                ax_r.add_patch(h_bg)

                ax_r.text(0.6, 4.95, "Economics",
                          fontsize=14, color=PURPLE, fontweight="bold",
                          alpha=al)
                ax_r.text(0.6, 4.3,
                          "i = 1 hour worked",
                          fontsize=14, color=ACCENT, fontweight="bold",
                          alpha=al)
                ax_r.text(0.6, 3.8,
                          "j = 1 dollar earned",
                          fontsize=14, color=GREEN, fontweight="bold",
                          alpha=al)

                ax_r.text(6.5, 4.6,
                          "(8, 120)  =  8 hours  +  $120 earned",
                          fontsize=13, color=TEXT, ha="center",
                          va="center", alpha=al)

            # --- Phase 4: pixels example ---
            if "pixels" in phases_done:
                al = min(1.0, t * 3) if phase_name == "pixels" else 1.0

                p_bg = FancyBboxPatch(
                    (0.3, 1.9), 9.4, 1.5,
                    boxstyle="round,pad=0.2",
                    facecolor=ACCENT2, alpha=0.06 * al,
                    edgecolor=ACCENT2, lw=2)
                ax_r.add_patch(p_bg)

                ax_r.text(0.6, 3.05, "Image pixels",
                          fontsize=14, color=ACCENT2, fontweight="bold",
                          alpha=al)
                ax_r.text(0.6, 2.4,
                          "i = intensity of pixel 1",
                          fontsize=14, color=ACCENT, fontweight="bold",
                          alpha=al)
                ax_r.text(0.6, 1.9,
                          "j = intensity of pixel 2",
                          fontsize=14, color=GREEN, fontweight="bold",
                          alpha=al)

                ax_r.text(6.5, 2.7,
                          "(200, 55)  =  pixel 1 at 200  +  pixel 2 at 55",
                          fontsize=13, color=TEXT, ha="center",
                          va="center", alpha=al)

            # --- Phase 5: takeaway ---
            if "takeaway" in phases_done:
                al = min(1.0, t * 3) if phase_name == "takeaway" else 1.0

                tk_bg = FancyBboxPatch(
                    (1.0, 0.15), 8.0, 0.9,
                    boxstyle="round,pad=0.15",
                    facecolor=GREEN, alpha=0.1 * al,
                    edgecolor=GREEN, lw=2)
                ax_r.add_patch(tk_bg)
                ax_r.text(5.0, 0.6,
                          "The units are arbitrary — the linear algebra "
                          "works the same way every time",
                          fontsize=13, color=GREEN, fontweight="bold",
                          ha="center", va="center", alpha=al)

            frames.append(fig_to_pil(fig))
            durations.append(500)

    # Hold
    for _ in range(6):
        frames.append(frames[-1].copy())
        durations.append(800)

    save_gif(frames, durations, "perceptron_slide02g_unit_vectors_meaning.gif")


# =====================================================================
# SLIDE 2h — GIF: Checkpoint review — geometry vs algebra side by side
# =====================================================================
def make_slide2h():
    """
    Checkpoint review: four rows, each showing the geometric picture on
    the left and the algebraic notation on the right.
    Row 1 — Unit vectors i, j
    Row 2 — Vector addition
    Row 3 — Magnitude
    Row 4 — Scalar multiplication
    """
    frames, durations = [], []

    phase_spec = [
        ("unit",      6),
        ("addition",  6),
        ("magnitude", 6),
        ("scalar",    6),
        ("all_done",  6),
    ]

    def make_base():
        fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)
        fig.text(0.5, 0.96,
                 "Checkpoint: Geometry vs Algebra",
                 fontsize=30, fontweight="bold", color=TEXT, ha="center")
        fig.text(0.5, 0.91,
                 "The same idea, two ways to write it",
                 fontsize=14, color=SUB, ha="center", style="italic")
        return fig

    def _mini_axes(fig, rect):
        """Create a small Cartesian plot."""
        ax = fig.add_axes(rect)
        ax.set_aspect("equal")
        ax.grid(True, color="#eee", ls="--", lw=0.5)
        for sp in ax.spines.values():
            sp.set_edgecolor("#ccc")
        ax.tick_params(labelsize=7, length=2)
        return ax

    # Row geometry: 4 evenly spaced rows between y=0.06 and y=0.82
    # Each row is 0.17 tall with 0.02 gap
    row_tops = [0.82, 0.61, 0.40, 0.19]  # figure-coord top of each row
    row_h = 0.17
    row_h_small = 0.15

    phases_done = set()
    for phase_name, n_fr in phase_spec:
        phases_done.add(phase_name)
        for fi in range(n_fr):
            t = fi / max(n_fr - 1, 1)
            fig = make_base()

            # Column headers
            fig.text(0.27, 0.87, "Geometric Picture",
                     fontsize=16, fontweight="bold", color=ACCENT,
                     ha="center")
            fig.text(0.73, 0.87, "Algebraic Notation",
                     fontsize=16, fontweight="bold", color=ACCENT2,
                     ha="center")

            # Dividing line
            line_ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
            line_ax.set_xlim(0, 1)
            line_ax.set_ylim(0, 1)
            line_ax.axis("off")
            line_ax.plot([0.50, 0.50], [0.04, 0.85], color="#ccc",
                         lw=1.5, ls="--")

            # ── Row 1: Unit vectors ────────────────────────────
            if "unit" in phases_done:
                al = min(1.0, t * 3) if phase_name == "unit" else 1.0
                ry = row_tops[0]

                fig.text(0.02, ry + 0.01, "1. Unit Vectors",
                         fontsize=13, fontweight="bold", color=TEXT,
                         alpha=al)

                # Geometry side
                ax1 = _mini_axes(fig, [0.10, ry - row_h + 0.02,
                                       0.16, row_h - 0.03])
                ax1.set_xlim(-0.3, 1.8)
                ax1.set_ylim(-0.3, 1.8)
                ax1.set_xticks([0, 1])
                ax1.set_yticks([0, 1])
                ax1.annotate("", xy=(1, 0), xytext=(0, 0),
                             arrowprops=dict(arrowstyle="-|>",
                                             color=ACCENT, lw=2.5,
                                             mutation_scale=14,
                                             alpha=al))
                ax1.text(0.5, -0.2, "i", fontsize=12, color=ACCENT,
                         fontweight="bold", ha="center", alpha=al)
                ax1.annotate("", xy=(0, 1), xytext=(0, 0),
                             arrowprops=dict(arrowstyle="-|>",
                                             color=GREEN, lw=2.5,
                                             mutation_scale=14,
                                             alpha=al))
                ax1.text(-0.2, 0.5, "j", fontsize=12, color=GREEN,
                         fontweight="bold", ha="center", alpha=al)
                ax1.text(1.3, 0.8, "length=1", fontsize=7, color=SUB,
                         alpha=al)

                # Algebra side — use fig.text for no-overlap
                mid_y = ry - row_h / 2 + 0.02
                fig.text(0.53, mid_y + 0.03,
                         "i = [1, 0]    j = [0, 1]",
                         fontsize=14, color=ACCENT, fontweight="bold",
                         va="center", alpha=al, fontfamily="monospace")
                fig.text(0.53, mid_y - 0.03,
                         "||i|| = ||j|| = 1",
                         fontsize=13, color=TEXT, va="center",
                         alpha=al, fontfamily="monospace")

            # ── Row 2: Vector addition ─────────────────────────
            if "addition" in phases_done:
                al = min(1.0, t * 3) if phase_name == "addition" else 1.0
                ry = row_tops[1]

                fig.text(0.02, ry + 0.01, "2. Vector Addition",
                         fontsize=13, fontweight="bold", color=TEXT,
                         alpha=al)

                # Geometry side
                ax2 = _mini_axes(fig, [0.10, ry - row_h + 0.02,
                                       0.16, row_h - 0.03])
                ax2.set_xlim(-0.5, 8)
                ax2.set_ylim(-0.5, 10)
                ax2.set_xticks([0, 4, 6])
                ax2.set_yticks([0, 3, 6, 9])
                ax2.annotate("", xy=(4, 3), xytext=(0, 0),
                             arrowprops=dict(arrowstyle="-|>",
                                             color=ACCENT, lw=2,
                                             mutation_scale=12,
                                             alpha=al))
                ax2.text(1.5, 2.0, "a", fontsize=10, color=ACCENT,
                         fontweight="bold", alpha=al)
                ax2.annotate("", xy=(6, 9), xytext=(4, 3),
                             arrowprops=dict(arrowstyle="-|>",
                                             color=ACCENT2, lw=2,
                                             mutation_scale=12,
                                             alpha=al))
                ax2.text(5.2, 5.5, "b", fontsize=10, color=ACCENT2,
                         fontweight="bold", alpha=al)
                ax2.annotate("", xy=(6, 9), xytext=(0, 0),
                             arrowprops=dict(arrowstyle="-|>",
                                             color=GREEN, lw=2.5,
                                             mutation_scale=14,
                                             alpha=al))
                ax2.text(2, 5.5, "a+b", fontsize=10, color=GREEN,
                         fontweight="bold", alpha=al)

                # Algebra side — text only
                mid_y = ry - row_h / 2 + 0.02
                fig.text(0.53, mid_y + 0.03,
                         "[4, 3] + [2, 6] = [6, 9]",
                         fontsize=14, color=TEXT, fontweight="bold",
                         va="center", alpha=al, fontfamily="monospace")
                fig.text(0.53, mid_y - 0.03,
                         "add each row independently",
                         fontsize=11, color=SUB, va="center", alpha=al)

            # ── Row 3: Magnitude ───────────────────────────────
            if "magnitude" in phases_done:
                al = min(1.0, t * 3) if phase_name == "magnitude" else 1.0
                ry = row_tops[2]

                fig.text(0.02, ry + 0.01, "3. Magnitude",
                         fontsize=13, fontweight="bold", color=TEXT,
                         alpha=al)

                # Geometry side
                ax3 = _mini_axes(fig, [0.10, ry - row_h + 0.02,
                                       0.16, row_h - 0.03])
                ax3.set_xlim(-0.5, 5.5)
                ax3.set_ylim(-0.5, 4.5)
                ax3.set_xticks([0, 2, 4])
                ax3.set_yticks([0, 1, 2, 3])
                ax3.annotate("", xy=(4, 3), xytext=(0, 0),
                             arrowprops=dict(arrowstyle="-|>",
                                             color=PURPLE, lw=2.5,
                                             mutation_scale=14,
                                             alpha=al))
                ax3.text(1.2, 2.0, "v", fontsize=11, color=PURPLE,
                         fontweight="bold", rotation=37, alpha=al)
                ax3.plot([0, 4], [0, 0], '--', color=ORANGE, lw=1.2,
                         alpha=0.5 * al)
                ax3.plot([4, 4], [0, 3], '--', color=ORANGE, lw=1.2,
                         alpha=0.5 * al)
                ax3.text(2, -0.35, "4", fontsize=9, color=ORANGE,
                         ha="center", fontweight="bold", alpha=al)
                ax3.text(4.3, 1.5, "3", fontsize=9, color=ORANGE,
                         fontweight="bold", alpha=al)
                ax3.text(3.0, 3.6, "= 5", fontsize=9,
                         color=PURPLE, fontweight="bold", alpha=al)

                # Algebra side — text only
                mid_y = ry - row_h / 2 + 0.02
                fig.text(0.53, mid_y + 0.03,
                         "||v|| = \u221a( v\u2081\u00b2 + v\u2082\u00b2 )",
                         fontsize=14, color=TEXT, va="center",
                         alpha=al, fontfamily="monospace")
                fig.text(0.53, mid_y - 0.03,
                         "\u221a(4\u00b2 + 3\u00b2) = \u221a25 = 5",
                         fontsize=13, color=PURPLE, va="center",
                         fontweight="bold", alpha=al,
                         fontfamily="monospace")

            # ── Row 4: Scalar multiplication ───────────────────
            if "scalar" in phases_done:
                al = min(1.0, t * 3) if phase_name == "scalar" else 1.0
                ry = row_tops[3]

                fig.text(0.02, ry + 0.01,
                         "4. Scalar \u00d7 Vector",
                         fontsize=13, fontweight="bold", color=TEXT,
                         alpha=al)

                # Geometry side
                ax4 = _mini_axes(fig, [0.10, ry - row_h_small + 0.01,
                                       0.16, row_h_small - 0.02])
                ax4.set_xlim(-0.5, 9)
                ax4.set_ylim(-0.5, 7)
                ax4.set_xticks([0, 4, 8])
                ax4.set_yticks([0, 3, 6])
                ax4.annotate("", xy=(4, 3), xytext=(0, 0),
                             arrowprops=dict(arrowstyle="-|>",
                                             color=ACCENT, lw=2,
                                             mutation_scale=12,
                                             alpha=0.5 * al))
                ax4.text(1.5, 2.2, "v", fontsize=9, color=ACCENT,
                         fontweight="bold", alpha=al)
                ax4.annotate("", xy=(8, 6), xytext=(0, 0),
                             arrowprops=dict(arrowstyle="-|>",
                                             color=GREEN, lw=2.5,
                                             mutation_scale=14,
                                             alpha=al))
                ax4.text(3.5, 4.0, "2v", fontsize=10, color=GREEN,
                         fontweight="bold", alpha=al)

                # Algebra side — text only
                mid_y = ry - row_h_small / 2 + 0.01
                fig.text(0.53, mid_y + 0.03,
                         "2 \u00d7 [4, 3] = [8, 6]",
                         fontsize=14, color=TEXT, fontweight="bold",
                         va="center", alpha=al, fontfamily="monospace")
                fig.text(0.53, mid_y - 0.03,
                         "multiply each element by the scalar",
                         fontsize=11, color=SUB, va="center", alpha=al)

            # ── Final: checkmark banner ────────────────────────
            if "all_done" in phases_done:
                al = min(1.0, t * 3) if phase_name == "all_done" else 1.0
                line_ax.plot([0.10, 0.90], [0.025, 0.025],
                             color=GREEN, lw=3, alpha=al)
                line_ax.text(0.50, 0.015,
                             "You now have the building blocks for "
                             "understanding the dot product",
                             fontsize=12, color=GREEN, fontweight="bold",
                             ha="center", va="center", alpha=al)

            frames.append(fig_to_pil(fig))
            durations.append(500)

    # Hold
    for _ in range(6):
        frames.append(frames[-1].copy())
        durations.append(800)

    save_gif(frames, durations, "perceptron_slide02h_checkpoint.gif")


# =====================================================================
# SLIDE 3 — GIF: Introducing the Dot Product (projection / shadow)
# =====================================================================
def make_slide3():
    """
    Phase 1 — Notation: bold lowercase = vector, dot = dot product.
    Phase 2 — Plot vectors a=(4,0) and b=(5,5) on Cartesian axes.
    Phase 3 — Drop a perpendicular from tip of b to a → the "shadow".
    Phase 4 — Label the shadow length and connect to the formula.
    Phase 5 — Compute a·b element-by-element and confirm the result.
    """
    frames, durations = [], []

    # Vectors
    a = np.array([4.0, 0.0])
    b = np.array([5.0, 5.0])
    # Scalar projection of b onto a = (a·b)/||a||
    dot_ab = np.dot(a, b)          # 20
    mag_a = np.linalg.norm(a)      # 4
    scalar_proj = dot_ab / mag_a   # 5  (shadow length)
    # Projection point on a-direction
    proj_pt = (scalar_proj / mag_a) * a  # (5, 0)

    phase_spec = [
        ("notation",   6),
        ("vectors",    6),
        ("shadow",     8),
        ("formula",    6),
        ("compute",    8),
    ]

    def make_base():
        fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)
        fig.text(0.5, 0.95,
                 "The Dot Product: A Vector Operation",
                 fontsize=30, fontweight="bold", color=TEXT, ha="center")
        fig.text(0.5, 0.895,
                 "How much of one vector points in the direction of another",
                 fontsize=14, color=SUB, ha="center", style="italic")

        # --- Static text panel (left) ---
        ax_t = fig.add_axes([0.02, 0.04, 0.30, 0.80])
        ax_t.set_xlim(0, 10)
        ax_t.set_ylim(0, 10)
        ax_t.axis("off")
        bg_box = FancyBboxPatch((0.1, 0.1), 9.8, 9.8,
                                 boxstyle="round,pad=0.4",
                                 facecolor="#f8f9fa", edgecolor=ACCENT,
                                 lw=2)
        ax_t.add_patch(bg_box)

        info = [
            (9.3, "Notation", 17, ACCENT, "bold"),
            (8.4, "Vectors: bold lowercase", 13, TEXT, "bold"),
            (7.7, "a , b , v , w", 15, ACCENT, "bold"),
            (6.7, "Dot product symbol:", 13, TEXT, "bold"),
            (6.0, "a \u00b7 b", 18, ACCENT2, "bold"),
            (4.8, "What it tells you:", 13, TEXT, "bold"),
            (4.0, "How much of b", 13, SUB, "normal"),
            (3.3, "points along a.", 13, SUB, "normal"),
            (2.1, "Think of it as the", 13, GREEN, "bold"),
            (1.4, "shadow of b cast", 13, GREEN, "bold"),
            (0.7, "onto a by a light.", 13, GREEN, "bold"),
        ]
        for yp, txt, fs, col, fw in info:
            ax_t.text(5, yp, txt, fontsize=fs, color=col, ha="center",
                      fontweight=fw)
        return fig

    phases_done = set()
    for phase_name, n_fr in phase_spec:
        phases_done.add(phase_name)
        for fi in range(n_fr):
            t = fi / max(n_fr - 1, 1)
            fig = make_base()

            # --- Phase 1: notation ---
            if "notation" in phases_done and "vectors" not in phases_done:
                al = min(1.0, t * 3) if phase_name == "notation" else 1.0

                fig.text(0.65, 0.70,
                         "In linear algebra we write vectors\n"
                         "with bold lowercase letters:",
                         fontsize=16, color=TEXT, ha="center",
                         va="center", alpha=al)
                fig.text(0.65, 0.58,
                         "a    b    v    w",
                         fontsize=28, color=ACCENT, fontweight="bold",
                         ha="center", va="center", alpha=al)
                fig.text(0.65, 0.46,
                         "The dot product of a and b\n"
                         "is written with a centred dot:",
                         fontsize=16, color=TEXT, ha="center",
                         va="center", alpha=al)
                fig.text(0.65, 0.34,
                         "a \u00b7 b",
                         fontsize=36, color=ACCENT2, fontweight="bold",
                         ha="center", va="center", alpha=al)

            # --- Cartesian plot (phases 2–5) ---
            if "vectors" in phases_done:
                al_v = (min(1.0, t * 3)
                        if phase_name == "vectors" else 1.0)

                # Plot sits in the middle-right, with room above
                # for the formula and below for the computation
                ax_p = fig.add_axes([0.40, 0.16, 0.52, 0.54])
                ax_p.set_xlim(-0.5, 7.5)
                ax_p.set_ylim(-1.5, 7)
                ax_p.set_aspect("equal")
                ax_p.grid(True, color="#eee", ls="--", lw=0.5)
                ax_p.set_xlabel("x", fontsize=12, color=SUB)
                ax_p.set_ylabel("y", fontsize=12, color=SUB)
                ax_p.set_xticks(range(0, 8))
                ax_p.set_yticks(range(0, 7))
                for sp in ax_p.spines.values():
                    sp.set_edgecolor("#ccc")

                # Vector a
                ax_p.annotate("",
                              xy=(a[0], a[1]), xytext=(0, 0),
                              arrowprops=dict(arrowstyle="-|>",
                                              color=ACCENT, lw=3,
                                              mutation_scale=16,
                                              alpha=al_v))
                ax_p.text(2.0, 0.4,
                          "a = (4, 0)", fontsize=13,
                          color=ACCENT, fontweight="bold",
                          ha="center", alpha=al_v)

                # Vector b
                ax_p.annotate("",
                              xy=(b[0], b[1]), xytext=(0, 0),
                              arrowprops=dict(arrowstyle="-|>",
                                              color=ACCENT2, lw=3,
                                              mutation_scale=16,
                                              alpha=al_v))
                ax_p.text(b[0] + 0.3, b[1] + 0.3,
                          "b = (5, 5)", fontsize=13,
                          color=ACCENT2, fontweight="bold", alpha=al_v)

                # --- Phase 3: shadow / projection ---
                if "shadow" in phases_done:
                    al_s = (min(1.0, t * 3)
                            if phase_name == "shadow" else 1.0)

                    # Dashed perpendicular from b tip to projection pt
                    ax_p.plot([b[0], proj_pt[0]],
                              [b[1], proj_pt[1]],
                              '--', color=ORANGE, lw=2, alpha=0.6 * al_s)

                    # Right-angle marker at projection point
                    sq = 0.3
                    ax_p.plot([proj_pt[0], proj_pt[0],
                               proj_pt[0] - sq],
                              [sq, 0, 0],
                              color=ORANGE, lw=1.5, alpha=0.5 * al_s)

                    # Shadow on the a-axis (thick coloured bar)
                    ax_p.plot([0, proj_pt[0]], [0, 0],
                              color=GREEN, lw=7, alpha=0.45 * al_s,
                              solid_capstyle="round", zorder=0)

                    # Shadow label below the axis
                    ax_p.text(proj_pt[0] / 2, -1.0,
                              f"shadow of b on a  (length = "
                              f"{scalar_proj:.0f})",
                              fontsize=11, color=GREEN,
                              fontweight="bold", ha="center",
                              alpha=al_s)

                    # Projection point dot
                    ax_p.plot(proj_pt[0], proj_pt[1], 'o',
                              color=ORANGE, ms=6, alpha=al_s,
                              zorder=5)

                # --- Phase 4: formula (above the plot) ---
                if "formula" in phases_done:
                    al_f = (min(1.0, t * 3)
                            if phase_name == "formula" else 1.0)

                    fig.text(0.66, 0.82,
                             "a \u00b7 b  =  ||a||  \u00d7  "
                             "(shadow of b on a)",
                             fontsize=15, color=PURPLE,
                             fontweight="bold", ha="center",
                             alpha=al_f)
                    fig.text(0.66, 0.77,
                             f"a \u00b7 b  =  {mag_a:.0f}  \u00d7  "
                             f"{scalar_proj:.0f}  =  {dot_ab:.0f}",
                             fontsize=15, color=PURPLE,
                             fontweight="bold", ha="center",
                             alpha=al_f, fontfamily="monospace")

                # --- Phase 5: element-by-element (below the plot) ---
                if "compute" in phases_done:
                    al_c = (min(1.0, t * 3)
                            if phase_name == "compute" else 1.0)

                    fig.text(0.66, 0.10,
                             "Element-by-element check:",
                             fontsize=13, color=TEXT,
                             fontweight="bold", ha="center",
                             alpha=al_c)
                    fig.text(0.66, 0.055,
                             "a \u00b7 b  =  (4\u00d75) + (0\u00d75)"
                             "  =  20 + 0  =  20",
                             fontsize=15, color=GREEN,
                             fontweight="bold", ha="center",
                             alpha=al_c, fontfamily="monospace")

            frames.append(fig_to_pil(fig))
            durations.append(700)

    # Hold
    for _ in range(6):
        frames.append(frames[-1].copy())
        durations.append(1000)

    save_gif(frames, durations, "perceptron_slide03_dot_product_intro.gif")


# =====================================================================
# SLIDE 3_cos — GIF: Dot product = ||a|| ||b|| cos(θ)
# =====================================================================
def make_slide3_cos():
    """
    Phase 1 — Show vectors a=(4,0) and b=(5,5) with the angle θ between them.
    Phase 2 — Present the formula: a·b = ||a|| ||b|| cos(θ).
    Phase 3 — Calculate each piece: ||a||=4, ||b||=√50≈7.07, θ=45°, cos45°≈0.707.
    Phase 4 — Multiply: 4 × 7.07 × 0.707 = 20. Confirm matches element-by-element.
    Phase 5 — Why cosine? cos(0°)=1 (same dir), cos(90°)=0 (perpendicular),
              cos(180°)=−1 (opposite).
    """
    frames, durations = [], []

    a = np.array([4.0, 0.0])
    b = np.array([5.0, 5.0])
    mag_a = np.linalg.norm(a)           # 4
    mag_b = np.linalg.norm(b)           # √50 ≈ 7.071
    dot_ab = np.dot(a, b)               # 20
    theta_rad = np.arccos(dot_ab / (mag_a * mag_b))  # π/4
    theta_deg = np.degrees(theta_rad)   # 45

    phase_spec = [
        ("angle",     6),
        ("formula",   6),
        ("pieces",    8),
        ("multiply",  6),
        ("why_cos",   8),
    ]

    def make_base():
        fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)
        fig.text(0.5, 0.95,
                 "The Dot Product Formula",
                 fontsize=30, fontweight="bold", color=TEXT, ha="center")
        fig.text(0.5, 0.895,
                 "a \u00b7 b  =  ||a||  ||b||  cos(\u03b8)",
                 fontsize=20, color=ACCENT2, ha="center",
                 fontweight="bold", fontfamily="monospace")

        # --- Static text panel (left) ---
        ax_t = fig.add_axes([0.02, 0.04, 0.30, 0.78])
        ax_t.set_xlim(0, 10)
        ax_t.set_ylim(0, 10)
        ax_t.axis("off")
        bg_box = FancyBboxPatch((0.1, 0.1), 9.8, 9.8,
                                 boxstyle="round,pad=0.4",
                                 facecolor="#f8f9fa", edgecolor=ACCENT,
                                 lw=2)
        ax_t.add_patch(bg_box)

        info = [
            (9.3, "The Formula", 17, ACCENT, "bold"),
            (8.3, "a \u00b7 b = ||a|| ||b|| cos(\u03b8)", 13, ACCENT2, "bold"),
            (7.2, "||a|| = length of a", 12, TEXT, "normal"),
            (6.5, "||b|| = length of b", 12, TEXT, "normal"),
            (5.8, "\u03b8 = angle between", 12, TEXT, "normal"),
            (5.1, "      a and b", 12, TEXT, "normal"),
            (3.8, "cos(\u03b8) captures", 13, GREEN, "bold"),
            (3.1, "how aligned the", 13, GREEN, "bold"),
            (2.4, "two vectors are.", 13, GREEN, "bold"),
            (1.2, "Same direction: cos=1", 11, SUB, "normal"),
            (0.6, "Perpendicular: cos=0", 11, SUB, "normal"),
            (0.0, "Opposite: cos=\u22121", 11, SUB, "normal"),
        ]
        for yp, txt, fs, col, fw in info:
            ax_t.text(5, yp, txt, fontsize=fs, color=col, ha="center",
                      fontweight=fw)
        return fig

    phases_done = set()
    for phase_name, n_fr in phase_spec:
        phases_done.add(phase_name)
        for fi in range(n_fr):
            t = fi / max(n_fr - 1, 1)
            fig = make_base()

            # --- Cartesian plot (right side, always visible from phase 1) ---
            ax_p = fig.add_axes([0.40, 0.18, 0.42, 0.52])
            ax_p.set_xlim(-0.5, 7)
            ax_p.set_ylim(-0.8, 6.5)
            ax_p.set_aspect("equal")
            ax_p.grid(True, color="#eee", ls="--", lw=0.5)
            ax_p.set_xlabel("x", fontsize=11, color=SUB)
            ax_p.set_ylabel("y", fontsize=11, color=SUB)
            ax_p.set_xticks(range(0, 8))
            ax_p.set_yticks(range(0, 7))
            for sp in ax_p.spines.values():
                sp.set_edgecolor("#ccc")

            # --- Phase 1: vectors + angle arc ---
            if "angle" in phases_done:
                al = min(1.0, t * 3) if phase_name == "angle" else 1.0

                # Vector a
                ax_p.annotate("",
                              xy=(a[0], a[1]), xytext=(0, 0),
                              arrowprops=dict(arrowstyle="-|>",
                                              color=ACCENT, lw=3,
                                              mutation_scale=16,
                                              alpha=al))
                ax_p.text(2.0, 0.4, "a = (4, 0)", fontsize=12,
                          color=ACCENT, fontweight="bold",
                          ha="center", alpha=al)

                # Vector b
                ax_p.annotate("",
                              xy=(b[0], b[1]), xytext=(0, 0),
                              arrowprops=dict(arrowstyle="-|>",
                                              color=ACCENT2, lw=3,
                                              mutation_scale=16,
                                              alpha=al))
                ax_p.text(b[0] + 0.3, b[1] + 0.3,
                          "b = (5, 5)", fontsize=12,
                          color=ACCENT2, fontweight="bold", alpha=al)

                # Angle arc
                arc_r = 1.5
                arc_angles = np.linspace(0, theta_rad, 30)
                arc_x = arc_r * np.cos(arc_angles)
                arc_y = arc_r * np.sin(arc_angles)
                ax_p.plot(arc_x, arc_y, color=ORANGE, lw=2.5,
                          alpha=0.8 * al)

                # θ label
                label_angle = theta_rad / 2
                ax_p.text(arc_r * 1.3 * np.cos(label_angle),
                          arc_r * 1.3 * np.sin(label_angle),
                          "\u03b8 = 45\u00b0", fontsize=14,
                          color=ORANGE, fontweight="bold",
                          ha="center", va="center", alpha=al)

            # --- Phase 2: formula banner ---
            if "formula" in phases_done:
                al = min(1.0, t * 3) if phase_name == "formula" else 1.0

                fig.text(0.66, 0.82,
                         "a \u00b7 b  =  ||a||  \u00d7  ||b||  "
                         "\u00d7  cos(\u03b8)",
                         fontsize=18, color=PURPLE, fontweight="bold",
                         ha="center", alpha=al, fontfamily="monospace")

            # --- Phase 3: calculate each piece ---
            if "pieces" in phases_done:
                al = min(1.0, t * 3) if phase_name == "pieces" else 1.0

                # Pieces listed to the right of the plot
                px = 0.85
                fig.text(px, 0.62,
                         f"||a|| = {mag_a:.0f}",
                         fontsize=14, color=ACCENT, fontweight="bold",
                         ha="center", alpha=al, fontfamily="monospace")
                fig.text(px, 0.56,
                         f"||b|| = \u221a50 \u2248 {mag_b:.2f}",
                         fontsize=14, color=ACCENT2, fontweight="bold",
                         ha="center", alpha=al, fontfamily="monospace")
                fig.text(px, 0.50,
                         f"\u03b8 = {theta_deg:.0f}\u00b0",
                         fontsize=14, color=ORANGE, fontweight="bold",
                         ha="center", alpha=al, fontfamily="monospace")
                fig.text(px, 0.44,
                         f"cos(45\u00b0) \u2248 0.707",
                         fontsize=14, color=ORANGE, fontweight="bold",
                         ha="center", alpha=al, fontfamily="monospace")

            # --- Phase 4: multiply them ---
            if "multiply" in phases_done:
                al = min(1.0, t * 3) if phase_name == "multiply" else 1.0

                fig.text(0.66, 0.12,
                         f"a \u00b7 b  =  {mag_a:.0f}  \u00d7  "
                         f"{mag_b:.2f}  \u00d7  0.707",
                         fontsize=15, color=PURPLE, fontweight="bold",
                         ha="center", alpha=al, fontfamily="monospace")

                ans_bg = FancyBboxPatch(
                    (0.52, 0.05), 0.28, 0.05,
                    boxstyle="round,pad=0.008",
                    facecolor=GREEN, alpha=0.1 * al,
                    edgecolor=GREEN, lw=2,
                    transform=fig.transFigure)
                fig.patches.append(ans_bg)
                fig.text(0.66, 0.075,
                         f"=  {dot_ab:.0f}",
                         fontsize=20, color=GREEN, fontweight="bold",
                         ha="center", alpha=al, fontfamily="monospace")

            # --- Phase 5: why cosine matters ---
            if "why_cos" in phases_done:
                al = min(1.0, t * 3) if phase_name == "why_cos" else 1.0

                # Small inset showing cos at 0°, 90°, 180°
                ax_cos = fig.add_axes([0.40, 0.04, 0.20, 0.10])
                ax_cos.set_xlim(-10, 200)
                ax_cos.set_ylim(-1.3, 1.3)
                ax_cos.set_xticks([0, 90, 180])
                ax_cos.set_xticklabels(["0\u00b0", "90\u00b0", "180\u00b0"],
                                       fontsize=8)
                ax_cos.set_yticks([-1, 0, 1])
                ax_cos.tick_params(labelsize=8)
                ax_cos.set_title("cos(\u03b8)", fontsize=9, color=SUB,
                                 pad=2)
                for sp in ax_cos.spines.values():
                    sp.set_edgecolor("#ccc")
                    sp.set_alpha(al)

                xs = np.linspace(0, 180, 100)
                ys = np.cos(np.radians(xs))
                ax_cos.plot(xs, ys, color=ORANGE, lw=2, alpha=al)
                ax_cos.axhline(0, color="#ccc", lw=0.5, alpha=al)

                # Dots at key angles
                for deg, label, col, va in [
                    (0, "1 (same dir)", GREEN, "bottom"),
                    (90, "0 (perp.)", SUB, "top"),
                    (180, "\u22121 (opposite)", ACCENT2, "bottom"),
                ]:
                    cv = np.cos(np.radians(deg))
                    ax_cos.plot(deg, cv, 'o', color=col, ms=5,
                                alpha=al, zorder=5)
                    ax_cos.text(deg, cv + (0.25 if va == "bottom"
                                           else -0.25),
                                label, fontsize=7, color=col,
                                ha="center", va=va, alpha=al,
                                fontweight="bold")

                fig.text(0.72, 0.09,
                         "cos(\u03b8) tells you how aligned the vectors are",
                         fontsize=11, color=TEXT, fontweight="bold",
                         alpha=al)
                fig.text(0.72, 0.05,
                         "Parallel \u2192 max dot product   |   "
                         "Perpendicular \u2192 zero",
                         fontsize=10, color=SUB, alpha=al)

            frames.append(fig_to_pil(fig))
            durations.append(700)

    # Hold
    for _ in range(6):
        frames.append(frames[-1].copy())
        durations.append(1000)

    save_gif(frames, durations, "perceptron_slide03_cos_formula.gif")


# =====================================================================
# SLIDE 3_ortho — GIF: Orthogonal vectors → dot product = 0
# =====================================================================
def make_slide3_ortho():
    """
    Phase 1 — Show vectors a=(4,0) and b=(0,5) at 90° with angle arc.
    Phase 2 — Apply the cosine formula: cos(90°) = 0 → dot product = 0.
    Phase 3 — Verify element-by-element: 4×0 + 0×5 = 0.
    Phase 4 — Key takeaway: perpendicular vectors have zero dot product.
    """
    frames, durations = [], []

    a = np.array([4.0, 0.0])
    b = np.array([0.0, 5.0])
    mag_a = np.linalg.norm(a)           # 4
    mag_b = np.linalg.norm(b)           # 5

    phase_spec = [
        ("vectors",    6),
        ("cosine",     7),
        ("element",    7),
        ("takeaway",   8),
    ]

    def make_base():
        fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)
        fig.text(0.5, 0.95,
                 "Orthogonal Vectors: Dot Product = 0",
                 fontsize=30, fontweight="bold", color=TEXT, ha="center")
        fig.text(0.5, 0.895,
                 "When two vectors are perpendicular (\u03b8 = 90\u00b0), "
                 "their dot product is always zero.",
                 fontsize=17, color=SUB, ha="center")

        # --- Static text panel (left) ---
        ax_t = fig.add_axes([0.02, 0.04, 0.30, 0.78])
        ax_t.set_xlim(0, 10)
        ax_t.set_ylim(0, 10)
        ax_t.axis("off")
        bg_box = FancyBboxPatch((0.1, 0.1), 9.8, 9.8,
                                 boxstyle="round,pad=0.4",
                                 facecolor="#f8f9fa", edgecolor=ACCENT,
                                 lw=2)
        ax_t.add_patch(bg_box)

        info = [
            (9.3, "Orthogonality", 17, ACCENT, "bold"),
            (8.3, "Two vectors are orthogonal", 13, TEXT, "normal"),
            (7.7, "(perpendicular) when the", 13, TEXT, "normal"),
            (7.1, "angle between them is 90\u00b0.", 13, TEXT, "normal"),
            (5.8, "Why does dot = 0?", 14, ACCENT2, "bold"),
            (5.0, "cos(90\u00b0) = 0", 14, ORANGE, "bold"),
            (4.2, "a \u00b7 b = ||a|| ||b|| cos(\u03b8)", 12, TEXT, "normal"),
            (3.5, "= ||a|| ||b|| \u00d7 0", 12, TEXT, "normal"),
            (2.8, "= 0", 14, GREEN, "bold"),
            (1.5, "No shadow of one", 12, SUB, "normal"),
            (0.9, "vector falls on the other.", 12, SUB, "normal"),
        ]
        for yp, txt, fs, col, fw in info:
            ax_t.text(5, yp, txt, fontsize=fs, color=col, ha="center",
                      fontweight=fw)
        return fig

    phases_done = set()
    for phase_name, n_fr in phase_spec:
        phases_done.add(phase_name)
        for fi in range(n_fr):
            t = fi / max(n_fr - 1, 1)
            fig = make_base()

            # --- Cartesian plot (right side) ---
            ax_p = fig.add_axes([0.40, 0.18, 0.42, 0.52])
            ax_p.set_xlim(-1, 7)
            ax_p.set_ylim(-1, 7)
            ax_p.set_aspect("equal")
            ax_p.grid(True, color="#eee", ls="--", lw=0.5)
            ax_p.set_xlabel("x", fontsize=11, color=SUB)
            ax_p.set_ylabel("y", fontsize=11, color=SUB)
            ax_p.set_xticks(range(0, 8))
            ax_p.set_yticks(range(0, 8))
            for sp in ax_p.spines.values():
                sp.set_edgecolor("#ccc")

            # --- Phase 1: vectors + 90° angle ---
            if "vectors" in phases_done:
                al = min(1.0, t * 3) if phase_name == "vectors" else 1.0

                # Vector a (along x-axis)
                ax_p.annotate("",
                              xy=(a[0], a[1]), xytext=(0, 0),
                              arrowprops=dict(arrowstyle="-|>",
                                              color=ACCENT, lw=3,
                                              mutation_scale=16,
                                              alpha=al))
                ax_p.text(2.0, -0.6, "a = (4, 0)", fontsize=12,
                          color=ACCENT, fontweight="bold",
                          ha="center", alpha=al)

                # Vector b (along y-axis)
                ax_p.annotate("",
                              xy=(b[0], b[1]), xytext=(0, 0),
                              arrowprops=dict(arrowstyle="-|>",
                                              color=ACCENT2, lw=3,
                                              mutation_scale=16,
                                              alpha=al))
                ax_p.text(-0.7, 2.5, "b = (0, 5)", fontsize=12,
                          color=ACCENT2, fontweight="bold",
                          ha="center", alpha=al, rotation=90)

                # Right-angle square instead of arc
                sq = 0.6
                ax_p.plot([sq, sq, 0], [0, sq, sq],
                          color=ORANGE, lw=2.5, alpha=0.8 * al)
                ax_p.text(0.9, 0.9, "90\u00b0", fontsize=13,
                          color=ORANGE, fontweight="bold",
                          ha="center", va="center", alpha=al)

            # --- Phase 2: cosine formula → 0 ---
            if "cosine" in phases_done:
                al = min(1.0, t * 3) if phase_name == "cosine" else 1.0

                fig.text(0.62, 0.80,
                         "a \u00b7 b  =  ||a||  \u00d7  ||b||  "
                         "\u00d7  cos(\u03b8)",
                         fontsize=16, color=PURPLE, fontweight="bold",
                         ha="center", alpha=al, fontfamily="monospace")
                fig.text(0.62, 0.76,
                         f"=  {mag_a:.0f}  \u00d7  {mag_b:.0f}  "
                         "\u00d7  cos(90\u00b0)",
                         fontsize=16, color=PURPLE, fontweight="bold",
                         ha="center", alpha=al, fontfamily="monospace")
                fig.text(0.62, 0.72,
                         f"=  {mag_a:.0f}  \u00d7  {mag_b:.0f}  "
                         "\u00d7  0",
                         fontsize=16, color=ORANGE, fontweight="bold",
                         ha="center", alpha=al, fontfamily="monospace")

                ans_bg = FancyBboxPatch(
                    (0.52, 0.135), 0.20, 0.045,
                    boxstyle="round,pad=0.008",
                    facecolor=GREEN, alpha=0.15 * al,
                    edgecolor=GREEN, lw=2,
                    transform=fig.transFigure)
                fig.patches.append(ans_bg)
                fig.text(0.62, 0.155,
                         "=  0",
                         fontsize=20, color=GREEN, fontweight="bold",
                         ha="center", alpha=al, fontfamily="monospace")

            # --- Phase 3: element-by-element verification ---
            if "element" in phases_done:
                al = min(1.0, t * 3) if phase_name == "element" else 1.0

                fig.text(0.88, 0.62,
                         "Element-by-element:",
                         fontsize=12, color=TEXT, fontweight="bold",
                         ha="center", alpha=al)
                fig.text(0.88, 0.56,
                         "a\u2081\u00d7b\u2081 + a\u2082\u00d7b\u2082",
                         fontsize=13, color=TEXT, fontweight="bold",
                         ha="center", alpha=al, fontfamily="monospace")
                fig.text(0.88, 0.50,
                         "= 4\u00d70 + 0\u00d75",
                         fontsize=13, color=SUB,
                         ha="center", alpha=al, fontfamily="monospace")
                fig.text(0.88, 0.44,
                         "= 0 + 0",
                         fontsize=13, color=SUB,
                         ha="center", alpha=al, fontfamily="monospace")
                fig.text(0.88, 0.38,
                         "= 0  \u2713",
                         fontsize=14, color=GREEN, fontweight="bold",
                         ha="center", alpha=al, fontfamily="monospace")

            # --- Phase 4: takeaway ---
            if "takeaway" in phases_done:
                al = min(1.0, t * 3) if phase_name == "takeaway" else 1.0

                # Dashed projection line showing zero shadow
                ax_p.plot([0, 0], [0, 5], color=ORANGE, ls=":",
                          lw=2, alpha=0.5 * al)
                ax_p.text(3.5, 6.2,
                          "No shadow \u2192 zero projection \u2192 dot = 0",
                          fontsize=13, color=ORANGE, fontweight="bold",
                          ha="center", alpha=al)

                fig.text(0.62, 0.06,
                         "Orthogonal vectors share no component "
                         "in each other\u2019s direction",
                         fontsize=13, color=TEXT, fontweight="bold",
                         ha="center", alpha=al)

            frames.append(fig_to_pil(fig))
            durations.append(700)

    # Hold
    for _ in range(6):
        frames.append(frames[-1].copy())
        durations.append(1000)

    save_gif(frames, durations, "perceptron_slide03_orthogonal.gif")


# =====================================================================
# SLIDE 3_elem — GIF: Dot product WITHOUT θ — element-by-element
# =====================================================================
def make_slide3_elem():
    """
    Simplified: compute dot product element-by-element.
    Phase 1 (columns)  — Show column vectors a=[4,3] and b=[2,6] with dot.
    Phase 2 (multiply) — Multiply matching elements: 4×2=8, 3×6=18.
    Phase 3 (result)   — Sum: 8+18=26, show full equation.
    Phase 4 (general)  — General formula: a·b = a₁b₁ + a₂b₂.
    """
    frames, durations = [], []

    a_vals = [4, 3]
    b_vals = [2, 6]
    prod1 = a_vals[0] * b_vals[0]   # 8
    prod2 = a_vals[1] * b_vals[1]   # 18
    dot_val = prod1 + prod2         # 26

    phase_spec = [
        ("columns",   1),
        ("multiply",  1),
        ("result",    1),
        ("general",   1),
    ]

    def make_base():
        fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)
        fig.text(0.5, 0.95,
                 "Computing the Dot Product",
                 fontsize=30, fontweight="bold", color=TEXT, ha="center")
        fig.text(0.5, 0.895,
                 "Multiply matching elements, then add.",
                 fontsize=17, color=SUB, ha="center")

        # --- Left info panel ---
        ax_t = fig.add_axes([0.02, 0.04, 0.30, 0.78])
        ax_t.set_xlim(0, 10)
        ax_t.set_ylim(0, 10)
        ax_t.axis("off")
        bg_box = FancyBboxPatch((0.1, 0.1), 9.8, 9.8,
                                 boxstyle="round,pad=0.4",
                                 facecolor="#f8f9fa", edgecolor=ACCENT,
                                 lw=2)
        ax_t.add_patch(bg_box)

        info = [
            (9.3, "Dot Product", 17, ACCENT, "bold"),
            (8.2, "Step 1:", 13, TEXT, "bold"),
            (7.5, "Multiply matching", 13, TEXT, "normal"),
            (6.9, "elements", 13, TEXT, "normal"),
            (5.8, "Step 2:", 13, TEXT, "bold"),
            (5.1, "Add the products", 13, TEXT, "normal"),
            (3.8, "Result:", 13, TEXT, "bold"),
            (3.1, "A single number", 13, TEXT, "normal"),
            (1.6, "Works for any", 12, SUB, "normal"),
            (1.0, "number of dimensions!", 12, SUB, "normal"),
        ]
        for yp, txt, fs, col, fw in info:
            ax_t.text(5, yp, txt, fontsize=fs, color=col, ha="center",
                      fontweight=fw)
        return fig

    phases_done = set()
    for phase_name, n_fr in phase_spec:
        phases_done.add(phase_name)
        for fi in range(n_fr):
            fig = make_base()

            # --- Right content area ---
            ax_r = fig.add_axes([0.35, 0.04, 0.62, 0.80])
            ax_r.set_xlim(0, 10)
            ax_r.set_ylim(0, 10)
            ax_r.axis("off")

            # --- Phase 1: Column vectors with dot symbol ---
            if "columns" in phases_done:
                # Column vector a
                ax_r.text(2.5, 8.5, "a", fontsize=18, color=ACCENT,
                          fontweight="bold", ha="center")
                _draw_col_vector(ax_r, 2.5, 7.8, a_vals, ACCENT,
                                 fontsize=24, row_gap=1.2,
                                 bracket_width=0.25)

                # Dot symbol
                ax_r.text(4.0, 7.2, "\u00b7", fontsize=36,
                          color=TEXT, ha="center", va="center",
                          fontweight="bold")

                # Column vector b
                ax_r.text(5.5, 8.5, "b", fontsize=18, color=ACCENT2,
                          fontweight="bold", ha="center")
                _draw_col_vector(ax_r, 5.5, 7.8, b_vals, ACCENT2,
                                 fontsize=24, row_gap=1.2,
                                 bracket_width=0.25)

            # --- Phase 2: Multiply matching elements ---
            if "multiply" in phases_done:
                ax_r.text(5.0, 5.5, "Multiply matching elements:",
                          fontsize=16, color=TEXT, fontweight="bold",
                          ha="center")

                # First pair
                ax_r.text(3.0, 4.4,
                          f"{a_vals[0]}  \u00d7  {b_vals[0]}  =  {prod1}",
                          fontsize=20, color=ORANGE, fontweight="bold",
                          ha="center", fontfamily="monospace")
                ax_r.text(3.0, 3.7, "first elements",
                          fontsize=11, color=SUB, ha="center")

                # Second pair
                ax_r.text(7.0, 4.4,
                          f"{a_vals[1]}  \u00d7  {b_vals[1]}  =  {prod2}",
                          fontsize=20, color=ORANGE, fontweight="bold",
                          ha="center", fontfamily="monospace")
                ax_r.text(7.0, 3.7, "second elements",
                          fontsize=11, color=SUB, ha="center")

            # --- Phase 3: Sum and result ---
            if "result" in phases_done:
                ax_r.text(5.0, 2.7,
                          f"Add:   {prod1}  +  {prod2}  =  {dot_val}",
                          fontsize=20, color=TEXT, fontweight="bold",
                          ha="center", fontfamily="monospace")

                ans_bg = FancyBboxPatch(
                    (2.0, 1.3), 6.0, 1.0,
                    boxstyle="round,pad=0.15",
                    facecolor=GREEN, alpha=0.12,
                    edgecolor=GREEN, lw=2)
                ax_r.add_patch(ans_bg)
                ax_r.text(5.0, 1.8,
                          f"a \u00b7 b  =  {dot_val}",
                          fontsize=24, color=GREEN, fontweight="bold",
                          ha="center", va="center",
                          fontfamily="monospace")

            # --- Phase 4: General formula ---
            if "general" in phases_done:
                gen_bg = FancyBboxPatch(
                    (1.5, 0.05), 7.0, 0.9,
                    boxstyle="round,pad=0.15",
                    facecolor=ACCENT, alpha=0.08,
                    edgecolor=ACCENT, lw=2)
                ax_r.add_patch(gen_bg)
                ax_r.text(5.0, 0.5,
                          "In general:   a \u00b7 b  =  a\u2081b\u2081 + a\u2082b\u2082 + \u2026",
                          fontsize=16, color=ACCENT, fontweight="bold",
                          ha="center", va="center")

            frames.append(fig_to_pil(fig))
            durations.append(2500)
            plt.close(fig)

    save_gif(frames, durations, "perceptron_slide03_elem_dot.gif")


def _draw_col_vector_fig(fig, cx, top_y, values, color,
                         alpha=1.0, fontsize=20, label=None):
    """Draw a column vector with brackets using fig-level coordinates."""
    n = len(values)
    row_gap = 0.045
    total_h = (n - 1) * row_gap
    bw = 0.015  # bracket width

    lx = cx - 0.03
    rx = cx + 0.03
    top = top_y + 0.015
    bot = top_y - total_h - 0.015

    # Left bracket
    fig.lines.extend([
        plt.Line2D([lx, lx], [bot, top], color=color, lw=2.5,
                   alpha=alpha, transform=fig.transFigure, clip_on=False),
        plt.Line2D([lx, lx + bw], [top, top], color=color, lw=2.5,
                   alpha=alpha, transform=fig.transFigure, clip_on=False),
        plt.Line2D([lx, lx + bw], [bot, bot], color=color, lw=2.5,
                   alpha=alpha, transform=fig.transFigure, clip_on=False),
    ])
    # Right bracket
    fig.lines.extend([
        plt.Line2D([rx, rx], [bot, top], color=color, lw=2.5,
                   alpha=alpha, transform=fig.transFigure, clip_on=False),
        plt.Line2D([rx, rx - bw], [top, top], color=color, lw=2.5,
                   alpha=alpha, transform=fig.transFigure, clip_on=False),
        plt.Line2D([rx, rx - bw], [bot, bot], color=color, lw=2.5,
                   alpha=alpha, transform=fig.transFigure, clip_on=False),
    ])

    # Values
    for i, v in enumerate(values):
        y = top_y - i * row_gap
        fig.text(cx, y, str(v), fontsize=fontsize, color=color,
                 fontweight="bold", ha="center", va="center", alpha=alpha)

    # Label above
    if label:
        fig.text(cx, top + 0.025, label, fontsize=14, color=color,
                 fontweight="bold", ha="center", va="center", alpha=alpha)


# =====================================================================
# SLIDE 3a — GIF: Dot product element-by-element computation
# =====================================================================
def make_slide3a():
    """
    Animate the element-by-element multiply-and-sum with concrete numbers.
    Shows w = [w1, w2], x = [x1, x2], the products, then the sum.
    Cycles through several different x vectors to show how the result
    changes.
    """
    frames, durations = [], []

    w = np.array([0.6, 0.8])
    test_xs = [
        np.array([2.0,  1.0]),   # positive dot
        np.array([-1.0, 2.0]),   # small positive
        np.array([0.8, -0.6]),   # zero (perpendicular)
        np.array([-2.0, -1.0]),  # negative
        np.array([1.5,  0.5]),   # positive again
    ]
    hold_per_example = 18

    for ex_idx, x in enumerate(test_xs):
        prods = w * x
        dot = np.dot(w, x)

        # 6 sub-phases: show w, show x, show products, show sum, show result
        phase_frames = [
            ("show_w", 3),
            ("show_x", 3),
            ("show_products", 4),
            ("show_sum", 4),
            ("show_result", hold_per_example - 14),
        ]

        revealed = set()
        for phase_name, n_fr in phase_frames:
            revealed.add(phase_name)
            for _ in range(n_fr):
                fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

                # --- Titles (static) ---
                fig.text(0.5, 0.95,
                         "Dot Product: Multiply & Sum",
                         fontsize=32, fontweight="bold", color=TEXT,
                         ha="center")
                fig.text(0.5, 0.89,
                         "w · x  =  w₁x₁ + w₂x₂    (multiply matching "
                         "elements, then add them up)",
                         fontsize=15, color=SUB, ha="center",
                         style="italic")

                # --- Left: text explanation (static) ---
                ax_t = fig.add_axes([0.02, 0.06, 0.28, 0.76])
                ax_t.set_xlim(0, 10)
                ax_t.set_ylim(0, 10)
                ax_t.axis("off")
                bg = FancyBboxPatch((0.1, 0.1), 9.8, 9.8,
                                     boxstyle="round,pad=0.4",
                                     facecolor="#f8f9fa", edgecolor=ACCENT,
                                     lw=2)
                ax_t.add_patch(bg)
                info = [
                    (9.2, "The recipe", 17, ACCENT, "bold"),
                    (8.0, "1. Line up w and x", 13, TEXT, "bold"),
                    (7.2, "2. Multiply each pair:", 13, TEXT, "bold"),
                    (6.4, "   w₁ × x₁,  w₂ × x₂", 12, ORANGE, "bold"),
                    (5.3, "3. Add the products:", 13, TEXT, "bold"),
                    (4.5, "   w₁x₁ + w₂x₂ = z", 12, ORANGE, "bold"),
                    (3.2, "This gives a single", 13, TEXT, "normal"),
                    (2.5, 'number z — the "score".', 13, TEXT, "normal"),
                    (1.3, "Then: step(z + b)", 13, ACCENT2, "bold"),
                    (0.5, "gives the output.", 13, ACCENT2, "bold"),
                ]
                for yp, txt, fs, col, fw in info:
                    ax_t.text(5, yp, txt, fontsize=fs, color=col,
                              ha="center", fontweight=fw)

                # --- Right: animated computation ---
                ax_c = fig.add_axes([0.34, 0.08, 0.63, 0.74])
                ax_c.set_xlim(0, 10)
                ax_c.set_ylim(0, 10)
                ax_c.axis("off")

                ax_c.text(5, 9.5, f"Example {ex_idx+1} of {len(test_xs)}",
                          fontsize=13, color=SUB, ha="center")

                # --- Row 1: Weight vector ---
                if "show_w" in revealed:
                    ax_c.text(0.5, 8.5, "w  =", fontsize=18,
                              color=ACCENT, fontweight="bold", va="center")
                    # Bracket
                    ax_c.text(2.0, 8.5, "[", fontsize=30, color=ACCENT,
                              va="center", ha="center")
                    ax_c.text(3.2, 8.5, f"{w[0]:.1f}", fontsize=20,
                              color=ACCENT, fontweight="bold",
                              va="center", ha="center",
                              bbox=dict(boxstyle="round,pad=0.2",
                                        facecolor=ACCENT, alpha=0.1))
                    ax_c.text(4.5, 8.5, ",", fontsize=20, color=TEXT,
                              va="center", ha="center")
                    ax_c.text(5.8, 8.5, f"{w[1]:.1f}", fontsize=20,
                              color=ACCENT, fontweight="bold",
                              va="center", ha="center",
                              bbox=dict(boxstyle="round,pad=0.2",
                                        facecolor=ACCENT, alpha=0.1))
                    ax_c.text(7.0, 8.5, "]", fontsize=30, color=ACCENT,
                              va="center", ha="center")

                # --- Row 2: Input vector ---
                if "show_x" in revealed:
                    ax_c.text(0.5, 7.0, "x  =", fontsize=18,
                              color=ACCENT2, fontweight="bold", va="center")
                    ax_c.text(2.0, 7.0, "[", fontsize=30, color=ACCENT2,
                              va="center", ha="center")
                    ax_c.text(3.2, 7.0, f"{x[0]:+.1f}", fontsize=20,
                              color=ACCENT2, fontweight="bold",
                              va="center", ha="center",
                              bbox=dict(boxstyle="round,pad=0.2",
                                        facecolor=ACCENT2, alpha=0.1))
                    ax_c.text(4.5, 7.0, ",", fontsize=20, color=TEXT,
                              va="center", ha="center")
                    ax_c.text(5.8, 7.0, f"{x[1]:+.1f}", fontsize=20,
                              color=ACCENT2, fontweight="bold",
                              va="center", ha="center",
                              bbox=dict(boxstyle="round,pad=0.2",
                                        facecolor=ACCENT2, alpha=0.1))
                    ax_c.text(7.0, 7.0, "]", fontsize=30, color=ACCENT2,
                              va="center", ha="center")

                # --- Row 3: multiply arrows + products ---
                if "show_products" in revealed:
                    # Multiply symbols
                    ax_c.text(3.2, 6.1, "×", fontsize=16, color=TEXT,
                              ha="center", va="center")
                    ax_c.text(5.8, 6.1, "×", fontsize=16, color=TEXT,
                              ha="center", va="center")

                    # Products
                    ax_c.text(3.2, 5.2,
                              f"{w[0]:.1f}×{x[0]:+.1f}\n= {prods[0]:+.2f}",
                              fontsize=14, color=ORANGE, fontweight="bold",
                              ha="center", va="center", linespacing=1.3,
                              bbox=dict(boxstyle="round,pad=0.3",
                                        facecolor=ORANGE, alpha=0.1))
                    ax_c.text(5.8, 5.2,
                              f"{w[1]:.1f}×{x[1]:+.1f}\n= {prods[1]:+.2f}",
                              fontsize=14, color=ORANGE, fontweight="bold",
                              ha="center", va="center", linespacing=1.3,
                              bbox=dict(boxstyle="round,pad=0.3",
                                        facecolor=ORANGE, alpha=0.1))

                # --- Row 4: sum ---
                if "show_sum" in revealed:
                    ax_c.text(4.5, 3.6, "+", fontsize=22, color=TEXT,
                              ha="center", va="center", fontweight="bold")

                    ax_c.text(4.5, 2.6,
                              f"z  =  {prods[0]:+.2f} + {prods[1]:+.2f}"
                              f"  =  {dot:+.2f}",
                              fontsize=18, color=PURPLE, fontweight="bold",
                              ha="center", va="center",
                              bbox=dict(boxstyle="round,pad=0.4",
                                        facecolor=PURPLE, alpha=0.1))

                # --- Row 5: result ---
                if "show_result" in revealed:
                    if dot > 0.01:
                        res_col = GREEN
                        res_txt = (f"z = {dot:+.2f} > 0  →  "
                                   f"step(z) = 1  (class 1)")
                    elif dot < -0.01:
                        res_col = ACCENT2
                        res_txt = (f"z = {dot:+.2f} < 0  →  "
                                   f"step(z) = 0  (class 0)")
                    else:
                        res_col = ORANGE
                        res_txt = (f"z = {dot:+.2f} ≈ 0  →  "
                                   f"right on the boundary!")

                    ax_c.text(4.5, 1.2, res_txt,
                              fontsize=15, color=res_col, fontweight="bold",
                              ha="center", va="center",
                              bbox=dict(boxstyle="round,pad=0.4",
                                        facecolor=res_col, alpha=0.12))

                frames.append(fig_to_pil(fig))
                durations.append(120)

    # Hold last
    for _ in range(15):
        frames.append(frames[-1].copy())
        durations.append(150)

    save_gif(frames, durations, "perceptron_slide03a_dot_product_math.gif")


# =====================================================================
# SLIDE 3b — GIF: Dot product as projection (geometric meaning)
# =====================================================================
def make_slide3b():
    """
    Show w fixed, x rotating.  Draw the projection of x onto w,
    color-code by sign, and show how the sign of the dot product
    determines which side of the boundary the point is on.
    """
    n_anim = 48
    n_hold = 15
    frames, durations = [], []

    w_vec = np.array([0.6, 0.8])
    w_hat = w_vec / np.linalg.norm(w_vec)  # unit weight direction
    perp = np.array([-w_hat[1], w_hat[0]])  # perpendicular (boundary dir)

    for i in range(n_anim):
        t = i / (n_anim - 1)
        angle = t * 2 * np.pi

        x_vec = np.array([np.cos(angle), np.sin(angle)])
        dot = np.dot(w_vec, x_vec)

        fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

        # --- Static titles ---
        fig.text(0.5, 0.95,
                 "Dot Product as Projection",
                 fontsize=32, fontweight="bold", color=TEXT, ha="center")
        fig.text(0.5, 0.89,
                 "w · x projects x onto the w direction — the sign tells "
                 "you which side of the boundary x falls on",
                 fontsize=14, color=SUB, ha="center", style="italic")

        # --- Left: static explanation ---
        ax_t = fig.add_axes([0.02, 0.06, 0.30, 0.76])
        ax_t.set_xlim(0, 10)
        ax_t.set_ylim(0, 10)
        ax_t.axis("off")
        bg = FancyBboxPatch((0.1, 0.1), 9.8, 9.8,
                             boxstyle="round,pad=0.4",
                             facecolor="#f8f9fa", edgecolor=ACCENT, lw=2)
        ax_t.add_patch(bg)
        info = [
            (9.2, "Geometric View", 17, ACCENT, "bold"),
            (8.0, "w · x  measures how far", 13, TEXT, "normal"),
            (7.3, "x reaches in the w", 13, TEXT, "normal"),
            (6.6, "direction (its projection).", 13, TEXT, "normal"),
            (5.3, "Positive projection:", 13, GREEN, "bold"),
            (4.6, '  x is on the "w side"', 12, GREEN, "normal"),
            (3.6, "Negative projection:", 13, ACCENT2, "bold"),
            (2.9, '  x is on the other side', 12, ACCENT2, "normal"),
            (1.8, "Zero projection:", 13, ORANGE, "bold"),
            (1.1, "  x is exactly on the", 12, ORANGE, "normal"),
            (0.4, "  decision boundary", 12, ORANGE, "normal"),
        ]
        for yp, txt, fs, col, fw in info:
            ax_t.text(5, yp, txt, fontsize=fs, color=col, ha="center",
                      fontweight=fw)

        # --- Right: animated vector plot ---
        ax = fig.add_axes([0.37, 0.08, 0.60, 0.74])
        ax.set_xlim(-2.0, 2.0)
        ax.set_ylim(-2.0, 2.0)
        ax.set_aspect("equal")
        ax.grid(True, color="#eee", ls="--", lw=0.5)
        ax.axhline(0, color="#ccc", lw=0.5)
        ax.axvline(0, color="#ccc", lw=0.5)

        # Draw boundary line (perpendicular to w, through origin)
        bnd_ext = 2.0
        ax.plot([-perp[0] * bnd_ext, perp[0] * bnd_ext],
                [-perp[1] * bnd_ext, perp[1] * bnd_ext],
                '-', color=TEXT, lw=2, alpha=0.5)
        ax.text(perp[0] * bnd_ext * 0.85 + 0.1,
                perp[1] * bnd_ext * 0.85 + 0.1,
                "boundary\n(w·x = 0)", fontsize=9, color=SUB,
                ha="center", style="italic")

        # Shade the two sides
        # Fill using a polygon trick
        from matplotlib.patches import Polygon
        # w-side (positive dot product side)
        far = 3
        corners_pos = [
            perp * bnd_ext, -perp * bnd_ext,
            -perp * bnd_ext + w_hat * far,
            perp * bnd_ext + w_hat * far
        ]
        poly_pos = Polygon(corners_pos, facecolor=GREEN, alpha=0.05,
                           edgecolor="none")
        ax.add_patch(poly_pos)
        corners_neg = [
            perp * bnd_ext, -perp * bnd_ext,
            -perp * bnd_ext - w_hat * far,
            perp * bnd_ext - w_hat * far
        ]
        poly_neg = Polygon(corners_neg, facecolor=ACCENT2, alpha=0.05,
                           edgecolor="none")
        ax.add_patch(poly_neg)

        # Weight vector (fixed)
        w_scale = 1.2
        ax.annotate("", xy=(w_vec[0] * w_scale, w_vec[1] * w_scale),
                    xytext=(0, 0),
                    arrowprops=dict(arrowstyle="-|>", color=ACCENT, lw=3,
                                    mutation_scale=18))
        ax.text(w_vec[0] * w_scale + 0.12, w_vec[1] * w_scale + 0.12,
                "w", fontsize=16, color=ACCENT, fontweight="bold")

        # Input vector (rotates)
        x_scale = 1.3
        ax.annotate("", xy=(x_vec[0] * x_scale, x_vec[1] * x_scale),
                    xytext=(0, 0),
                    arrowprops=dict(arrowstyle="-|>", color=ACCENT2, lw=3,
                                    mutation_scale=18))
        ax.text(x_vec[0] * x_scale + 0.12, x_vec[1] * x_scale - 0.12,
                "x", fontsize=16, color=ACCENT2, fontweight="bold")

        # Projection of x onto w direction
        proj_scalar = dot / np.dot(w_vec, w_vec)  # project onto w
        proj_pt = w_vec * proj_scalar
        proj_color = GREEN if dot > 0.05 else (ACCENT2 if dot < -0.05
                                                else ORANGE)

        # Projection dashed line from x tip down to w line
        ax.plot([x_vec[0] * x_scale, proj_pt[0] * w_scale],
                [x_vec[1] * x_scale, proj_pt[1] * w_scale],
                '--', color=proj_color, lw=2, alpha=0.6)

        # Projection segment on w (bold colored)
        ax.plot([0, proj_pt[0] * w_scale], [0, proj_pt[1] * w_scale],
                '-', color=proj_color, lw=5, alpha=0.6,
                solid_capstyle="round")
        ax.plot(proj_pt[0] * w_scale, proj_pt[1] * w_scale, 'o',
                color=proj_color, markersize=8, zorder=5)

        # Right angle mark at projection point
        if abs(dot) > 0.1:
            sq = 0.08
            d1 = w_hat * sq
            perp_dir = x_vec * x_scale - proj_pt * w_scale
            if np.linalg.norm(perp_dir) > 0.01:
                perp_dir = perp_dir / np.linalg.norm(perp_dir) * sq
                corner = proj_pt * w_scale
                ax.plot([corner[0] + perp_dir[0],
                         corner[0] + perp_dir[0] - d1[0],
                         corner[0] - d1[0]],
                        [corner[1] + perp_dir[1],
                         corner[1] + perp_dir[1] - d1[1],
                         corner[1] - d1[1]],
                        color=proj_color, lw=1.5, alpha=0.7)

        # Dot product value and verdict
        if dot > 0.05:
            verdict = "w · x > 0  →  class 1"
            v_color = GREEN
        elif dot < -0.05:
            verdict = "w · x < 0  →  class 0"
            v_color = ACCENT2
        else:
            verdict = "w · x ≈ 0  →  on boundary"
            v_color = ORANGE

        ax.text(0.0, -1.65, f"w · x = {dot:+.2f}", fontsize=20,
                fontweight="bold", color=v_color, ha="center",
                bbox=dict(boxstyle="round,pad=0.3", facecolor=v_color,
                          alpha=0.12))
        ax.text(0.0, -1.90, verdict, fontsize=13, color=v_color,
                ha="center", fontweight="bold")

        # Side labels
        ax.text(w_hat[0] * 1.6, w_hat[1] * 1.6, "class 1\nside",
                fontsize=10, color=GREEN, ha="center", fontweight="bold",
                alpha=0.7)
        ax.text(-w_hat[0] * 1.6, -w_hat[1] * 1.6, "class 0\nside",
                fontsize=10, color=ACCENT2, ha="center", fontweight="bold",
                alpha=0.7)

        frames.append(fig_to_pil(fig))
        durations.append(90)

    for _ in range(n_hold):
        frames.append(frames[-1].copy())
        durations.append(150)

    save_gif(frames, durations, "perceptron_slide03b_dot_projection.gif")


# =====================================================================
# SLIDE 3c — GIF: How bias shifts the boundary
# =====================================================================
def make_slide3c():
    """
    Show the boundary line w·x + b = 0.
    Animate b sliding from -2 to +2, showing the boundary shift
    away from / toward the origin.  w stays fixed.
    Points are plotted to show how classification changes.
    """
    n_anim = 50
    n_hold = 15
    frames, durations = [], []

    w_vec = np.array([0.6, 0.8])
    w_hat = w_vec / np.linalg.norm(w_vec)
    perp = np.array([-w_hat[1], w_hat[0]])

    np.random.seed(42)
    pts = np.random.randn(30, 2) * 1.2

    b_values = np.concatenate([
        np.linspace(0, -2, n_anim // 4),
        np.linspace(-2, 2, n_anim // 2),
        np.linspace(2, 0, n_anim // 4),
    ])

    for i, b_val in enumerate(b_values):
        fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

        fig.text(0.5, 0.95,
                 "Bias Shifts the Boundary",
                 fontsize=32, fontweight="bold", color=TEXT, ha="center")
        fig.text(0.5, 0.89,
                 "w · x + b = 0  — changing b slides the boundary "
                 "toward or away from the origin",
                 fontsize=14, color=SUB, ha="center", style="italic")

        # --- Left: explanation ---
        ax_t = fig.add_axes([0.02, 0.06, 0.28, 0.76])
        ax_t.set_xlim(0, 10)
        ax_t.set_ylim(0, 10)
        ax_t.axis("off")
        bg = FancyBboxPatch((0.1, 0.1), 9.8, 9.8,
                             boxstyle="round,pad=0.4",
                             facecolor="#f8f9fa", edgecolor=ACCENT, lw=2)
        ax_t.add_patch(bg)
        info = [
            (9.2, "Role of the Bias", 17, PURPLE, "bold"),
            (8.0, "w · x = 0 passes", 13, TEXT, "normal"),
            (7.3, "through the origin.", 13, TEXT, "normal"),
            (6.2, "Adding b shifts it:", 13, TEXT, "bold"),
            (5.2, "b > 0: boundary moves", 12, GREEN, "bold"),
            (4.5, "  away from w", 12, GREEN, "normal"),
            (3.5, "b < 0: boundary moves", 12, ACCENT2, "bold"),
            (2.8, "  toward w", 12, ACCENT2, "normal"),
            (1.6, "b = 0: boundary", 12, ORANGE, "bold"),
            (0.9, "  passes through origin", 12, ORANGE, "normal"),
        ]
        for yp, txt, fs, col, fw in info:
            ax_t.text(5, yp, txt, fontsize=fs, color=col, ha="center",
                      fontweight=fw)

        # --- Right: plot ---
        ax = fig.add_axes([0.35, 0.08, 0.62, 0.74])
        ax.set_xlim(-3, 3)
        ax.set_ylim(-3, 3)
        ax.set_aspect("equal")
        ax.grid(True, color="#eee", ls="--", lw=0.5)
        ax.axhline(0, color="#ccc", lw=0.5)
        ax.axvline(0, color="#ccc", lw=0.5)
        ax.plot(0, 0, '+', color=TEXT, markersize=12, markeredgewidth=2)

        # Decision boundary: w·x + b = 0
        # The line is perpendicular to w, shifted by -b/||w||^2 * w
        shift = -b_val / np.dot(w_vec, w_vec) * w_vec
        bnd_ext = 3.5
        p1 = shift + perp * bnd_ext
        p2 = shift - perp * bnd_ext
        ax.plot([p1[0], p2[0]], [p1[1], p2[1]], '-', color=TEXT, lw=3)

        # Shade regions
        from matplotlib.patches import Polygon
        far = 5
        c_pos = [p1, p2, p2 + w_hat * far, p1 + w_hat * far]
        c_neg = [p1, p2, p2 - w_hat * far, p1 - w_hat * far]
        ax.add_patch(Polygon(c_pos, facecolor=GREEN, alpha=0.07,
                             edgecolor="none"))
        ax.add_patch(Polygon(c_neg, facecolor=ACCENT2, alpha=0.07,
                             edgecolor="none"))

        # Weight vector from origin
        ax.annotate("", xy=(w_vec[0], w_vec[1]), xytext=(0, 0),
                    arrowprops=dict(arrowstyle="-|>", color=ACCENT, lw=3,
                                    mutation_scale=16))
        ax.text(w_vec[0] + 0.15, w_vec[1] + 0.1, "w",
                fontsize=14, color=ACCENT, fontweight="bold")

        # Points colored by classification
        scores = pts @ w_vec + b_val
        for j in range(len(pts)):
            c = GREEN if scores[j] > 0 else ACCENT2
            ax.plot(pts[j, 0], pts[j, 1], 'o', color=c, markersize=7,
                    alpha=0.7, markeredgecolor="white", markeredgewidth=0.5)

        # b value display
        b_color = (GREEN if b_val > 0.1 else
                   ACCENT2 if b_val < -0.1 else ORANGE)
        ax.text(2.8, -2.7, f"b = {b_val:+.1f}", fontsize=18,
                fontweight="bold", color=b_color, ha="right",
                bbox=dict(boxstyle="round,pad=0.3", facecolor=b_color,
                          alpha=0.12))

        # Boundary label
        mid = shift
        ax.text(mid[0] + perp[0] * 0.3, mid[1] + perp[1] * 0.3,
                "w·x + b = 0", fontsize=11, color=TEXT,
                fontweight="bold", rotation=-37,
                ha="center", va="center")

        # Distance from origin label
        dist = abs(b_val) / np.linalg.norm(w_vec)
        if abs(b_val) > 0.15:
            ax.plot([0, shift[0]], [0, shift[1]], '--', color=PURPLE,
                    lw=1.5, alpha=0.6)
            ax.text(shift[0] / 2 - 0.2, shift[1] / 2 + 0.2,
                    f"d = {dist:.1f}", fontsize=10, color=PURPLE,
                    fontweight="bold")

        n_pos = np.sum(scores > 0)
        n_neg = len(scores) - n_pos
        ax.text(-2.8, 2.7,
                f"Class 1: {n_pos}   Class 0: {n_neg}",
                fontsize=11, color=TEXT, ha="left",
                bbox=dict(boxstyle="round,pad=0.2", facecolor="white",
                          alpha=0.8))

        frames.append(fig_to_pil(fig))
        durations.append(90)

    for _ in range(n_hold):
        frames.append(frames[-1].copy())
        durations.append(150)

    save_gif(frames, durations, "perceptron_slide03c_bias_shift.gif")


# =====================================================================
# SLIDE 4 — GIF: Orthogonality & the decision boundary (hyperplane)
# =====================================================================
def make_slide4():
    n_anim = 35
    n_hold = 15
    frames, durations = [], []

    np.random.seed(42)
    # Two clusters
    class0 = np.random.randn(25, 2) * 0.5 + np.array([-1.2, -0.8])
    class1 = np.random.randn(25, 2) * 0.5 + np.array([1.2, 0.8])

    # True separating weights
    w_final = np.array([0.8, 0.6])
    w_final = w_final / np.linalg.norm(w_final)
    b_final = 0.0

    for i in range(n_anim):
        t = i / (n_anim - 1)

        # Animate weight vector growing from zero
        w = w_final * t
        w_len = np.linalg.norm(w) if np.linalg.norm(w) > 0.01 else 0.01

        fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

        # Static titles
        fig.text(0.5, 0.94, "The Weight Vector Is Perpendicular to the Boundary",
                 fontsize=28, fontweight="bold", color=TEXT, ha="center")
        fig.text(0.5, 0.88,
                 "w · x + b = 0 defines a line (hyperplane). "
                 "w points away from class 0 toward class 1.",
                 fontsize=14, color=SUB, ha="center", style="italic")

        # Static explanation panel (left)
        ax_txt = fig.add_axes([0.02, 0.10, 0.30, 0.70])
        ax_txt.set_xlim(0, 10)
        ax_txt.set_ylim(0, 10)
        ax_txt.axis("off")

        box = FancyBboxPatch((0.1, 0.1), 9.8, 9.8,
                              boxstyle="round,pad=0.4",
                              facecolor="#f8f9fa", edgecolor=ACCENT, lw=2)
        ax_txt.add_patch(box)

        info = [
            (9.2, "Key Insight", 17, ACCENT, "bold"),
            (8.0, "The decision boundary is", 13, TEXT, "normal"),
            (7.3, "w · x + b = 0", 16, ACCENT2, "bold"),
            (6.2, "w is perpendicular (⊥)", 13, TEXT, "normal"),
            (5.5, "to this boundary line.", 13, TEXT, "normal"),
            (4.2, "Points on the w-side:", 13, GREEN, "bold"),
            (3.5, "w · x + b > 0 → class 1", 12, GREEN, "normal"),
            (2.4, "Points on the other side:", 13, ACCENT2, "bold"),
            (1.7, "w · x + b < 0 → class 0", 12, ACCENT2, "normal"),
            (0.6, "b shifts the line off-center", 11, PURPLE, "bold"),
        ]
        for y, txt, fs, col, fw in info:
            ax_txt.text(5, y, txt, fontsize=fs, color=col, ha="center",
                        fontweight=fw)

        # Animated plot (right)
        ax = fig.add_axes([0.38, 0.10, 0.58, 0.75])
        ax.set_xlim(-3, 3)
        ax.set_ylim(-3, 3)
        ax.set_aspect("equal")
        ax.grid(True, color="#ddd", ls="--", lw=0.5)
        ax.set_xlabel("x₁", fontsize=13)
        ax.set_ylabel("x₂", fontsize=13)

        # Data points (always visible)
        ax.scatter(class0[:, 0], class0[:, 1], c=ACCENT2, s=60, alpha=0.7,
                   edgecolors="white", linewidths=0.5, zorder=3, label="Class 0")
        ax.scatter(class1[:, 0], class1[:, 1], c=GREEN, s=60, alpha=0.7,
                   edgecolors="white", linewidths=0.5, zorder=3, label="Class 1")

        if t > 0.05:
            # Decision boundary line (perpendicular to w)
            # w · x + b = 0  =>  w[0]*x1 + w[1]*x2 + b = 0
            # x2 = -(w[0]*x1 + b) / w[1]
            wn = w_final  # use final direction always for the line
            x1_line = np.linspace(-3, 3, 100)
            if abs(wn[1]) > 1e-6:
                x2_line = -(wn[0] * x1_line + b_final) / wn[1]
                mask = (x2_line > -3) & (x2_line < 3)
                ax.plot(x1_line[mask], x2_line[mask], '-', color=TEXT,
                        lw=2.5, alpha=t, zorder=2)
                ax.text(x1_line[mask][-1] + 0.1, x2_line[mask][-1],
                        "w·x + b = 0", fontsize=11, color=TEXT, alpha=t)

            # Shade regions
            xx, yy = np.meshgrid(np.linspace(-3, 3, 200),
                                 np.linspace(-3, 3, 200))
            zz = wn[0] * xx + wn[1] * yy + b_final
            ax.contourf(xx, yy, zz, levels=[-999, 0, 999],
                        colors=[ACCENT2, GREEN], alpha=0.08 * t, zorder=1)

            # Weight vector arrow (grows with t)
            scale = 1.5 * t
            ax.annotate("", xy=(wn[0] * scale, wn[1] * scale),
                        xytext=(0, 0),
                        arrowprops=dict(arrowstyle="-|>", color=ACCENT,
                                        lw=3, mutation_scale=18))
            ax.text(wn[0] * scale + 0.15, wn[1] * scale + 0.2,
                    "w", fontsize=16, color=ACCENT, fontweight="bold")

            # Right-angle mark at origin showing w ⊥ boundary
            if t > 0.3:
                perp = np.array([-wn[1], wn[0]])  # along boundary
                sq_size = 0.15
                sq = np.array([perp * sq_size,
                               perp * sq_size + wn * sq_size,
                               wn * sq_size])
                ax.plot(sq[:, 0], sq[:, 1], color=ORANGE, lw=2, alpha=min(1, (t - 0.3) * 3))

        ax.legend(fontsize=11, loc="upper left")

        frames.append(fig_to_pil(fig))
        durations.append(100)

    for _ in range(n_hold):
        frames.append(frames[-1].copy())
        durations.append(150)

    save_gif(frames, durations, "perceptron_slide04_hyperplane.gif")


# =====================================================================
# SLIDE 5 — GIF: Perceptron learning (iterative weight updates)
# =====================================================================
def make_slide5():
    np.random.seed(7)
    # Linearly separable data
    class0 = np.random.randn(15, 2) * 0.6 + np.array([-1.5, -1.0])
    class1 = np.random.randn(15, 2) * 0.6 + np.array([1.5, 1.0])
    X = np.vstack([class0, class1])
    y = np.array([0] * 15 + [1] * 15)

    # Run perceptron and record weight history
    w = np.array([0.0, 0.0])
    b = 0.0
    lr = 0.3
    history = [(w.copy(), b)]

    for epoch in range(12):
        for j in range(len(X)):
            pred = 1 if np.dot(w, X[j]) + b > 0 else 0
            if pred != y[j]:
                if y[j] == 1:
                    w = w + lr * X[j]
                    b = b + lr
                else:
                    w = w - lr * X[j]
                    b = b - lr
                history.append((w.copy(), b))

    # Subsample history to ~25 frames
    if len(history) > 25:
        indices = np.linspace(0, len(history) - 1, 25, dtype=int)
        history = [history[i] for i in indices]

    frames, durations = [], []

    for step, (w_cur, b_cur) in enumerate(history):
        fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

        # Static titles
        fig.text(0.5, 0.94, "Perceptron Learning: Adjusting the Boundary",
                 fontsize=30, fontweight="bold", color=TEXT, ha="center")
        fig.text(0.5, 0.88,
                 "When it misclassifies a point, nudge the weights toward "
                 "the correct answer",
                 fontsize=14, color=SUB, ha="center", style="italic")

        # Static explanation (left)
        ax_txt = fig.add_axes([0.02, 0.08, 0.30, 0.72])
        ax_txt.set_xlim(0, 10)
        ax_txt.set_ylim(0, 10)
        ax_txt.axis("off")

        box = FancyBboxPatch((0.1, 0.1), 9.8, 9.8,
                              boxstyle="round,pad=0.4",
                              facecolor="#f8f9fa", edgecolor=ACCENT, lw=2)
        ax_txt.add_patch(box)

        info = [
            (9.2, "Learning Rule", 17, ACCENT, "bold"),
            (8.0, "For each training point:", 13, TEXT, "normal"),
            (7.0, "If correct → do nothing", 13, GREEN, "bold"),
            (6.0, "If wrong (should be 1):", 12, TEXT, "normal"),
            (5.2, "  w ← w + lr · x", 13, ACCENT2, "bold"),
            (4.2, "If wrong (should be 0):", 12, TEXT, "normal"),
            (3.4, "  w ← w − lr · x", 13, ACCENT2, "bold"),
            (2.2, "This nudges the boundary", 12, TEXT, "normal"),
            (1.4, "until all points are", 12, TEXT, "normal"),
            (0.6, "correctly classified!", 13, GREEN, "bold"),
        ]
        for yp, txt, fs, col, fw in info:
            ax_txt.text(5, yp, txt, fontsize=fs, color=col, ha="center",
                        fontweight=fw)

        # Animated plot (right)
        ax = fig.add_axes([0.38, 0.08, 0.58, 0.75])
        ax.set_xlim(-3.5, 3.5)
        ax.set_ylim(-3.5, 3.5)
        ax.set_aspect("equal")
        ax.grid(True, color="#ddd", ls="--", lw=0.5)
        ax.set_xlabel("x₁", fontsize=13)
        ax.set_ylabel("x₂", fontsize=13)

        ax.scatter(class0[:, 0], class0[:, 1], c=ACCENT2, s=60, alpha=0.7,
                   edgecolors="white", linewidths=0.5, zorder=3)
        ax.scatter(class1[:, 0], class1[:, 1], c=GREEN, s=60, alpha=0.7,
                   edgecolors="white", linewidths=0.5, zorder=3)

        # Decision boundary
        w_norm = np.linalg.norm(w_cur)
        if w_norm > 1e-4:
            wn = w_cur / w_norm
            x1_line = np.linspace(-3.5, 3.5, 200)
            if abs(w_cur[1]) > 1e-6:
                x2_line = -(w_cur[0] * x1_line + b_cur) / w_cur[1]
                mask = (x2_line > -3.5) & (x2_line < 3.5)
                ax.plot(x1_line[mask], x2_line[mask], '-', color=TEXT, lw=2.5)

            # Shade
            xx, yy = np.meshgrid(np.linspace(-3.5, 3.5, 200),
                                 np.linspace(-3.5, 3.5, 200))
            zz = w_cur[0] * xx + w_cur[1] * yy + b_cur
            ax.contourf(xx, yy, zz, levels=[-999, 0, 999],
                        colors=[ACCENT2, GREEN], alpha=0.08, zorder=1)

            # w arrow
            scale = 0.8
            ax.annotate("", xy=(w_cur[0] * scale, w_cur[1] * scale),
                        xytext=(0, 0),
                        arrowprops=dict(arrowstyle="-|>", color=ACCENT,
                                        lw=3, mutation_scale=16))

        ax.set_title(f"Update step {step}/{len(history) - 1}",
                     fontsize=14, color=SUB)

        # Count errors
        preds = (X @ w_cur + b_cur > 0).astype(int)
        errors = np.sum(preds != y)
        err_color = ACCENT2 if errors > 0 else GREEN
        ax.text(3.3, -3.2, f"Errors: {errors}",
                fontsize=16, fontweight="bold", color=err_color,
                ha="right",
                bbox=dict(boxstyle="round,pad=0.3", facecolor=err_color,
                          alpha=0.12))

        frames.append(fig_to_pil(fig))
        durations.append(200)

    # Hold last
    for _ in range(15):
        frames.append(frames[-1].copy())
        durations.append(150)

    save_gif(frames, durations, "perceptron_slide05_learning.gif")


# =====================================================================
# SLIDE 6 — GIF: Full classification demo with decision regions
# =====================================================================
def make_slide6():
    np.random.seed(824)
    # Tall, narrow clusters — separable but the perceptron needs
    # many tries to find the right orientation (17 updates)
    n = 20
    class0 = np.random.randn(n, 2) * np.array([0.6, 1.5]) + np.array([-1.2, 0.0])
    class1 = np.random.randn(n, 2) * np.array([0.6, 1.5]) + np.array([1.2, 0.0])
    X = np.vstack([class0, class1])
    y = np.array([0] * n + [1] * n)

    # Train
    w = np.array([0.0, 0.0])
    b = 0.0
    lr = 0.15
    history = [(w.copy(), b, -1)]

    for epoch in range(100):
        any_error = False
        for j in range(len(X)):
            pred = 1 if np.dot(w, X[j]) + b > 0 else 0
            if pred != y[j]:
                any_error = True
                if y[j] == 1:
                    w = w + lr * X[j]
                    b = b + lr
                else:
                    w = w - lr * X[j]
                    b = b - lr
                history.append((w.copy(), b, j))
        if not any_error:
            break

    # Keep all updates — don't subsample, so every try is visible

    frames, durations = [], []

    for step, (w_cur, b_cur, pt_idx) in enumerate(history):
        fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

        fig.text(0.5, 0.94, "Perceptron in Action: Classifying 2D Data",
                 fontsize=30, fontweight="bold", color=TEXT, ha="center")
        fig.text(0.5, 0.88,
                 "Watch the decision boundary converge to separate two classes",
                 fontsize=14, color=SUB, ha="center", style="italic")

        ax = fig.add_axes([0.08, 0.08, 0.84, 0.75])
        ax.set_xlim(-4, 4)
        ax.set_ylim(-3.5, 3.5)
        ax.set_aspect("equal")
        ax.grid(True, color="#ddd", ls="--", lw=0.5)
        ax.set_xlabel("x₁", fontsize=14)
        ax.set_ylabel("x₂", fontsize=14)

        # Decision regions
        w_norm = np.linalg.norm(w_cur)
        if w_norm > 1e-4:
            xx, yy = np.meshgrid(np.linspace(-4, 4, 300),
                                 np.linspace(-3.5, 3.5, 300))
            zz = w_cur[0] * xx + w_cur[1] * yy + b_cur
            ax.contourf(xx, yy, zz, levels=[-999, 0, 999],
                        colors=[ACCENT2, GREEN], alpha=0.10, zorder=1)

            if abs(w_cur[1]) > 1e-6:
                x1_line = np.linspace(-4, 4, 200)
                x2_line = -(w_cur[0] * x1_line + b_cur) / w_cur[1]
                mask = (x2_line > -3.5) & (x2_line < 3.5)
                ax.plot(x1_line[mask], x2_line[mask], '-', color=TEXT,
                        lw=3, zorder=2, label="Decision boundary")

        # Data
        ax.scatter(class0[:, 0], class0[:, 1], c=ACCENT2, s=70,
                   edgecolors="white", linewidths=0.5, zorder=3,
                   label="Class 0")
        ax.scatter(class1[:, 0], class1[:, 1], c=GREEN, s=70,
                   edgecolors="white", linewidths=0.5, zorder=3,
                   label="Class 1")

        # Errors (compute before highlight so we can check)
        preds = (X @ w_cur + b_cur > 0).astype(int)
        errors = np.sum(preds != y)

        # Highlight misclassified point — only if it's still wrong
        if 0 <= pt_idx < len(X) and preds[pt_idx] != y[pt_idx]:
            ax.scatter(X[pt_idx, 0], X[pt_idx, 1], s=200,
                       facecolors="none", edgecolors=ORANGE, linewidths=3,
                       zorder=4)
            ax.text(X[pt_idx, 0] + 0.2, X[pt_idx, 1] + 0.2,
                    "misclassified!", fontsize=10, color=ORANGE,
                    fontweight="bold")
        err_color = ACCENT2 if errors > 0 else GREEN
        status = f"Errors: {errors}" if errors > 0 else "All correct!"
        ax.text(3.8, -3.2, status, fontsize=16, fontweight="bold",
                color=err_color, ha="right",
                bbox=dict(boxstyle="round,pad=0.3", facecolor=err_color,
                          alpha=0.15))

        ax.legend(fontsize=11, loc="upper left")

        frames.append(fig_to_pil(fig))
        durations.append(180)

    for _ in range(18):
        frames.append(frames[-1].copy())
        durations.append(150)

    save_gif(frames, durations, "perceptron_slide06_classification.gif")


# =====================================================================
# SLIDE 6b — GIF: No unique solution — different runs, different lines
# =====================================================================
def make_slide6b():
    """
    Same data, multiple perceptron runs with different random weight
    initialisations. Each converges to a DIFFERENT valid boundary.
    Shows them one-by-one, then overlays all of them to make the point
    that the perceptron gives no guarantee of finding the best line.
    """
    np.random.seed(824)
    n = 20
    class0 = np.random.randn(n, 2) * np.array([0.6, 1.5]) + np.array([-1.2, 0.0])
    class1 = np.random.randn(n, 2) * np.array([0.6, 1.5]) + np.array([1.2, 0.0])
    X = np.vstack([class0, class1])
    y_labels = np.array([0] * n + [1] * n)

    # Train multiple perceptrons with different initialisations
    line_colors = ["#e74c3c", "#3498db", "#27ae60", "#f39c12", "#9b59b6"]
    n_runs = 5
    solutions = []

    for run in range(n_runs):
        rng = np.random.RandomState(run * 17 + 3)
        w = rng.randn(2) * 0.5
        b_val = rng.randn() * 0.3
        lr = 0.15

        for epoch in range(200):
            any_error = False
            # Shuffle order each epoch for variety
            order = rng.permutation(len(X))
            for j in order:
                pred = 1 if np.dot(w, X[j]) + b_val > 0 else 0
                if pred != y_labels[j]:
                    any_error = True
                    if y_labels[j] == 1:
                        w = w + lr * X[j]
                        b_val = b_val + lr
                    else:
                        w = w - lr * X[j]
                        b_val = b_val - lr
            if not any_error:
                break

        solutions.append((w.copy(), b_val))

    frames, durations = [], []
    hold_per_line = 12
    overlay_frames = 18

    def make_base_fig():
        fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)
        fig.text(0.5, 0.94,
                 "No Unique Answer: The Perceptron Finds Just One Solution",
                 fontsize=28, fontweight="bold", color=TEXT, ha="center")
        fig.text(0.5, 0.88,
                 "Different starting weights lead to different valid "
                 "boundaries — no guarantee of the best one",
                 fontsize=14, color=SUB, ha="center", style="italic")

        # Static text panel
        ax_txt = fig.add_axes([0.02, 0.06, 0.28, 0.74])
        ax_txt.set_xlim(0, 10)
        ax_txt.set_ylim(0, 10)
        ax_txt.axis("off")
        box = FancyBboxPatch((0.1, 0.1), 9.8, 9.8,
                              boxstyle="round,pad=0.4",
                              facecolor="#f8f9fa", edgecolor=ACCENT, lw=2)
        ax_txt.add_patch(box)
        info = [
            (9.2, "Key Takeaway", 17, ACCENT, "bold"),
            (8.0, "The perceptron stops", 13, TEXT, "normal"),
            (7.3, "as soon as it finds", 13, TEXT, "normal"),
            (6.6, "any valid boundary.", 13, TEXT, "bold"),
            (5.3, "Different starting", 13, ORANGE, "bold"),
            (4.6, "weights → different", 13, ORANGE, "bold"),
            (3.9, "final boundaries.", 13, ORANGE, "bold"),
            (2.6, "All are correct, but", 13, TEXT, "normal"),
            (1.9, "some leave more margin", 13, TEXT, "normal"),
            (1.2, "than others.", 13, TEXT, "normal"),
            (0.3, "(SVM fixes this later!)", 11, SUB, "normal"),
        ]
        for yp, txt, fs, col, fw in info:
            ax_txt.text(5, yp, txt, fontsize=fs, color=col, ha="center",
                        fontweight=fw)
        return fig

    # --- Show each solution one at a time ---
    for run_idx in range(n_runs):
        w_cur, b_cur = solutions[run_idx]
        color = line_colors[run_idx]

        for _ in range(hold_per_line):
            fig = make_base_fig()
            ax = fig.add_axes([0.35, 0.06, 0.62, 0.78])
            ax.set_xlim(-3.5, 3.5)
            ax.set_ylim(-4, 4)
            ax.set_aspect("equal")
            ax.grid(True, color="#ddd", ls="--", lw=0.5)
            ax.set_xlabel("x₁", fontsize=13)
            ax.set_ylabel("x₂", fontsize=13)
            ax.set_title(f"Run {run_idx + 1} of {n_runs}  "
                         f"(different random start)",
                         fontsize=13, color=color, fontweight="bold")

            # Data
            ax.scatter(class0[:, 0], class0[:, 1], c=ACCENT2, s=70,
                       edgecolors="white", linewidths=0.5, zorder=3,
                       label="Class 0")
            ax.scatter(class1[:, 0], class1[:, 1], c=GREEN, s=70,
                       edgecolors="white", linewidths=0.5, zorder=3,
                       label="Class 1")

            # Show previous solutions faintly
            for prev in range(run_idx):
                wp, bp = solutions[prev]
                if abs(wp[1]) > 1e-6:
                    x1 = np.linspace(-3.5, 3.5, 200)
                    x2 = -(wp[0] * x1 + bp) / wp[1]
                    mask = (x2 > -4) & (x2 < 4)
                    ax.plot(x1[mask], x2[mask], '-',
                            color=line_colors[prev], lw=1.5, alpha=0.3)

            # Current solution — bold
            if abs(w_cur[1]) > 1e-6:
                x1 = np.linspace(-3.5, 3.5, 200)
                x2 = -(w_cur[0] * x1 + b_cur) / w_cur[1]
                mask = (x2 > -4) & (x2 < 4)
                ax.plot(x1[mask], x2[mask], '-', color=color, lw=3.5,
                        label=f"Run {run_idx + 1}", zorder=5)

                # Shade
                xx, yy = np.meshgrid(np.linspace(-3.5, 3.5, 200),
                                     np.linspace(-4, 4, 200))
                zz = w_cur[0] * xx + w_cur[1] * yy + b_cur
                ax.contourf(xx, yy, zz, levels=[-999, 0, 999],
                            colors=[ACCENT2, GREEN], alpha=0.06, zorder=1)

            ax.legend(fontsize=10, loc="upper left")
            frames.append(fig_to_pil(fig))
            durations.append(150)

    # --- Overlay all solutions ---
    for _ in range(overlay_frames):
        fig = make_base_fig()
        ax = fig.add_axes([0.35, 0.06, 0.62, 0.78])
        ax.set_xlim(-3.5, 3.5)
        ax.set_ylim(-4, 4)
        ax.set_aspect("equal")
        ax.grid(True, color="#ddd", ls="--", lw=0.5)
        ax.set_xlabel("x₁", fontsize=13)
        ax.set_ylabel("x₂", fontsize=13)
        ax.set_title("All 5 runs overlaid — all correct, all different!",
                     fontsize=14, color=TEXT, fontweight="bold")

        ax.scatter(class0[:, 0], class0[:, 1], c=ACCENT2, s=70,
                   edgecolors="white", linewidths=0.5, zorder=3,
                   label="Class 0")
        ax.scatter(class1[:, 0], class1[:, 1], c=GREEN, s=70,
                   edgecolors="white", linewidths=0.5, zorder=3,
                   label="Class 1")

        for run_idx in range(n_runs):
            w_cur, b_cur = solutions[run_idx]
            color = line_colors[run_idx]
            if abs(w_cur[1]) > 1e-6:
                x1 = np.linspace(-3.5, 3.5, 200)
                x2 = -(w_cur[0] * x1 + b_cur) / w_cur[1]
                mask = (x2 > -4) & (x2 < 4)
                ax.plot(x1[mask], x2[mask], '-', color=color, lw=3,
                        label=f"Run {run_idx + 1}", zorder=5)

        ax.legend(fontsize=10, loc="upper left")

        fig.text(0.66, 0.02,
                 "Which line is best?  The perceptron doesn't know!",
                 fontsize=14, fontweight="bold", color=ACCENT2,
                 ha="center")

        frames.append(fig_to_pil(fig))
        durations.append(150)

    # Hold
    for _ in range(15):
        frames.append(frames[-1].copy())
        durations.append(150)

    save_gif(frames, durations, "perceptron_slide06b_no_unique_solution.gif")


# =====================================================================
# SLIDE 7 — GIF: Limitations — XOR problem
# =====================================================================
def make_slide7():
    n_anim = 50
    n_hold = 20
    frames, durations = [], []

    # XOR data
    xor_X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
    xor_y = np.array([0, 1, 1, 0])

    # Try to train a perceptron on XOR
    w = np.array([0.0, 0.0])
    b = 0.0
    lr = 0.3
    all_states = [(w.copy(), b)]

    for epoch in range(30):
        for j in range(4):
            pred = 1 if np.dot(w, xor_X[j]) + b > 0 else 0
            if pred != xor_y[j]:
                if xor_y[j] == 1:
                    w = w + lr * xor_X[j]
                    b = b + lr
                else:
                    w = w - lr * xor_X[j]
                    b = b - lr
            all_states.append((w.copy(), b))

    # Sample frames
    indices = np.linspace(0, len(all_states) - 1, n_anim, dtype=int)

    for i, idx in enumerate(indices):
        w_cur, b_cur = all_states[idx]

        fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

        # Static title
        fig.text(0.5, 0.94, "Limitation: What the Perceptron Cannot Learn",
                 fontsize=30, fontweight="bold", color=TEXT, ha="center")
        fig.text(0.5, 0.88,
                 "The XOR problem — no single straight line can separate these classes",
                 fontsize=15, color=ACCENT2, ha="center", style="italic")

        # Static explanation (left)
        ax_txt = fig.add_axes([0.02, 0.08, 0.32, 0.72])
        ax_txt.set_xlim(0, 10)
        ax_txt.set_ylim(0, 10)
        ax_txt.axis("off")

        box = FancyBboxPatch((0.1, 0.1), 9.8, 9.8,
                              boxstyle="round,pad=0.4",
                              facecolor="#fff5f5", edgecolor=ACCENT2, lw=2)
        ax_txt.add_patch(box)

        info = [
            (9.2, "The XOR Problem", 17, ACCENT2, "bold"),
            (8.0, "XOR (exclusive or):", 13, TEXT, "bold"),
            (7.0, "(0,0) → 0    (0,1) → 1", 12, TEXT, "normal"),
            (6.2, "(1,0) → 1    (1,1) → 0", 12, TEXT, "normal"),
            (4.8, "Same inputs → 0", 13, ACCENT2, "bold"),
            (4.0, "Different inputs → 1", 13, GREEN, "bold"),
            (2.8, "No straight line can", 13, TEXT, "normal"),
            (2.0, "separate the classes!", 14, ACCENT2, "bold"),
            (0.8, "This is NOT linearly\nseparable.", 12, SUB, "normal"),
        ]
        for yp, txt, fs, col, fw in info:
            ax_txt.text(5, yp, txt, fontsize=fs, color=col, ha="center",
                        fontweight=fw)

        # Animated XOR plot (right)
        ax = fig.add_axes([0.40, 0.08, 0.55, 0.72])
        ax.set_xlim(-0.5, 1.5)
        ax.set_ylim(-0.5, 1.5)
        ax.set_aspect("equal")
        ax.grid(True, color="#ddd", ls="--", lw=0.5)
        ax.set_xlabel("x₁", fontsize=14)
        ax.set_ylabel("x₂", fontsize=14)
        ax.set_title("Perceptron tries (and fails) to learn XOR",
                     fontsize=14, color=SUB)

        # Data points
        for j in range(4):
            color = GREEN if xor_y[j] == 1 else ACCENT2
            marker = "^" if xor_y[j] == 1 else "o"
            ax.scatter(xor_X[j, 0], xor_X[j, 1], c=color, s=250,
                       marker=marker, edgecolors="white", linewidths=2,
                       zorder=4)
            label = f"({int(xor_X[j,0])},{int(xor_X[j,1])})→{xor_y[j]}"
            ax.text(xor_X[j, 0] + 0.08, xor_X[j, 1] - 0.12, label,
                    fontsize=10, color=TEXT, fontweight="bold")

        # Decision boundary (flailing)
        w_norm = np.linalg.norm(w_cur)
        if w_norm > 1e-4:
            x1_line = np.linspace(-0.5, 1.5, 200)
            if abs(w_cur[1]) > 1e-6:
                x2_line = -(w_cur[0] * x1_line + b_cur) / w_cur[1]
                mask = (x2_line > -0.5) & (x2_line < 1.5)
                ax.plot(x1_line[mask], x2_line[mask], '-', color=TEXT,
                        lw=2.5, alpha=0.7)

            # Shade
            xx, yy = np.meshgrid(np.linspace(-0.5, 1.5, 200),
                                 np.linspace(-0.5, 1.5, 200))
            zz = w_cur[0] * xx + w_cur[1] * yy + b_cur
            ax.contourf(xx, yy, zz, levels=[-999, 0, 999],
                        colors=[ACCENT2, GREEN], alpha=0.08, zorder=1)

        # Always show errors
        preds = (xor_X @ w_cur + b_cur > 0).astype(int)
        errors = np.sum(preds != xor_y)
        ax.text(1.4, -0.4, f"Errors: {errors}/4",
                fontsize=16, fontweight="bold", color=ACCENT2, ha="right",
                bbox=dict(boxstyle="round,pad=0.3", facecolor=ACCENT2,
                          alpha=0.12))

        # The red X marks where we need a curved boundary
        if i > n_anim * 0.7:
            alpha = min(1.0, (i / n_anim - 0.7) * 3.3)
            ax.text(0.5, 1.35,
                    "The boundary keeps oscillating — it can never converge!",
                    fontsize=12, color=ACCENT2, ha="center",
                    fontweight="bold", alpha=alpha)

        frames.append(fig_to_pil(fig))
        durations.append(120)

    # Hold
    for _ in range(n_hold):
        frames.append(frames[-1].copy())
        durations.append(150)

    save_gif(frames, durations, "perceptron_slide07_xor_limitation.gif")


# =====================================================================
# SLIDE 8 — GIF: An image is a grid of numbers
# =====================================================================
def make_slide8():
    """
    Show that a grayscale image is just a 2D grid of numbers (0-255 or
    0.0-1.0).  Animate a highlight scanning across a small image,
    revealing the numeric value of each pixel.
    """
    n_anim = 40
    n_hold = 18
    frames, durations = [], []

    # Build a simple 8×8 "X" pattern
    img = np.ones((8, 8)) * 0.15
    for i in range(8):
        img[i, i] = 0.9
        img[i, 7 - i] = 0.9

    # We'll scan through the grid cell by cell
    total_cells = 64

    for i in range(n_anim):
        t = i / (n_anim - 1)
        cells_revealed = int(t * total_cells)

        fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

        # --- Static titles ---
        fig.text(0.5, 0.95, "An Image Is Just a Grid of Numbers",
                 fontsize=34, fontweight="bold", color=TEXT, ha="center")
        fig.text(0.5, 0.89,
                 "Each square (pixel) stores a brightness value — "
                 "the computer sees numbers, not pictures",
                 fontsize=15, color=SUB, ha="center", style="italic")

        # --- Static text panel (left) ---
        ax_txt = fig.add_axes([0.02, 0.06, 0.28, 0.76])
        ax_txt.set_xlim(0, 10)
        ax_txt.set_ylim(0, 10)
        ax_txt.axis("off")

        box = FancyBboxPatch((0.1, 0.1), 9.8, 9.8,
                              boxstyle="round,pad=0.4",
                              facecolor="#f8f9fa", edgecolor=ACCENT, lw=2)
        ax_txt.add_patch(box)

        info = [
            (9.2, "What is a pixel?", 17, ACCENT, "bold"),
            (8.1, "A pixel is one tiny square", 13, TEXT, "normal"),
            (7.4, "in the image grid.", 13, TEXT, "normal"),
            (6.3, "Its value = brightness:", 13, TEXT, "bold"),
            (5.4, "0.0 = black", 13, TEXT, "normal"),
            (4.7, "1.0 = white", 13, TEXT, "normal"),
            (3.5, "An 8×8 image has", 13, ORANGE, "bold"),
            (2.7, "8 rows × 8 cols = 64", 13, ORANGE, "bold"),
            (1.9, "numbers total.", 13, ORANGE, "bold"),
            (0.7, "Bigger images (e.g. 256×256)\nhave 65,536 numbers!", 11, SUB, "normal"),
        ]
        for yp, txt, fs, col, fw in info:
            ax_txt.text(5, yp, txt, fontsize=fs, color=col, ha="center",
                        fontweight=fw)

        # --- Left visual: the image as a picture ---
        ax_pic = fig.add_axes([0.33, 0.38, 0.25, 0.42])
        ax_pic.imshow(img, cmap="gray", vmin=0, vmax=1,
                      interpolation="nearest")
        ax_pic.set_title('What you see: an "X"', fontsize=14,
                        fontweight="bold", color=ACCENT, pad=10)
        for sp in ax_pic.spines.values():
            sp.set_edgecolor(ACCENT)
            sp.set_linewidth(2)
        ax_pic.set_xticks(range(8))
        ax_pic.set_yticks(range(8))
        ax_pic.set_xticklabels([f"c{i}" for i in range(8)], fontsize=7)
        ax_pic.set_yticklabels([f"r{i}" for i in range(8)], fontsize=7)

        # Highlight the currently-scanning cell
        if cells_revealed < total_cells:
            hr, hc = divmod(cells_revealed, 8)
            highlight = plt.Rectangle((hc - 0.5, hr - 0.5), 1, 1,
                                       fill=False, edgecolor=ORANGE,
                                       linewidth=3)
            ax_pic.add_patch(highlight)

        # --- Right visual: the numeric grid (revealed progressively) ---
        ax_num = fig.add_axes([0.62, 0.38, 0.35, 0.42])
        ax_num.set_xlim(-0.5, 7.5)
        ax_num.set_ylim(7.5, -0.5)  # top-to-bottom
        ax_num.set_aspect("equal")
        ax_num.set_title("What the computer sees: numbers", fontsize=14,
                        fontweight="bold", color=ACCENT2, pad=10)

        # Draw grid lines
        for g in range(9):
            ax_num.axhline(g - 0.5, color="#ccc", lw=0.5)
            ax_num.axvline(g - 0.5, color="#ccc", lw=0.5)

        # Fill in revealed cells with their numeric values
        for idx in range(cells_revealed):
            r, c = divmod(idx, 8)
            val = img[r, c]
            # Background color matching the pixel
            bg_rect = plt.Rectangle((c - 0.5, r - 0.5), 1, 1,
                                     facecolor=plt.cm.gray(val),
                                     edgecolor="#aaa", lw=0.5)
            ax_num.add_patch(bg_rect)
            # Text value — dark text on light bg, light text on dark bg
            txt_col = "white" if val < 0.45 else "#222"
            ax_num.text(c, r, f"{val:.1f}", fontsize=9,
                       ha="center", va="center", color=txt_col,
                       fontweight="bold")

        ax_num.set_xticks(range(8))
        ax_num.set_yticks(range(8))
        ax_num.set_xticklabels([f"c{i}" for i in range(8)], fontsize=7)
        ax_num.set_yticklabels([f"r{i}" for i in range(8)], fontsize=7)

        # --- Bottom: row/column explanation ---
        fig.text(0.5, 0.18,
                 "Each pixel has an address:  image[row, column]  →  "
                 "a single number",
                 fontsize=15, fontweight="bold", color=TEXT, ha="center")

        if cells_revealed > 0:
            last_r, last_c = divmod(min(cells_revealed - 1, 63), 8)
            last_val = img[last_r, last_c]
            fig.text(0.5, 0.11,
                     f"image[{last_r}, {last_c}] = {last_val:.1f}   "
                     f'({"bright — part of the X" if last_val > 0.5 else "dark — background"})',
                     fontsize=14, color=ORANGE, ha="center",
                     fontweight="bold")

        fig.text(0.5, 0.04,
                 "A real photo works the same way — "
                 "just many more rows and columns!",
                 fontsize=13, color=SUB, ha="center", style="italic")

        frames.append(fig_to_pil(fig))
        durations.append(80)

    for _ in range(n_hold):
        frames.append(frames[-1].copy())
        durations.append(150)

    save_gif(frames, durations, "perceptron_slide08_image_is_numbers.gif")


# =====================================================================
# SLIDE 9 — GIF: Flattening a 2D grid into a 1D column vector
# =====================================================================
def make_slide9():
    """
    Three-phase animation:
      Phase 1 – Show the 8×8 grid with numbers.
      Phase 2 – Row-by-row unrolling into a vertical column vector
                drawn with proper bracket notation.
      Phase 3 – Show the final column-vector in standard linear-algebra
                notation:  x = [ x₁  x₂  ...  x₆₄ ]ᵀ  (with brackets,
                subscripts, and the transpose symbol).
    """
    n_hold = 20
    frames, durations = [], []

    # Same 8×8 "X" image
    img = np.ones((8, 8)) * 0.15
    for i in range(8):
        img[i, i] = 0.9
        img[i, 7 - i] = 0.9
    flat = img.flatten()

    # --- helper: draw the 8×8 grid ---
    def draw_grid(ax, highlight_row=None, rows_gone=0, row_alpha=1.0):
        ax.set_xlim(-1.2, 7.5)
        ax.set_ylim(7.5, -0.5)
        ax.set_aspect("equal")
        for r in range(8):
            for c in range(8):
                val = img[r, c]
                alpha = 1.0
                ec = "#aaa"
                lw = 0.5
                if highlight_row is not None:
                    if r < rows_gone:
                        alpha = 0.25
                    elif r == highlight_row:
                        alpha = row_alpha
                        ec = ORANGE
                        lw = 2.5
                rect = plt.Rectangle((c - 0.48, r - 0.48), 0.96, 0.96,
                                      facecolor=plt.cm.gray(val),
                                      edgecolor=ec, lw=lw, alpha=alpha)
                ax.add_patch(rect)
                txt_col = "white" if val < 0.45 else "#222"
                ax.text(c, r, f"{val:.1f}", fontsize=8, ha="center",
                        va="center", color=txt_col, fontweight="bold",
                        alpha=alpha)
            col = ORANGE if r == highlight_row else SUB
            ax.text(-0.85, r, f"R{r}", fontsize=8, color=col,
                    ha="center", va="center", fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor(ACCENT)
            sp.set_linewidth(1.5)

    # --- helper: draw the column vector with bracket notation ---
    def draw_col_vector(ax, n_filled, active_start=None, show_notation=False):
        """Draw a proper column vector with large square brackets.
        Shows 14 visible rows: first 6, '...', last 6, plus subscript labels.
        """
        # We show a truncated view: indices 0..5, ..., 58..63
        vis_indices = list(range(min(n_filled, 6)))
        has_dots = n_filled > 12
        if n_filled > 6:
            tail_start = max(6, n_filled - 6)
            vis_indices_tail = list(range(tail_start, n_filled))
        else:
            vis_indices_tail = []

        n_rows = len(vis_indices) + (1 if has_dots else 0) + len(vis_indices_tail)
        if n_rows == 0:
            n_rows = 1

        ax.set_xlim(-1.5, 6)
        ax.set_ylim(n_rows + 0.5, -0.5)
        ax.set_aspect("auto")
        ax.axis("off")

        # Draw bracket lines
        bx_l = -0.3  # left bracket x
        bx_r = 0.0
        bracket_top = -0.3
        bracket_bot = n_rows - 0.7

        # Left bracket: vertical line + top/bottom caps
        ax.plot([bx_r, bx_l, bx_l, bx_r],
                [bracket_top, bracket_top, bracket_bot, bracket_bot],
                color=ACCENT2, lw=2.5, solid_capstyle="round")
        # Right bracket
        rbx_l = 3.8
        rbx_r = 4.1
        ax.plot([rbx_l, rbx_r, rbx_r, rbx_l],
                [bracket_top, bracket_top, bracket_bot, bracket_bot],
                color=ACCENT2, lw=2.5, solid_capstyle="round")

        # Fill rows
        row_y = 0
        for idx in vis_indices:
            val = flat[idx]
            is_active = (active_start is not None
                         and active_start <= idx < active_start + 8)
            fc = plt.cm.gray(val)
            ec = GREEN if is_active else "#aaa"
            lw = 2 if is_active else 0.5
            rect = plt.Rectangle((0.2, row_y - 0.4), 3.4, 0.8,
                                  facecolor=fc, edgecolor=ec, lw=lw)
            ax.add_patch(rect)
            txt_col = "white" if val < 0.45 else "#222"
            ax.text(1.9, row_y, f"{val:.2f}", fontsize=9, ha="center",
                    va="center", color=txt_col, fontweight="bold")
            # subscript label
            ax.text(4.5, row_y, f"x{idx+1}", fontsize=8, color=SUB,
                    ha="left", va="center", style="italic")
            row_y += 1

        if has_dots:
            ax.text(1.9, row_y, ".\n.\n.", fontsize=10, ha="center",
                    va="center", color=SUB)
            ax.text(4.5, row_y, "...", fontsize=10, ha="left",
                    va="center", color=SUB)
            row_y += 1

        for idx in vis_indices_tail:
            val = flat[idx]
            is_active = (active_start is not None
                         and active_start <= idx < active_start + 8)
            fc = plt.cm.gray(val)
            ec = GREEN if is_active else "#aaa"
            lw = 2 if is_active else 0.5
            rect = plt.Rectangle((0.2, row_y - 0.4), 3.4, 0.8,
                                  facecolor=fc, edgecolor=ec, lw=lw)
            ax.add_patch(rect)
            txt_col = "white" if val < 0.45 else "#222"
            ax.text(1.9, row_y, f"{val:.2f}", fontsize=9, ha="center",
                    va="center", color=txt_col, fontweight="bold")
            ax.text(4.5, row_y, f"x{idx+1}", fontsize=8, color=SUB,
                    ha="left", va="center", style="italic")
            row_y += 1

        # Notation label below vector
        if show_notation:
            ax.text(1.9, n_rows + 0.1,
                    "x  ∈  ℝ⁶⁴",
                    fontsize=14, ha="center", va="top",
                    color=ACCENT2, fontweight="bold")

    # --- helper: common frame layout ---
    def make_frame_base():
        fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)
        fig.text(0.5, 0.95, "Flattening: From Grid to Vector",
                 fontsize=34, fontweight="bold", color=TEXT, ha="center")
        fig.text(0.5, 0.89,
                 "Unroll the 2D pixel grid into a column vector "
                 "— the language of linear algebra",
                 fontsize=15, color=SUB, ha="center", style="italic")

        # Static text panel
        ax_txt = fig.add_axes([0.02, 0.06, 0.24, 0.76])
        ax_txt.set_xlim(0, 10)
        ax_txt.set_ylim(0, 10)
        ax_txt.axis("off")
        box = FancyBboxPatch((0.1, 0.1), 9.8, 9.8,
                              boxstyle="round,pad=0.4",
                              facecolor="#f8f9fa", edgecolor=ACCENT, lw=2)
        ax_txt.add_patch(box)
        info = [
            (9.2, "Why flatten?", 17, ACCENT, "bold"),
            (8.1, "A perceptron takes a", 13, TEXT, "normal"),
            (7.4, "vector as input,", 13, TEXT, "normal"),
            (6.5, "not a 2D grid.", 13, TEXT, "normal"),
            (5.3, "How to flatten:", 14, ORANGE, "bold"),
            (4.3, "Read left → right,", 13, TEXT, "normal"),
            (3.6, "top → bottom", 13, TEXT, "normal"),
            (2.9, "(like reading a book).", 13, TEXT, "normal"),
            (1.7, "Result: a column vector", 12, ACCENT2, "bold"),
            (0.9, "x  ∈  ℝ⁶⁴  with 64 entries", 12, ACCENT2, "bold"),
        ]
        for yp, txt, fs, col, fw in info:
            ax_txt.text(5, yp, txt, fontsize=fs, color=col, ha="center",
                        fontweight=fw)
        return fig

    # ===================== PHASE 1: intro (grid only) =====================
    intro_frames = 8
    for _ in range(intro_frames):
        fig = make_frame_base()

        ax_grid = fig.add_axes([0.28, 0.18, 0.28, 0.60])
        draw_grid(ax_grid)
        ax_grid.set_title("8 × 8 image  (2D grid)", fontsize=14,
                         fontweight="bold", color=ACCENT, pad=8)

        ax_vec = fig.add_axes([0.65, 0.10, 0.30, 0.72])
        draw_col_vector(ax_vec, n_filled=0)

        fig.text(0.59, 0.50, "→", fontsize=36, color=SUB,
                 ha="center", va="center")

        frames.append(fig_to_pil(fig))
        durations.append(120)

    # ============ PHASE 2: row-by-row unrolling ==========================
    row_frames = 5
    for row in range(8):
        for f in range(row_frames):
            prog = f / (row_frames - 1)

            fig = make_frame_base()

            ax_grid = fig.add_axes([0.28, 0.18, 0.28, 0.60])
            draw_grid(ax_grid, highlight_row=row, rows_gone=row,
                      row_alpha=1.0 - prog * 0.6)
            ax_grid.set_title("8 × 8 image  (2D grid)", fontsize=14,
                             fontweight="bold", color=ACCENT, pad=8)

            n_filled = row * 8 + int(prog * 8)
            ax_vec = fig.add_axes([0.65, 0.10, 0.30, 0.72])
            draw_col_vector(ax_vec, n_filled=n_filled,
                           active_start=row * 8)

            fig.text(0.59, 0.50, "→", fontsize=36, color=SUB,
                     ha="center", va="center")

            fig.text(0.50, 0.08,
                     f"Row {row}  →  x{row*8+1} … x{row*8+8}  "
                     f"in the vector",
                     fontsize=15, fontweight="bold", color=ORANGE,
                     ha="center")

            frames.append(fig_to_pil(fig))
            durations.append(100)

    # ======= PHASE 3: full vector with proper notation ===================
    notation_frames = 15
    for i in range(notation_frames):
        t = i / (notation_frames - 1)

        fig = make_frame_base()

        # Shrink the grid to make room for the notation
        ax_grid = fig.add_axes([0.28, 0.18, 0.22, 0.50])
        draw_grid(ax_grid)
        ax_grid.set_title("Image", fontsize=12, fontweight="bold",
                         color=ACCENT, pad=6)

        # Column vector with all 64 entries
        ax_vec = fig.add_axes([0.55, 0.10, 0.18, 0.72])
        draw_col_vector(ax_vec, n_filled=64, show_notation=True)

        fig.text(0.51, 0.50, "→", fontsize=30, color=SUB,
                 ha="center", va="center")

        # --- Notation panel (right) – fades in ---
        alpha = min(1.0, t / 0.4)

        ax_n = fig.add_axes([0.74, 0.10, 0.24, 0.72])
        ax_n.set_xlim(0, 10)
        ax_n.set_ylim(0, 10)
        ax_n.axis("off")

        nbox = FancyBboxPatch((0.1, 0.1), 9.8, 9.8,
                               boxstyle="round,pad=0.4",
                               facecolor="#f5f0ff", edgecolor=PURPLE,
                               lw=2, alpha=0.9 * alpha)
        ax_n.add_patch(nbox)

        ax_n.text(5, 9.3, "Linear Algebra Form", fontsize=15,
                  color=PURPLE, ha="center", fontweight="bold", alpha=alpha)
        ax_n.text(5, 8.0, "Column vector:", fontsize=13,
                  color=TEXT, ha="center", fontweight="bold", alpha=alpha)

        # Hand-drawn column vector with bracket characters
        vec_lines = [
            "x  =   ┌  x₁   ┐",
            "       │  x₂   │",
            "       │  x₃   │",
            "       │   :   │",
            "       │  x₆₃  │",
            "       └  x₆₄  ┘",
        ]
        for vi, vl in enumerate(vec_lines):
            ax_n.text(5, 7.0 - vi * 0.65, vl, fontsize=12,
                      color=ACCENT2, ha="center", fontweight="bold",
                      fontfamily="monospace", alpha=alpha)

        ax_n.text(5, 3.5, "Each  xᵢ  is one pixel's", fontsize=12,
                  color=TEXT, ha="center", alpha=alpha)
        ax_n.text(5, 2.8, "brightness (0.0 – 1.0).", fontsize=12,
                  color=TEXT, ha="center", alpha=alpha)
        ax_n.text(5, 1.8, "The weight vector:", fontsize=13,
                  color=TEXT, ha="center", fontweight="bold", alpha=alpha)
        ax_n.text(5, 1.0, "w · x + b  =  decision", fontsize=14,
                  color=ORANGE, ha="center", fontweight="bold", alpha=alpha)
        ax_n.text(5, 0.2, "Both w and x live in  ℝ⁶⁴", fontsize=11,
                  color=SUB, ha="center", alpha=alpha)

        fig.text(0.50, 0.05,
                 "Each pixel becomes one entry in x — "
                 "the perceptron does w · x + b in this 64-D space",
                 fontsize=14, fontweight="bold", color=GREEN,
                 ha="center", alpha=alpha)

        frames.append(fig_to_pil(fig))
        durations.append(140)

    # Hold
    for _ in range(n_hold):
        frames.append(frames[-1].copy())
        durations.append(150)

    save_gif(frames, durations, "perceptron_slide09_flatten.gif")


# =====================================================================
# SLIDE 10 — GIF: Putting it together — perceptron classifies an image
# =====================================================================
def make_slide10():
    """
    Now that we understand flattening, show the full pipeline:
    image → flatten → dot with weights → threshold → class.
    Uses the trained "X" vs "O" perceptron from before.
    """
    n_anim = 45
    n_hold = 18
    frames, durations = [], []

    # --- Create two tiny 8x8 images ---
    def make_x_image():
        img = np.ones((8, 8)) * 0.15
        for i in range(8):
            img[i, i] = 0.9
            img[i, 7 - i] = 0.9
        return img

    def make_o_image():
        img = np.ones((8, 8)) * 0.15
        cx, cy = 3.5, 3.5
        for r in range(8):
            for c in range(8):
                dist = np.sqrt((r - cy) ** 2 + (c - cx) ** 2)
                if 2.2 < dist < 3.8:
                    img[r, c] = 0.9
        return img

    img_x = make_x_image()
    img_o = make_o_image()

    # Train
    np.random.seed(42)
    n_each = 30
    X_data, y_data = [], []
    for _ in range(n_each):
        X_data.append((img_x + np.random.randn(8, 8) * 0.12).clip(0, 1).flatten())
        y_data.append(1)
        X_data.append((img_o + np.random.randn(8, 8) * 0.12).clip(0, 1).flatten())
        y_data.append(0)
    X_data = np.array(X_data)
    y_data = np.array(y_data)

    w = np.zeros(64)
    b = 0.0
    lr = 0.05
    for epoch in range(20):
        for j in range(len(X_data)):
            pred = 1 if np.dot(w, X_data[j]) + b > 0 else 0
            if pred != y_data[j]:
                if y_data[j] == 1:
                    w = w + lr * X_data[j]
                    b = b + lr
                else:
                    w = w - lr * X_data[j]
                    b = b - lr

    w_img = w.reshape(8, 8)

    np.random.seed(7)
    test_img = (img_x + np.random.randn(8, 8) * 0.08).clip(0, 1)
    test_flat = test_img.flatten()
    test_dot = np.dot(w, test_flat) + b

    for i in range(n_anim):
        t = i / (n_anim - 1)

        fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

        # --- Static titles ---
        fig.text(0.5, 0.95, "Putting It Together: Image Classification",
                 fontsize=32, fontweight="bold", color=TEXT, ha="center")
        fig.text(0.5, 0.89,
                 "Flatten → multiply each pixel by its weight → sum → decide",
                 fontsize=15, color=SUB, ha="center", style="italic")

        # --- Static text panel (left) ---
        ax_txt = fig.add_axes([0.01, 0.06, 0.22, 0.76])
        ax_txt.set_xlim(0, 10)
        ax_txt.set_ylim(0, 10)
        ax_txt.axis("off")

        box = FancyBboxPatch((0.1, 0.1), 9.8, 9.8,
                              boxstyle="round,pad=0.4",
                              facecolor="#f8f9fa", edgecolor=ACCENT, lw=2)
        ax_txt.add_patch(box)

        info = [
            (9.3, "The pipeline", 16, ACCENT, "bold"),
            (8.2, "1. Flatten image", 12, TEXT, "bold"),
            (7.4, "   (previous slide)", 10, SUB, "normal"),
            (6.5, "2. Multiply each pixel", 12, TEXT, "bold"),
            (5.7, "   by its weight", 12, TEXT, "bold"),
            (4.8, "3. Sum all products", 12, TEXT, "bold"),
            (4.0, "   + add the bias", 12, TEXT, "bold"),
            (3.0, "4. Is the sum > 0 ?", 12, TEXT, "bold"),
            (2.2, '   yes → "X"', 12, GREEN, "bold"),
            (1.4, '   no  → "O"', 12, ACCENT2, "bold"),
        ]
        for yp, txt, fs, col, fw in info:
            ax_txt.text(5, yp, txt, fontsize=fs, color=col, ha="center",
                        fontweight=fw)

        # --- Phase 1: Image + flatten ---
        ax_img = fig.add_axes([0.25, 0.52, 0.14, 0.28])
        ax_img.imshow(test_img, cmap="gray", vmin=0, vmax=1,
                      interpolation="nearest")
        ax_img.set_title("Input", fontsize=11, fontweight="bold",
                        color=TEXT, pad=4)
        for sp in ax_img.spines.values():
            sp.set_edgecolor(ACCENT); sp.set_linewidth(2)
        ax_img.set_xticks([]); ax_img.set_yticks([])

        # Show flattened vector below (compact bar)
        ax_bar_pix = fig.add_axes([0.25, 0.38, 0.14, 0.08])
        ax_bar_pix.imshow(test_flat.reshape(1, -1), cmap="gray",
                         vmin=0, vmax=1, aspect="auto")
        ax_bar_pix.set_title("flattened (64 values)", fontsize=8,
                            color=SUB, pad=2)
        ax_bar_pix.set_xticks([]); ax_bar_pix.set_yticks([])

        # --- Phase 2: Learned weights (always visible) ---
        if t > 0.10:
            alpha_w = min(1.0, (t - 0.10) / 0.15)

            ax_w = fig.add_axes([0.44, 0.52, 0.14, 0.28])
            vmax = max(abs(w_img.min()), abs(w_img.max()))
            ax_w.imshow(w_img, cmap="RdBu_r", vmin=-vmax, vmax=vmax,
                       interpolation="nearest", alpha=alpha_w)
            ax_w.set_title("Weights", fontsize=11, fontweight="bold",
                          color=ORANGE, pad=4)
            for sp in ax_w.spines.values():
                sp.set_edgecolor(ORANGE); sp.set_linewidth(2)
            ax_w.set_xticks([]); ax_w.set_yticks([])

            ax_bar_w = fig.add_axes([0.44, 0.38, 0.14, 0.08])
            ax_bar_w.imshow(w.reshape(1, -1), cmap="RdBu_r",
                           vmin=-vmax, vmax=vmax, aspect="auto",
                           alpha=alpha_w)
            ax_bar_w.set_title("flattened weights", fontsize=8,
                              color=SUB, pad=2)
            ax_bar_w.set_xticks([]); ax_bar_w.set_yticks([])

            fig.text(0.41, 0.66, "×", fontsize=22, fontweight="bold",
                     color=TEXT, ha="center", va="center", alpha=alpha_w)

        # --- Phase 3: Element-wise product ---
        if t > 0.30:
            alpha_p = min(1.0, (t - 0.30) / 0.15)

            product = test_flat * w
            product_img = product.reshape(8, 8)
            pmax = max(abs(product.min()), abs(product.max()))

            ax_prod = fig.add_axes([0.63, 0.52, 0.14, 0.28])
            ax_prod.imshow(product_img, cmap="RdBu_r", vmin=-pmax,
                          vmax=pmax, interpolation="nearest",
                          alpha=alpha_p)
            ax_prod.set_title("pixel × weight", fontsize=11,
                            fontweight="bold", color=PURPLE, pad=4)
            for sp in ax_prod.spines.values():
                sp.set_edgecolor(PURPLE); sp.set_linewidth(2)
            ax_prod.set_xticks([]); ax_prod.set_yticks([])

            fig.text(0.60, 0.66, "=", fontsize=22, fontweight="bold",
                     color=TEXT, ha="center", va="center", alpha=alpha_p)

            # Show product bar
            ax_bar_prod = fig.add_axes([0.63, 0.38, 0.14, 0.08])
            ax_bar_prod.imshow(product.reshape(1, -1), cmap="RdBu_r",
                              vmin=-pmax, vmax=pmax, aspect="auto",
                              alpha=alpha_p)
            ax_bar_prod.set_title("element-wise products", fontsize=8,
                                 color=SUB, pad=2)
            ax_bar_prod.set_xticks([]); ax_bar_prod.set_yticks([])

        # --- Phase 4: Sum → result ---
        if t > 0.50:
            alpha_s = min(1.0, (t - 0.50) / 0.15)

            ax_sum = fig.add_axes([0.82, 0.42, 0.16, 0.40])
            ax_sum.set_xlim(0, 10)
            ax_sum.set_ylim(0, 10)
            ax_sum.axis("off")

            sum_box = FancyBboxPatch(
                (0.2, 0.2), 9.6, 9.6, boxstyle="round,pad=0.4",
                facecolor=GREEN, alpha=0.06 * alpha_s,
                edgecolor=GREEN, lw=2)
            ax_sum.add_patch(sum_box)

            fig.text(0.79, 0.66, "Σ →", fontsize=22, fontweight="bold",
                     color=TEXT, ha="center", va="center", alpha=alpha_s)

            ax_sum.text(5, 8.5, "Sum all 64\nproducts + bias",
                       fontsize=12, fontweight="bold", color=TEXT,
                       ha="center", alpha=alpha_s, linespacing=1.3)

            # Animated sum
            partial = test_dot * min(1.0, (t - 0.50) / 0.30)
            bar_c = GREEN if partial > 0 else ACCENT2

            ax_sum.text(5, 5.5, f"= {partial:+.2f}",
                       fontsize=20, fontweight="bold", color=bar_c,
                       ha="center", alpha=alpha_s)

        if t > 0.70:
            alpha_v = min(1.0, (t - 0.70) / 0.15)
            verdict = '"X"' if test_dot > 0 else '"O"'
            v_color = GREEN if test_dot > 0 else ACCENT2

            ax_sum.text(5, 3.0, f"> 0  →  Class {verdict}",
                       fontsize=16, fontweight="bold", color=v_color,
                       ha="center", alpha=alpha_v,
                       bbox=dict(boxstyle="round,pad=0.4",
                                 facecolor=v_color, alpha=0.15 * alpha_v))

        # --- Bottom: summary for both images ---
        if t > 0.80:
            alpha_b = min(1.0, (t - 0.80) / 0.15)
            # Show both X and O classified
            o_img = make_o_image()
            o_dot = np.dot(w, o_img.flatten()) + b

            fig.text(0.30, 0.18,
                     f'"X" image → w·x+b = {test_dot:+.2f} > 0 → Class "X"',
                     fontsize=13, fontweight="bold", color=GREEN,
                     ha="center", alpha=alpha_b)
            fig.text(0.30, 0.10,
                     f'"O" image → w·x+b = {o_dot:+.2f} ≤ 0 → Class "O"',
                     fontsize=13, fontweight="bold", color=ACCENT2,
                     ha="center", alpha=alpha_b)
            fig.text(0.75, 0.14,
                     "The weight pattern looks like an X because\n"
                     "those pixels matter most for the decision!",
                     fontsize=12, color=ORANGE, ha="center",
                     fontweight="bold", alpha=alpha_b, linespacing=1.4)

        frames.append(fig_to_pil(fig))
        durations.append(120)

    for _ in range(n_hold):
        frames.append(frames[-1].copy())
        durations.append(150)

    save_gif(frames, durations, "perceptron_slide10_image_classification.gif")


# =====================================================================
# SLIDE voronoi — GIF: Voronoi Cells (John Snow's Cholera Map)
# =====================================================================
def make_slide_voronoi():
    """
    Three-phase progressive reveal:
      1. Pump locations on a simplified Soho map
      2. Voronoi cells with clean raster fills + boundary lines
      3. Key insight — highlight Broad St. cell
    """
    from scipy.spatial import Voronoi
    from matplotlib.colors import ListedColormap, to_rgb

    frames, durations = [], []

    # Pump locations (approximate, map-like)
    pump_coords = np.array([
        [5.0, 5.5], [2.5, 7.0], [3.0, 3.5], [1.5, 5.0],
        [2.0, 1.5], [6.5, 7.5], [7.5, 3.0], [8.0, 6.0],
    ])
    n_pumps = len(pump_coords)

    # Plot bounds
    xmin, xmax = 0.0, 10.0
    ymin, ymax = 0.0, 10.0

    # Pastel palette for cells (RGB tuples)
    pastels = [
        "#fce4ec", "#dce8f6", "#d6f2f7", "#fff5b3",
        "#f0ddf5", "#d8f0dc", "#ffe8cc", "#e8d6f0",
    ]

    # Pre-compute raster Voronoi map (nearest-neighbor assignment)
    res = 400
    xs = np.linspace(xmin, xmax, res)
    ys = np.linspace(ymin, ymax, res)
    gx, gy = np.meshgrid(xs, ys)
    # For each pixel, find nearest pump
    dists = np.stack([
        (gx - px)**2 + (gy - py)**2
        for px, py in pump_coords
    ], axis=-1)
    region_map = np.argmin(dists, axis=-1)  # shape (res, res)

    # Build RGBA image for the cells
    def _build_cell_image(highlight_idx=None):
        """Return RGBA array (res, res, 4) with cell colours."""
        img = np.zeros((res, res, 4), dtype=np.float32)
        for pi in range(n_pumps):
            mask = region_map == pi
            if highlight_idx is not None and pi == highlight_idx:
                rgb = to_rgb("#ffe0b2")
            else:
                rgb = to_rgb(pastels[pi % len(pastels)])
            img[mask, :3] = rgb
            img[mask, 3] = 1.0
        return img

    # Build boundary mask (pixels where a neighbour belongs to a different region)
    def _boundary_mask(region_map):
        mask = np.zeros_like(region_map, dtype=bool)
        mask[:-1, :] |= region_map[:-1, :] != region_map[1:, :]
        mask[1:, :]  |= region_map[:-1, :] != region_map[1:, :]
        mask[:, :-1] |= region_map[:, :-1] != region_map[:, 1:]
        mask[:, 1:]  |= region_map[:, :-1] != region_map[:, 1:]
        return mask

    boundary = _boundary_mask(region_map)
    # Thicken boundary by 1 pixel in each direction
    thick = boundary.copy()
    thick[:-1, :] |= boundary[1:, :]
    thick[1:, :]  |= boundary[:-1, :]
    thick[:, :-1] |= boundary[:, 1:]
    thick[:, 1:]  |= boundary[:, :-1]
    boundary = thick

    # --- Build frames ---
    phase_spec = [
        ("pumps", 1),
        ("voronoi", 1),
        ("insight", 1),
    ]

    phases_done = set()
    for phase_name, n_fr in phase_spec:
        phases_done.add(phase_name)
        for fi in range(n_fr):
            fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

            # --- Title ---
            fig.text(0.5, 0.95,
                     "Voronoi Cells: Nearest-Pump Regions",
                     fontsize=28, fontweight="bold", color=TEXT, ha="center")
            fig.text(0.5, 0.89,
                     "John Snow's cholera investigation — "
                     "which pump is closest to each house?",
                     fontsize=14, color=SUB, ha="center", style="italic")

            # === Left info panel ===
            ax_t = fig.add_axes([0.02, 0.04, 0.28, 0.78])
            ax_t.set_xlim(0, 10)
            ax_t.set_ylim(0, 10)
            ax_t.axis("off")
            bg_box = FancyBboxPatch((0.1, 0.1), 9.8, 9.8,
                                     boxstyle="round,pad=0.4",
                                     facecolor="#f8f9fa", edgecolor=ACCENT,
                                     lw=2)
            ax_t.add_patch(bg_box)

            info = [
                (9.3, "Voronoi Cells", 17, ACCENT, "bold"),
                (8.2, "Each dot is a", 13, TEXT, "normal"),
                (7.5, "seed (water pump)", 13, TEXT, "normal"),
                (6.4, "Draw cell boundaries", 13, TEXT, "bold"),
                (5.7, "so every point in a", 13, TEXT, "normal"),
                (5.0, "cell is closest to", 13, TEXT, "normal"),
                (4.3, "its own seed.", 13, TEXT, "normal"),
                (3.0, "John Snow used this", 12, SUB, "normal"),
                (2.3, "idea to trace cholera", 12, SUB, "normal"),
                (1.6, "to the Broad St. pump.", 12, SUB, "normal"),
            ]
            for yp, txt, fs, col, fw in info:
                ax_t.text(5, yp, txt, fontsize=fs, color=col,
                          ha="center", fontweight=fw)

            # === Right: map plot ===
            ax_map = fig.add_axes([0.35, 0.10, 0.60, 0.75])
            ax_map.set_xlim(xmin, xmax)
            ax_map.set_ylim(ymin, ymax)
            ax_map.set_facecolor("#faf3e0")
            ax_map.set_xticks([])
            ax_map.set_yticks([])
            for spine in ax_map.spines.values():
                spine.set_color("#c0a060")
                spine.set_linewidth(1.5)
            ax_map.set_title("Soho, 1854", fontsize=14, color=SUB,
                             style="italic", pad=6)

            # Phase 2+: draw Voronoi cells as a clean raster image
            if "voronoi" in phases_done:
                highlight = 0 if "insight" in phases_done else None
                cell_img = _build_cell_image(highlight_idx=highlight)
                # Burn boundary lines into the image
                bnd_color = np.array([0.30, 0.30, 0.30, 1.0])
                cell_img[boundary] = bnd_color
                # For insight phase, draw Broad St. boundary thicker in accent
                if "insight" in phases_done:
                    broad_mask = region_map == 0
                    broad_bnd = np.zeros_like(boundary)
                    broad_bnd[:-1, :] |= (broad_mask[:-1, :] != broad_mask[1:, :])
                    broad_bnd[1:, :]  |= (broad_mask[:-1, :] != broad_mask[1:, :])
                    broad_bnd[:, :-1] |= (broad_mask[:, :-1] != broad_mask[:, 1:])
                    broad_bnd[:, 1:]  |= (broad_mask[:, :-1] != broad_mask[:, 1:])
                    # Extra thickness
                    for _ in range(3):
                        tmp = broad_bnd.copy()
                        tmp[:-1, :] |= broad_bnd[1:, :]
                        tmp[1:, :]  |= broad_bnd[:-1, :]
                        tmp[:, :-1] |= broad_bnd[:, 1:]
                        tmp[:, 1:]  |= broad_bnd[:, :-1]
                        broad_bnd = tmp
                    accent_color = np.array(list(to_rgb(ACCENT)) + [1.0])
                    cell_img[broad_bnd] = accent_color

                ax_map.imshow(cell_img, extent=[xmin, xmax, ymin, ymax],
                              origin="lower", aspect="auto", zorder=1,
                              interpolation="bilinear")

            # Phase 3: highlight Broad St. cell + simple label
            if "insight" in phases_done:
                ax_map.text(pump_coords[0][0], pump_coords[0][1] + 0.8,
                            "Broad St. cell",
                            fontsize=13, color=ACCENT, fontweight="bold",
                            ha="center", zorder=8,
                            bbox=dict(boxstyle="round,pad=0.3",
                                      facecolor="white", alpha=0.9,
                                      edgecolor=ACCENT, lw=1.5))

                # Bottom summary bar
                summary_box = FancyBboxPatch(
                    (0.08, 0.015), 0.84, 0.055,
                    boxstyle="round,pad=0.01",
                    facecolor=GREEN, alpha=0.12, edgecolor=GREEN, lw=2,
                    transform=fig.transFigure)
                fig.patches.append(summary_box)
                fig.text(0.50, 0.035,
                         "Every point inside a cell is closer to its "
                         "seed than to any other seed.",
                         fontsize=14, fontweight="bold", color=GREEN,
                         ha="center", va="center")

            # Pump dots (always on top)
            ax_map.scatter(pump_coords[:, 0], pump_coords[:, 1],
                           c="black", s=70, zorder=5, edgecolors="white",
                           linewidths=1.5)

            # Label Broad St. in pumps/voronoi phases only
            if "insight" not in phases_done:
                px, py = pump_coords[0]
                ax_map.text(px + 0.4, py - 0.55, "Broad St.",
                            fontsize=10, color="#333333",
                            fontweight="bold", zorder=6,
                            bbox=dict(boxstyle="round,pad=0.15",
                                      facecolor="white", alpha=0.7,
                                      edgecolor="none"))

            frames.append(fig_to_pil(fig))
            durations.append(2500)

    save_gif(frames, durations, "perceptron_slide_voronoi.gif")


def make_slide_voronoi_distance():
    """
    Six-phase slide teaching the Euclidean distance formula via a concrete
    example: measuring distance from a house to two water pumps.
    Outputs: perceptron_slide_voronoi_distance.gif  (6 frames, 2500 ms each)
    """
    frames, durations = [], []

    # Points
    house = (6, 7)
    pump_a = (3, 4)
    pump_b = (8, 5)

    # Pre-computed distances
    # d_A = sqrt((6-3)^2 + (7-4)^2) = sqrt(9+9) = sqrt(18) ≈ 4.24
    # d_B = sqrt((6-8)^2 + (7-5)^2) = sqrt(4+4) = sqrt(8)  ≈ 2.83
    d_a = np.sqrt(18)
    d_b = np.sqrt(8)

    phase_spec = [
        ("setup", 1),
        ("formula", 1),
        ("calc_a", 1),
        ("calc_b", 1),
        ("compare", 1),
        ("conclusion", 1),
    ]

    phases_done = set()
    for phase_name, n_fr in phase_spec:
        phases_done.add(phase_name)
        for fi in range(n_fr):
            fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

            # --- Title ---
            fig.text(0.5, 0.95,
                     "Euclidean Distance: Which Pump Is Closer?",
                     fontsize=28, fontweight="bold", color=TEXT,
                     ha="center")
            fig.text(0.5, 0.89,
                     "Measuring straight-line distance on a coordinate grid",
                     fontsize=14, color=SUB, ha="center", style="italic")

            # === Left info panel ===
            ax_t = fig.add_axes([0.02, 0.14, 0.28, 0.72])
            ax_t.set_xlim(0, 10)
            ax_t.set_ylim(0, 10)
            ax_t.axis("off")
            bg_box = FancyBboxPatch((0.1, 0.1), 9.8, 9.8,
                                     boxstyle="round,pad=0.4",
                                     facecolor="#f8f9fa", edgecolor=ACCENT,
                                     lw=2)
            ax_t.add_patch(bg_box)

            info = [
                (9.3, "Distance Formula", 16, ACCENT, "bold"),
                (8.3, "Given two points", 13, TEXT, "normal"),
                (7.6, "(x\u2081, y\u2081) and (x\u2082, y\u2082)", 13, TEXT, "normal"),
                (6.6, "the straight-line", 13, TEXT, "normal"),
                (5.9, "distance between them", 13, TEXT, "normal"),
                (5.2, "is computed using", 13, TEXT, "normal"),
                (4.5, "the Pythagorean", 13, TEXT, "normal"),
                (3.8, "theorem.", 13, TEXT, "normal"),
                (2.6, "This is how Voronoi", 12, SUB, "normal"),
                (1.9, "cells decide which", 12, SUB, "normal"),
                (1.2, "seed owns each point.", 12, SUB, "normal"),
            ]
            for yp, txt, fs, col, fw in info:
                ax_t.text(5, yp, txt, fontsize=fs, color=col,
                          ha="center", fontweight=fw)

            # === Right: coordinate plot ===
            ax = fig.add_axes([0.35, 0.14, 0.60, 0.72])
            ax.set_xlim(0, 10)
            ax.set_ylim(0, 10)
            ax.set_aspect("equal")
            ax.grid(True, color="#ddd", ls="--", lw=0.5)
            ax.set_xlabel("x", fontsize=13, fontweight="bold")
            ax.set_ylabel("y", fontsize=13, fontweight="bold")
            ax.set_xticks(range(11))
            ax.set_yticks(range(11))
            for spine in ax.spines.values():
                spine.set_color("#999")
                spine.set_linewidth(1)

            # --- Always draw house + pumps ---
            # House (purple star)
            ax.plot(*house, marker="*", color=PURPLE, markersize=22,
                    zorder=10, markeredgecolor="white", markeredgewidth=0.5)
            ax.text(house[0] + 0.35, house[1] + 0.4,
                    f"House ({house[0]}, {house[1]})",
                    fontsize=11, color=PURPLE, fontweight="bold", zorder=10)

            # Pump A (black dot, blue label)
            ax.plot(*pump_a, "o", color="black", markersize=10, zorder=10)
            ax.text(pump_a[0] - 0.3, pump_a[1] - 0.7,
                    f"Pump A ({pump_a[0]}, {pump_a[1]})",
                    fontsize=11, color=ACCENT, fontweight="bold",
                    ha="center", zorder=10)

            # Pump B (black dot, red label)
            ax.plot(*pump_b, "o", color="black", markersize=10, zorder=10)
            ax.text(pump_b[0] + 0.35, pump_b[1] - 0.6,
                    f"Pump B ({pump_b[0]}, {pump_b[1]})",
                    fontsize=11, color=ACCENT2, fontweight="bold", zorder=10)

            # --- Phase: formula ---
            if "formula" in phases_done and "conclusion" not in phases_done:
                formula_box = FancyBboxPatch(
                    (3.5, 8.5), 5.5, 1.0,
                    boxstyle="round,pad=0.25",
                    facecolor=ORANGE, alpha=0.10,
                    edgecolor=ORANGE, lw=2,
                    transform=ax.transData)
                ax.add_patch(formula_box)
                ax.text(6.25, 9.0,
                        "d = \u221a((x\u2082\u2013x\u2081)\u00b2 + "
                        "(y\u2082\u2013y\u2081)\u00b2)",
                        fontsize=15, fontweight="bold", color=ORANGE,
                        ha="center", va="center", family="monospace",
                        zorder=8)

            # --- Phase: calc_a  (dashed line + triangle + calculation) ---
            if "calc_a" in phases_done:
                # Line style depends on compare/conclusion phase
                if "compare" in phases_done:
                    a_lw = 1.5
                    a_alpha = 0.35
                else:
                    a_lw = 2.5
                    a_alpha = 0.9
                if "conclusion" not in phases_done:
                    ax.plot([house[0], pump_a[0]], [house[1], pump_a[1]],
                            ls="--", color=ACCENT, lw=a_lw, alpha=a_alpha,
                            zorder=3)

                # Right-triangle legs (only during calc_a phase itself)
                if phase_name == "calc_a":
                    # Horizontal leg: house_x -> pump_a_x at pump_a_y
                    ax.plot([pump_a[0], house[0]], [pump_a[1], pump_a[1]],
                            ls=":", color="#888", lw=1.5, zorder=2)
                    # Vertical leg: house_x at pump_a_y -> house_y
                    ax.plot([house[0], house[0]], [pump_a[1], house[1]],
                            ls=":", color="#888", lw=1.5, zorder=2)
                    # Right-angle mark
                    sq = 0.3
                    ax.plot([house[0] - sq, house[0] - sq, house[0]],
                            [pump_a[1], pump_a[1] + sq, pump_a[1] + sq],
                            color=ORANGE, lw=1.5, zorder=3)
                    # Leg labels
                    ax.text(4.5, 3.5, "\u0394x = 3", fontsize=12,
                            color=ORANGE, fontweight="bold", ha="center")
                    ax.text(6.5, 5.5, "\u0394y = 3", fontsize=12,
                            color=ORANGE, fontweight="bold", ha="center")

                    # Step-by-step calculation text (right side of plot)
                    calc_lines_a = [
                        ("d\u2090 = \u221a(\u0394x\u00b2 + \u0394y\u00b2)",
                         TEXT, 12),
                        ("   = \u221a(3\u00b2 + 3\u00b2)", ORANGE, 12),
                        ("   = \u221a(9 + 9)", ORANGE, 12),
                        ("   = \u221a18", ORANGE, 12),
                        (f"   \u2248 {d_a:.2f}", GREEN, 14),
                    ]
                    for ci, (ctxt, ccol, cfs) in enumerate(calc_lines_a):
                        ax.text(0.8, 9.0 - ci * 0.7, ctxt,
                                fontsize=cfs, color=ccol,
                                fontweight="bold", family="monospace",
                                zorder=8)

                # Distance label on line (post calc_a, before conclusion)
                if phase_name != "calc_a" and "conclusion" not in phases_done:
                    mid_ax = (house[0] + pump_a[0]) / 2
                    mid_ay = (house[1] + pump_a[1]) / 2
                    ax.text(mid_ax - 0.6, mid_ay + 0.3,
                            f"d\u2090\u22484.24", fontsize=12,
                            color=ACCENT, fontweight="bold",
                            bbox=dict(boxstyle="round,pad=0.2",
                                      facecolor="white", alpha=0.85,
                                      edgecolor=ACCENT, lw=1),
                            zorder=7)

            # --- Phase: calc_b (dashed line + condensed calculation) ---
            if "calc_b" in phases_done:
                if "compare" in phases_done and "conclusion" not in phases_done:
                    b_lw = 3.5
                    b_alpha = 1.0
                elif "conclusion" in phases_done:
                    b_lw = 3.5
                    b_alpha = 1.0
                else:
                    b_lw = 2.5
                    b_alpha = 0.9
                ax.plot([house[0], pump_b[0]], [house[1], pump_b[1]],
                        ls="--", color=ACCENT2, lw=b_lw, alpha=b_alpha,
                        zorder=4)

                if phase_name == "calc_b":
                    calc_lines_b = [
                        ("d\u2082 = \u221a((\u22122)\u00b2 + 2\u00b2)",
                         TEXT, 12),
                        ("   = \u221a(4 + 4)", ORANGE, 12),
                        ("   = \u221a8", ORANGE, 12),
                        (f"   \u2248 {d_b:.2f}", GREEN, 14),
                    ]
                    for ci, (ctxt, ccol, cfs) in enumerate(calc_lines_b):
                        ax.text(0.8, 9.0 - ci * 0.7, ctxt,
                                fontsize=cfs, color=ccol,
                                fontweight="bold", family="monospace",
                                zorder=8)

                # Distance label on line (post calc_b, before conclusion)
                if phase_name != "calc_b":
                    mid_bx = (house[0] + pump_b[0]) / 2
                    mid_by = (house[1] + pump_b[1]) / 2
                    ax.text(mid_bx + 0.3, mid_by + 0.3,
                            f"d\u2082\u22482.83", fontsize=12,
                            color=ACCENT2, fontweight="bold",
                            bbox=dict(boxstyle="round,pad=0.2",
                                      facecolor="white", alpha=0.85,
                                      edgecolor=ACCENT2, lw=1),
                            zorder=7)

            # --- Phase: compare ---
            if "compare" in phases_done and "conclusion" not in phases_done:
                compare_box = FancyBboxPatch(
                    (1.0, 0.3), 8.0, 1.8,
                    boxstyle="round,pad=0.25",
                    facecolor=GREEN, alpha=0.10,
                    edgecolor=GREEN, lw=2,
                    transform=ax.transData)
                ax.add_patch(compare_box)
                ax.text(5.0, 1.55,
                        f"{d_b:.2f}  <  {d_a:.2f}",
                        fontsize=20, fontweight="bold", color=GREEN,
                        ha="center", va="center", family="monospace",
                        zorder=8)
                ax.text(5.0, 0.75,
                        "Pump B is closer!",
                        fontsize=14, fontweight="bold", color=GREEN,
                        ha="center", va="center", zorder=8)

            # --- Phase: conclusion ---
            if "conclusion" in phases_done:
                ax.text(5.0, 1.8,
                        "This house belongs to\nPump B\u2019s Voronoi cell",
                        fontsize=16, fontweight="bold", color=GREEN,
                        ha="center", va="center",
                        bbox=dict(boxstyle="round,pad=0.4",
                                  facecolor=GREEN, alpha=0.10,
                                  edgecolor=GREEN, lw=2),
                        zorder=8)

            # === Bottom formula bar ===
            bar_texts = {
                "setup":      "Which pump is closest to this house?",
                "formula":    "The Euclidean distance formula",
                "calc_a":     ("d\u2090 = \u221a((6\u20133)\u00b2 + "
                               "(7\u20134)\u00b2) = \u221a18 \u2248 4.24"),
                "calc_b":     ("d\u2082 = \u221a((6\u20138)\u00b2 + "
                               "(7\u20135)\u00b2) = \u221a8 \u2248 2.83"),
                "compare":    f"{d_b:.2f} < {d_a:.2f}  \u2192  "
                              "Pump B is closer!",
                "conclusion": "Do this for every point \u2192 Voronoi diagram!",
            }
            bar_color = GREEN if phase_name in ("compare", "conclusion") \
                else ORANGE if phase_name in ("calc_a", "calc_b") \
                else TEXT
            bar_bg = GREEN if phase_name in ("compare", "conclusion") \
                else ORANGE if phase_name in ("calc_a", "calc_b", "formula") \
                else ACCENT
            fig.text(0.50, 0.05,
                     bar_texts[phase_name],
                     fontsize=14, fontweight="bold", color=bar_color,
                     ha="center", va="center", family="monospace",
                     bbox=dict(boxstyle="round,pad=0.3",
                               facecolor=bar_bg, alpha=0.10,
                               edgecolor=bar_bg, lw=2))

            frames.append(fig_to_pil(fig))
            durations.append(2500)

    save_gif(frames, durations, "perceptron_slide_voronoi_distance.gif")


def make_slide_voronoi_manhattan():
    """
    Six-phase slide teaching the Manhattan (taxicab) distance formula via the
    same house/pump scenario used in the Euclidean slide.
    Outputs: perceptron_slide_voronoi_manhattan.gif  (6 frames, 2500 ms each)
    """
    frames, durations = [], []

    # Points (same as Euclidean slide)
    house = (6, 7)
    pump_a = (3, 4)
    pump_b = (8, 5)

    # Pre-computed Manhattan distances
    # d_A = |6-3| + |7-4| = 3 + 3 = 6
    # d_B = |6-8| + |7-5| = 2 + 2 = 4
    d_a = 6
    d_b = 4

    phase_spec = [
        ("setup", 1),
        ("formula", 1),
        ("calc_a", 1),
        ("calc_b", 1),
        ("compare", 1),
        ("conclusion", 1),
    ]

    phases_done = set()
    for phase_name, n_fr in phase_spec:
        phases_done.add(phase_name)
        for fi in range(n_fr):
            fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

            # --- Title ---
            fig.text(0.5, 0.95,
                     "Manhattan Distance: Which Pump Is Closer?",
                     fontsize=28, fontweight="bold", color=TEXT,
                     ha="center")
            fig.text(0.5, 0.89,
                     "Measuring distance along grid lines (city blocks)",
                     fontsize=14, color=SUB, ha="center", style="italic")

            # === Left info panel ===
            ax_t = fig.add_axes([0.02, 0.14, 0.28, 0.72])
            ax_t.set_xlim(0, 10)
            ax_t.set_ylim(0, 10)
            ax_t.axis("off")
            bg_box = FancyBboxPatch((0.1, 0.1), 9.8, 9.8,
                                     boxstyle="round,pad=0.4",
                                     facecolor="#f8f9fa", edgecolor=ACCENT,
                                     lw=2)
            ax_t.add_patch(bg_box)

            info = [
                (9.3, "Manhattan Distance", 15, ACCENT, "bold"),
                (8.3, "Also called taxicab", 13, TEXT, "normal"),
                (7.6, "or city-block distance.", 13, TEXT, "normal"),
                (6.6, "Instead of a straight", 13, TEXT, "normal"),
                (5.9, "line, you travel only", 13, TEXT, "normal"),
                (5.2, "horizontally & vertically", 12, TEXT, "normal"),
                (4.5, "\u2014 like navigating a", 13, TEXT, "normal"),
                (3.8, "city street grid.", 13, TEXT, "normal"),
                (2.6, "Sum the absolute", 12, SUB, "normal"),
                (1.9, "differences along", 12, SUB, "normal"),
                (1.2, "each axis.", 12, SUB, "normal"),
            ]
            for yp, txt, fs, col, fw in info:
                ax_t.text(5, yp, txt, fontsize=fs, color=col,
                          ha="center", fontweight=fw)

            # === Right: coordinate plot ===
            ax = fig.add_axes([0.35, 0.14, 0.60, 0.72])
            ax.set_xlim(0, 10)
            ax.set_ylim(0, 10)
            ax.set_aspect("equal")
            ax.grid(True, color="#ddd", ls="--", lw=0.5)
            ax.set_xlabel("x", fontsize=13, fontweight="bold")
            ax.set_ylabel("y", fontsize=13, fontweight="bold")
            ax.set_xticks(range(11))
            ax.set_yticks(range(11))
            for spine in ax.spines.values():
                spine.set_color("#999")
                spine.set_linewidth(1)

            # --- Always draw house + pumps ---
            ax.plot(*house, marker="*", color=PURPLE, markersize=22,
                    zorder=10, markeredgecolor="white", markeredgewidth=0.5)
            ax.text(house[0] + 0.35, house[1] + 0.4,
                    f"House ({house[0]}, {house[1]})",
                    fontsize=11, color=PURPLE, fontweight="bold", zorder=10)

            ax.plot(*pump_a, "o", color="black", markersize=10, zorder=10)
            ax.text(pump_a[0] - 0.3, pump_a[1] - 0.7,
                    f"Pump A ({pump_a[0]}, {pump_a[1]})",
                    fontsize=11, color=ACCENT, fontweight="bold",
                    ha="center", zorder=10)

            ax.plot(*pump_b, "o", color="black", markersize=10, zorder=10)
            ax.text(pump_b[0] + 0.35, pump_b[1] - 0.6,
                    f"Pump B ({pump_b[0]}, {pump_b[1]})",
                    fontsize=11, color=ACCENT2, fontweight="bold", zorder=10)

            # --- Phase: formula ---
            if "formula" in phases_done and "conclusion" not in phases_done:
                formula_box = FancyBboxPatch(
                    (3.0, 8.5), 6.5, 1.0,
                    boxstyle="round,pad=0.25",
                    facecolor=ORANGE, alpha=0.10,
                    edgecolor=ORANGE, lw=2,
                    transform=ax.transData)
                ax.add_patch(formula_box)
                ax.text(6.25, 9.0,
                        "d = |x\u2082\u2013x\u2081| + |y\u2082\u2013y\u2081|",
                        fontsize=15, fontweight="bold", color=ORANGE,
                        ha="center", va="center", family="monospace",
                        zorder=8)

            # --- Phase: calc_a  (L-shaped blue path + calculation) ---
            if "calc_a" in phases_done:
                if "compare" in phases_done:
                    a_lw = 1.5
                    a_alpha = 0.35
                else:
                    a_lw = 2.5
                    a_alpha = 0.9
                if "conclusion" not in phases_done:
                    # Horizontal segment: house -> pump_a x at house y
                    ax.plot([house[0], pump_a[0]], [house[1], house[1]],
                            ls="--", color=ACCENT, lw=a_lw, alpha=a_alpha,
                            zorder=3)
                    # Vertical segment: pump_a x from house y -> pump_a y
                    ax.plot([pump_a[0], pump_a[0]], [house[1], pump_a[1]],
                            ls="--", color=ACCENT, lw=a_lw, alpha=a_alpha,
                            zorder=3)

                if phase_name == "calc_a":
                    # Leg labels
                    ax.text(4.5, 7.5, "|Δx| = 3", fontsize=12,
                            color=ORANGE, fontweight="bold", ha="center")
                    ax.text(2.3, 5.5, "|Δy| = 3", fontsize=12,
                            color=ORANGE, fontweight="bold", ha="center")

                    # Step-by-step calculation
                    calc_lines_a = [
                        ("d\u2090 = |Δx| + |Δy|", TEXT, 12),
                        ("   = |6−3| + |7−4|", ORANGE, 12),
                        ("   = 3 + 3", ORANGE, 12),
                        (f"   = {d_a}", GREEN, 14),
                    ]
                    for ci, (ctxt, ccol, cfs) in enumerate(calc_lines_a):
                        ax.text(6.5, 3.0 - ci * 0.7, ctxt,
                                fontsize=cfs, color=ccol,
                                fontweight="bold", family="monospace",
                                zorder=8)

                # Distance label (post calc_a, before conclusion)
                if phase_name != "calc_a" and "conclusion" not in phases_done:
                    ax.text(3.8, 6.0,
                            f"d\u2090 = {d_a}", fontsize=12,
                            color=ACCENT, fontweight="bold",
                            bbox=dict(boxstyle="round,pad=0.2",
                                      facecolor="white", alpha=0.85,
                                      edgecolor=ACCENT, lw=1),
                            zorder=7)

            # --- Phase: calc_b (L-shaped red path + condensed calculation) ---
            if "calc_b" in phases_done:
                if "compare" in phases_done:
                    b_lw = 3.5
                    b_alpha = 1.0
                else:
                    b_lw = 2.5
                    b_alpha = 0.9
                # Horizontal segment: house -> pump_b x at house y
                ax.plot([house[0], pump_b[0]], [house[1], house[1]],
                        ls="--", color=ACCENT2, lw=b_lw, alpha=b_alpha,
                        zorder=4)
                # Vertical segment: pump_b x from house y -> pump_b y
                ax.plot([pump_b[0], pump_b[0]], [house[1], pump_b[1]],
                        ls="--", color=ACCENT2, lw=b_lw, alpha=b_alpha,
                        zorder=4)

                if phase_name == "calc_b":
                    calc_lines_b = [
                        ("d\u2082 = |6−8| + |7−5|", TEXT, 12),
                        ("   = 2 + 2", ORANGE, 12),
                        (f"   = {d_b}", GREEN, 14),
                    ]
                    for ci, (ctxt, ccol, cfs) in enumerate(calc_lines_b):
                        ax.text(6.5, 3.0 - ci * 0.7, ctxt,
                                fontsize=cfs, color=ccol,
                                fontweight="bold", family="monospace",
                                zorder=8)

                # Distance label (post calc_b, before conclusion)
                if phase_name != "calc_b":
                    ax.text(8.3, 6.3,
                            f"d\u2082 = {d_b}", fontsize=12,
                            color=ACCENT2, fontweight="bold",
                            bbox=dict(boxstyle="round,pad=0.2",
                                      facecolor="white", alpha=0.85,
                                      edgecolor=ACCENT2, lw=1),
                            zorder=7)

            # --- Phase: compare ---
            if "compare" in phases_done and "conclusion" not in phases_done:
                compare_box = FancyBboxPatch(
                    (1.0, 0.3), 8.0, 1.8,
                    boxstyle="round,pad=0.25",
                    facecolor=GREEN, alpha=0.10,
                    edgecolor=GREEN, lw=2,
                    transform=ax.transData)
                ax.add_patch(compare_box)
                ax.text(5.0, 1.55,
                        f"{d_b}  <  {d_a}",
                        fontsize=20, fontweight="bold", color=GREEN,
                        ha="center", va="center", family="monospace",
                        zorder=8)
                ax.text(5.0, 0.75,
                        "Pump B is closer!",
                        fontsize=14, fontweight="bold", color=GREEN,
                        ha="center", va="center", zorder=8)

            # --- Phase: conclusion ---
            if "conclusion" in phases_done:
                ax.text(5.0, 1.8,
                        "Manhattan distance follows a grid\n"
                        "\u2014 like city blocks!",
                        fontsize=16, fontweight="bold", color=GREEN,
                        ha="center", va="center",
                        bbox=dict(boxstyle="round,pad=0.4",
                                  facecolor=GREEN, alpha=0.10,
                                  edgecolor=GREEN, lw=2),
                        zorder=8)

            # === Bottom formula bar ===
            bar_texts = {
                "setup":      "Manhattan distance: only horizontal "
                              "& vertical steps",
                "formula":    "The Manhattan distance formula",
                "calc_a":     "d\u2090 = |6\u22123| + |7\u22124| "
                              "= 3 + 3 = 6",
                "calc_b":     "d\u2082 = |6\u22128| + |7\u22125| "
                              "= 2 + 2 = 4",
                "compare":    f"{d_b} < {d_a}  \u2192  "
                              "Pump B is closer!",
                "conclusion": "Different formula, but same idea "
                              "\u2192 assign to nearest!",
            }
            bar_color = GREEN if phase_name in ("compare", "conclusion") \
                else ORANGE if phase_name in ("calc_a", "calc_b") \
                else TEXT
            bar_bg = GREEN if phase_name in ("compare", "conclusion") \
                else ORANGE if phase_name in ("calc_a", "calc_b", "formula") \
                else ACCENT
            fig.text(0.50, 0.05,
                     bar_texts[phase_name],
                     fontsize=14, fontweight="bold", color=bar_color,
                     ha="center", va="center", family="monospace",
                     bbox=dict(boxstyle="round,pad=0.3",
                               facecolor=bar_bg, alpha=0.10,
                               edgecolor=bar_bg, lw=2))

            frames.append(fig_to_pil(fig))
            durations.append(2500)

    save_gif(frames, durations, "perceptron_slide_voronoi_manhattan.gif")


# =====================================================================
# Shared data: 7x9 binary digit templates for NN digit slides
# Each pattern is a list of 9 rows, each row a list of 7 values (0 or 1)
# =====================================================================
DIGIT_PATTERNS = {
    0: [
        [0,1,1,1,1,1,0],
        [1,1,0,0,0,1,1],
        [1,1,0,0,0,1,1],
        [1,1,0,0,0,1,1],
        [1,1,0,0,0,1,1],
        [1,1,0,0,0,1,1],
        [1,1,0,0,0,1,1],
        [1,1,0,0,0,1,1],
        [0,1,1,1,1,1,0],
    ],
    1: [
        [0,0,0,1,1,0,0],
        [0,0,1,1,1,0,0],
        [0,1,0,1,1,0,0],
        [0,0,0,1,1,0,0],
        [0,0,0,1,1,0,0],
        [0,0,0,1,1,0,0],
        [0,0,0,1,1,0,0],
        [0,0,0,1,1,0,0],
        [0,1,1,1,1,1,0],
    ],
    2: [
        [0,1,1,1,1,1,0],
        [1,1,0,0,0,1,1],
        [0,0,0,0,0,1,1],
        [0,0,0,0,1,1,0],
        [0,0,0,1,1,0,0],
        [0,0,1,1,0,0,0],
        [0,1,1,0,0,0,0],
        [1,1,0,0,0,0,0],
        [1,1,1,1,1,1,1],
    ],
    3: [
        [0,1,1,1,1,1,0],
        [1,1,0,0,0,1,1],
        [0,0,0,0,0,1,1],
        [0,0,0,0,1,1,0],
        [0,0,1,1,1,0,0],
        [0,0,0,0,1,1,0],
        [0,0,0,0,0,1,1],
        [1,1,0,0,0,1,1],
        [0,1,1,1,1,1,0],
    ],
    4: [
        [0,0,0,0,1,1,0],
        [0,0,0,1,1,1,0],
        [0,0,1,0,1,1,0],
        [0,1,0,0,1,1,0],
        [1,0,0,0,1,1,0],
        [1,1,1,1,1,1,1],
        [0,0,0,0,1,1,0],
        [0,0,0,0,1,1,0],
        [0,0,0,0,1,1,0],
    ],
    5: [
        [1,1,1,1,1,1,1],
        [1,1,0,0,0,0,0],
        [1,1,0,0,0,0,0],
        [1,1,1,1,1,1,0],
        [0,0,0,0,0,1,1],
        [0,0,0,0,0,1,1],
        [0,0,0,0,0,1,1],
        [1,1,0,0,0,1,1],
        [0,1,1,1,1,1,0],
    ],
    6: [
        [0,1,1,1,1,1,0],
        [1,1,0,0,0,1,1],
        [1,1,0,0,0,0,0],
        [1,1,1,1,1,1,0],
        [1,1,0,0,0,1,1],
        [1,1,0,0,0,1,1],
        [1,1,0,0,0,1,1],
        [1,1,0,0,0,1,1],
        [0,1,1,1,1,1,0],
    ],
    7: [
        [1,1,1,1,1,1,1],
        [0,0,0,0,0,1,1],
        [0,0,0,0,1,1,0],
        [0,0,0,0,1,1,0],
        [0,0,0,1,1,0,0],
        [0,0,0,1,1,0,0],
        [0,0,1,1,0,0,0],
        [0,0,1,1,0,0,0],
        [0,0,1,1,0,0,0],
    ],
    8: [
        [0,1,1,1,1,1,0],
        [1,1,0,0,0,1,1],
        [1,1,0,0,0,1,1],
        [0,1,1,1,1,1,0],
        [1,1,0,0,0,1,1],
        [1,1,0,0,0,1,1],
        [1,1,0,0,0,1,1],
        [1,1,0,0,0,1,1],
        [0,1,1,1,1,1,0],
    ],
    9: [
        [0,1,1,1,1,1,0],
        [1,1,0,0,0,1,1],
        [1,1,0,0,0,1,1],
        [1,1,0,0,0,1,1],
        [0,1,1,1,1,1,1],
        [0,0,0,0,0,1,1],
        [0,0,0,0,0,1,1],
        [1,1,0,0,0,1,1],
        [0,1,1,1,1,1,0],
    ],
}

# Noisy "8" — differs from stored 8 in exactly 3 pixels
# Flips: (6,3) 0→1, (7,3) 0→1, (8,5) 1→0
UNKNOWN_DIGIT = [
    [0,1,1,1,1,1,0],
    [1,1,0,0,0,1,1],
    [1,1,0,0,0,1,1],
    [0,1,1,1,1,1,0],
    [1,1,0,0,0,1,1],
    [1,1,0,0,0,1,1],
    [1,1,0,1,0,1,1],  # (6,3): 0→1
    [1,1,0,1,0,1,1],  # (7,3): 0→1
    [0,1,1,1,1,0,0],  # (8,5): 1→0
]


def _digit_distance(a, b):
    """Count number of differing pixels between two 9x7 patterns."""
    count = 0
    for r in range(9):
        for c in range(7):
            if a[r][c] != b[r][c]:
                count += 1
    return count


def _digit_diff_positions(a, b):
    """Return list of (row, col) positions where patterns differ."""
    diffs = []
    for r in range(9):
        for c in range(7):
            if a[r][c] != b[r][c]:
                diffs.append((r, c))
    return diffs


def draw_digit_grid(ax, pattern, x0, y0, cell_size,
                    show_values=False, highlight_diffs=None,
                    border_color=None):
    """Draw a 7x9 digit grid on axes at (x0, y0) with given cell_size."""
    rows, cols = 9, 7
    w = cols * cell_size
    h = rows * cell_size
    highlight_set = set(highlight_diffs) if highlight_diffs else set()

    for r in range(rows):
        for c in range(cols):
            cx = x0 + c * cell_size
            cy = y0 + (rows - 1 - r) * cell_size  # top row first
            val = pattern[r][c]

            if (r, c) in highlight_set:
                fc = ORANGE
            elif val == 1:
                fc = "#222"
            else:
                fc = "white"

            rect = plt.Rectangle((cx, cy), cell_size, cell_size,
                                 facecolor=fc, edgecolor="#ccc",
                                 linewidth=0.5, zorder=3)
            ax.add_patch(rect)

            if show_values:
                txt_color = "white" if (val == 1 and (r, c) not in highlight_set) else "#333"
                ax.text(cx + cell_size / 2, cy + cell_size / 2,
                        str(val), fontsize=max(6, cell_size * 7),
                        ha="center", va="center", color=txt_color,
                        fontweight="bold", zorder=4)

    if border_color:
        border = plt.Rectangle((x0, y0), w, h,
                                facecolor="none", edgecolor=border_color,
                                linewidth=3, zorder=5)
        ax.add_patch(border)

    return w, h


def draw_digit_thumbnail(ax, pattern, x0, y0, size, label=None,
                         border_color=None):
    """Draw a small digit thumbnail. size = total width."""
    cell = size / 7
    draw_digit_grid(ax, pattern, x0, y0, cell, border_color=border_color)
    if label is not None:
        ax.text(x0 + size / 2, y0 - cell * 0.8, str(label),
                fontsize=11, ha="center", va="top", color=TEXT,
                fontweight="bold", zorder=5)


# =====================================================================
# SLIDE NN-1: Digit images as vectors
# =====================================================================
def make_slide_nn_digits_grid():
    frames, durations = [], []

    phase_spec = [
        ("show_digit",  1),
        ("show_values", 1),
        ("vectorize",   1),
        ("multiple",    1),
    ]

    bottom_texts = {
        "show_digit":  "A 7×9 image: each pixel is 0 (white) or 1 (black)",
        "show_values": "7 × 9 = 63 pixels — each one a number",
        "vectorize":   "Flatten row-by-row → a 63-dimensional vector",
        "multiple":    "Each image = a point in 63-dimensional space",
    }

    def make_base(phase_name):
        fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)
        fig.text(0.5, 0.95, "Images as Vectors",
                 fontsize=32, fontweight="bold", color=TEXT, ha="center")
        fig.text(0.5, 0.89,
                 "How a 7×9 pixel image becomes a point in 63-D space",
                 fontsize=15, color=SUB, ha="center", style="italic")

        # Left info panel
        ax_t = fig.add_axes([0.02, 0.04, 0.28, 0.78])
        ax_t.set_xlim(0, 10); ax_t.set_ylim(0, 10); ax_t.axis("off")
        bg_box = FancyBboxPatch((0.1, 0.1), 9.8, 9.8,
                                 boxstyle="round,pad=0.4",
                                 facecolor="#f8f9fa", edgecolor=ACCENT,
                                 lw=2)
        ax_t.add_patch(bg_box)
        info = [
            (9.0, "Images as Vectors", 16, ACCENT, "bold"),
            (7.8, "A 7×9 grid of pixels", 12, TEXT, "normal"),
            (7.0, "Each pixel is 0 or 1", 12, TEXT, "normal"),
            (6.2, "(white or black)", 11, SUB, "normal"),
            (5.0, "Flatten row-by-row", 12, TEXT, "normal"),
            (4.2, "→ 63-number vector", 12, ACCENT2, "bold"),
            (3.0, "That vector is a point", 12, TEXT, "normal"),
            (2.2, "in 63-dimensional space!", 12, ORANGE, "bold"),
        ]
        for yp, txt, fs, col, fw in info:
            ax_t.text(5, yp, txt, fontsize=fs, color=col, ha="center",
                      fontweight=fw)

        # Bottom bar
        fig.text(0.65, 0.05, bottom_texts[phase_name],
                 fontsize=15, fontweight="bold", color=TEXT, ha="center",
                 bbox=dict(boxstyle="round,pad=0.3", facecolor=ACCENT,
                           alpha=0.08))
        return fig

    phases_done = set()
    for phase_name, n_fr in phase_spec:
        phases_done.add(phase_name)
        for fi in range(n_fr):
            fig = make_base(phase_name)

            if phase_name == "show_digit":
                ax = fig.add_axes([0.35, 0.14, 0.60, 0.70])
                ax.set_xlim(-0.5, 8); ax.set_ylim(-1, 10.5); ax.axis("off")
                cell = 1.0
                draw_digit_grid(ax, DIGIT_PATTERNS[3], 0.5, 0.5, cell)
                ax.text(4.0, 10.0, 'Digit "3"', fontsize=20,
                        fontweight="bold", color=ACCENT, ha="center")

            elif phase_name == "show_values":
                ax = fig.add_axes([0.35, 0.14, 0.60, 0.70])
                ax.set_xlim(-0.5, 8); ax.set_ylim(-1, 10.5); ax.axis("off")
                cell = 1.0
                draw_digit_grid(ax, DIGIT_PATTERNS[3], 0.5, 0.5, cell,
                                show_values=True)
                ax.text(4.0, 10.0, 'Each cell = 0 or 1', fontsize=18,
                        fontweight="bold", color=ACCENT, ha="center")

            elif phase_name == "vectorize":
                ax = fig.add_axes([0.33, 0.14, 0.63, 0.70])
                ax.set_xlim(-0.5, 18); ax.set_ylim(-1, 10.5); ax.axis("off")
                # Small grid on left
                cell = 0.7
                draw_digit_grid(ax, DIGIT_PATTERNS[3], 0, 0.5, cell)
                # Arrow
                ax.annotate("", xy=(7.5, 4.5), xytext=(5.5, 4.5),
                            arrowprops=dict(arrowstyle="-|>", color=ACCENT,
                                            lw=3, mutation_scale=20))
                ax.text(6.5, 5.2, "flatten", fontsize=12, color=ACCENT,
                        ha="center", fontweight="bold")
                # Vector notation
                vec = []
                for r in range(9):
                    for c in range(7):
                        vec.append(str(DIGIT_PATTERNS[3][r][c]))
                vec_display = "[" + ",".join(vec[:7]) + ",\n " + \
                              ",".join(vec[7:14]) + ",\n " + \
                              ",".join(vec[14:21]) + ",\n  ...\n " + \
                              ",".join(vec[-7:]) + "]"
                ax.text(8.5, 7.5, "x =", fontsize=16, color=TEXT,
                        fontweight="bold", family="monospace")
                ax.text(10.0, 7.5, vec_display, fontsize=9, color=TEXT,
                        family="monospace", va="top",
                        bbox=dict(boxstyle="round,pad=0.3",
                                  facecolor="#f0f0f0", edgecolor="#ccc"))
                ax.text(13, 1.5, "63 numbers!", fontsize=16, color=ORANGE,
                        fontweight="bold", ha="center")

            elif phase_name == "multiple":
                ax = fig.add_axes([0.33, 0.14, 0.63, 0.70])
                ax.set_xlim(-1, 22); ax.set_ylim(-2, 10); ax.axis("off")
                digits_show = [3, 8, 2]
                labels = ['"3"', '"8"', '"2"']
                for i, (d, lab) in enumerate(zip(digits_show, labels)):
                    xoff = i * 7
                    cell = 0.55
                    draw_digit_grid(ax, DIGIT_PATTERNS[d], xoff, 2.5, cell)
                    ax.text(xoff + 7 * cell / 2, 2.0, lab, fontsize=14,
                            ha="center", color=ACCENT, fontweight="bold")
                    ax.text(xoff + 7 * cell / 2, 1.0,
                            f"x ∈ ℝ⁶³", fontsize=11,
                            ha="center", color=SUB, family="monospace")
                ax.text(10.5, 8.5,
                        "Every digit image becomes\na point in 63-D space",
                        fontsize=18, fontweight="bold", color=TEXT,
                        ha="center")

            frames.append(fig_to_pil(fig))
            durations.append(2500)

    save_gif(frames, durations, "perceptron_slide_nn_digits_grid.gif")


# =====================================================================
# SLIDE NN-2: NN digit gallery and recognition
# =====================================================================
def make_slide_nn_digits_gallery():
    frames, durations = [], []

    phase_spec = [
        ("gallery",  1),
        ("unknown",  1),
        ("compare",  1),
        ("predict",  1),
    ]

    bottom_texts = {
        "gallery": "We know what each digit looks like — 10 reference patterns",
        "unknown": "A new image arrives — which digit is it?",
        "compare": "Compare by counting pixel differences (= distance)",
        "predict": "Closest match wins → predict the digit!",
    }

    def make_base(phase_name):
        fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)
        fig.text(0.5, 0.95, "Nearest Neighbor Classification",
                 fontsize=32, fontweight="bold", color=TEXT, ha="center")
        fig.text(0.5, 0.89,
                 "Find the closest stored pattern to classify a new image",
                 fontsize=15, color=SUB, ha="center", style="italic")

        # Left info panel
        ax_t = fig.add_axes([0.02, 0.04, 0.28, 0.78])
        ax_t.set_xlim(0, 10); ax_t.set_ylim(0, 10); ax_t.axis("off")
        bg_box = FancyBboxPatch((0.1, 0.1), 9.8, 9.8,
                                 boxstyle="round,pad=0.4",
                                 facecolor="#f8f9fa", edgecolor=ACCENT,
                                 lw=2)
        ax_t.add_patch(bg_box)
        info = [
            (9.0, "Nearest Neighbor", 16, ACCENT, "bold"),
            (7.8, "Store reference patterns", 12, TEXT, "normal"),
            (7.0, "for each digit (0–9)", 12, TEXT, "normal"),
            (5.8, "New image arrives:", 12, TEXT, "normal"),
            (5.0, "Compare to every", 12, TEXT, "normal"),
            (4.2, "stored pattern", 12, TEXT, "normal"),
            (3.0, "Pick the closest one", 12, ACCENT2, "bold"),
            (2.2, "→ that's our prediction!", 12, ORANGE, "bold"),
        ]
        for yp, txt, fs, col, fw in info:
            ax_t.text(5, yp, txt, fontsize=fs, color=col, ha="center",
                      fontweight=fw)

        # Bottom bar
        fig.text(0.65, 0.05, bottom_texts[phase_name],
                 fontsize=15, fontweight="bold", color=TEXT, ha="center",
                 bbox=dict(boxstyle="round,pad=0.3", facecolor=ACCENT,
                           alpha=0.08))
        return fig

    def draw_gallery(ax, y_top):
        """Draw 10 digit thumbnails in 2 rows of 5."""
        thumb_size = 1.6
        gap = 0.6
        row_gap = 1.8
        total_w = 5 * thumb_size + 4 * gap
        x_start = (16 - total_w) / 2 - 3  # center in axes
        for d in range(10):
            row = d // 5
            col = d % 5
            x = x_start + col * (thumb_size + gap)
            y = y_top - row * (thumb_size * 9 / 7 + row_gap)
            draw_digit_thumbnail(ax, DIGIT_PATTERNS[d], x, y,
                                 thumb_size, label=str(d))

    dist_8 = _digit_distance(UNKNOWN_DIGIT, DIGIT_PATTERNS[8])
    dist_3 = _digit_distance(UNKNOWN_DIGIT, DIGIT_PATTERNS[3])
    diffs_8 = _digit_diff_positions(UNKNOWN_DIGIT, DIGIT_PATTERNS[8])
    diffs_3 = _digit_diff_positions(UNKNOWN_DIGIT, DIGIT_PATTERNS[3])

    phases_done = set()
    for phase_name, n_fr in phase_spec:
        phases_done.add(phase_name)
        for fi in range(n_fr):
            fig = make_base(phase_name)

            if phase_name == "gallery":
                ax = fig.add_axes([0.33, 0.14, 0.63, 0.70])
                ax.set_xlim(-1, 14); ax.set_ylim(-3.5, 10); ax.axis("off")
                ax.text(6.5, 9.5, "Training data: stored digit patterns",
                        fontsize=16, fontweight="bold", color=TEXT,
                        ha="center")
                draw_gallery(ax, 6.5)

            elif phase_name == "unknown":
                ax = fig.add_axes([0.33, 0.14, 0.63, 0.70])
                ax.set_xlim(-1, 14); ax.set_ylim(-5.5, 10); ax.axis("off")
                ax.text(6.5, 9.5, "Training data: stored digit patterns",
                        fontsize=14, fontweight="bold", color=SUB,
                        ha="center")
                draw_gallery(ax, 6.5)
                # Unknown digit below
                cell = 0.6
                ux, uy = 4.0, -5.0
                draw_digit_grid(ax, UNKNOWN_DIGIT, ux, uy, cell,
                                border_color=ORANGE)
                ax.text(ux + 7 * cell / 2, uy + 9 * cell + 0.4, "?",
                        fontsize=28, fontweight="bold", color=ORANGE,
                        ha="center")
                ax.text(ux + 7 * cell / 2, uy - 0.6,
                        "New image — which digit?",
                        fontsize=13, color=ORANGE, ha="center",
                        fontweight="bold")

            elif phase_name == "compare":
                ax = fig.add_axes([0.33, 0.14, 0.63, 0.70])
                ax.set_xlim(-1, 18); ax.set_ylim(-2, 9); ax.axis("off")
                cell = 0.55
                # Unknown on left
                ux, uy = 0, 1.0
                draw_digit_grid(ax, UNKNOWN_DIGIT, ux, uy, cell,
                                border_color=ORANGE)
                ax.text(ux + 7 * cell / 2, uy + 9 * cell + 0.4,
                        "Unknown", fontsize=13, fontweight="bold",
                        color=ORANGE, ha="center")

                # vs stored "8" (highlighting diffs)
                sx8, sy8 = 5.5, 1.0
                draw_digit_grid(ax, DIGIT_PATTERNS[8], sx8, sy8, cell,
                                highlight_diffs=diffs_8, border_color=GREEN)
                ax.text(sx8 + 7 * cell / 2, sy8 + 9 * cell + 0.4,
                        'Stored "8"', fontsize=13, fontweight="bold",
                        color=GREEN, ha="center")
                ax.text(sx8 + 7 * cell / 2, sy8 - 0.6,
                        f"vs 8: {dist_8} pixels differ",
                        fontsize=12, color=GREEN, ha="center",
                        fontweight="bold")

                # vs stored "3" (highlighting diffs)
                sx3, sy3 = 11.0, 1.0
                draw_digit_grid(ax, DIGIT_PATTERNS[3], sx3, sy3, cell,
                                highlight_diffs=diffs_3, border_color=ACCENT2)
                ax.text(sx3 + 7 * cell / 2, sy3 + 9 * cell + 0.4,
                        'Stored "3"', fontsize=13, fontweight="bold",
                        color=ACCENT2, ha="center")
                ax.text(sx3 + 7 * cell / 2, sy3 - 0.6,
                        f"vs 3: {dist_3} pixels differ",
                        fontsize=12, color=ACCENT2, ha="center",
                        fontweight="bold")

                # "vs" arrows
                ax.text(3.5, 4.5, "vs", fontsize=16, color=TEXT,
                        ha="center", fontweight="bold")
                ax.text(9.0, 4.5, "vs", fontsize=16, color=TEXT,
                        ha="center", fontweight="bold")

            elif phase_name == "predict":
                ax = fig.add_axes([0.33, 0.14, 0.63, 0.70])
                ax.set_xlim(-1, 16); ax.set_ylim(-2, 9); ax.axis("off")
                cell = 0.65
                # Unknown
                ux, uy = 1.0, 1.0
                draw_digit_grid(ax, UNKNOWN_DIGIT, ux, uy, cell,
                                border_color=ORANGE)
                ax.text(ux + 7 * cell / 2, uy - 0.6,
                        "Unknown", fontsize=13, color=ORANGE,
                        ha="center", fontweight="bold")
                # ≈
                ax.text(6.5, 4.5, "≈", fontsize=40, color=GREEN,
                        ha="center", va="center", fontweight="bold")
                # Stored 8
                sx, sy = 8.0, 1.0
                draw_digit_grid(ax, DIGIT_PATTERNS[8], sx, sy, cell,
                                border_color=GREEN)
                ax.text(sx + 7 * cell / 2, sy - 0.6,
                        'Stored "8"', fontsize=13, color=GREEN,
                        ha="center", fontweight="bold")
                # Prediction box
                pred_box = FancyBboxPatch(
                    (2.0, 7.5), 12.0, 1.5,
                    boxstyle="round,pad=0.3",
                    facecolor=GREEN, alpha=0.15, edgecolor=GREEN,
                    lw=3, transform=ax.transData)
                ax.add_patch(pred_box)
                ax.text(8.0, 8.25,
                        "Nearest neighbor: 8  →  Prediction = 8!",
                        fontsize=18, fontweight="bold", color=GREEN,
                        ha="center", va="center")

            frames.append(fig_to_pil(fig))
            durations.append(2500)

    save_gif(frames, durations, "perceptron_slide_nn_digits_gallery.gif")


# =====================================================================
# SLIDE NN-3: NN pipeline summary
# =====================================================================
def make_slide_nn_digits_summary():
    frames, durations = [], []

    phase_spec = [
        ("pipeline",    1),
        ("why_works",   1),
        ("limitations", 1),
    ]

    bottom_texts = {
        "pipeline":    "The full pipeline: image → vector → nearest neighbor → label",
        "why_works":   "Simple but powerful — and it really works!",
        "limitations": "Simple nearest neighbor → foundation for more advanced methods",
    }

    def make_base(phase_name):
        fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)
        fig.text(0.5, 0.95, "Putting It All Together",
                 fontsize=32, fontweight="bold", color=TEXT, ha="center")
        fig.text(0.5, 0.89,
                 "From pixel grid to digit prediction — the full pipeline",
                 fontsize=15, color=SUB, ha="center", style="italic")

        # Left info panel
        ax_t = fig.add_axes([0.02, 0.04, 0.28, 0.78])
        ax_t.set_xlim(0, 10); ax_t.set_ylim(0, 10); ax_t.axis("off")
        bg_box = FancyBboxPatch((0.1, 0.1), 9.8, 9.8,
                                 boxstyle="round,pad=0.4",
                                 facecolor="#f8f9fa", edgecolor=ACCENT,
                                 lw=2)
        ax_t.add_patch(bg_box)
        info = [
            (9.0, "Putting It Together", 16, ACCENT, "bold"),
            (7.8, "1. Image → 63-D vector", 12, TEXT, "normal"),
            (7.0, "2. Compare to all stored", 12, TEXT, "normal"),
            (6.2, "   digit patterns", 12, TEXT, "normal"),
            (5.2, "3. Find closest match", 12, ACCENT2, "bold"),
            (4.2, "4. Predict its label", 12, ORANGE, "bold"),
            (2.8, "This is 1-NN", 13, SUB, "normal"),
            (2.0, "(one nearest neighbor)", 11, SUB, "normal"),
            (1.0, "Extends to k-NN!", 13, PURPLE, "bold"),
        ]
        for yp, txt, fs, col, fw in info:
            ax_t.text(5, yp, txt, fontsize=fs, color=col, ha="center",
                      fontweight=fw)

        # Bottom bar
        fig.text(0.65, 0.05, bottom_texts[phase_name],
                 fontsize=15, fontweight="bold", color=TEXT, ha="center",
                 bbox=dict(boxstyle="round,pad=0.3", facecolor=ACCENT,
                           alpha=0.08))
        return fig

    def draw_pipeline_box(ax, x, y, w, h, label, color, sublabel=None):
        box = FancyBboxPatch((x, y), w, h,
                              boxstyle="round,pad=0.2",
                              facecolor=color, alpha=0.12,
                              edgecolor=color, lw=2.5,
                              transform=ax.transData)
        ax.add_patch(box)
        ax.text(x + w / 2, y + h / 2 + (0.2 if sublabel else 0),
                label, fontsize=13, fontweight="bold", color=color,
                ha="center", va="center")
        if sublabel:
            ax.text(x + w / 2, y + h / 2 - 0.4,
                    sublabel, fontsize=9, color=SUB,
                    ha="center", va="center")

    phases_done = set()
    for phase_name, n_fr in phase_spec:
        phases_done.add(phase_name)
        for fi in range(n_fr):
            fig = make_base(phase_name)

            if phase_name == "pipeline":
                ax = fig.add_axes([0.33, 0.14, 0.63, 0.70])
                ax.set_xlim(-1, 18); ax.set_ylim(-1, 8); ax.axis("off")

                # Pipeline boxes
                bw, bh = 3.2, 2.0
                boxes = [
                    (0.0, 3.0, "7×9 Image", ACCENT, "grid of pixels"),
                    (4.5, 3.0, "63-D Vector", ACCENT2, "flatten row-by-row"),
                    (9.0, 3.0, "Find Nearest\nNeighbor", ORANGE, "compare distances"),
                    (13.5, 3.0, "Prediction!", GREEN, "closest label"),
                ]
                for bx, by, lab, col, sub in boxes:
                    draw_pipeline_box(ax, bx, by, bw, bh, lab, col, sub)

                # Arrows between boxes
                for i in range(3):
                    x_from = boxes[i][0] + bw + 0.1
                    x_to = boxes[i + 1][0] - 0.1
                    ax.annotate("", xy=(x_to, 4.0),
                                xytext=(x_from, 4.0),
                                arrowprops=dict(arrowstyle="-|>",
                                                color=TEXT, lw=2.5,
                                                mutation_scale=18))

                ax.text(8.5, 7.0, "The Full Pipeline",
                        fontsize=20, fontweight="bold", color=TEXT,
                        ha="center")

            elif phase_name == "why_works":
                ax = fig.add_axes([0.33, 0.14, 0.63, 0.70])
                ax.set_xlim(-1, 18); ax.set_ylim(-2, 9); ax.axis("off")

                ax.text(8.5, 8.0, "It Really Works!",
                        fontsize=20, fontweight="bold", color=GREEN,
                        ha="center")

                # 3 correct predictions
                examples = [(3, 3), (0, 0), (7, 7)]
                cell = 0.35
                for i, (test_d, pred_d) in enumerate(examples):
                    xoff = i * 5.5 + 0.5
                    # "Input"
                    draw_digit_grid(ax, DIGIT_PATTERNS[test_d],
                                    xoff, 3.0, cell)
                    ax.text(xoff + 7 * cell / 2, 2.5, "?",
                            fontsize=14, color=ORANGE, ha="center",
                            fontweight="bold")
                    # Arrow
                    ax.annotate("", xy=(xoff + 7 * cell + 0.8, 4.5),
                                xytext=(xoff + 7 * cell + 0.1, 4.5),
                                arrowprops=dict(arrowstyle="-|>",
                                                color=GREEN, lw=2))
                    # Prediction label
                    ax.text(xoff + 7 * cell + 1.2, 4.5,
                            f"= {pred_d}  ✓",
                            fontsize=16, color=GREEN, fontweight="bold",
                            va="center")

                # 1 wrong prediction (messy 9 → 4)
                ax.text(8.5, 1.2,
                        "Works well when digit patterns are distinct!",
                        fontsize=14, color=TEXT, ha="center",
                        fontweight="bold",
                        bbox=dict(boxstyle="round,pad=0.3",
                                  facecolor=GREEN, alpha=0.1))

            elif phase_name == "limitations":
                ax = fig.add_axes([0.33, 0.14, 0.63, 0.70])
                ax.set_xlim(-1, 18); ax.set_ylim(-2, 9); ax.axis("off")

                ax.text(8.5, 8.0, "Limitations & Next Steps",
                        fontsize=20, fontweight="bold", color=PURPLE,
                        ha="center")

                notes = [
                    (6.5, "More training data = better accuracy",
                     GREEN, "●"),
                    (5.2, "Sensitive to noise and distortions",
                     ORANGE, "●"),
                    (3.9, "Slow for large datasets (must compare all)",
                     ACCENT2, "●"),
                    (2.2, "→ Foundation for more advanced methods (k-NN, "
                     "neural nets, ...)", ACCENT, "★"),
                ]
                for yp, txt, col, bullet in notes:
                    ax.text(1.5, yp, bullet, fontsize=14, color=col,
                            fontweight="bold")
                    ax.text(2.5, yp, txt, fontsize=14, color=TEXT,
                            va="center")

                # Small pipeline reminder
                mini_labels = ["Image", "→", "Vector", "→", "NN", "→",
                               "Label"]
                for i, ml in enumerate(mini_labels):
                    col = [ACCENT, TEXT, ACCENT2, TEXT, ORANGE, TEXT,
                           GREEN][i]
                    ax.text(2.0 + i * 2.0, 0.5, ml, fontsize=12,
                            color=col, ha="center", fontweight="bold")

            frames.append(fig_to_pil(fig))
            durations.append(2500)

    save_gif(frames, durations, "perceptron_slide_nn_digits_summary.gif")
if __name__ == "__main__":
    print("Generating Perceptron explainer slides ...")
    print("\nSlide 0: ML is about finding patterns (PNG)...")
    make_slide0()
    print("\nSlide 0b: Algebraic notation (PNG)...")
    make_slide0b()
    print("\nSlide 0c: ML finds the weights (PNG)...")
    make_slide0c()
    print("\nSlide 0d: Reveal the weights (PNG)...")
    make_slide0d()
    print("\nSlide 0e: Housing price intro (PNG)...")
    make_slide0e()
    print("\nSlide 0f: Linear regression model (PNG)...")
    make_slide0f()
    print("\nSlide 0g: Predict new house (PNG)...")
    make_slide0g()
    print("\nSlide 0h: From prediction to decision — the perceptron (PNG)...")
    make_slide0h()
    print("\nSlide 0i: The perceptron computes a dot product (GIF)...")
    make_slide0i()
    print("\nSlide 1: Biological neuron vs perceptron (PNG)...")
    make_slide1()
    print("\nSlide 2: Weights, bias & activation (PNG)...")
    make_slide2()
    print("\nSlide 2b: Activation function in depth (GIF)...")
    make_slide2b()
    print("\nSlide 2c: Scalars, vectors & magnitude (GIF)...")
    make_slide2c()
    print("\nSlide 2d: Vectors as arrays (GIF)...")
    make_slide2d()
    print("\nSlide 2d2: Vector addition geometric (GIF)...")
    make_slide2d2()
    print("\nSlide 2e: Scalar multiply & magnitude (GIF)...")
    make_slide2e()
    print("\nSlide 2e_geo: Scalar multiply geometric (GIF)...")
    make_slide2e_geo()
    print("\nSlide 2e2: Magnitude is Pythagoras (GIF)...")
    make_slide2e2()
    print("\nSlide 2f: Unit vectors i, j (GIF)...")
    make_slide2f()
    print("\nSlide 2g: Unit vectors define the space (GIF)...")
    make_slide2g()
    print("\nSlide 2h: Checkpoint review (GIF)...")
    make_slide2h()
    print("\nSlide 3: Dot product intro — projection (GIF)...")
    make_slide3()
    print("\nSlide 3_cos: Dot product cosine formula (GIF)...")
    make_slide3_cos()
    print("\nSlide 3_ortho: Orthogonal vectors dot product = 0 (GIF)...")
    make_slide3_ortho()
    print("\nSlide 3_elem: Dot product without theta (GIF)...")
    make_slide3_elem()
    print("\nSlide 3a: Dot product element-by-element (GIF)...")
    make_slide3a()
    print("\nSlide 3b: Dot product as projection (GIF)...")
    make_slide3b()
    print("\nSlide 3c: Bias shifts the boundary (GIF)...")
    make_slide3c()
    print("\nSlide 4: Orthogonality & hyperplane (GIF)...")
    make_slide4()
    print("\nSlide 5: Perceptron learning (GIF)...")
    make_slide5()
    print("\nSlide 6: Classification demo (GIF)...")
    make_slide6()
    print("\nSlide 6b: No unique solution (GIF)...")
    make_slide6b()
    print("\nSlide 7: XOR limitation (GIF)...")
    make_slide7()
    print("\nSlide 8: Image is a grid of numbers (GIF)...")
    make_slide8()
    print("\nSlide 9: Flattening grid to vector (GIF)...")
    make_slide9()
    print("\nSlide 10: Image classification pipeline (GIF)...")
    make_slide10()
    print("\nSlide voronoi: Voronoi cells — John Snow's cholera map (GIF)...")
    make_slide_voronoi()
    print("\nSlide voronoi_distance: Euclidean distance for cells (GIF)...")
    make_slide_voronoi_distance()
    print("\nSlide voronoi_manhattan: Manhattan distance for cells (GIF)...")
    make_slide_voronoi_manhattan()
    print("\nSlide nn_digits_grid: Digit images as vectors (GIF)...")
    make_slide_nn_digits_grid()
    print("\nSlide nn_digits_gallery: NN digit recognition (GIF)...")
    make_slide_nn_digits_gallery()
    print("\nSlide nn_digits_summary: NN pipeline summary (GIF)...")
    make_slide_nn_digits_summary()
    print("\nAll Perceptron slides generated!")
