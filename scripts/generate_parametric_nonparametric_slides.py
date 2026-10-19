"""
Generate slides explaining Parametric vs Non-Parametric models.

Connects back to existing course slides: linear regression (parametric)
and k-NN (non-parametric) as concrete examples students already know.

Slides:
  1. PNG  — The big question: what does the model actually "learn"?
  2. GIF  — Parametric: learn a fixed recipe (slope + intercept), then discard the data.
  3. GIF  — Non-parametric: keep the data, look it up at prediction time.
  4. PNG  — Summary: trade-offs side by side.
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.lines import Line2D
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


# ── Shared data (hours studied → exam score) ────────────────────────
np.random.seed(7)
X_DATA = np.linspace(0.5, 9.5, 20)
Y_DATA = 7.5 * X_DATA + 25.0 + np.random.randn(20) * 6.0

# Linear fit
lin_coef = np.polyfit(X_DATA, Y_DATA, 1)
LIN_SLOPE, LIN_INT = lin_coef[0], lin_coef[1]


# =====================================================================
# SLIDE 1 — PNG: The big question
# =====================================================================
def make_slide1():
    fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

    fig.text(0.5, 0.95, "Parametric vs Non-Parametric Models",
             fontsize=30, fontweight="bold", color=TEXT, ha="center")
    fig.text(0.5, 0.895,
             "What does the model actually \"learn\" from the training data?",
             fontsize=16, color=SUB, ha="center", style="italic")

    # Two side-by-side cards
    card_w = 0.42
    card_h = 0.68
    card_y = 0.10
    gap = 0.06

    # --- Left card: Parametric ---
    lx = (1.0 - 2 * card_w - gap) / 2
    card_l = FancyBboxPatch(
        (lx, card_y), card_w, card_h,
        boxstyle="round,pad=0.015", facecolor=PANEL_BG,
        edgecolor=ACCENT, lw=2.5, transform=fig.transFigure)
    fig.patches.append(card_l)

    fig.text(lx + card_w / 2, card_y + card_h - 0.04,
             "Parametric", fontsize=22, color=ACCENT, fontweight="bold",
             ha="center", va="top")
    fig.text(lx + card_w / 2, card_y + card_h - 0.09,
             "\"Learn a recipe, throw away the cookbook\"",
             fontsize=11, color=SUB, ha="center", style="italic")

    left_lines = [
        ("The model learns a fixed set", TEXT, "normal"),
        ("of numbers (parameters) from", TEXT, "normal"),
        ("the training data.", TEXT, "normal"),
        ("", TEXT, "normal"),
        ("Once trained, it only needs", TEXT, "normal"),
        ("those numbers to predict.", TEXT, "normal"),
        ("The data can be discarded.", GREEN, "bold"),
        ("", TEXT, "normal"),
        ("Examples:", ACCENT, "bold"),
        ("  Linear regression (slope, intercept)", TEXT, "normal"),
        ("  Neural networks (weights, biases)", TEXT, "normal"),
        ("  Logistic regression", TEXT, "normal"),
        ("", TEXT, "normal"),
        ("Fixed complexity:", PURPLE, "bold"),
        ("  model size doesn't grow", TEXT, "normal"),
        ("  with more data", TEXT, "normal"),
    ]
    for li, (line, col, fw) in enumerate(left_lines):
        ly = card_y + card_h - 0.15 - li * 0.035
        fig.text(lx + 0.03, ly, line, fontsize=11, color=col,
                 fontweight=fw)

    # --- Right card: Non-Parametric ---
    rx = lx + card_w + gap
    card_r = FancyBboxPatch(
        (rx, card_y), card_w, card_h,
        boxstyle="round,pad=0.015", facecolor=PANEL_BG,
        edgecolor=ACCENT2, lw=2.5, transform=fig.transFigure)
    fig.patches.append(card_r)

    fig.text(rx + card_w / 2, card_y + card_h - 0.04,
             "Non-Parametric", fontsize=22, color=ACCENT2, fontweight="bold",
             ha="center", va="top")
    fig.text(rx + card_w / 2, card_y + card_h - 0.09,
             "\"Keep the cookbook, look it up every time\"",
             fontsize=11, color=SUB, ha="center", style="italic")

    right_lines = [
        ("The model keeps the training", TEXT, "normal"),
        ("data around and consults it", TEXT, "normal"),
        ("at prediction time.", TEXT, "normal"),
        ("", TEXT, "normal"),
        ("No fixed formula \u2014 predictions", TEXT, "normal"),
        ("depend on nearby data points.", TEXT, "normal"),
        ("The data IS the model.", ACCENT2, "bold"),
        ("", TEXT, "normal"),
        ("Examples:", ACCENT2, "bold"),
        ("  k-Nearest Neighbors (k-NN)", TEXT, "normal"),
        ("  Decision trees", TEXT, "normal"),
        ("  Kernel methods (SVM)", TEXT, "normal"),
        ("", TEXT, "normal"),
        ("Growing complexity:", PURPLE, "bold"),
        ("  model grows as you", TEXT, "normal"),
        ("  add more training data", TEXT, "normal"),
    ]
    for li, (line, col, fw) in enumerate(right_lines):
        ly = card_y + card_h - 0.15 - li * 0.035
        fig.text(rx + 0.03, ly, line, fontsize=11, color=col,
                 fontweight=fw)

    # Bottom bar
    fig.text(0.5, 0.03,
             "Both can work well \u2014 the choice depends on your data, "
             "your compute budget, and how interpretable you need the model to be.",
             fontsize=13, color=PURPLE, fontweight="bold", ha="center")

    save_png(fig, "param_slide01_overview.png")


# =====================================================================
# SLIDE 2 — GIF: Parametric in action (linear regression)
# =====================================================================
def make_slide2():
    """Train linear regression, show it learns two numbers, then
    'throw away' the data and still predict."""
    x_line = np.linspace(-0.5, 10.5, 100)
    y_line = LIN_SLOPE * x_line + LIN_INT

    # A new student to predict
    x_new = 6.5
    y_pred = LIN_SLOPE * x_new + LIN_INT

    phases = [
        ("show_data", 5),
        ("fit", 8),
        ("learn_params", 8),
        ("discard", 8),
        ("predict", 8),
    ]

    frames = []
    durations = []
    phases_done = set()

    for phase_name, n_frames in phases:
        for fi in range(n_frames):
            t = fi / max(n_frames - 1, 1)
            fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

            fig.text(0.5, 0.95,
                     "Parametric: Learn a Formula, Discard the Data",
                     fontsize=28, fontweight="bold", color=TEXT, ha="center")
            fig.text(0.5, 0.895,
                     "Linear regression learns just two numbers: slope and intercept",
                     fontsize=16, color=SUB, ha="center", style="italic")

            info = [
                (9.3, "Parametric Model", 16, ACCENT, "bold"),
                (8.2, "Training phase:", 13, ACCENT, "bold"),
                (7.4, "Look at all the data,", 13, TEXT, "normal"),
                (6.7, "compute the best slope", 13, TEXT, "normal"),
                (6.0, "and intercept.", 13, TEXT, "normal"),
                (4.8, "After training:", 13, GREEN, "bold"),
                (4.0, "Only need 2 numbers!", 13, GREEN, "normal"),
                (3.3, "Data can be deleted.", 13, GREEN, "normal"),
                (2.1, "Prediction:", 13, ORANGE, "bold"),
                (1.3, "Plug in the new hours,", 13, TEXT, "normal"),
                (0.6, "get a score instantly.", 13, TEXT, "normal"),
            ]
            draw_info_panel(fig, info)

            ax = fig.add_axes([0.36, 0.14, 0.58, 0.68])
            ax.set_xlim(-0.5, 10.5)
            ax.set_ylim(10, 110)
            ax.grid(True, color=GRID_COLOR, ls="--", lw=0.5, alpha=0.5)
            ax.set_xlabel("Hours Studied", fontsize=12, color=SUB)
            ax.set_ylabel("Exam Score", fontsize=12, color=SUB)

            # --- Data points (fade out in "discard" phase) ---
            data_alpha = 1.0
            if phase_name == "show_data" and "show_data" not in phases_done:
                data_alpha = min(1.0, t * 2)
            if phase_name == "discard":
                data_alpha = max(0.0, 1.0 - t)
            if "discard" in phases_done:
                data_alpha = 0.0

            if data_alpha > 0:
                ax.scatter(X_DATA, Y_DATA, c=ACCENT, s=80, zorder=5,
                           edgecolors="white", linewidths=0.5,
                           alpha=data_alpha, label="Training data")

            # --- Fit line ---
            if "show_data" in phases_done:
                alpha_line = 1.0
                if phase_name == "fit" and "fit" not in phases_done:
                    alpha_line = min(1.0, t * 2)
                ax.plot(x_line, y_line, color=ACCENT2, lw=2.5,
                        alpha=alpha_line, zorder=3)

            # --- Parameter box ---
            if "fit" in phases_done:
                alpha_p = 1.0
                if phase_name == "learn_params" and "learn_params" not in phases_done:
                    alpha_p = min(1.0, t * 2)

                param_text = (f"slope = {LIN_SLOPE:.2f}\n"
                              f"intercept = {LIN_INT:.1f}")
                ax.text(2.0, 100, param_text,
                        fontsize=15, color=ACCENT2, fontweight="bold",
                        ha="center", alpha=alpha_p, fontfamily="monospace",
                        bbox=dict(boxstyle="round,pad=0.4", fc="white",
                                  ec=ACCENT2, alpha=0.9 * alpha_p, lw=2))

                if phase_name == "learn_params" and t > 0.5:
                    ax.text(2.0, 90, "These 2 numbers ARE\nthe entire model!",
                            fontsize=12, color=GREEN, fontweight="bold",
                            ha="center", alpha=alpha_p)

            # --- "Data discarded" label ---
            if phase_name == "discard" and t > 0.5:
                ax.text(5.0, 60,
                        "Training data discarded!\nOnly the formula remains.",
                        fontsize=16, color=PURPLE, fontweight="bold",
                        ha="center",
                        bbox=dict(boxstyle="round,pad=0.4", fc="white",
                                  ec=PURPLE, alpha=0.85, lw=2))

            if "discard" in phases_done and "predict" not in phases_done:
                ax.text(5.0, 60,
                        "Training data discarded!\nOnly the formula remains.",
                        fontsize=16, color=PURPLE, fontweight="bold",
                        ha="center",
                        bbox=dict(boxstyle="round,pad=0.4", fc="white",
                                  ec=PURPLE, alpha=0.85, lw=2))

            # --- Prediction for new student ---
            if "discard" in phases_done and (
                    phase_name == "predict" or "predict" in phases_done):
                alpha_pred = 1.0
                if phase_name == "predict" and "predict" not in phases_done:
                    alpha_pred = min(1.0, t * 2)

                # New point
                ax.scatter(x_new, y_pred, c=ORANGE, s=250, marker="*",
                           zorder=7, edgecolors="black", linewidths=1.0,
                           alpha=alpha_pred)
                # Dashed lines to axes
                ax.plot([x_new, x_new], [10, y_pred], color=ORANGE,
                        ls=":", lw=1.5, alpha=0.5 * alpha_pred, zorder=4)
                ax.plot([-0.5, x_new], [y_pred, y_pred], color=ORANGE,
                        ls=":", lw=1.5, alpha=0.5 * alpha_pred, zorder=4)

                ax.text(x_new + 0.4, y_pred + 4,
                        f"New student: {x_new} hours\n"
                        f"Predicted score: {y_pred:.0f}",
                        fontsize=13, color=ORANGE, fontweight="bold",
                        alpha=alpha_pred,
                        bbox=dict(boxstyle="round,pad=0.3", fc="white",
                                  ec=ORANGE, alpha=0.9 * alpha_pred))

                ax.text(5.0, 18,
                        f"score = {LIN_SLOPE:.2f} \u00d7 {x_new} + "
                        f"{LIN_INT:.1f} = {y_pred:.0f}",
                        fontsize=14, color=ACCENT2, fontweight="bold",
                        ha="center", alpha=alpha_pred, fontfamily="monospace",
                        bbox=dict(boxstyle="round,pad=0.3", fc="white",
                                  ec=ACCENT2, alpha=0.85 * alpha_pred))

            frames.append(fig_to_pil(fig))
            durations.append(500)

        phases_done.add(phase_name)

    save_gif(frames, durations, "param_slide02_parametric.gif")


# =====================================================================
# SLIDE 3 — GIF: Non-parametric in action (k-NN)
# =====================================================================
def make_slide3():
    """k-NN keeps all data; at prediction time, looks up neighbors."""
    K = 5
    x_new = 6.5

    # Distances and neighbors
    dists = np.abs(X_DATA - x_new)
    sorted_idx = np.argsort(dists)
    k_idx = sorted_idx[:K]
    k_scores = Y_DATA[k_idx]
    pred_score = np.mean(k_scores)

    phases = [
        ("show_data", 5),
        ("no_formula", 6),
        ("new_query", 6),
        ("find_neighbors", 10),
        ("average", 8),
    ]

    frames = []
    durations = []
    phases_done = set()

    for phase_name, n_frames in phases:
        for fi in range(n_frames):
            t = fi / max(n_frames - 1, 1)
            fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

            fig.text(0.5, 0.95,
                     "Non-Parametric: Keep the Data, Look It Up",
                     fontsize=28, fontweight="bold", color=TEXT, ha="center")
            fig.text(0.5, 0.895,
                     "k-NN doesn't learn a formula — it memorizes the training data "
                     "and consults it every time",
                     fontsize=15, color=SUB, ha="center", style="italic")

            info = [
                (9.3, "Non-Parametric", 16, ACCENT2, "bold"),
                (8.2, "Training phase:", 13, ACCENT2, "bold"),
                (7.4, "Just store the data.", 13, TEXT, "normal"),
                (6.7, "That's it. Done!", 13, TEXT, "normal"),
                (5.5, "Prediction phase:", 13, ORANGE, "bold"),
                (4.7, "1. Find the k closest", 13, TEXT, "normal"),
                (4.0, "   training points", 13, TEXT, "normal"),
                (3.1, "2. Average their scores", 13, TEXT, "normal"),
                (2.0, "The data must stay!", 13, ACCENT2, "bold"),
                (1.2, "Delete it and the", 13, ACCENT2, "normal"),
                (0.5, "model is gone.", 13, ACCENT2, "normal"),
            ]
            draw_info_panel(fig, info)

            ax = fig.add_axes([0.36, 0.14, 0.58, 0.68])
            ax.set_xlim(-0.5, 10.5)
            ax.set_ylim(10, 110)
            ax.grid(True, color=GRID_COLOR, ls="--", lw=0.5, alpha=0.5)
            ax.set_xlabel("Hours Studied", fontsize=12, color=SUB)
            ax.set_ylabel("Exam Score", fontsize=12, color=SUB)

            # Training data — always present (that's the point!)
            alpha_d = 1.0
            if phase_name == "show_data" and "show_data" not in phases_done:
                alpha_d = min(1.0, t * 2)
            ax.scatter(X_DATA, Y_DATA, c=ACCENT, s=80, zorder=5,
                       edgecolors="white", linewidths=0.5, alpha=alpha_d)

            # "No formula" label
            if phase_name == "no_formula" or (
                    "no_formula" in phases_done and "new_query" not in phases_done):
                alpha_nf = 1.0
                if phase_name == "no_formula" and "no_formula" not in phases_done:
                    alpha_nf = min(1.0, t * 2)
                ax.text(5.0, 103,
                        "No slope. No intercept. No formula.\n"
                        "The data IS the model.",
                        fontsize=15, color=PURPLE, fontweight="bold",
                        ha="center", alpha=alpha_nf,
                        bbox=dict(boxstyle="round,pad=0.4", fc="white",
                                  ec=PURPLE, alpha=0.85 * alpha_nf, lw=2))

            # New query point
            if "no_formula" in phases_done:
                alpha_q = 1.0
                if phase_name == "new_query" and "new_query" not in phases_done:
                    alpha_q = min(1.0, t * 2)
                ax.scatter(x_new, 15, c=ORANGE, s=200, marker="^",
                           zorder=7, edgecolors="black", linewidths=1.0,
                           alpha=alpha_q)
                ax.text(x_new + 0.4, 18,
                        f"New student:\n{x_new} hours",
                        fontsize=12, color=ORANGE, fontweight="bold",
                        alpha=alpha_q)

            # Find neighbors
            if phase_name == "find_neighbors":
                # Progressively highlight neighbors
                n_found = max(1, int(t * K))
                for rank in range(n_found):
                    idx = k_idx[rank]
                    ax.scatter(X_DATA[idx], Y_DATA[idx], s=200,
                               facecolors="none", edgecolors=GREEN,
                               linewidths=3, zorder=6)
                    ax.plot([x_new, X_DATA[idx]], [15, Y_DATA[idx]],
                            color=GREEN, ls="--", lw=1.5, alpha=0.5, zorder=4)
                    # Label the score
                    offset_x = 0.35 if X_DATA[idx] < x_new else -0.35
                    ha = "left" if X_DATA[idx] < x_new else "right"
                    ax.text(X_DATA[idx] + offset_x, Y_DATA[idx] + 2,
                            f"{Y_DATA[idx]:.0f}",
                            fontsize=10, color=GREEN, fontweight="bold",
                            ha=ha, alpha=min(1.0, t * 3))

            if "find_neighbors" in phases_done:
                for rank in range(K):
                    idx = k_idx[rank]
                    ax.scatter(X_DATA[idx], Y_DATA[idx], s=200,
                               facecolors="none", edgecolors=GREEN,
                               linewidths=3, zorder=6)
                    ax.plot([x_new, X_DATA[idx]], [15, Y_DATA[idx]],
                            color=GREEN, ls="--", lw=1.5, alpha=0.5, zorder=4)
                    offset_x = 0.35 if X_DATA[idx] < x_new else -0.35
                    ha = "left" if X_DATA[idx] < x_new else "right"
                    ax.text(X_DATA[idx] + offset_x, Y_DATA[idx] + 2,
                            f"{Y_DATA[idx]:.0f}",
                            fontsize=10, color=GREEN, fontweight="bold",
                            ha=ha)

            # Average and predict
            if "find_neighbors" in phases_done:
                alpha_a = 1.0
                if phase_name == "average" and "average" not in phases_done:
                    alpha_a = min(1.0, t * 2)

                # Show the prediction
                ax.scatter(x_new, pred_score, c=ORANGE, s=250, marker="*",
                           zorder=8, edgecolors="black", linewidths=1.0,
                           alpha=alpha_a)
                ax.plot([x_new, x_new], [15, pred_score], color=ORANGE,
                        ls=":", lw=2, alpha=0.5 * alpha_a, zorder=4)

                scores_str = " + ".join(f"{s:.0f}" for s in k_scores)
                ax.text(5.0, 103,
                        f"Average of {K} neighbors:\n"
                        f"({scores_str}) / {K} = {pred_score:.0f}",
                        fontsize=13, color=ORANGE, fontweight="bold",
                        ha="center", alpha=alpha_a,
                        bbox=dict(boxstyle="round,pad=0.4", fc="white",
                                  ec=ORANGE, alpha=0.9 * alpha_a, lw=2))

                ax.text(x_new - 0.4, pred_score + 3,
                        f"Predicted: {pred_score:.0f}",
                        fontsize=14, color=ORANGE, fontweight="bold",
                        ha="right", alpha=alpha_a)

            frames.append(fig_to_pil(fig))
            durations.append(500)

        phases_done.add(phase_name)

    save_gif(frames, durations, "param_slide03_nonparametric.gif")


# =====================================================================
# SLIDE 4 — PNG: Summary trade-offs
# =====================================================================
def make_slide4():
    fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

    fig.text(0.5, 0.95, "Parametric vs Non-Parametric: Trade-offs",
             fontsize=28, fontweight="bold", color=TEXT, ha="center")
    fig.text(0.5, 0.895,
             "Neither is always better \u2014 it depends on the problem",
             fontsize=16, color=SUB, ha="center", style="italic")

    # Comparison table
    table_left = 0.06
    table_right = 0.94
    table_top = 0.80
    row_h = 0.075
    col_divs = [0.06, 0.30, 0.62, 0.94]  # property | parametric | non-parametric

    # Header
    header_bg = FancyBboxPatch(
        (table_left, table_top - row_h), table_right - table_left, row_h,
        boxstyle="round,pad=0.005", facecolor=TEXT, alpha=0.08,
        edgecolor=TEXT, lw=2, transform=fig.transFigure)
    fig.patches.append(header_bg)

    headers = [
        (0.18, "", TEXT),
        (0.46, "Parametric", ACCENT),
        (0.78, "Non-Parametric", ACCENT2),
    ]
    for hx, label, col in headers:
        fig.text(hx, table_top - row_h / 2, label,
                 fontsize=16, color=col, fontweight="bold",
                 ha="center", va="center")

    # Rows
    rows = [
        ("What it learns",
         "A fixed formula\n(e.g. slope + intercept)",
         "Nothing \u2014 stores the data"),
        ("Training speed",
         "Slower (must optimize)",
         "Instant (just store)"),
        ("Prediction speed",
         "Fast (plug into formula)",
         "Slower (search neighbors)"),
        ("Memory needed",
         "Small (just parameters)",
         "Large (all training data)"),
        ("More data helps?",
         "Better parameters,\nsame model size",
         "Model grows bigger\nand (usually) better"),
        ("Risk of underfitting",
         "Higher if model is\ntoo simple for the data",
         "Lower \u2014 flexible shape"),
        ("Risk of overfitting",
         "Lower (constrained form)",
         "Higher (memorizes noise)"),
        ("Interpretability",
         "Easy (read the formula)",
         "Harder (no formula)"),
    ]

    for ri, (prop, param_text, nonparam_text) in enumerate(rows):
        ry = table_top - (ri + 1.5) * row_h

        # Alternating row background
        if ri % 2 == 0:
            row_bg = FancyBboxPatch(
                (table_left, ry - row_h / 2),
                table_right - table_left, row_h,
                boxstyle="square,pad=0",
                facecolor="#f0f0f0", alpha=0.5,
                edgecolor="none", transform=fig.transFigure)
            fig.patches.append(row_bg)

        fig.text(0.18, ry, prop,
                 fontsize=12, color=PURPLE, fontweight="bold",
                 ha="center", va="center")
        fig.text(0.46, ry, param_text,
                 fontsize=11, color=TEXT, ha="center", va="center")
        fig.text(0.78, ry, nonparam_text,
                 fontsize=11, color=TEXT, ha="center", va="center")

    # Column dividers
    for x in col_divs[1:-1]:
        fig.lines.append(plt.Line2D(
            [x, x], [table_top - row_h, ry - row_h / 2],
            color=GRID_COLOR, lw=1, transform=fig.transFigure, clip_on=False))

    # Bottom bar
    fig.text(0.5, 0.03,
             "You already know one of each: "
             "linear regression (parametric) and k-NN (non-parametric)!",
             fontsize=14, color=GREEN, fontweight="bold", ha="center")

    save_png(fig, "param_slide04_summary.png")


# =====================================================================
# Main
# =====================================================================
if __name__ == "__main__":
    print("Generating Parametric vs Non-Parametric slides...")
    print("\n[Slide 1] Overview (PNG)")
    make_slide1()
    print("\n[Slide 2] Parametric: linear regression (GIF)")
    make_slide2()
    print("\n[Slide 3] Non-parametric: k-NN (GIF)")
    make_slide3()
    print("\n[Slide 4] Summary trade-offs (PNG)")
    make_slide4()
    print("\nDone!")
