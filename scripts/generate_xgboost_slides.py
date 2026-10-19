"""
Generate slides + GIFs explaining XGBoost / Gradient Boosting.

Slides:
  1. PNG  — From forest to boosting: sequential correction
  2. GIF  — Boosting intuition: each tree fixes previous errors
  3. GIF  — Residual fitting step-by-step
  4. GIF  — Learning rate and number of trees tradeoff
  5. GIF  — Gradient boosting vs random forest comparison
  6. PNG  — Summary
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.lines import Line2D
from matplotlib.colors import ListedColormap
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


# ── Regression data for boosting demo ────────────────────────────────
np.random.seed(42)
N = 60
x_data = np.sort(np.random.uniform(0, 10, N))
y_true_fn = lambda x: np.sin(x * 0.8) * 2.5 + 0.3 * x
y_data = y_true_fn(x_data) + np.random.randn(N) * 0.7

x_plot = np.linspace(0, 10, 300)
y_true_plot = y_true_fn(x_plot)


# ── Simple stump for boosting ────────────────────────────────────────
def fit_stump(x, y):
    """Fit a single decision stump (1-split regression tree)."""
    best_mse = np.inf
    best_t = 0
    best_left = 0
    best_right = 0
    for t in np.percentile(x, np.linspace(5, 95, 30)):
        left_mask = x <= t
        right_mask = ~left_mask
        if np.sum(left_mask) < 2 or np.sum(right_mask) < 2:
            continue
        left_val = np.mean(y[left_mask])
        right_val = np.mean(y[right_mask])
        pred = np.where(left_mask, left_val, right_val)
        mse = np.mean((y - pred) ** 2)
        if mse < best_mse:
            best_mse = mse
            best_t = t
            best_left = left_val
            best_right = right_val
    return best_t, best_left, best_right


def predict_stump(x, t, left_val, right_val):
    return np.where(x <= t, left_val, right_val)


# ── Build boosted model incrementally ────────────────────────────────
def build_boosted_model(x, y, n_rounds=10, lr=0.3):
    """Returns list of (stump_params, cumulative_predictions_on_x_plot)."""
    residuals = y.copy()
    pred_cumulative = np.zeros(len(x_plot))
    pred_train = np.zeros(len(x))
    stages = []

    for i in range(n_rounds):
        t, lv, rv = fit_stump(x, residuals)
        stump_pred_train = predict_stump(x, t, lv, rv)
        stump_pred_plot = predict_stump(x_plot, t, lv, rv)

        pred_train += lr * stump_pred_train
        pred_cumulative += lr * stump_pred_plot
        residuals = y - pred_train

        stages.append({
            "threshold": t,
            "left_val": lv,
            "right_val": rv,
            "cumulative_plot": pred_cumulative.copy(),
            "cumulative_train": pred_train.copy(),
            "residuals": residuals.copy(),
            "stump_plot": lr * stump_pred_plot,
        })

    return stages


stages_fast = build_boosted_model(x_data, y_data, n_rounds=15, lr=0.5)
stages_slow = build_boosted_model(x_data, y_data, n_rounds=15, lr=0.1)
stages_med = build_boosted_model(x_data, y_data, n_rounds=15, lr=0.3)


# =====================================================================
# SLIDE 1 — PNG: From Forest to Boosting
# =====================================================================
def make_slide1():
    fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

    fig.text(0.5, 0.95, "From Random Forest to Gradient Boosting",
             fontsize=30, fontweight="bold", color=TEXT, ha="center")
    fig.text(0.5, 0.895,
             "Instead of independent trees, build trees that correct each other's mistakes",
             fontsize=16, color=SUB, ha="center", style="italic")

    info = [
        (9.3, "Key Difference", 17, ACCENT, "bold"),
        (8.1, "Random Forest:", 14, GREEN, "bold"),
        (7.3, "Trees work in parallel,", 13, TEXT, "normal"),
        (6.6, "independently.", 13, TEXT, "normal"),
        (5.3, "Gradient Boosting:", 14, ACCENT2, "bold"),
        (4.5, "Trees work in sequence.", 13, TEXT, "normal"),
        (3.8, "Each fixes mistakes of", 13, TEXT, "normal"),
        (3.1, "the previous ones.", 13, TEXT, "normal"),
        (1.6, "XGBoost = optimized", 13, PURPLE, "bold"),
        (0.8, "gradient boosting", 13, PURPLE, "bold"),
    ]
    draw_info_panel(fig, info)

    ax = fig.add_axes([0.36, 0.06, 0.58, 0.78])
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")

    # Random Forest diagram (top)
    ax.text(5, 9.5, "Random Forest: Parallel", fontsize=18,
            ha="center", color=GREEN, fontweight="bold")

    tree_xs = [1.5, 3.5, 5.5, 7.5]
    for i, cx in enumerate(tree_xs):
        # Tree icon
        triangle_x = [cx - 0.4, cx + 0.4, cx]
        triangle_y = [7.6, 7.6, 8.4]
        ax.fill(triangle_x, triangle_y, color=GREEN, alpha=0.3)
        ax.plot(triangle_x + [triangle_x[0]], triangle_y + [triangle_y[0]],
                color=GREEN, lw=2)
        ax.plot([cx, cx], [7.6, 7.2], color=GREEN, lw=2)

    # Arrows down to "Vote"
    for cx in tree_xs:
        ax.annotate("", xy=(5, 6.5), xytext=(cx, 7.2),
                    arrowprops=dict(arrowstyle="->,head_width=0.12",
                                    color=GREEN, lw=1.2))
    ax.text(5, 6.2, "Vote / Average", fontsize=13, ha="center",
            color=GREEN, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.3", fc=GREEN + "15", ec=GREEN))

    # Gradient Boosting diagram (bottom)
    ax.text(5, 5.0, "Gradient Boosting: Sequential", fontsize=18,
            ha="center", color=ACCENT2, fontweight="bold")

    tree_xs_b = [1.5, 3.5, 5.5, 7.5]
    for i, cx in enumerate(tree_xs_b):
        triangle_x = [cx - 0.4, cx + 0.4, cx]
        triangle_y = [3.1, 3.1, 3.9]
        ax.fill(triangle_x, triangle_y, color=ACCENT2, alpha=0.3)
        ax.plot(triangle_x + [triangle_x[0]], triangle_y + [triangle_y[0]],
                color=ACCENT2, lw=2)
        ax.plot([cx, cx], [3.1, 2.7], color=ACCENT2, lw=2)

        if i < len(tree_xs_b) - 1:
            ax.annotate("", xy=(tree_xs_b[i + 1] - 0.5, 3.5),
                        xytext=(cx + 0.5, 3.5),
                        arrowprops=dict(arrowstyle="->,head_width=0.15",
                                        color=ACCENT2, lw=2))
            ax.text((cx + tree_xs_b[i + 1]) / 2, 4.1, "fix\nerrors",
                    fontsize=9, ha="center", color=SUB, style="italic")

    ax.text(5, 1.8, "Each tree learns from the residuals (errors) of all previous trees",
            fontsize=12, ha="center", color=TEXT,
            bbox=dict(boxstyle="round,pad=0.4", fc=PANEL_BG, ec=ACCENT2, lw=1.5))

    # Plus signs between trees
    for i, cx in enumerate(tree_xs_b):
        ax.text(cx, 2.4, f"+", fontsize=14, ha="center", color=ACCENT2,
                fontweight="bold")
    ax.text(9, 2.7, "= Final", fontsize=12, ha="center", color=ACCENT2,
            fontweight="bold")

    save_png(fig, "xgb_slide01_intro.png")


# =====================================================================
# SLIDE 2 — GIF: Boosting intuition
# =====================================================================
def make_slide2():
    show_rounds = [0, 1, 2, 4, 9, 14]

    phases = [("data", 5)]
    for r in show_rounds:
        phases.append((f"round{r}", 8))

    frames, durations, phases_done = [], [], set()

    for phase_name, n_frames in phases:
        for fi in range(n_frames):
            t = fi / max(n_frames - 1, 1)
            fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

            fig.text(0.5, 0.95, "Boosting: Each Tree Fixes Previous Errors",
                     fontsize=30, fontweight="bold", color=TEXT, ha="center")
            fig.text(0.5, 0.895,
                     "Watch the prediction improve as we add more trees",
                     fontsize=16, color=SUB, ha="center", style="italic")

            info = [
                (9.3, "How It Works", 17, ACCENT, "bold"),
                (8.2, "1. Fit a simple tree", 13, TEXT, "normal"),
                (7.2, "2. Compute residuals", 13, TEXT, "normal"),
                (6.4, "   (errors)", 13, TEXT, "normal"),
                (5.3, "3. Fit next tree to", 13, GREEN, "bold"),
                (4.6, "   the residuals", 13, GREEN, "bold"),
                (3.4, "4. Add to model with", 13, TEXT, "normal"),
                (2.7, "   a learning rate", 13, TEXT, "normal"),
                (1.5, "5. Repeat!", 14, ACCENT2, "bold"),
            ]
            draw_info_panel(fig, info)

            ax = fig.add_axes([0.36, 0.08, 0.60, 0.76])
            ax.set_xlim(-0.5, 10.5)
            y_range = max(abs(y_data.min()), abs(y_data.max())) + 1.5
            ax.set_ylim(-y_range, y_range)
            ax.grid(True, color=GRID_COLOR, ls="--", lw=0.5, alpha=0.5)
            ax.set_xlabel("x", fontsize=12, color=SUB)
            ax.set_ylabel("y", fontsize=12, color=SUB)

            # Data points
            ax.scatter(x_data, y_data, c=ACCENT, s=40, zorder=3,
                       edgecolors="white", linewidths=0.5, label="Data")

            # True function
            ax.plot(x_plot, y_true_plot, color=GRID_COLOR, lw=2, ls=":",
                    zorder=2, label="True pattern")

            # Current boosted prediction
            current_round = None
            for r in show_rounds:
                if phase_name == f"round{r}":
                    current_round = r
                    break

            if current_round is not None:
                alpha_r = min(1.0, t * 2) if phase_name not in phases_done else 1.0

                stage = stages_med[current_round]
                ax.plot(x_plot, stage["cumulative_plot"], color=ACCENT2, lw=3,
                        alpha=alpha_r, zorder=4,
                        label=f"Boosted ({current_round + 1} trees)")

                mse = np.mean((y_data - stage["cumulative_train"]) ** 2)
                ax.set_title(f"After {current_round + 1} Tree{'s' if current_round > 0 else ''}  |  MSE = {mse:.2f}",
                             fontsize=18, color=ACCENT2, fontweight="bold", pad=10)

                # Show residual bars for first few rounds
                if current_round <= 2:
                    for xi, yi, pred_i in zip(x_data[::3], y_data[::3],
                                               stage["cumulative_train"][::3]):
                        ax.plot([xi, xi], [yi, pred_i], color=ORANGE,
                                lw=1.5, alpha=0.4 * alpha_r, zorder=2)
            else:
                ax.set_title("Training Data", fontsize=18, color=ACCENT,
                             fontweight="bold", pad=10)

            ax.legend(loc="upper left", fontsize=10, framealpha=0.9)

            frames.append(fig_to_pil(fig))
            durations.append(500)
        phases_done.add(phase_name)

    save_gif(frames, durations, "xgb_slide02_boosting_intuition.gif")


# =====================================================================
# SLIDE 3 — GIF: Residual fitting step-by-step
# =====================================================================
def make_slide3():
    phases = [
        ("initial_fit", 8),
        ("show_residuals", 8),
        ("fit_residuals", 8),
        ("add_to_model", 8),
        ("new_residuals", 8),
    ]

    frames, durations, phases_done = [], [], set()

    for phase_name, n_frames in phases:
        for fi in range(n_frames):
            t_frac = fi / max(n_frames - 1, 1)
            fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

            fig.text(0.5, 0.95, "Residual Fitting: The Core of Boosting",
                     fontsize=30, fontweight="bold", color=TEXT, ha="center")
            fig.text(0.5, 0.895,
                     "Each new tree targets the errors left by previous trees",
                     fontsize=16, color=SUB, ha="center", style="italic")

            info = [
                (9.3, "Residuals", 17, ACCENT, "bold"),
                (8.2, "Residual = actual", 13, TEXT, "normal"),
                (7.4, "value minus prediction", 13, TEXT, "normal"),
                (6.2, r"$r_i$ = $y_i$ $-$ $\hat{y}_i$", 16, ORANGE, "bold"),
                (4.8, "Positive residual:", 13, GREEN, "bold"),
                (4.0, "model under-predicted", 13, GREEN, "normal"),
                (2.8, "Negative residual:", 13, ACCENT2, "bold"),
                (2.0, "model over-predicted", 13, ACCENT2, "normal"),
                (0.7, "Next tree learns these!", 13, PURPLE, "bold"),
            ]
            draw_info_panel(fig, info)

            # Two panels: top = data + model, bottom = residuals
            ax_top = fig.add_axes([0.36, 0.46, 0.60, 0.38])
            ax_bot = fig.add_axes([0.36, 0.06, 0.60, 0.34])

            for ax in [ax_top, ax_bot]:
                ax.set_xlim(-0.5, 10.5)
                ax.grid(True, color=GRID_COLOR, ls="--", lw=0.5, alpha=0.5)

            ax_top.set_ylabel("y", fontsize=11, color=SUB)
            ax_bot.set_xlabel("x", fontsize=11, color=SUB)
            ax_bot.set_ylabel("Residual", fontsize=11, color=SUB)

            stage0 = stages_med[0]
            stage1 = stages_med[1]
            y_range = max(abs(y_data.min()), abs(y_data.max())) + 1
            ax_top.set_ylim(-y_range, y_range)

            residuals_0 = stage0["residuals"]
            r_range = max(abs(residuals_0.min()), abs(residuals_0.max())) + 1
            ax_bot.set_ylim(-r_range, r_range)
            ax_bot.axhline(0, color=TEXT, lw=1, alpha=0.3)

            # Always show data
            ax_top.scatter(x_data, y_data, c=ACCENT, s=40, zorder=3,
                           edgecolors="white", linewidths=0.5)

            # Phase: initial fit
            if phase_name == "initial_fit" or "initial_fit" in phases_done:
                alpha_f = min(1.0, t_frac * 2) if phase_name == "initial_fit" and "initial_fit" not in phases_done else 1.0
                ax_top.plot(x_plot, stage0["cumulative_plot"], color=ACCENT2,
                            lw=2.5, alpha=alpha_f, zorder=4, label="Tree 1 prediction")
                ax_top.set_title("Step 1: First tree fits the data", fontsize=14,
                                 color=ACCENT2, fontweight="bold", pad=5)
                ax_top.legend(loc="upper left", fontsize=9, framealpha=0.9)

            # Phase: show residuals
            if phase_name == "show_residuals" or "show_residuals" in phases_done:
                ax_top.plot(x_plot, stage0["cumulative_plot"], color=ACCENT2,
                            lw=2.5, zorder=4)
                ax_top.set_title("Step 2: Compute residuals (errors)", fontsize=14,
                                 color=ORANGE, fontweight="bold", pad=5)

                alpha_r = min(1.0, t_frac * 2) if phase_name == "show_residuals" and "show_residuals" not in phases_done else 1.0

                # Show residual bars in top plot
                for xi, yi, pred_i in zip(x_data, y_data, stage0["cumulative_train"]):
                    ax_top.plot([xi, xi], [yi, pred_i], color=ORANGE,
                                lw=1.5, alpha=0.5 * alpha_r, zorder=2)

                # Plot residuals in bottom
                colors = [GREEN if r >= 0 else ACCENT2 for r in residuals_0]
                ax_bot.scatter(x_data, residuals_0, c=colors, s=40,
                               zorder=3, alpha=alpha_r, edgecolors="white", linewidths=0.5)
                ax_bot.set_title("Residuals after Tree 1", fontsize=12,
                                 color=ORANGE, fontweight="bold", pad=5)

            # Phase: fit residuals with tree 2
            if phase_name == "fit_residuals" or "fit_residuals" in phases_done:
                ax_top.plot(x_plot, stage0["cumulative_plot"], color=ACCENT2,
                            lw=2, alpha=0.5, zorder=4)
                ax_top.set_title("Step 3: Fit a new tree to the residuals", fontsize=14,
                                 color=GREEN, fontweight="bold", pad=5)

                colors = [GREEN if r >= 0 else ACCENT2 for r in residuals_0]
                ax_bot.scatter(x_data, residuals_0, c=colors, s=40,
                               zorder=3, edgecolors="white", linewidths=0.5)

                alpha_t2 = min(1.0, t_frac * 2) if phase_name == "fit_residuals" and "fit_residuals" not in phases_done else 1.0
                ax_bot.plot(x_plot, stages_med[1]["stump_plot"] / 0.3 * 1,
                            color=GREEN, lw=2.5, alpha=alpha_t2, zorder=4)
                ax_bot.set_title("Tree 2 fits the residuals", fontsize=12,
                                 color=GREEN, fontweight="bold", pad=5)

            # Phase: add to model
            if phase_name == "add_to_model" or "add_to_model" in phases_done:
                alpha_a = min(1.0, t_frac * 2) if phase_name == "add_to_model" and "add_to_model" not in phases_done else 1.0

                # Interpolate between stage 0 and stage 1
                blend = alpha_a
                pred_blend = (1 - blend) * stage0["cumulative_plot"] + blend * stage1["cumulative_plot"]

                ax_top.plot(x_plot, pred_blend, color=PURPLE, lw=3,
                            zorder=4, label="Tree 1 + Tree 2")
                ax_top.plot(x_plot, stage0["cumulative_plot"], color=ACCENT2,
                            lw=1.5, alpha=0.3, zorder=3, ls="--")
                ax_top.set_title("Step 4: Add Tree 2 to the model", fontsize=14,
                                 color=PURPLE, fontweight="bold", pad=5)
                ax_top.legend(loc="upper left", fontsize=9, framealpha=0.9)

                # Show new residuals
                new_residuals = stage1["residuals"]
                colors = [GREEN if r >= 0 else ACCENT2 for r in new_residuals]
                ax_bot.scatter(x_data, new_residuals, c=colors, s=40,
                               zorder=3, alpha=alpha_a, edgecolors="white", linewidths=0.5)
                ax_bot.axhline(0, color=TEXT, lw=1, alpha=0.3)
                ax_bot.set_title("New (smaller) residuals", fontsize=12,
                                 color=PURPLE, fontweight="bold", pad=5)

            # Phase: show improvement
            if phase_name == "new_residuals":
                ax_top.plot(x_plot, stage1["cumulative_plot"], color=PURPLE,
                            lw=3, zorder=4)
                ax_top.set_title("Residuals are smaller \u2192 model improved!", fontsize=14,
                                 color=GREEN, fontweight="bold", pad=5)

                new_residuals = stage1["residuals"]
                colors = [GREEN if r >= 0 else ACCENT2 for r in new_residuals]
                ax_bot.scatter(x_data, new_residuals, c=colors, s=40,
                               zorder=3, edgecolors="white", linewidths=0.5)
                ax_bot.axhline(0, color=TEXT, lw=1, alpha=0.3)

                alpha_n = min(1.0, t_frac * 2) if "new_residuals" not in phases_done else 1.0
                ax_bot.text(5, r_range * 0.7,
                            "Repeat: fit another tree to these residuals!",
                            fontsize=13, ha="center", color=PURPLE,
                            fontweight="bold", alpha=alpha_n,
                            bbox=dict(boxstyle="round,pad=0.3", fc=PURPLE + "15",
                                      ec=PURPLE, alpha=0.8 * alpha_n))

            frames.append(fig_to_pil(fig))
            durations.append(500)
        phases_done.add(phase_name)

    save_gif(frames, durations, "xgb_slide03_residual_fitting.gif")


# =====================================================================
# SLIDE 4 — GIF: Learning rate tradeoff
# =====================================================================
def make_slide4():
    phases = [
        ("fast", 10),
        ("slow", 10),
        ("comparison", 10),
    ]

    frames, durations, phases_done = [], [], set()

    for phase_name, n_frames in phases:
        for fi in range(n_frames):
            t_frac = fi / max(n_frames - 1, 1)
            fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

            fig.text(0.5, 0.95, "Learning Rate: Controlling the Step Size",
                     fontsize=30, fontweight="bold", color=TEXT, ha="center")
            fig.text(0.5, 0.895,
                     "Smaller learning rate = more trees needed, but often better results",
                     fontsize=16, color=SUB, ha="center", style="italic")

            info = [
                (9.3, "Learning Rate (\u03b7)", 17, ACCENT, "bold"),
                (8.2, "Scales how much each", 13, TEXT, "normal"),
                (7.4, "new tree contributes", 13, TEXT, "normal"),
                (6.2, "High \u03b7 (e.g. 0.5):", 14, ACCENT2, "bold"),
                (5.4, "Fast learning, fewer", 13, ACCENT2, "normal"),
                (4.7, "trees, risk overfitting", 13, ACCENT2, "normal"),
                (3.4, "Low \u03b7 (e.g. 0.1):", 14, GREEN, "bold"),
                (2.6, "Slow learning, needs", 13, GREEN, "normal"),
                (1.9, "more trees, often", 13, GREEN, "normal"),
                (1.2, "generalizes better", 13, GREEN, "normal"),
            ]
            draw_info_panel(fig, info)

            ax = fig.add_axes([0.36, 0.08, 0.60, 0.76])
            ax.set_xlim(-0.5, 10.5)
            y_range = max(abs(y_data.min()), abs(y_data.max())) + 1.5
            ax.set_ylim(-y_range, y_range)
            ax.grid(True, color=GRID_COLOR, ls="--", lw=0.5, alpha=0.5)
            ax.set_xlabel("x", fontsize=12, color=SUB)
            ax.set_ylabel("y", fontsize=12, color=SUB)

            ax.scatter(x_data, y_data, c=ACCENT, s=40, zorder=3,
                       edgecolors="white", linewidths=0.5, label="Data")
            ax.plot(x_plot, y_true_plot, color=GRID_COLOR, lw=2, ls=":",
                    zorder=2, label="True pattern")

            if phase_name == "fast":
                # Show fast learning rate at different round counts
                round_idx = min(14, int(t_frac * 14))
                alpha_f = min(1.0, t_frac * 2)
                ax.plot(x_plot, stages_fast[round_idx]["cumulative_plot"],
                        color=ACCENT2, lw=3, alpha=alpha_f, zorder=4,
                        label=f"\u03b7=0.5, {round_idx + 1} trees")
                mse = np.mean((y_data - stages_fast[round_idx]["cumulative_train"]) ** 2)
                ax.set_title(f"Learning Rate = 0.5  |  Trees: {round_idx + 1}  |  MSE: {mse:.2f}",
                             fontsize=16, color=ACCENT2, fontweight="bold", pad=10)

            elif phase_name == "slow":
                round_idx = min(14, int(t_frac * 14))
                alpha_s = min(1.0, t_frac * 2)
                ax.plot(x_plot, stages_slow[round_idx]["cumulative_plot"],
                        color=GREEN, lw=3, alpha=alpha_s, zorder=4,
                        label=f"\u03b7=0.1, {round_idx + 1} trees")
                mse = np.mean((y_data - stages_slow[round_idx]["cumulative_train"]) ** 2)
                ax.set_title(f"Learning Rate = 0.1  |  Trees: {round_idx + 1}  |  MSE: {mse:.2f}",
                             fontsize=16, color=GREEN, fontweight="bold", pad=10)

            else:
                alpha_c = min(1.0, t_frac * 2) if "comparison" not in phases_done else 1.0
                ax.plot(x_plot, stages_fast[-1]["cumulative_plot"],
                        color=ACCENT2, lw=2.5, alpha=alpha_c, zorder=4,
                        label="\u03b7=0.5 (15 trees)")
                ax.plot(x_plot, stages_slow[-1]["cumulative_plot"],
                        color=GREEN, lw=2.5, alpha=alpha_c, zorder=4,
                        label="\u03b7=0.1 (15 trees)")
                ax.set_title("Comparison: Same number of trees, different learning rates",
                             fontsize=15, color=ACCENT, fontweight="bold", pad=10)

            ax.legend(loc="upper left", fontsize=10, framealpha=0.9)

            frames.append(fig_to_pil(fig))
            durations.append(500)
        phases_done.add(phase_name)

    save_gif(frames, durations, "xgb_slide04_learning_rate.gif")


# =====================================================================
# SLIDE 5 — GIF: Boosting vs Random Forest comparison
# =====================================================================
def make_slide5():
    # Classification comparison
    np.random.seed(42)
    cA1 = np.random.randn(20, 2) * 0.8 + [3, 7]
    cA2 = np.random.randn(15, 2) * 0.7 + [7, 3]
    class_a = np.vstack([cA1, cA2])
    cB1 = np.random.randn(20, 2) * 0.8 + [7, 7]
    cB2 = np.random.randn(15, 2) * 0.7 + [3, 3]
    class_b = np.vstack([cB1, cB2])
    all_pts = np.vstack([class_a, class_b])
    all_labels = np.array([0] * len(class_a) + [1] * len(class_b))

    def gini_local(labels):
        if len(labels) == 0:
            return 0.0
        p = np.mean(labels == 0)
        return 1 - p**2 - (1 - p)**2

    def build_tree_local(X, y, max_depth=3, depth=0):
        node = {"pred": 0 if np.mean(y == 0) >= 0.5 else 1}
        if depth >= max_depth or len(y) < 4 or gini_local(y) < 0.05:
            return node
        best_g, best_f, best_t = 999, 0, 0
        for f in range(X.shape[1]):
            for t in np.percentile(X[:, f], np.linspace(10, 90, 15)):
                left, right = y[X[:, f] <= t], y[X[:, f] > t]
                if len(left) == 0 or len(right) == 0:
                    continue
                g = (len(left) * gini_local(left) + len(right) * gini_local(right)) / len(y)
                if g < best_g:
                    best_g, best_f, best_t = g, f, t
        if best_g >= gini_local(y):
            return node
        node["f"], node["t"] = best_f, best_t
        mask = X[:, best_f] <= best_t
        node["left"] = build_tree_local(X[mask], y[mask], max_depth, depth + 1)
        node["right"] = build_tree_local(X[~mask], y[~mask], max_depth, depth + 1)
        return node

    def predict_local(node, X):
        if "f" not in node:
            return np.full(len(X), node["pred"])
        preds = np.zeros(len(X), dtype=int)
        mask = X[:, node["f"]] <= node["t"]
        preds[mask] = predict_local(node["left"], X[mask])
        preds[~mask] = predict_local(node["right"], X[~mask])
        return preds

    grid_res = 80
    xx, yy = np.meshgrid(np.linspace(0, 10, grid_res), np.linspace(0, 10, grid_res))
    grid_pts = np.c_[xx.ravel(), yy.ravel()]

    # Random Forest
    np.random.seed(42)
    rf_preds = np.zeros((len(grid_pts), 10))
    for i in range(10):
        idx = np.random.choice(len(all_pts), size=len(all_pts), replace=True)
        t = build_tree_local(all_pts[idx], all_labels[idx], max_depth=3)
        rf_preds[:, i] = predict_local(t, grid_pts)
    pred_rf = (np.mean(rf_preds, axis=1) >= 0.5).astype(int).reshape(xx.shape)

    # Simple boosted classifier (weighted stumps)
    np.random.seed(42)
    weights = np.ones(len(all_labels)) / len(all_labels)
    boosted_scores = np.zeros(len(grid_pts))
    for i in range(10):
        t = build_tree_local(all_pts, all_labels, max_depth=2)
        train_pred = predict_local(t, all_pts)
        err = np.sum(weights * (train_pred != all_labels))
        err = max(err, 1e-10)
        alpha = 0.5 * np.log((1 - err) / err)
        weights *= np.exp(-alpha * (2 * (train_pred == all_labels).astype(float) - 1))
        weights /= weights.sum()
        grid_pred = predict_local(t, grid_pts)
        boosted_scores += alpha * (2 * grid_pred - 1)
    pred_boost = (boosted_scores >= 0).astype(int).reshape(xx.shape)

    cmap_bg = ListedColormap([ACCENT + "22", ACCENT2 + "22"])

    phases = [
        ("rf", 10),
        ("boost", 10),
        ("side_by_side", 8),
    ]

    frames, durations, phases_done = [], [], set()

    for phase_name, n_frames in phases:
        for fi in range(n_frames):
            t_frac = fi / max(n_frames - 1, 1)
            fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

            fig.text(0.5, 0.95, "Random Forest vs Gradient Boosting",
                     fontsize=30, fontweight="bold", color=TEXT, ha="center")
            fig.text(0.5, 0.895,
                     "Both are ensemble methods, but they combine trees differently",
                     fontsize=16, color=SUB, ha="center", style="italic")

            if phase_name != "side_by_side" and "side_by_side" not in phases_done:
                ax = fig.add_axes([0.08, 0.08, 0.84, 0.76])
                ax.set_xlim(0, 10)
                ax.set_ylim(0, 10)
                ax.set_aspect("equal")
                ax.grid(True, color=GRID_COLOR, ls="--", lw=0.5, alpha=0.3)

                alpha_bg = min(1.0, t_frac * 2) if phase_name not in phases_done else 1.0

                if phase_name == "rf":
                    pred, title, tc = pred_rf, "Random Forest (10 trees)", GREEN
                else:
                    pred, title, tc = pred_boost, "Gradient Boosting (10 rounds)", ORANGE

                ax.set_title(title, fontsize=20, fontweight="bold", color=tc, pad=10)
                ax.contourf(xx, yy, pred, levels=[-0.5, 0.5, 1.5],
                            cmap=cmap_bg, alpha=alpha_bg, zorder=1)
                ax.contour(xx, yy, pred, levels=[0.5],
                           colors=[TEXT], linewidths=2, alpha=alpha_bg, zorder=2)
                ax.scatter(class_a[:, 0], class_a[:, 1], c=ACCENT, s=60,
                           zorder=3, edgecolors="white", linewidths=0.5)
                ax.scatter(class_b[:, 0], class_b[:, 1], c=ACCENT2, s=60,
                           zorder=3, edgecolors="white", linewidths=0.5)
            else:
                alpha_both = min(1.0, t_frac * 2) if "side_by_side" not in phases_done else 1.0
                for pi, (pred, label, tc) in enumerate([
                    (pred_rf, "Random Forest", GREEN),
                    (pred_boost, "Gradient Boosting", ORANGE)
                ]):
                    x0 = 0.06 + pi * 0.48
                    ax = fig.add_axes([x0, 0.08, 0.42, 0.76])
                    ax.set_xlim(0, 10)
                    ax.set_ylim(0, 10)
                    ax.set_aspect("equal")
                    ax.grid(True, color=GRID_COLOR, ls="--", lw=0.5, alpha=0.3)
                    ax.set_title(label, fontsize=16, fontweight="bold", color=tc, pad=8)

                    ax.contourf(xx, yy, pred, levels=[-0.5, 0.5, 1.5],
                                cmap=cmap_bg, alpha=alpha_both, zorder=1)
                    ax.contour(xx, yy, pred, levels=[0.5],
                               colors=[TEXT], linewidths=2, alpha=alpha_both, zorder=2)
                    ax.scatter(class_a[:, 0], class_a[:, 1], c=ACCENT, s=40,
                               zorder=3, edgecolors="white", linewidths=0.5)
                    ax.scatter(class_b[:, 0], class_b[:, 1], c=ACCENT2, s=40,
                               zorder=3, edgecolors="white", linewidths=0.5)

                fig.text(0.27, 0.03, "Parallel: averages many views",
                         fontsize=13, color=GREEN, ha="center", fontweight="bold",
                         alpha=alpha_both)
                fig.text(0.73, 0.03, "Sequential: refines iteratively",
                         fontsize=13, color=ORANGE, ha="center", fontweight="bold",
                         alpha=alpha_both)

            frames.append(fig_to_pil(fig))
            durations.append(500)
        phases_done.add(phase_name)

    save_gif(frames, durations, "xgb_slide05_rf_vs_boosting.gif")


# =====================================================================
# SLIDE 6 — PNG: Summary
# =====================================================================
def make_slide6():
    fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

    fig.text(0.5, 0.95, "XGBoost / Gradient Boosting: Summary",
             fontsize=30, fontweight="bold", color=TEXT, ha="center")
    fig.text(0.5, 0.895,
             "The go-to algorithm for structured/tabular data competitions and production ML",
             fontsize=16, color=SUB, ha="center", style="italic")

    ax_l = fig.add_axes([0.04, 0.08, 0.43, 0.74])
    ax_l.set_xlim(0, 10)
    ax_l.set_ylim(0, 10)
    ax_l.axis("off")
    bg_l = FancyBboxPatch((0.1, 0.1), 9.8, 9.8,
                           boxstyle="round,pad=0.4",
                           facecolor=PANEL_BG, edgecolor=GREEN, lw=2)
    ax_l.add_patch(bg_l)

    left_lines = [
        (9.2, "Strengths", 22, GREEN, "bold"),
        (7.8, "\u2713  State-of-the-art accuracy", 14, TEXT, "normal"),
        (6.8, "\u2713  Handles missing data", 14, TEXT, "normal"),
        (5.8, "\u2713  Built-in regularization", 14, TEXT, "normal"),
        (4.8, "\u2713  Feature importance", 14, TEXT, "normal"),
        (3.8, "\u2713  Fast (parallel tree", 14, TEXT, "normal"),
        (3.1, "    building in XGBoost)", 14, TEXT, "normal"),
        (1.8, "Dominant in Kaggle", 14, PURPLE, "bold"),
        (0.9, "competitions!", 14, PURPLE, "bold"),
    ]
    for yp, txt, fs, col, fw in left_lines:
        ax_l.text(5, yp, txt, fontsize=fs, color=col, ha="center", fontweight=fw)

    ax_r = fig.add_axes([0.53, 0.08, 0.43, 0.74])
    ax_r.set_xlim(0, 10)
    ax_r.set_ylim(0, 10)
    ax_r.axis("off")
    bg_r = FancyBboxPatch((0.1, 0.1), 9.8, 9.8,
                           boxstyle="round,pad=0.4",
                           facecolor=PANEL_BG, edgecolor=ACCENT2, lw=2)
    ax_r.add_patch(bg_r)

    right_lines = [
        (9.2, "Watch Out For", 22, ACCENT2, "bold"),
        (7.8, "\u2717  Many hyperparameters", 14, TEXT, "normal"),
        (6.8, "\u2717  Can overfit with too", 14, TEXT, "normal"),
        (6.1, "    many rounds", 14, TEXT, "normal"),
        (5.1, "\u2717  Slower to train than", 14, TEXT, "normal"),
        (4.4, "    Random Forest", 14, TEXT, "normal"),
        (3.4, "\u2717  Less interpretable", 14, TEXT, "normal"),
        (2.0, "Key hyperparameters:", 14, ORANGE, "bold"),
        (1.1, "learning rate, max depth,", 13, ORANGE, "normal"),
        (0.4, "n_estimators", 13, ORANGE, "normal"),
    ]
    for yp, txt, fs, col, fw in right_lines:
        ax_r.text(5, yp, txt, fontsize=fs, color=col, ha="center", fontweight=fw)

    fig.text(0.5, 0.02,
             "XGBoost = eXtreme Gradient Boosting: a fast, regularized implementation of gradient boosting",
             fontsize=13, color=PURPLE, ha="center", fontweight="bold")

    save_png(fig, "xgb_slide06_summary.png")


# =====================================================================
# Main
# =====================================================================
if __name__ == "__main__":
    print("Generating XGBoost / Gradient Boosting slides...")
    print("\n[Slide 1] Intro: Forest vs Boosting (PNG)")
    make_slide1()
    print("\n[Slide 2] Boosting intuition (GIF)")
    make_slide2()
    print("\n[Slide 3] Residual fitting (GIF)")
    make_slide3()
    print("\n[Slide 4] Learning rate (GIF)")
    make_slide4()
    print("\n[Slide 5] RF vs Boosting comparison (GIF)")
    make_slide5()
    print("\n[Slide 6] Summary (PNG)")
    make_slide6()
    print("\nDone!")
