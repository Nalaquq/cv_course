"""
Generate slides + GIFs explaining the ML workflow: start with a hypothesis,
measure error, adjust via learning rate, and split data to avoid overfitting.

Narrative flow:
  1. PNG  — We have a hypothesis: "X predicts Y." How do we test it?
  2. GIF  — What is error? Measuring how wrong the model is.
  3. GIF  — Reducing error: gradient descent & the learning rate.
  4. GIF  — Learning rate too small vs just right vs too large.
  5. GIF  — The trap: testing on training data hides overfitting.
  6. PNG  — The solution: train / test split (and validation).
  7. GIF  — Full workflow: train, validate, pick best, final test.
  8. PNG  — Summary: hypothesis → error → learning rate → data splits.
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.lines import Line2D
from PIL import Image
from scipy.ndimage import uniform_filter1d

# ── Paths ────────────────────────────────────────────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(SCRIPT_DIR, "demo_photos")
os.makedirs(OUT_DIR, exist_ok=True)

# ── Style (matches course slides) ────────────────────────────────────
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
    """Draw a left-side info panel with text lines."""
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


# ── Loss curve helpers ───────────────────────────────────────────────
def loss_fn(w):
    return 0.5 * (w - 3.0) ** 2 + 0.3


def loss_grad(w):
    return w - 3.0


# ── Shared regression data ──────────────────────────────────────────
# Concrete scenario: "hours studied" predicts "exam score (out of 100)"
np.random.seed(7)
X_ALL = np.linspace(0.5, 9.5, 20)          # hours studied
TRUE_SLOPE = 7.5
TRUE_INT = 25.0
Y_ALL = TRUE_SLOPE * X_ALL + TRUE_INT + np.random.randn(20) * 6.0  # exam scores


# =====================================================================
# SLIDE 1 — PNG: We have a hypothesis
# =====================================================================
def make_slide1():
    fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

    fig.text(0.5, 0.95, "Starting Point: We Have a Hypothesis",
             fontsize=30, fontweight="bold", color=TEXT, ha="center")
    fig.text(0.5, 0.895,
             "\"Students who study more hours score higher on the exam.\"  "
             "Can we predict how much?",
             fontsize=16, color=SUB, ha="center", style="italic")

    info = [
        (9.3, "The Process", 17, ACCENT, "bold"),
        (8.2, "1. State a hypothesis", 13, TEXT, "normal"),
        (7.3, '   "More study hours', 13, PURPLE, "bold"),
        (6.6, '    = higher score"', 13, PURPLE, "bold"),
        (5.5, "2. Collect data from", 13, TEXT, "normal"),
        (4.8, "   past students", 13, TEXT, "normal"),
        (3.7, "3. Fit a model:", 13, TEXT, "normal"),
        (3.0, "   hours \u2192 score", 13, TEXT, "normal"),
        (1.9, "4. Measure the error", 13, ACCENT2, "bold"),
        (0.9, "5. Reduce the error", 13, GREEN, "bold"),
        (0.0, "But how?", 14, ORANGE, "bold"),
    ]
    draw_info_panel(fig, info)

    # Right: show the data
    ax = fig.add_axes([0.36, 0.14, 0.58, 0.68])
    ax.set_xlim(-0.5, 10.5)
    ax.set_ylim(10, 110)
    ax.grid(True, color=GRID_COLOR, ls="--", lw=0.5, alpha=0.5)
    ax.set_xlabel("Hours Studied", fontsize=13, color=SUB)
    ax.set_ylabel("Exam Score", fontsize=13, color=SUB)
    ax.set_title("20 students: hours studied vs exam score",
                 fontsize=16, fontweight="bold", color=ACCENT, pad=10)

    ax.scatter(X_ALL, Y_ALL, c=ACCENT, s=90, zorder=5,
               edgecolors="white", linewidths=0.5)

    # Equation box — bottom-center of the plot, below the data cloud
    ax.text(5.0, 16, "score = ? \u00b7 hours + ?",
            fontsize=22, color=ORANGE, fontweight="bold",
            ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.5", fc="white",
                      ec=ORANGE, alpha=0.9, lw=2),
            zorder=10)

    # Hypothesis annotation — upper-right where there's open space
    ax.annotate("Hypothesis:\nmore hours = higher score",
                xy=(6.5, Y_ALL[12]), xytext=(3.0, 103),
                fontsize=13, color=PURPLE, fontweight="bold",
                ha="center",
                arrowprops=dict(arrowstyle="-|>", color=PURPLE, lw=2))

    save_png(fig, "lr_slide01_hypothesis.png")


# =====================================================================
# SLIDE 2 — GIF: What is error?
# =====================================================================
def make_slide2():
    """Show a model prediction line, then reveal error bars one by one."""
    pred_slope, pred_int = 6.0, 30.0  # slightly wrong model
    x_line = np.linspace(0, 10, 100)
    y_pred_line = pred_slope * x_line + pred_int
    y_pred_at_x = pred_slope * X_ALL + pred_int
    errors = Y_ALL - y_pred_at_x
    mse = np.mean(errors ** 2)

    phases = [
        ("show_data", 5),
        ("show_model", 6),
        ("show_errors", 14),
        ("show_mse", 8),
    ]

    frames = []
    durations = []
    phases_done = set()

    for phase_name, n_frames in phases:
        for fi in range(n_frames):
            t = fi / max(n_frames - 1, 1)
            fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

            fig.text(0.5, 0.95, "Measuring Error: How Wrong Is the Model?",
                     fontsize=30, fontweight="bold", color=TEXT, ha="center")
            fig.text(0.5, 0.895,
                     "Error = the gap between the predicted score and the actual score",
                     fontsize=16, color=SUB, ha="center", style="italic")

            info = [
                (9.3, "What is Error?", 17, ACCENT, "bold"),
                (8.2, "Our model predicts a", 13, TEXT, "normal"),
                (7.5, "score for each student.", 13, TEXT, "normal"),
                (6.4, "The error is the", 13, TEXT, "normal"),
                (5.7, "distance between the", 13, TEXT, "normal"),
                (5.0, "prediction and reality.", 13, TEXT, "normal"),
                (3.8, "We square the errors", 13, ACCENT2, "bold"),
                (3.1, "so negatives don't", 13, TEXT, "normal"),
                (2.4, "cancel positives.", 13, TEXT, "normal"),
                (1.2, "MSE = mean of all", 13, ORANGE, "bold"),
                (0.5, "squared errors", 13, ORANGE, "bold"),
            ]
            draw_info_panel(fig, info)

            ax = fig.add_axes([0.36, 0.14, 0.58, 0.68])
            ax.set_xlim(-0.5, 10.5)
            ax.set_ylim(10, 110)
            ax.grid(True, color=GRID_COLOR, ls="--", lw=0.5, alpha=0.5)
            ax.set_xlabel("Hours Studied", fontsize=13, color=SUB)
            ax.set_ylabel("Exam Score", fontsize=13, color=SUB)

            # Data points
            alpha_d = 1.0
            if phase_name == "show_data" and "show_data" not in phases_done:
                alpha_d = min(1.0, t * 2)
            ax.scatter(X_ALL, Y_ALL, c=ACCENT, s=80, zorder=5,
                       edgecolors="white", linewidths=0.5, alpha=alpha_d,
                       label="Actual scores")

            # Model line
            if phase_name != "show_data" or "show_data" in phases_done:
                alpha_m = 1.0
                if phase_name == "show_model" and "show_model" not in phases_done:
                    alpha_m = min(1.0, t * 2)
                ax.plot(x_line, y_pred_line, color=ACCENT2, lw=2.5,
                        alpha=alpha_m, zorder=3, label="Model prediction")

            # Error bars revealed progressively
            if phase_name == "show_errors" and "show_errors" not in phases_done:
                n_show = max(1, int(t * len(X_ALL)))
                for i in range(n_show):
                    ax.plot([X_ALL[i], X_ALL[i]], [Y_ALL[i], y_pred_at_x[i]],
                            color=ORANGE, lw=2, alpha=0.8, zorder=4)
            elif "show_errors" in phases_done:
                for i in range(len(X_ALL)):
                    ax.plot([X_ALL[i], X_ALL[i]], [Y_ALL[i], y_pred_at_x[i]],
                            color=ORANGE, lw=2, alpha=0.8, zorder=4)

            # MSE number
            if "show_errors" in phases_done:
                alpha_mse = 1.0
                if phase_name == "show_mse" and "show_mse" not in phases_done:
                    alpha_mse = min(1.0, t * 2)
                ax.text(2.5, 100,
                        f"MSE = {mse:.1f}",
                        fontsize=18, color=ORANGE, fontweight="bold",
                        ha="center", alpha=alpha_mse,
                        bbox=dict(boxstyle="round,pad=0.4", fc="white",
                                  ec=ORANGE, alpha=0.9 * alpha_mse, lw=2))
                ax.text(2.5, 91,
                        "Can we make this\nnumber smaller?",
                        fontsize=13, color=GREEN, fontweight="bold",
                        ha="center", alpha=alpha_mse)

            if "show_model" in phases_done:
                ax.legend(loc="lower right", fontsize=11, framealpha=0.9)

            frames.append(fig_to_pil(fig))
            durations.append(500)

        phases_done.add(phase_name)

    save_gif(frames, durations, "lr_slide02_what_is_error.gif")


# =====================================================================
# SLIDE 2b — GIF: Where does the loss curve come from?
# Bridge: try many slopes, plot MSE for each → reveals the bowl
# =====================================================================
def make_slide2b():
    """Try different slopes for score = slope * hours + intercept,
    compute MSE for each, and plot them — building the loss curve
    that students will see in slide 3."""
    fixed_int = 30.0  # keep intercept fixed for simplicity
    slope_range = np.linspace(-2, 15, 200)
    mse_values = np.array([
        np.mean((Y_ALL - (s * X_ALL + fixed_int)) ** 2)
        for s in slope_range
    ])
    best_slope = slope_range[np.argmin(mse_values)]
    best_mse = np.min(mse_values)

    # Pick a handful of slope "guesses" to highlight
    guess_slopes = [0.0, 3.0, 5.0, 7.0, best_slope, 10.0, 13.0]

    phases = [
        ("show_scatter", 5),
        ("try_slopes", len(guess_slopes) * 5),
        ("reveal_curve", 10),
        ("connect", 8),
    ]

    frames = []
    durations = []
    phases_done = set()

    for phase_name, n_frames in phases:
        for fi in range(n_frames):
            t = fi / max(n_frames - 1, 1)
            fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

            fig.text(0.5, 0.95,
                     "Where Does the Loss Curve Come From?",
                     fontsize=30, fontweight="bold", color=TEXT, ha="center")
            fig.text(0.5, 0.895,
                     "Try different slopes, measure MSE for each — "
                     "the errors trace out a curve",
                     fontsize=16, color=SUB, ha="center", style="italic")

            info = [
                (9.3, "Key Insight", 17, ACCENT, "bold"),
                (8.2, "Our model is:", 13, TEXT, "normal"),
                (7.4, "score = slope \u00b7 hours", 12, PURPLE, "bold"),
                (6.7, "           + 30", 12, PURPLE, "bold"),
                (5.5, "What if we try every", 13, TEXT, "normal"),
                (4.8, "possible slope and", 13, TEXT, "normal"),
                (4.1, "record the MSE?", 13, TEXT, "normal"),
                (2.9, "We get a curve!", 14, GREEN, "bold"),
                (2.1, "The bottom of that", 13, TEXT, "normal"),
                (1.4, "curve is the best", 13, TEXT, "normal"),
                (0.7, "slope — lowest error.", 13, TEXT, "normal"),
            ]
            draw_info_panel(fig, info)

            # Left plot: scatter + current trial line
            ax_scatter = fig.add_axes([0.35, 0.14, 0.28, 0.68])
            ax_scatter.set_xlim(-0.5, 10.5)
            ax_scatter.set_ylim(10, 110)
            ax_scatter.grid(True, color=GRID_COLOR, ls="--", lw=0.5, alpha=0.5)
            ax_scatter.set_xlabel("Hours Studied", fontsize=11, color=SUB)
            ax_scatter.set_ylabel("Exam Score", fontsize=11, color=SUB)
            ax_scatter.set_title("Data + trial line", fontsize=14,
                                 fontweight="bold", color=ACCENT, pad=8)

            # Data always visible
            alpha_d = 1.0
            if phase_name == "show_scatter" and "show_scatter" not in phases_done:
                alpha_d = min(1.0, t * 2)
            ax_scatter.scatter(X_ALL, Y_ALL, c=ACCENT, s=60, zorder=5,
                               edgecolors="white", linewidths=0.5, alpha=alpha_d)

            # Right plot: MSE vs slope (builds up)
            ax_loss = fig.add_axes([0.68, 0.14, 0.28, 0.68])
            ax_loss.set_xlim(-3, 16)
            ax_loss.set_ylim(-20, max(mse_values) * 1.05)
            ax_loss.grid(True, color=GRID_COLOR, ls="--", lw=0.5, alpha=0.5)
            ax_loss.set_xlabel("Slope value", fontsize=11, color=SUB)
            ax_loss.set_ylabel("MSE (error)", fontsize=11, color=SUB)
            ax_loss.set_title("Error for each slope", fontsize=14,
                              fontweight="bold", color=ORANGE, pad=8)

            # Phase: try slopes one at a time
            if phase_name == "try_slopes":
                n_guesses = len(guess_slopes)
                guess_frac = t * n_guesses
                guess_idx = min(int(guess_frac), n_guesses - 1)
                sub_t = guess_frac - guess_idx

                # Show all previous trial lines faded
                for gi in range(guess_idx):
                    s = guess_slopes[gi]
                    mse_s = np.mean((Y_ALL - (s * X_ALL + fixed_int)) ** 2)
                    x_l = np.linspace(0, 10, 50)
                    ax_scatter.plot(x_l, s * x_l + fixed_int,
                                    color="#cccccc", lw=1, alpha=0.4, zorder=2)
                    ax_loss.plot(s, mse_s, 'o', color=ORANGE,
                                markersize=8, alpha=0.5, zorder=5)

                # Current trial line — bold
                s_cur = guess_slopes[guess_idx]
                mse_cur = np.mean((Y_ALL - (s_cur * X_ALL + fixed_int)) ** 2)
                alpha_cur = min(1.0, sub_t * 3)
                x_l = np.linspace(0, 10, 50)
                y_l = np.clip(s_cur * x_l + fixed_int, 10, 110)
                ax_scatter.plot(x_l, y_l, color=ACCENT2, lw=2.5,
                                alpha=alpha_cur, zorder=3)
                ax_scatter.text(8.5, 105,
                                f"slope = {s_cur:.1f}",
                                fontsize=12, color=ACCENT2, fontweight="bold",
                                ha="center", alpha=alpha_cur,
                                bbox=dict(boxstyle="round,pad=0.2", fc="white",
                                          ec=ACCENT2, alpha=0.8 * alpha_cur))

                # Error bars for current trial
                y_pred_cur = s_cur * X_ALL + fixed_int
                for i in range(len(X_ALL)):
                    ax_scatter.plot([X_ALL[i], X_ALL[i]],
                                   [Y_ALL[i], np.clip(y_pred_cur[i], 10, 110)],
                                   color=ORANGE, lw=1.5, alpha=0.5 * alpha_cur,
                                   zorder=4)

                # Current point on loss plot
                ax_loss.plot(s_cur, mse_cur, 'o', color=ACCENT2,
                             markersize=12, zorder=7, alpha=alpha_cur,
                             markeredgecolor="black", markeredgewidth=1.5)
                ax_loss.text(s_cur, mse_cur + max(mse_values) * 0.06,
                             f"MSE={mse_cur:.0f}",
                             fontsize=10, color=ACCENT2, fontweight="bold",
                             ha="center", alpha=alpha_cur)

            # After trying slopes: show all dots
            if "try_slopes" in phases_done:
                for s in guess_slopes:
                    mse_s = np.mean((Y_ALL - (s * X_ALL + fixed_int)) ** 2)
                    ax_loss.plot(s, mse_s, 'o', color=ORANGE,
                                markersize=8, alpha=0.6, zorder=5)

                # Best line on scatter
                x_l = np.linspace(0, 10, 50)
                ax_scatter.plot(x_l, best_slope * x_l + fixed_int,
                                color=GREEN, lw=2.5, zorder=3)
                ax_scatter.text(8.5, 105,
                                f"best slope = {best_slope:.1f}",
                                fontsize=11, color=GREEN, fontweight="bold",
                                ha="center",
                                bbox=dict(boxstyle="round,pad=0.2", fc="white",
                                          ec=GREEN, alpha=0.9))

            # Reveal the full continuous curve
            if phase_name == "reveal_curve" or "reveal_curve" in phases_done:
                alpha_c = 1.0
                if phase_name == "reveal_curve" and "reveal_curve" not in phases_done:
                    n_show = max(1, int(t * len(slope_range)))
                    ax_loss.plot(slope_range[:n_show], mse_values[:n_show],
                                color=ACCENT, lw=2.5, zorder=3)
                else:
                    ax_loss.plot(slope_range, mse_values,
                                color=ACCENT, lw=2.5, zorder=3)

            # Mark the minimum
            if "reveal_curve" in phases_done:
                alpha_m = 1.0
                if phase_name == "connect" and "connect" not in phases_done:
                    alpha_m = min(1.0, t * 2)
                ax_loss.plot(best_slope, best_mse, 'v', color=GREEN,
                             markersize=14, zorder=8, alpha=alpha_m)
                ax_loss.text(best_slope, best_mse - max(mse_values) * 0.07,
                             f"minimum\nslope={best_slope:.1f}",
                             fontsize=11, color=GREEN, fontweight="bold",
                             ha="center", alpha=alpha_m)

            # Connect message
            if phase_name == "connect" or "connect" in phases_done:
                alpha_msg = 1.0
                if phase_name == "connect" and "connect" not in phases_done:
                    alpha_msg = min(1.0, t * 2)
                fig.text(0.52, 0.04,
                         "This is the loss curve! "
                         "Gradient descent walks downhill to find the minimum.",
                         fontsize=15, color=GREEN, fontweight="bold",
                         ha="center", alpha=alpha_msg)

            frames.append(fig_to_pil(fig))
            durations.append(500)

        phases_done.add(phase_name)

    save_gif(frames, durations, "lr_slide02b_loss_curve_origin.gif")


# =====================================================================
# SLIDE 2c — GIF: From "try every slope" to "walk downhill smartly"
# =====================================================================
def make_slide2c():
    """Show that trying every slope is slow; gradient descent is smarter —
    it reads the slope of the curve to know which way to step."""
    fixed_int = 30.0
    slope_range = np.linspace(-2, 15, 200)
    mse_values = np.array([
        np.mean((Y_ALL - (s * X_ALL + fixed_int)) ** 2)
        for s in slope_range
    ])
    best_slope_idx = np.argmin(mse_values)
    best_slope = slope_range[best_slope_idx]

    # Build a smooth MSE function for gradient-descent-like stepping
    # We'll do simple numerical gradient on the discrete curve
    def mse_at(s):
        return np.mean((Y_ALL - (s * X_ALL + fixed_int)) ** 2)

    def mse_grad(s, h=0.01):
        return (mse_at(s + h) - mse_at(s - h)) / (2 * h)

    # Gradient descent path
    lr = 0.002
    w = 13.0  # start far right
    gd_path = [w]
    for _ in range(25):
        w = w - lr * mse_grad(w)
        gd_path.append(w)
    gd_path = np.array(gd_path)
    n_gd = len(gd_path)

    phases = [
        ("brute_force", 8),
        ("problem", 6),
        ("idea", 6),
        ("descend", 18),
        ("done", 8),
    ]

    frames = []
    durations = []
    phases_done = set()

    for phase_name, n_frames in phases:
        for fi in range(n_frames):
            t = fi / max(n_frames - 1, 1)
            fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

            fig.text(0.5, 0.95,
                     "Gradient Descent: A Smarter Way Down",
                     fontsize=30, fontweight="bold", color=TEXT, ha="center")
            fig.text(0.5, 0.895,
                     "Instead of trying every slope, read the curve's tilt "
                     "and step downhill",
                     fontsize=16, color=SUB, ha="center", style="italic")

            info = [
                (9.3, "The Problem", 17, ACCENT2, "bold"),
                (8.2, "Trying every slope", 13, TEXT, "normal"),
                (7.5, "works but is slow.", 13, TEXT, "normal"),
                (6.3, "Smarter approach:", 14, GREEN, "bold"),
                (5.5, "1. Pick a starting slope", 13, TEXT, "normal"),
                (4.7, "2. Check: is the curve", 13, TEXT, "normal"),
                (4.0, "   tilting left or right?", 13, TEXT, "normal"),
                (3.1, "3. Step in the downhill", 13, TEXT, "normal"),
                (2.4, "   direction", 13, TEXT, "normal"),
                (1.4, "4. Repeat until the", 13, TEXT, "normal"),
                (0.7, "   bottom is reached!", 13, GREEN, "bold"),
            ]
            draw_info_panel(fig, info)

            ax = fig.add_axes([0.38, 0.14, 0.56, 0.68])
            ax.set_xlim(-3, 16)
            ax.set_ylim(-50, max(mse_values) * 1.05)
            ax.grid(True, color=GRID_COLOR, ls="--", lw=0.5, alpha=0.5)
            ax.set_xlabel("Slope value", fontsize=13, color=SUB)
            ax.set_ylabel("MSE (error)", fontsize=13, color=SUB)

            # Loss curve always visible
            ax.plot(slope_range, mse_values, color=ACCENT, lw=3, zorder=3)

            # Phase 1: brute-force dots covering the whole curve
            if phase_name == "brute_force":
                n_dots = max(1, int(t * 40))
                bf_slopes = np.linspace(-1, 14, 40)[:n_dots]
                for s in bf_slopes:
                    ax.plot(s, mse_at(s), 'o', color=ORANGE, markersize=5,
                            alpha=0.6, zorder=5)
                ax.set_title("Brute force: try every slope?", fontsize=16,
                             fontweight="bold", color=ORANGE, pad=10)

            elif "brute_force" in phases_done and "descend" not in phases_done:
                # Show all brute force dots faded
                bf_slopes = np.linspace(-1, 14, 40)
                for s in bf_slopes:
                    ax.plot(s, mse_at(s), 'o', color=ORANGE, markersize=4,
                            alpha=0.2, zorder=5)

            # Phase 2: "this is slow" label
            if phase_name == "problem" or ("problem" in phases_done
                                            and "idea" not in phases_done):
                alpha_p = 1.0
                if phase_name == "problem" and "problem" not in phases_done:
                    alpha_p = min(1.0, t * 2)
                ax.text(6.5, max(mse_values) * 0.85,
                        "40 tries and we're still guessing!\nWith many parameters, "
                        "this is impossible.",
                        fontsize=13, color=ACCENT2, fontweight="bold",
                        ha="center", alpha=alpha_p,
                        bbox=dict(boxstyle="round,pad=0.4", fc="white",
                                  ec=ACCENT2, alpha=0.9 * alpha_p))
                ax.set_title("Brute force: too slow!", fontsize=16,
                             fontweight="bold", color=ACCENT2, pad=10)

            # Phase 3: "but the curve's tilt tells us which way to go"
            if phase_name == "idea" or ("idea" in phases_done
                                         and "descend" not in phases_done):
                alpha_i = 1.0
                if phase_name == "idea" and "idea" not in phases_done:
                    alpha_i = min(1.0, t * 2)
                # Tangent line at starting point
                s0 = gd_path[0]
                g0 = mse_grad(s0)
                tang_s = np.linspace(s0 - 2, s0 + 2, 50)
                tang_mse = mse_at(s0) + g0 * (tang_s - s0)
                ax.plot(tang_s, tang_mse, color=ORANGE, lw=2, ls="--",
                        alpha=0.7 * alpha_i, zorder=4)
                ax.plot(s0, mse_at(s0), 'o', color=ACCENT2, markersize=14,
                        zorder=7, markeredgecolor="black", markeredgewidth=1.5,
                        alpha=alpha_i)
                ax.annotate("The slope of the curve\ntells us which way is downhill!",
                            xy=(s0 - 1.5, mse_at(s0) + g0 * (-1.5)),
                            xytext=(s0 - 5, mse_at(s0) + g0 * (-1.5) + 150),
                            fontsize=12, color=ORANGE, fontweight="bold",
                            ha="center", alpha=alpha_i,
                            arrowprops=dict(arrowstyle="->", color=ORANGE,
                                            lw=1.5, alpha=alpha_i))
                ax.set_title("Read the tilt \u2192 step downhill", fontsize=16,
                             fontweight="bold", color=GREEN, pad=10)

            # Phase 4: gradient descent steps
            if phase_name == "descend":
                step_frac = t * (n_gd - 1)
                step_int = min(int(step_frac), n_gd - 2)
                step_sub = step_frac - step_int

                # Trail
                for s in range(step_int + 1):
                    ax.plot(gd_path[s], mse_at(gd_path[s]), 'o',
                            color=ACCENT2, markersize=6, alpha=0.3, zorder=6)

                # Current position
                w_cur = gd_path[step_int] + step_sub * (
                    gd_path[min(step_int + 1, n_gd - 1)] - gd_path[step_int])
                ax.plot(w_cur, mse_at(w_cur), 'o', color=ACCENT2,
                        markersize=14, zorder=7, markeredgecolor="black",
                        markeredgewidth=1.5)

                # Step arrow
                if step_int < n_gd - 2:
                    ax.annotate("",
                                xy=(gd_path[step_int + 1],
                                    mse_at(gd_path[step_int + 1])),
                                xytext=(gd_path[step_int],
                                        mse_at(gd_path[step_int])),
                                arrowprops=dict(arrowstyle="-|>", color=GREEN,
                                                lw=2, alpha=0.6),
                                zorder=5)

                ax.set_title("Gradient descent: step downhill!", fontsize=16,
                             fontweight="bold", color=GREEN, pad=10)
                ax.text(14.5, max(mse_values) * 0.9,
                        f"Step {step_int + 1}",
                        fontsize=13, color=TEXT, fontweight="bold",
                        ha="center",
                        bbox=dict(boxstyle="round,pad=0.2", fc=PANEL_BG,
                                  ec=ACCENT, alpha=0.9))
                ax.text(14.5, max(mse_values) * 0.78,
                        f"slope = {w_cur:.1f}\nMSE = {mse_at(w_cur):.0f}",
                        fontsize=11, color=SUB, ha="center",
                        fontfamily="monospace")

            # Phase 5: done
            if "descend" in phases_done:
                # Full trail
                for s in range(n_gd):
                    ax.plot(gd_path[s], mse_at(gd_path[s]), 'o',
                            color=ACCENT2, markersize=5, alpha=0.3, zorder=6)
                ax.plot(gd_path[-1], mse_at(gd_path[-1]), 'o',
                        color=ACCENT2, markersize=14, zorder=7,
                        markeredgecolor="black", markeredgewidth=1.5)
                ax.plot(best_slope, np.min(mse_values), 'v', color=GREEN,
                        markersize=14, zorder=8)

                alpha_done = 1.0
                if phase_name == "done" and "done" not in phases_done:
                    alpha_done = min(1.0, t * 2)
                ax.text(gd_path[-1] + 0.5, mse_at(gd_path[-1]) + 80,
                        f"Found it!\nslope \u2248 {gd_path[-1]:.1f}\n"
                        f"MSE = {mse_at(gd_path[-1]):.0f}",
                        fontsize=13, color=GREEN, fontweight="bold",
                        ha="center", alpha=alpha_done,
                        bbox=dict(boxstyle="round,pad=0.3", fc="white",
                                  ec=GREEN, alpha=0.9 * alpha_done))
                ax.set_title("Gradient descent: found the best slope!",
                             fontsize=16, fontweight="bold",
                             color=GREEN, pad=10)

                fig.text(0.68, 0.04,
                         "Only ~25 steps instead of trying every value!",
                         fontsize=14, color=PURPLE, fontweight="bold",
                         ha="center", alpha=alpha_done)

            frames.append(fig_to_pil(fig))
            durations.append(500)

        phases_done.add(phase_name)

    save_gif(frames, durations, "lr_slide02c_gradient_descent_bridge.gif")


# =====================================================================
# SLIDE 3 — GIF: Gradient descent & learning rate
# =====================================================================
def make_slide3():
    """Ball rolling down loss curve toward minimum."""
    lr = 0.3
    w_start = 7.5
    n_steps = 12

    w_path = [w_start]
    w = w_start
    for _ in range(n_steps):
        w = w - lr * loss_grad(w)
        w_path.append(w)
    w_path = np.array(w_path)

    phases = [
        ("show_curve", 6),
        ("explain", 5),
        ("descend", n_steps * 3),
        ("arrived", 8),
    ]

    frames = []
    durations = []
    phases_done = set()

    for phase_name, n_frames in phases:
        for fi in range(n_frames):
            t = fi / max(n_frames - 1, 1)
            fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

            fig.text(0.5, 0.95, "Reducing Error: Gradient Descent",
                     fontsize=30, fontweight="bold", color=TEXT, ha="center")
            fig.text(0.5, 0.895,
                     "Adjust the model's parameters step by step to minimize the loss",
                     fontsize=16, color=SUB, ha="center", style="italic")

            info = [
                (9.3, "How It Works", 17, ACCENT, "bold"),
                (8.2, "1. Start with a", 13, TEXT, "normal"),
                (7.5, "   random guess", 13, TEXT, "normal"),
                (6.4, "2. Compute the slope", 13, TEXT, "normal"),
                (5.7, "   (gradient) of the", 13, TEXT, "normal"),
                (5.0, "   loss function", 13, TEXT, "normal"),
                (3.9, "3. Take a step in the", 13, TEXT, "normal"),
                (3.2, "   downhill direction", 13, TEXT, "normal"),
                (2.1, "4. Repeat!", 14, GREEN, "bold"),
                (1.0, "The learning rate (\u03b1)", 13, ACCENT2, "bold"),
                (0.3, "controls step size.", 13, ACCENT2, "normal"),
            ]
            draw_info_panel(fig, info)

            ax = fig.add_axes([0.38, 0.14, 0.56, 0.68])
            w_plot = np.linspace(-1, 8, 300)
            l_plot = loss_fn(w_plot)
            ax.set_xlim(-1.5, 8.5)
            ax.set_ylim(-0.5, 12)
            ax.grid(True, color=GRID_COLOR, ls="--", lw=0.5, alpha=0.5)
            ax.set_xlabel("Model parameter (w)", fontsize=13, color=SUB)
            ax.set_ylabel("Loss (error)", fontsize=13, color=SUB)

            # Loss curve
            alpha_curve = 1.0
            if phase_name == "show_curve" and "show_curve" not in phases_done:
                alpha_curve = min(1.0, t * 2)
            ax.plot(w_plot, l_plot, color=ACCENT, lw=3, alpha=alpha_curve, zorder=3)
            ax.text(3.0, -0.2, "minimum", fontsize=11, color=GREEN,
                    ha="center", alpha=alpha_curve, fontweight="bold")
            ax.plot(3.0, loss_fn(3.0), marker="v", color=GREEN, markersize=10,
                    zorder=5, alpha=alpha_curve)

            # Tangent / slope explanation
            if phase_name == "explain" or ("explain" in phases_done and "descend" not in phases_done):
                alpha_e = 1.0
                if phase_name == "explain" and "explain" not in phases_done:
                    alpha_e = min(1.0, t * 2)
                w0 = w_path[0]
                g0 = loss_grad(w0)
                tang_x = np.linspace(w0 - 1.5, w0 + 1.5, 50)
                tang_y = loss_fn(w0) + g0 * (tang_x - w0)
                ax.plot(tang_x, tang_y, color=ORANGE, lw=2, ls="--",
                        alpha=0.7 * alpha_e, zorder=4)
                ax.annotate("slope (gradient)",
                            xy=(w0 - 1.0, loss_fn(w0) + g0 * (-1.0)),
                            xytext=(w0 - 2.5, loss_fn(w0) + g0 * (-1.0) + 2.0),
                            fontsize=12, color=ORANGE, fontweight="bold",
                            alpha=alpha_e,
                            arrowprops=dict(arrowstyle="->", color=ORANGE,
                                            lw=1.5, alpha=alpha_e))
                ax.plot(w0, loss_fn(w0), 'o', color=ACCENT2, markersize=14,
                        zorder=7, markeredgecolor="black", markeredgewidth=1.5,
                        alpha=alpha_e)

            # Descent animation
            if phase_name == "descend":
                step_frac = t * n_steps
                step_int = min(int(step_frac), n_steps - 1)
                step_sub = step_frac - step_int

                for s in range(step_int + 1):
                    ax.plot(w_path[s], loss_fn(w_path[s]), 'o', color=ACCENT2,
                            markersize=7, alpha=0.3, zorder=6)

                w_cur = w_path[step_int] + step_sub * (
                    w_path[min(step_int + 1, n_steps)] - w_path[step_int])
                l_cur = loss_fn(w_cur)
                ax.plot(w_cur, l_cur, 'o', color=ACCENT2, markersize=14,
                        zorder=7, markeredgecolor="black", markeredgewidth=1.5)

                if step_int < n_steps - 1:
                    ax.annotate("",
                                xy=(w_path[step_int + 1],
                                    loss_fn(w_path[step_int + 1])),
                                xytext=(w_path[step_int],
                                        loss_fn(w_path[step_int])),
                                arrowprops=dict(arrowstyle="-|>", color=GREEN,
                                                lw=2, alpha=0.6),
                                zorder=5)

                ax.text(7.5, 11.0, f"Step {step_int + 1}/{n_steps}",
                        fontsize=14, color=TEXT, fontweight="bold", ha="center",
                        bbox=dict(boxstyle="round,pad=0.3", fc=PANEL_BG,
                                  ec=ACCENT, alpha=0.9))
                ax.text(7.5, 9.8, f"w = {w_cur:.2f}",
                        fontsize=13, color=SUB, ha="center",
                        fontfamily="monospace")
                ax.text(7.5, 8.8, f"Loss = {l_cur:.2f}",
                        fontsize=13, color=ACCENT2, ha="center",
                        fontfamily="monospace", fontweight="bold")

            if "descend" in phases_done:
                for s in range(len(w_path)):
                    ax.plot(w_path[s], loss_fn(w_path[s]), 'o', color=ACCENT2,
                            markersize=5, alpha=0.3, zorder=6)
                ax.plot(w_path[-1], loss_fn(w_path[-1]), 'o', color=ACCENT2,
                        markersize=14, zorder=7, markeredgecolor="black",
                        markeredgewidth=1.5)

                alpha_a = 1.0
                if phase_name == "arrived" and "arrived" not in phases_done:
                    alpha_a = min(1.0, t * 2)
                ax.text(w_path[-1], loss_fn(w_path[-1]) + 1.2,
                        f"Converged!\nw = {w_path[-1]:.2f}, "
                        f"Loss = {loss_fn(w_path[-1]):.2f}",
                        fontsize=13, color=GREEN, fontweight="bold",
                        ha="center", alpha=alpha_a,
                        bbox=dict(boxstyle="round,pad=0.3", fc="white",
                                  ec=GREEN, alpha=0.9 * alpha_a))

            frames.append(fig_to_pil(fig))
            durations.append(500)

        phases_done.add(phase_name)

    save_gif(frames, durations, "lr_slide03_gradient_descent.gif")


# =====================================================================
# SLIDE 4 — GIF: Learning rate comparison (too small / just right / too large)
# =====================================================================
def make_slide4():
    lr_configs = [
        (0.03, "Too Small (\u03b1 = 0.03)", ACCENT, "Barely moves!"),
        (0.3,  "Just Right (\u03b1 = 0.3)", GREEN, "Smooth convergence"),
        (1.05, "Too Large (\u03b1 = 1.05)", ACCENT2, "Overshoots!"),
    ]
    w_start = 7.0
    n_steps = 20

    paths = []
    for lr_val, _, _, _ in lr_configs:
        w = w_start
        path = [w]
        for _ in range(n_steps):
            w = w - lr_val * loss_grad(w)
            w = np.clip(w, -5, 12)
            path.append(w)
        paths.append(np.array(path))

    total_anim_frames = n_steps * 2
    phases = [
        ("intro", 6),
        ("animate", total_anim_frames),
        ("hold", 8),
    ]

    frames = []
    durations = []
    phases_done = set()

    for phase_name, n_frames in phases:
        for fi in range(n_frames):
            t = fi / max(n_frames - 1, 1)
            fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

            fig.text(0.5, 0.95, "The Learning Rate Controls Step Size",
                     fontsize=30, fontweight="bold", color=TEXT, ha="center")
            fig.text(0.5, 0.895,
                     "Too small = slow, too large = unstable, just right = smooth convergence",
                     fontsize=16, color=SUB, ha="center", style="italic")

            w_plot = np.linspace(-2, 10, 300)
            l_plot = loss_fn(w_plot)

            for pi, (lr_val, title, color, annotation) in enumerate(lr_configs):
                x0 = 0.05 + pi * 0.32
                ax = fig.add_axes([x0, 0.14, 0.28, 0.66])
                ax.set_xlim(-2, 10)
                ax.set_ylim(-0.5, 14)
                ax.grid(True, color=GRID_COLOR, ls="--", lw=0.5, alpha=0.3)
                ax.set_title(title, fontsize=14, fontweight="bold",
                             color=color, pad=8)
                ax.set_xlabel("w", fontsize=11, color=SUB)
                if pi == 0:
                    ax.set_ylabel("Loss", fontsize=11, color=SUB)

                alpha_curve = 1.0
                if phase_name == "intro" and "intro" not in phases_done:
                    alpha_curve = min(1.0, t * 2)
                ax.plot(w_plot, l_plot, color="#888888", lw=2,
                        alpha=alpha_curve, zorder=2)

                path = paths[pi]
                if phase_name == "animate":
                    step_frac = t * n_steps
                    step_int = min(int(step_frac), n_steps - 1)

                    for s in range(step_int + 1):
                        ws = path[s]
                        ls = loss_fn(ws)
                        if -2 <= ws <= 10 and ls <= 14:
                            ax.plot(ws, ls, 'o', color=color, markersize=5,
                                    alpha=0.3, zorder=5)

                    w_cur = path[min(step_int + 1, n_steps)]
                    l_cur = loss_fn(w_cur)
                    if -2 <= w_cur <= 10:
                        ax.plot(w_cur, min(l_cur, 13.5), 'o', color=color,
                                markersize=12, zorder=7,
                                markeredgecolor="black", markeredgewidth=1.5)

                elif "animate" in phases_done:
                    for s in range(len(path)):
                        ws = path[s]
                        ls = loss_fn(ws)
                        if -2 <= ws <= 10 and ls <= 14:
                            ax.plot(ws, ls, 'o', color=color, markersize=4,
                                    alpha=0.3, zorder=5)
                    w_final = path[-1]
                    l_final = loss_fn(w_final)
                    if -2 <= w_final <= 10:
                        ax.plot(w_final, min(l_final, 13.5), 'o', color=color,
                                markersize=12, zorder=7,
                                markeredgecolor="black", markeredgewidth=1.5)

                    alpha_ann = 1.0
                    if phase_name == "hold" and "hold" not in phases_done:
                        alpha_ann = min(1.0, t * 2)
                    ax.text(4.0, 12.5, annotation,
                            fontsize=12, color=color, fontweight="bold",
                            ha="center", alpha=alpha_ann,
                            bbox=dict(boxstyle="round,pad=0.3", fc="white",
                                      ec=color, alpha=0.85 * alpha_ann))

            frames.append(fig_to_pil(fig))
            durations.append(400)

        phases_done.add(phase_name)

    save_gif(frames, durations, "lr_slide04_learning_rate_comparison.gif")


# =====================================================================
# SLIDE 5 — GIF: The trap — testing on training data
# =====================================================================
def make_slide5():
    """Show a model that fits training data perfectly (memorizes) but
    fails on new test points. The 'aha' moment for why we need splits.

    Key layout fix: all score callouts go in a dedicated bar BELOW the
    plot so nothing overlaps with the curves or data points."""
    np.random.seed(42)
    # Training data — spread out more so the poly doesn't go wild
    x_train = np.array([1, 2, 3, 4, 5, 6, 7, 8], dtype=float)
    y_train = np.array([2.1, 3.8, 3.2, 5.5, 4.8, 7.2, 6.1, 8.5])

    # Test data (same relationship, new points)
    x_test = np.array([1.5, 3.5, 5.5, 7.5])
    y_test = np.array([2.9, 4.0, 5.8, 7.0])

    # Overfit model (high-degree polynomial)
    poly_coef = np.polyfit(x_train, y_train, 7)
    poly_fn = np.poly1d(poly_coef)

    # Simple model (linear fit)
    lin_coef = np.polyfit(x_train, y_train, 1)
    lin_fn = np.poly1d(lin_coef)

    x_smooth = np.linspace(0.8, 8.2, 200)

    # Compute errors
    overfit_train_err = np.mean((y_train - poly_fn(x_train)) ** 2)
    overfit_test_err = np.mean((y_test - poly_fn(x_test)) ** 2)
    simple_train_err = np.mean((y_train - lin_fn(x_train)) ** 2)
    simple_test_err = np.mean((y_test - lin_fn(x_test)) ** 2)

    phases = [
        ("show_train", 5),
        ("fit_overfit", 8),
        ("train_score", 8),
        ("reveal_test", 8),
        ("test_score", 8),
        ("show_simple", 10),
    ]

    frames = []
    durations = []
    phases_done = set()

    for phase_name, n_frames in phases:
        for fi in range(n_frames):
            t = fi / max(n_frames - 1, 1)
            fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

            fig.text(0.5, 0.95,
                     "The Trap: Testing on Training Data",
                     fontsize=30, fontweight="bold", color=TEXT, ha="center")
            fig.text(0.5, 0.895,
                     "A model can memorize training data perfectly — "
                     "but fail on new data!",
                     fontsize=16, color=SUB, ha="center", style="italic")

            info = [
                (9.3, "The Problem", 17, ACCENT2, "bold"),
                (8.2, "If we test the model", 13, TEXT, "normal"),
                (7.5, "on the same data it", 13, TEXT, "normal"),
                (6.8, "was trained on...", 13, TEXT, "normal"),
                (5.6, "It looks perfect!", 14, ACCENT2, "bold"),
                (4.8, "But it just memorized", 13, TEXT, "normal"),
                (4.1, "the answers, like a", 13, TEXT, "normal"),
                (3.4, "student who memorizes", 13, TEXT, "normal"),
                (2.7, "the answer key.", 13, TEXT, "normal"),
                (1.5, "Solution:", 14, GREEN, "bold"),
                (0.7, "Test on data the model", 13, GREEN, "normal"),
                (0.0, "has never seen!", 13, GREEN, "bold"),
            ]
            draw_info_panel(fig, info)

            # Plot is taller and sits higher — leave room below for score bar
            ax = fig.add_axes([0.36, 0.22, 0.58, 0.62])
            ax.set_xlim(0.3, 8.7)
            ax.set_ylim(0, 10)
            ax.grid(True, color=GRID_COLOR, ls="--", lw=0.5, alpha=0.5)
            ax.set_xlabel("X", fontsize=13, color=SUB)
            ax.set_ylabel("Y", fontsize=13, color=SUB)

            # Training data always visible
            alpha_train = 1.0
            if phase_name == "show_train" and "show_train" not in phases_done:
                alpha_train = min(1.0, t * 2)
            ax.scatter(x_train, y_train, c=ACCENT, s=100, zorder=5,
                       edgecolors="white", linewidths=0.5, alpha=alpha_train,
                       label="Training data")

            # Overfit curve
            if "show_train" in phases_done:
                alpha_fit = 1.0
                if phase_name == "fit_overfit" and "fit_overfit" not in phases_done:
                    alpha_fit = min(1.0, t * 2)

                y_overfit = poly_fn(x_smooth)
                y_overfit_clipped = np.clip(y_overfit, -1, 12)
                ax.plot(x_smooth, y_overfit_clipped, color=PURPLE, lw=2.5,
                        alpha=alpha_fit, zorder=3,
                        label="Overfit model (degree 7)")

            # Reveal test points
            if "train_score" in phases_done:
                alpha_test = 1.0
                if phase_name == "reveal_test" and "reveal_test" not in phases_done:
                    alpha_test = min(1.0, t * 2)
                ax.scatter(x_test, y_test, c=ACCENT2, s=120, marker="D",
                           zorder=6, edgecolors="black", linewidths=1.0,
                           alpha=alpha_test, label="Test data (unseen)")

                # Error lines from test points to overfit curve
                if "reveal_test" in phases_done or (
                        phase_name == "reveal_test" and t > 0.5):
                    for i in range(len(x_test)):
                        pred_y = np.clip(poly_fn(x_test[i]), 0, 10)
                        ax.plot([x_test[i], x_test[i]],
                                [y_test[i], pred_y],
                                color=ACCENT2, lw=2, ls="--",
                                alpha=0.7 * alpha_test, zorder=4)

            # Simple model line (final phase only)
            if "test_score" in phases_done:
                alpha_simple = 1.0
                if phase_name == "show_simple" and "show_simple" not in phases_done:
                    alpha_simple = min(1.0, t * 2)
                ax.plot(x_smooth, lin_fn(x_smooth), color=GREEN, lw=2.5,
                        alpha=alpha_simple, zorder=3, ls="-",
                        label="Simple model (linear)")

            ax.legend(loc="upper left", fontsize=10, framealpha=0.9)

            # ── Score bar: BELOW the plot using fig.text ──
            # This avoids all overlap with chart content.
            bar_y = 0.12  # below the axes bottom (0.22)

            # Phase: train_score — show overfit training error
            if "fit_overfit" in phases_done and "test_score" not in phases_done:
                alpha_s = 1.0
                if phase_name == "train_score" and "train_score" not in phases_done:
                    alpha_s = min(1.0, t * 2)
                fig.text(0.65, bar_y,
                         f"Overfit model \u2014 Training error: "
                         f"{overfit_train_err:.4f}   "
                         "Almost zero! Looks great...",
                         fontsize=14, color=PURPLE, fontweight="bold",
                         ha="center", alpha=alpha_s)

            # Phase: test_score — show overfit test error (replaces train)
            if "reveal_test" in phases_done and "show_simple" not in phases_done:
                alpha_ts = 1.0
                if phase_name == "test_score" and "test_score" not in phases_done:
                    alpha_ts = min(1.0, t * 2)
                fig.text(0.65, bar_y,
                         f"Overfit model \u2014 Test error: "
                         f"{overfit_test_err:.2f}   "
                         "Much worse on new data!",
                         fontsize=14, color=ACCENT2, fontweight="bold",
                         ha="center", alpha=alpha_ts)

            # Phase: show_simple — side-by-side comparison
            if "test_score" in phases_done:
                alpha_cmp = 1.0
                if phase_name == "show_simple" and "show_simple" not in phases_done:
                    alpha_cmp = min(1.0, t * 2)

                # Two score boxes side by side below plot
                # Left: simple model
                fig.text(0.50, bar_y + 0.04,
                         f"Simple model:  "
                         f"Train err = {simple_train_err:.2f}  |  "
                         f"Test err = {simple_test_err:.2f}",
                         fontsize=13, color=GREEN, fontweight="bold",
                         ha="center", alpha=alpha_cmp)
                # Right: overfit model
                fig.text(0.50, bar_y - 0.01,
                         f"Overfit model:  "
                         f"Train err = {overfit_train_err:.4f}  |  "
                         f"Test err = {overfit_test_err:.2f}",
                         fontsize=13, color=PURPLE, fontweight="bold",
                         ha="center", alpha=alpha_cmp)

                fig.text(0.50, bar_y - 0.06,
                         "Lower training error \u2260 better model! "
                         "Test error is what matters.",
                         fontsize=13, color=ACCENT2, fontweight="bold",
                         ha="center", alpha=alpha_cmp)

            frames.append(fig_to_pil(fig))
            durations.append(500)

        phases_done.add(phase_name)

    save_gif(frames, durations, "lr_slide05_overfitting_trap.gif")


# =====================================================================
# SLIDE 6 — PNG: The solution — train / test / validation split
# =====================================================================
def make_slide6():
    fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

    fig.text(0.5, 0.95, "The Solution: Split Your Data",
             fontsize=30, fontweight="bold", color=TEXT, ha="center")
    fig.text(0.5, 0.895,
             "Three subsets, three jobs — never test on what you trained on",
             fontsize=16, color=SUB, ha="center", style="italic")

    # Data bar
    bar_y = 0.78
    bar_h = 0.06
    train_box = FancyBboxPatch(
        (0.06, bar_y), 0.56, bar_h,
        boxstyle="round,pad=0.008", facecolor=ACCENT, alpha=0.25,
        edgecolor=ACCENT, lw=2, transform=fig.transFigure)
    fig.patches.append(train_box)
    fig.text(0.34, bar_y + bar_h / 2, "Training Set (70%)",
             fontsize=14, color=ACCENT, fontweight="bold",
             ha="center", va="center")

    val_box = FancyBboxPatch(
        (0.63, bar_y), 0.12, bar_h,
        boxstyle="round,pad=0.008", facecolor=ORANGE, alpha=0.25,
        edgecolor=ORANGE, lw=2, transform=fig.transFigure)
    fig.patches.append(val_box)
    fig.text(0.69, bar_y + bar_h / 2, "Val (15%)",
             fontsize=13, color=ORANGE, fontweight="bold",
             ha="center", va="center")

    test_box = FancyBboxPatch(
        (0.76, bar_y), 0.12, bar_h,
        boxstyle="round,pad=0.008", facecolor=ACCENT2, alpha=0.25,
        edgecolor=ACCENT2, lw=2, transform=fig.transFigure)
    fig.patches.append(test_box)
    fig.text(0.82, bar_y + bar_h / 2, "Test (15%)",
             fontsize=13, color=ACCENT2, fontweight="bold",
             ha="center", va="center")

    # Three cards
    card_w = 0.27
    card_h = 0.52
    card_y = 0.12
    gap = 0.04
    cards = [
        ("Training Set", ACCENT, [
            "Used to learn",
            "the model's parameters",
            "(weights & biases).",
            "",
            "The model sees these",
            "examples repeatedly",
            "and adjusts to fit them.",
            "",
            "Analogy:",
            "Homework problems",
            "you practice on.",
        ]),
        ("Validation Set", ORANGE, [
            "Used to compare",
            "different models or",
            "hyperparameters.",
            "",
            "Checked during training",
            "to detect overfitting",
            "and pick the best model.",
            "",
            "Analogy:",
            "Practice exams you",
            "use to study smarter.",
        ]),
        ("Test Set", ACCENT2, [
            "Used once at the end",
            "to get an unbiased",
            "measure of performance.",
            "",
            "Never used during",
            "training or tuning!",
            "",
            "Analogy:",
            "The final exam \u2014 you",
            "only see it once.",
        ]),
    ]

    for ci, (title, color, lines) in enumerate(cards):
        cx = 0.06 + ci * (card_w + gap)
        card_bg = FancyBboxPatch(
            (cx, card_y), card_w, card_h,
            boxstyle="round,pad=0.015", facecolor=PANEL_BG,
            edgecolor=color, lw=2.5, transform=fig.transFigure)
        fig.patches.append(card_bg)

        fig.text(cx + card_w / 2, card_y + card_h - 0.04,
                 title, fontsize=18, color=color, fontweight="bold",
                 ha="center", va="top")

        for li, line in enumerate(lines):
            ly = card_y + card_h - 0.09 - li * 0.038
            col = TEXT
            fw = "normal"
            if line.startswith("Analogy"):
                col = PURPLE
                fw = "bold"
            fig.text(cx + card_w / 2, ly, line,
                     fontsize=12, color=col, ha="center", fontweight=fw)

    fig.text(0.5, 0.04,
             "If you tune on the test set, your final score is no longer unbiased!",
             fontsize=14, color=ACCENT2, fontweight="bold", ha="center")

    save_png(fig, "lr_slide06_train_val_test.png")


# =====================================================================
# SLIDE 7 — GIF: Full workflow — train, validate, compare, test
# =====================================================================
def make_slide7():
    """Animate the full workflow: try two algorithms, validate, pick winner, test."""
    np.random.seed(42)
    epochs = np.arange(1, 31)

    # Algorithm A: high learning rate — fast descent but overfits
    train_err_a = 4.5 * np.exp(-0.15 * epochs) + 0.15
    val_err_a = 4.5 * np.exp(-0.10 * epochs) + 0.5 + 0.006 * (epochs - 12) ** 2

    # Algorithm B: moderate learning rate — slower but generalizes
    train_err_b = 4.5 * np.exp(-0.08 * epochs) + 0.35
    val_err_b = 4.5 * np.exp(-0.07 * epochs) + 0.40 + 0.001 * (epochs - 20) ** 2

    train_err_a = uniform_filter1d(train_err_a, 3)
    val_err_a = uniform_filter1d(val_err_a, 3)
    train_err_b = uniform_filter1d(train_err_b, 3)
    val_err_b = uniform_filter1d(val_err_b, 3)

    best_epoch_a = np.argmin(val_err_a) + 1
    best_epoch_b = np.argmin(val_err_b) + 1
    best_val_a = val_err_a[best_epoch_a - 1]
    best_val_b = val_err_b[best_epoch_b - 1]

    winner = "B" if best_val_b < best_val_a else "A"

    phases = [
        ("train_a", 12),
        ("val_a", 8),
        ("train_b", 12),
        ("val_b", 8),
        ("compare", 8),
        ("test", 8),
    ]

    frames = []
    durations = []
    phases_done = set()

    for phase_name, n_frames in phases:
        for fi in range(n_frames):
            t = fi / max(n_frames - 1, 1)
            fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

            fig.text(0.5, 0.95,
                     "Putting It Together: Try, Validate, Pick, Test",
                     fontsize=28, fontweight="bold", color=TEXT, ha="center")
            fig.text(0.5, 0.895,
                     "Train two models, use validation to choose, test once for the final score",
                     fontsize=15, color=SUB, ha="center", style="italic")

            # Info panel — highlight current step
            step_map = {
                "train_a": 1, "val_a": 2, "train_b": 3,
                "val_b": 4, "compare": 5, "test": 6,
            }
            current_step = step_map.get(phase_name, 0)
            info_raw = [
                (9.3, "Workflow", 17, ACCENT, "bold"),
                (8.2, "1. Train Algorithm A", 13, TEXT, "normal"),
                (7.3, "2. Check validation", 13, TEXT, "normal"),
                (6.4, "3. Train Algorithm B", 13, TEXT, "normal"),
                (5.5, "4. Check validation", 13, TEXT, "normal"),
                (4.4, "5. Pick the winner", 13, TEXT, "normal"),
                (3.3, "6. Evaluate on test", 13, TEXT, "normal"),
                (2.2, "   (only once!)", 12, SUB, "normal"),
                (1.0, "This gives us an", 12, PURPLE, "bold"),
                (0.3, "honest final score.", 12, PURPLE, "bold"),
            ]
            highlighted = []
            for yp, txt, fs, col, fw in info_raw:
                matched = False
                for s_num in range(1, 7):
                    if txt.strip().startswith(f"{s_num}.") and s_num == current_step:
                        highlighted.append((yp, txt, fs, ORANGE, "bold"))
                        matched = True
                        break
                if not matched:
                    highlighted.append((yp, txt, fs, col, fw))
            draw_info_panel(fig, highlighted)

            # Two plots side by side
            ax_a = fig.add_axes([0.36, 0.14, 0.28, 0.66])
            ax_b = fig.add_axes([0.68, 0.14, 0.28, 0.66])

            for ax, label in [(ax_a, "Algorithm A (\u03b1 = large)"),
                               (ax_b, "Algorithm B (\u03b1 = moderate)")]:
                ax.set_xlim(0, 32)
                ax.set_ylim(0, 6)
                ax.grid(True, color=GRID_COLOR, ls="--", lw=0.5, alpha=0.3)
                ax.set_xlabel("Epochs", fontsize=11, color=SUB)
                ax.set_title(label, fontsize=13, fontweight="bold",
                             color=ACCENT, pad=8)
            ax_a.set_ylabel("Error", fontsize=11, color=SUB)

            # Model A
            if phase_name == "train_a" and "train_a" not in phases_done:
                n_show = max(1, int(t * 30))
                ax_a.plot(epochs[:n_show], train_err_a[:n_show],
                          color=ACCENT, lw=2.5, label="Train")
            elif "train_a" in phases_done:
                ax_a.plot(epochs, train_err_a, color=ACCENT, lw=2.5,
                          label="Train")

            if phase_name == "val_a" and "val_a" not in phases_done:
                n_show = max(1, int(t * 30))
                ax_a.plot(epochs[:n_show], val_err_a[:n_show],
                          color=ORANGE, lw=2.5, ls="--", label="Validation")
            elif "val_a" in phases_done:
                ax_a.plot(epochs, val_err_a, color=ORANGE, lw=2.5,
                          ls="--", label="Validation")
                ax_a.plot(best_epoch_a, best_val_a, 'o', color=GREEN,
                          markersize=10, zorder=6)
                ax_a.text(best_epoch_a + 1.5, best_val_a + 0.4,
                          f"Best: {best_val_a:.2f}",
                          fontsize=10, color=GREEN, fontweight="bold")

            if "train_a" in phases_done:
                ax_a.legend(loc="upper right", fontsize=9, framealpha=0.9)

            # Model B
            if phase_name == "train_b" and "train_b" not in phases_done:
                n_show = max(1, int(t * 30))
                ax_b.plot(epochs[:n_show], train_err_b[:n_show],
                          color=ACCENT, lw=2.5, label="Train")
            elif "train_b" in phases_done:
                ax_b.plot(epochs, train_err_b, color=ACCENT, lw=2.5,
                          label="Train")

            if phase_name == "val_b" and "val_b" not in phases_done:
                n_show = max(1, int(t * 30))
                ax_b.plot(epochs[:n_show], val_err_b[:n_show],
                          color=ORANGE, lw=2.5, ls="--", label="Validation")
            elif "val_b" in phases_done:
                ax_b.plot(epochs, val_err_b, color=ORANGE, lw=2.5,
                          ls="--", label="Validation")
                ax_b.plot(best_epoch_b, best_val_b, 'o', color=GREEN,
                          markersize=10, zorder=6)
                ax_b.text(best_epoch_b + 1.5, best_val_b + 0.4,
                          f"Best: {best_val_b:.2f}",
                          fontsize=10, color=GREEN, fontweight="bold")

            if "train_b" in phases_done:
                ax_b.legend(loc="upper right", fontsize=9, framealpha=0.9)

            # Compare
            if phase_name == "compare" or "compare" in phases_done:
                alpha_c = 1.0
                if phase_name == "compare" and "compare" not in phases_done:
                    alpha_c = min(1.0, t * 2)
                winner_ax = ax_b if winner == "B" else ax_a
                for spine in winner_ax.spines.values():
                    spine.set_edgecolor(GREEN)
                    spine.set_linewidth(3)
                    spine.set_alpha(alpha_c)

                if "test" not in phases_done:
                    fig.text(0.52, 0.04,
                             f"Algorithm {winner} wins! "
                             "Lower validation error = better generalization.",
                             fontsize=14, color=GREEN, fontweight="bold",
                             ha="center", alpha=alpha_c)

            # Test
            if "compare" in phases_done and (
                    phase_name == "test" or "test" in phases_done):
                alpha_t = 1.0
                if phase_name == "test" and "test" not in phases_done:
                    alpha_t = min(1.0, t * 2)
                test_err = (best_val_b + 0.12) if winner == "B" else (best_val_a + 0.12)
                fig.text(0.52, 0.04,
                         f"Final test error for Algorithm {winner}: "
                         f"{test_err:.2f}  \u2014  "
                         "our unbiased, honest performance estimate!",
                         fontsize=14, color=ACCENT2, fontweight="bold",
                         ha="center", alpha=alpha_t)

            frames.append(fig_to_pil(fig))
            durations.append(500)

        phases_done.add(phase_name)

    save_gif(frames, durations, "lr_slide07_full_workflow.gif")


# =====================================================================
# SLIDE 8 — PNG: Summary
# =====================================================================
def make_slide8():
    fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

    fig.text(0.5, 0.95,
             "Summary: From Hypothesis to Honest Evaluation",
             fontsize=28, fontweight="bold", color=TEXT, ha="center")

    # Four-step flow with arrows
    steps = [
        ("1. Hypothesis", PURPLE,
         "\"X predicts Y.\"\nWe have a question\nwe want to answer."),
        ("2. Measure Error", ACCENT,
         "How wrong is our\nmodel? Use loss\n(e.g. MSE) to quantify."),
        ("3. Reduce Error", ORANGE,
         "Gradient descent +\nlearning rate control\nhow fast we improve."),
        ("4. Split Data", GREEN,
         "Train / Val / Test\nensures we don't\nfool ourselves."),
    ]

    step_w = 0.19
    step_h = 0.52
    step_y = 0.18
    total_w = len(steps) * step_w + (len(steps) - 1) * 0.04
    start_x = (1.0 - total_w) / 2

    for si, (title, color, body) in enumerate(steps):
        sx = start_x + si * (step_w + 0.04)

        # Card
        card = FancyBboxPatch(
            (sx, step_y), step_w, step_h,
            boxstyle="round,pad=0.015", facecolor=PANEL_BG,
            edgecolor=color, lw=2.5, transform=fig.transFigure)
        fig.patches.append(card)

        # Number circle
        fig.text(sx + step_w / 2, step_y + step_h - 0.04,
                 title, fontsize=15, color=color, fontweight="bold",
                 ha="center", va="top")

        # Body text
        for li, line in enumerate(body.split("\n")):
            ly = step_y + step_h - 0.12 - li * 0.045
            fig.text(sx + step_w / 2, ly, line,
                     fontsize=12, color=TEXT, ha="center")

        # Arrow between cards
        if si < len(steps) - 1:
            arrow_x = sx + step_w + 0.005
            fig.text(arrow_x + 0.015, step_y + step_h / 2,
                     "\u2192", fontsize=24, color=SUB,
                     ha="center", va="center")

    # Key takeaways at bottom
    fig.text(0.5, 0.09,
             "Key insight: the test set gives you an honest answer to your hypothesis.",
             fontsize=15, color=GREEN, fontweight="bold", ha="center")
    fig.text(0.5, 0.04,
             "Without proper splits, low error on training data is meaningless.",
             fontsize=14, color=ACCENT2, fontweight="bold", ha="center")

    save_png(fig, "lr_slide08_summary.png")


# =====================================================================
# Main
# =====================================================================
if __name__ == "__main__":
    print("Generating Learning Rate, Error & Data Splits slides...")
    print("\n[Slide 1]  Hypothesis (PNG)")
    make_slide1()
    print("\n[Slide 2]  What is error? (GIF)")
    make_slide2()
    print("\n[Slide 2b] Where does the loss curve come from? (GIF)")
    make_slide2b()
    print("\n[Slide 2c] From brute force to gradient descent (GIF)")
    make_slide2c()
    print("\n[Slide 3]  Gradient descent (GIF)")
    make_slide3()
    print("\n[Slide 4]  Learning rate comparison (GIF)")
    make_slide4()
    print("\n[Slide 5]  Overfitting trap (GIF)")
    make_slide5()
    print("\n[Slide 6]  Train/Val/Test split (PNG)")
    make_slide6()
    print("\n[Slide 7]  Full workflow (GIF)")
    make_slide7()
    print("\n[Slide 8]  Summary (PNG)")
    make_slide8()
    print("\nDone!")
