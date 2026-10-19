"""
Generate slides + GIFs explaining MARS (Multivariate Adaptive Regression Splines).

Slides:
  1. PNG  — What is MARS? Piecewise linear with hinge functions
  2. GIF  — Fitting a single hinge/knot
  3. GIF  — Forward pass: adding basis functions greedily
  4. GIF  — Backward pruning
  5. GIF  — MARS vs polynomial vs decision tree comparison
  6. PNG  — Summary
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


# ── Data ─────────────────────────────────────────────────────────────
np.random.seed(42)
N = 80
x_data = np.sort(np.random.uniform(0, 10, N))
# True function with multiple regimes
y_true_fn = lambda x: np.where(x < 3, 2 + 0.5 * x,
                       np.where(x < 6, 3.5 - 0.8 * (x - 3),
                                1.1 + 0.6 * (x - 6)))
y_data = y_true_fn(x_data) + np.random.randn(N) * 0.35
x_plot = np.linspace(0, 10, 500)
y_true_plot = y_true_fn(x_plot)


# ── Hinge function helpers ───────────────────────────────────────────
def hinge_pos(x, knot):
    """max(0, x - knot)"""
    return np.maximum(0, x - knot)


def hinge_neg(x, knot):
    """max(0, knot - x)"""
    return np.maximum(0, knot - x)


# ── Simple MARS implementation for visualization ─────────────────────
class SimpleMars:
    def __init__(self):
        self.basis = []  # list of (type, knot) or 'intercept'
        self.coefficients = None

    def _build_design(self, x, basis_list):
        """Build design matrix from basis functions."""
        X = np.ones((len(x), 1))  # intercept
        for btype, knot in basis_list:
            if btype == "pos":
                X = np.column_stack([X, hinge_pos(x, knot)])
            elif btype == "neg":
                X = np.column_stack([X, hinge_neg(x, knot)])
        return X

    def forward_pass(self, x, y, max_terms=8):
        """Greedy forward pass: add basis functions one at a time."""
        self.basis = []
        stages = []

        # Stage 0: intercept only
        X = np.ones((len(x), 1))
        coef = np.linalg.lstsq(X, y, rcond=None)[0]
        pred = X @ coef
        mse = np.mean((y - pred) ** 2)
        stages.append({
            "basis": [],
            "coef": coef.copy(),
            "mse": mse,
            "pred_plot": np.full(len(x_plot), coef[0]),
        })

        candidate_knots = np.percentile(x, np.linspace(10, 90, 20))

        for _ in range(max_terms):
            best_mse = np.inf
            best_pair = None

            for knot in candidate_knots:
                # Try adding hinge_pos
                for btype in ["pos", "neg"]:
                    trial_basis = self.basis + [(btype, knot)]
                    X_trial = self._build_design(x, trial_basis)
                    try:
                        coef_trial = np.linalg.lstsq(X_trial, y, rcond=None)[0]
                        pred_trial = X_trial @ coef_trial
                        mse_trial = np.mean((y - pred_trial) ** 2)
                        if mse_trial < best_mse:
                            best_mse = mse_trial
                            best_pair = (btype, knot, coef_trial)
                    except np.linalg.LinAlgError:
                        continue

            if best_pair is None:
                break

            btype, knot, coef = best_pair
            self.basis.append((btype, knot))
            self.coefficients = coef

            X_plot = self._build_design(x_plot, self.basis)
            pred_plot = X_plot @ coef

            stages.append({
                "basis": list(self.basis),
                "coef": coef.copy(),
                "mse": best_mse,
                "pred_plot": pred_plot.copy(),
                "added": (btype, knot),
            })

        return stages

    def backward_prune(self, x, y, stages):
        """Remove basis functions one at a time, keep best at each step."""
        if len(stages) < 3:
            return stages

        full_basis = list(stages[-1]["basis"])
        full_coef = stages[-1]["coef"]
        current_basis = list(full_basis)
        prune_stages = [stages[-1]]

        while len(current_basis) > 1:
            best_mse = np.inf
            best_remove_idx = None
            best_coef = None

            for i in range(len(current_basis)):
                trial_basis = current_basis[:i] + current_basis[i + 1:]
                X_trial = self._build_design(x, trial_basis)
                try:
                    coef_trial = np.linalg.lstsq(X_trial, y, rcond=None)[0]
                    pred_trial = X_trial @ coef_trial
                    mse_trial = np.mean((y - pred_trial) ** 2)
                    if mse_trial < best_mse:
                        best_mse = mse_trial
                        best_remove_idx = i
                        best_coef = coef_trial
                except np.linalg.LinAlgError:
                    continue

            if best_remove_idx is None:
                break

            removed = current_basis[best_remove_idx]
            current_basis = current_basis[:best_remove_idx] + current_basis[best_remove_idx + 1:]

            X_plot = self._build_design(x_plot, current_basis)
            pred_plot = X_plot @ best_coef

            prune_stages.append({
                "basis": list(current_basis),
                "coef": best_coef.copy(),
                "mse": best_mse,
                "pred_plot": pred_plot.copy(),
                "removed": removed,
            })

        return prune_stages


mars = SimpleMars()
forward_stages = mars.forward_pass(x_data, y_data, max_terms=6)
prune_stages = mars.backward_prune(x_data, y_data, forward_stages)


# =====================================================================
# SLIDE 1 — PNG: What is MARS?
# =====================================================================
def make_slide1():
    fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

    fig.text(0.5, 0.95, "MARS: Multivariate Adaptive Regression Splines",
             fontsize=28, fontweight="bold", color=TEXT, ha="center")
    fig.text(0.5, 0.895,
             "Piecewise linear regression that automatically finds where the data changes behavior",
             fontsize=15, color=SUB, ha="center", style="italic")

    info = [
        (9.3, "Core Idea", 17, ACCENT, "bold"),
        (8.2, "Fit the data with", 13, TEXT, "normal"),
        (7.4, "connected line segments", 13, TEXT, "normal"),
        (6.3, "Breakpoints (knots)", 14, GREEN, "bold"),
        (5.5, "mark where the slope", 13, GREEN, "normal"),
        (4.8, "changes.", 13, GREEN, "normal"),
        (3.5, "Uses hinge functions:", 14, ORANGE, "bold"),
        (2.7, "max(0, x \u2212 knot)", 13, ORANGE, "normal"),
        (1.9, "max(0, knot \u2212 x)", 13, ORANGE, "normal"),
        (0.7, "Like a \"smart\" linear model", 12, PURPLE, "bold"),
    ]
    draw_info_panel(fig, info)

    # Right side: show the concept
    ax = fig.add_axes([0.36, 0.14, 0.58, 0.68])
    ax.set_xlim(-0.5, 10.5)
    ax.set_ylim(-0.5, 5)
    ax.grid(True, color=GRID_COLOR, ls="--", lw=0.5, alpha=0.5)
    ax.set_xlabel("x", fontsize=12, color=SUB)
    ax.set_ylabel("y", fontsize=12, color=SUB)
    ax.set_title("Piecewise Linear Fit with Knots", fontsize=18,
                 color=ACCENT, fontweight="bold", pad=10)

    # Data
    ax.scatter(x_data, y_data, c=ACCENT, s=40, zorder=3, alpha=0.6,
               edgecolors="white", linewidths=0.5, label="Data")

    # Show a good MARS fit
    if len(forward_stages) > 3:
        stage = forward_stages[min(4, len(forward_stages) - 1)]
        ax.plot(x_plot, stage["pred_plot"], color=ACCENT2, lw=3, zorder=4,
                label="MARS fit")

        # Mark knots
        for btype, knot in stage["basis"]:
            ax.axvline(knot, color=ORANGE, lw=1.5, ls=":", alpha=0.6, zorder=2)
            ax.scatter([knot], [np.interp(knot, x_plot, stage["pred_plot"])],
                       c=ORANGE, s=100, zorder=5, marker="D",
                       edgecolors="white", linewidths=1)

    ax.legend(loc="upper right", fontsize=11, framealpha=0.9)

    # Hinge function illustrations at bottom
    fig.text(0.50, 0.06, "Hinge functions: the building blocks of MARS",
             fontsize=13, ha="center", color=TEXT, fontweight="bold")

    ax_h1 = fig.add_axes([0.38, 0.01, 0.15, 0.10])
    ax_h2 = fig.add_axes([0.58, 0.01, 0.15, 0.10])
    xh = np.linspace(0, 10, 100)
    knot = 5

    for ax_h, fn, label, col in [(ax_h1, hinge_pos, "max(0, x\u22125)", GREEN),
                                   (ax_h2, hinge_neg, "max(0, 5\u2212x)", ACCENT2)]:
        ax_h.plot(xh, fn(xh, knot), color=col, lw=2)
        ax_h.set_xlim(0, 10)
        ax_h.set_ylim(-0.5, 5.5)
        ax_h.set_title(label, fontsize=9, color=col, fontweight="bold", pad=2)
        ax_h.axvline(knot, color=ORANGE, lw=1, ls=":", alpha=0.5)
        ax_h.set_xticks([])
        ax_h.set_yticks([])
        for spine in ax_h.spines.values():
            spine.set_color(GRID_COLOR)

    save_png(fig, "mars_slide01_intro.png")


# =====================================================================
# SLIDE 2 — GIF: Fitting a single hinge/knot
# =====================================================================
def make_slide2():
    phases = [
        ("show_data", 5),
        ("sweep_knot", 15),
        ("best_knot", 8),
    ]

    # Try different knot positions and compute fit quality
    knot_positions = np.linspace(1, 9, 25)
    mses = []
    fits = []
    for knot in knot_positions:
        X = np.column_stack([np.ones(N), hinge_pos(x_data, knot), hinge_neg(x_data, knot)])
        coef = np.linalg.lstsq(X, y_data, rcond=None)[0]
        X_plot_mat = np.column_stack([np.ones(len(x_plot)),
                                       hinge_pos(x_plot, knot),
                                       hinge_neg(x_plot, knot)])
        pred = X_plot_mat @ coef
        mse = np.mean((y_data - X @ coef) ** 2)
        mses.append(mse)
        fits.append(pred)

    best_idx = np.argmin(mses)
    best_knot = knot_positions[best_idx]

    frames, durations, phases_done = [], [], set()

    for phase_name, n_frames in phases:
        for fi in range(n_frames):
            t = fi / max(n_frames - 1, 1)
            fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

            fig.text(0.5, 0.95, "Finding the Best Knot Position",
                     fontsize=30, fontweight="bold", color=TEXT, ha="center")
            fig.text(0.5, 0.895,
                     "Try different knot locations, keep the one with lowest error",
                     fontsize=16, color=SUB, ha="center", style="italic")

            info = [
                (9.3, "Knot Selection", 17, ACCENT, "bold"),
                (8.2, "For each candidate", 13, TEXT, "normal"),
                (7.4, "knot position:", 13, TEXT, "normal"),
                (6.2, "1. Create hinge", 13, TEXT, "normal"),
                (5.5, "   functions at that knot", 13, TEXT, "normal"),
                (4.3, "2. Fit a linear model", 13, GREEN, "bold"),
                (3.6, "   using those hinges", 13, GREEN, "normal"),
                (2.4, "3. Measure the error", 13, TEXT, "normal"),
                (1.3, "Keep the best knot!", 14, ACCENT2, "bold"),
            ]
            draw_info_panel(fig, info)

            ax = fig.add_axes([0.36, 0.08, 0.60, 0.76])
            ax.set_xlim(-0.5, 10.5)
            ax.set_ylim(-0.5, 5)
            ax.grid(True, color=GRID_COLOR, ls="--", lw=0.5, alpha=0.5)
            ax.set_xlabel("x", fontsize=12, color=SUB)
            ax.set_ylabel("y", fontsize=12, color=SUB)

            ax.scatter(x_data, y_data, c=ACCENT, s=40, zorder=3, alpha=0.6,
                       edgecolors="white", linewidths=0.5)

            if phase_name == "sweep_knot":
                idx = min(len(knot_positions) - 1, int(t * (len(knot_positions) - 1)))
                knot = knot_positions[idx]
                pred = fits[idx]
                mse = mses[idx]

                ax.plot(x_plot, pred, color=ORANGE, lw=2.5, zorder=4)
                ax.axvline(knot, color=ORANGE, lw=2, ls="--", alpha=0.7, zorder=2)
                ax.scatter([knot], [np.interp(knot, x_plot, pred)],
                           c=ORANGE, s=120, zorder=5, marker="D",
                           edgecolors="white", linewidths=1)

                ax.set_title(f"Knot at x = {knot:.1f}  |  MSE = {mse:.3f}",
                             fontsize=16, color=ORANGE, fontweight="bold", pad=10)

            if "sweep_knot" in phases_done:
                alpha_b = min(1.0, t * 2) if phase_name == "best_knot" and "best_knot" not in phases_done else 1.0

                ax.plot(x_plot, fits[best_idx], color=GREEN, lw=3, zorder=4,
                        alpha=alpha_b)
                ax.axvline(best_knot, color=GREEN, lw=2.5, ls="--",
                           alpha=0.8 * alpha_b, zorder=2)
                ax.scatter([best_knot],
                           [np.interp(best_knot, x_plot, fits[best_idx])],
                           c=GREEN, s=150, zorder=5, marker="D",
                           edgecolors="white", linewidths=1.5, alpha=alpha_b)

                ax.set_title(f"Best Knot: x = {best_knot:.1f}  |  MSE = {mses[best_idx]:.3f}",
                             fontsize=16, color=GREEN, fontweight="bold", pad=10)

            frames.append(fig_to_pil(fig))
            durations.append(500)
        phases_done.add(phase_name)

    save_gif(frames, durations, "mars_slide02_knot_fitting.gif")


# =====================================================================
# SLIDE 3 — GIF: Forward pass
# =====================================================================
def make_slide3():
    # Show stages 0 through min(5, len-1)
    max_stage = min(5, len(forward_stages) - 1)
    show_stages = list(range(max_stage + 1))

    phases = [("data", 5)]
    for s in show_stages:
        phases.append((f"stage{s}", 8))

    frames, durations, phases_done = [], [], set()

    for phase_name, n_frames in phases:
        for fi in range(n_frames):
            t = fi / max(n_frames - 1, 1)
            fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

            fig.text(0.5, 0.95, "Forward Pass: Greedily Adding Basis Functions",
                     fontsize=28, fontweight="bold", color=TEXT, ha="center")
            fig.text(0.5, 0.895,
                     "Add the hinge function that reduces error the most, one at a time",
                     fontsize=15, color=SUB, ha="center", style="italic")

            info = [
                (9.3, "Forward Pass", 17, ACCENT, "bold"),
                (8.2, "Start with just an", 13, TEXT, "normal"),
                (7.4, "intercept (flat line)", 13, TEXT, "normal"),
                (6.2, "At each step:", 14, GREEN, "bold"),
                (5.4, "Try every possible", 13, TEXT, "normal"),
                (4.7, "knot position", 13, TEXT, "normal"),
                (3.5, "Add the hinge that", 13, GREEN, "bold"),
                (2.8, "lowers error most", 13, GREEN, "bold"),
                (1.5, "Stop when adding more", 13, ACCENT2, "normal"),
                (0.7, "doesn't help enough", 13, ACCENT2, "normal"),
            ]
            draw_info_panel(fig, info)

            ax = fig.add_axes([0.36, 0.08, 0.60, 0.76])
            ax.set_xlim(-0.5, 10.5)
            ax.set_ylim(-0.5, 5)
            ax.grid(True, color=GRID_COLOR, ls="--", lw=0.5, alpha=0.5)
            ax.set_xlabel("x", fontsize=12, color=SUB)
            ax.set_ylabel("y", fontsize=12, color=SUB)

            ax.scatter(x_data, y_data, c=ACCENT, s=40, zorder=3, alpha=0.6,
                       edgecolors="white", linewidths=0.5)

            # True function
            ax.plot(x_plot, y_true_plot, color=GRID_COLOR, lw=2, ls=":",
                    zorder=2, alpha=0.5)

            current_stage = None
            for s in show_stages:
                if phase_name == f"stage{s}":
                    current_stage = s
                    break

            if current_stage is not None:
                alpha_s = min(1.0, t * 2) if phase_name not in phases_done else 1.0
                stage = forward_stages[current_stage]

                # Show previous fit faded
                if current_stage > 0:
                    prev_stage = forward_stages[current_stage - 1]
                    ax.plot(x_plot, prev_stage["pred_plot"], color=ACCENT2,
                            lw=1.5, alpha=0.3, zorder=3, ls="--")

                ax.plot(x_plot, stage["pred_plot"], color=ACCENT2, lw=3,
                        alpha=alpha_s, zorder=4)

                # Mark knots
                for btype, knot in stage["basis"]:
                    ax.axvline(knot, color=ORANGE, lw=1.5, ls=":", alpha=0.4 * alpha_s)

                # Highlight the newly added knot
                if "added" in stage:
                    btype, knot = stage["added"]
                    ax.axvline(knot, color=GREEN, lw=2.5, ls="--", alpha=0.8 * alpha_s)
                    ax.scatter([knot], [np.interp(knot, x_plot, stage["pred_plot"])],
                               c=GREEN, s=120, zorder=5, marker="D",
                               edgecolors="white", linewidths=1.5, alpha=alpha_s)
                    label = f"max(0, x\u2212{knot:.1f})" if btype == "pos" else f"max(0, {knot:.1f}\u2212x)"
                    ax.text(knot + 0.3,
                            np.interp(knot, x_plot, stage["pred_plot"]) + 0.4,
                            f"+ {label}", fontsize=10, color=GREEN,
                            fontweight="bold", alpha=alpha_s)

                n_terms = len(stage["basis"])
                ax.set_title(f"Step {current_stage}: {n_terms} basis function{'s' if n_terms != 1 else ''}  |  MSE = {stage['mse']:.3f}",
                             fontsize=15, color=ACCENT2, fontweight="bold", pad=10)
            else:
                ax.set_title("Training Data", fontsize=16, color=ACCENT,
                             fontweight="bold", pad=10)

            frames.append(fig_to_pil(fig))
            durations.append(500)
        phases_done.add(phase_name)

    save_gif(frames, durations, "mars_slide03_forward_pass.gif")


# =====================================================================
# SLIDE 4 — GIF: Backward pruning
# =====================================================================
def make_slide4():
    n_prune = min(4, len(prune_stages) - 1)
    show_stages = list(range(n_prune + 1))

    phases = [("full_model", 6)]
    for s in show_stages[1:]:
        phases.append((f"prune{s}", 8))
    phases.append(("best", 8))

    frames, durations, phases_done = [], [], set()

    for phase_name, n_frames in phases:
        for fi in range(n_frames):
            t = fi / max(n_frames - 1, 1)
            fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

            fig.text(0.5, 0.95, "Backward Pruning: Removing Unnecessary Terms",
                     fontsize=28, fontweight="bold", color=TEXT, ha="center")
            fig.text(0.5, 0.895,
                     "After the forward pass, remove terms that don't help generalization",
                     fontsize=15, color=SUB, ha="center", style="italic")

            info = [
                (9.3, "Backward Pruning", 17, ACCENT, "bold"),
                (8.2, "Forward pass may", 13, TEXT, "normal"),
                (7.4, "add too many terms", 13, TEXT, "normal"),
                (6.2, "Pruning removes the", 14, ACCENT2, "bold"),
                (5.4, "least useful term", 13, ACCENT2, "normal"),
                (4.3, "Uses GCV (generalized", 13, TEXT, "normal"),
                (3.6, "cross-validation) to", 13, TEXT, "normal"),
                (2.9, "estimate test error", 13, TEXT, "normal"),
                (1.6, "Prevents overfitting!", 14, GREEN, "bold"),
            ]
            draw_info_panel(fig, info)

            ax = fig.add_axes([0.36, 0.08, 0.60, 0.76])
            ax.set_xlim(-0.5, 10.5)
            ax.set_ylim(-0.5, 5)
            ax.grid(True, color=GRID_COLOR, ls="--", lw=0.5, alpha=0.5)
            ax.set_xlabel("x", fontsize=12, color=SUB)
            ax.set_ylabel("y", fontsize=12, color=SUB)

            ax.scatter(x_data, y_data, c=ACCENT, s=40, zorder=3, alpha=0.6,
                       edgecolors="white", linewidths=0.5)
            ax.plot(x_plot, y_true_plot, color=GRID_COLOR, lw=2, ls=":",
                    zorder=2, alpha=0.5)

            current_stage_idx = None
            if phase_name == "full_model":
                current_stage_idx = 0
            elif phase_name == "best":
                # Find best by MSE among prune stages
                best_idx = min(range(len(prune_stages)),
                               key=lambda i: prune_stages[i]["mse"])
                current_stage_idx = best_idx
            else:
                for s in show_stages[1:]:
                    if phase_name == f"prune{s}":
                        current_stage_idx = s
                        break

            if current_stage_idx is not None:
                stage = prune_stages[min(current_stage_idx, len(prune_stages) - 1)]
                alpha_s = min(1.0, t * 2) if phase_name not in phases_done else 1.0

                ax.plot(x_plot, stage["pred_plot"], color=ACCENT2, lw=3,
                        alpha=alpha_s, zorder=4)

                # Mark remaining knots
                for btype, knot in stage["basis"]:
                    ax.axvline(knot, color=ORANGE, lw=1.5, ls=":", alpha=0.4 * alpha_s)
                    ax.scatter([knot], [np.interp(knot, x_plot, stage["pred_plot"])],
                               c=ORANGE, s=80, zorder=5, marker="D",
                               edgecolors="white", linewidths=1, alpha=alpha_s)

                # Show removed term
                if "removed" in stage:
                    btype, knot = stage["removed"]
                    ax.axvline(knot, color=ACCENT2, lw=2, ls="--", alpha=0.5 * alpha_s)
                    ax.scatter([knot], [np.interp(knot, x_plot, stage["pred_plot"])],
                               c=ACCENT2, s=100, zorder=5, marker="X",
                               edgecolors="white", linewidths=1.5, alpha=alpha_s)

                n_terms = len(stage["basis"])
                title_color = GREEN if phase_name == "best" else ACCENT2
                title_prefix = "Best Model: " if phase_name == "best" else ""
                ax.set_title(f"{title_prefix}{n_terms} basis function{'s' if n_terms != 1 else ''}  |  MSE = {stage['mse']:.3f}",
                             fontsize=15, color=title_color, fontweight="bold", pad=10)

            frames.append(fig_to_pil(fig))
            durations.append(500)
        phases_done.add(phase_name)

    save_gif(frames, durations, "mars_slide04_backward_pruning.gif")


# =====================================================================
# SLIDE 5 — GIF: MARS vs polynomial vs decision tree
# =====================================================================
def make_slide5():
    # Polynomial fits
    poly3_coef = np.polyfit(x_data, y_data, 3)
    poly3_pred = np.polyval(poly3_coef, x_plot)
    poly8_coef = np.polyfit(x_data, y_data, 8)
    poly8_pred = np.polyval(poly8_coef, x_plot)

    # Decision tree (piecewise constant)
    def tree_predict(x_train, y_train, x_test, n_splits=6):
        boundaries = np.linspace(x_train.min(), x_train.max(), n_splits + 1)
        pred = np.zeros(len(x_test))
        for i in range(n_splits):
            mask_train = (x_train >= boundaries[i]) & (x_train < boundaries[i + 1] + 0.01)
            mask_test = (x_test >= boundaries[i]) & (x_test < boundaries[i + 1] + 0.01)
            if np.sum(mask_train) > 0:
                pred[mask_test] = np.mean(y_train[mask_train])
        return pred

    tree_pred = tree_predict(x_data, y_data, x_plot)

    # MARS fit
    mars_stage = forward_stages[min(4, len(forward_stages) - 1)]
    mars_pred = mars_stage["pred_plot"]

    phases = [
        ("polynomial", 10),
        ("tree", 10),
        ("mars", 10),
        ("all", 8),
    ]

    frames, durations, phases_done = [], [], set()

    for phase_name, n_frames in phases:
        for fi in range(n_frames):
            t_frac = fi / max(n_frames - 1, 1)
            fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

            fig.text(0.5, 0.95, "MARS vs Other Approaches",
                     fontsize=30, fontweight="bold", color=TEXT, ha="center")
            fig.text(0.5, 0.895,
                     "How does MARS compare to polynomials and decision trees?",
                     fontsize=16, color=SUB, ha="center", style="italic")

            info = [
                (9.3, "Comparison", 17, ACCENT, "bold"),
                (8.0, "Polynomial:", 14, PURPLE, "bold"),
                (7.2, "Smooth but global,", 13, TEXT, "normal"),
                (6.5, "wiggles at edges", 13, TEXT, "normal"),
                (5.2, "Decision Tree:", 14, ORANGE, "bold"),
                (4.4, "Piecewise constant,", 13, TEXT, "normal"),
                (3.7, "blocky/discontinuous", 13, TEXT, "normal"),
                (2.4, "MARS:", 14, ACCENT2, "bold"),
                (1.6, "Piecewise linear,", 13, TEXT, "normal"),
                (0.9, "continuous, adaptive", 13, TEXT, "normal"),
            ]
            draw_info_panel(fig, info)

            if phase_name != "all" and "all" not in phases_done:
                ax = fig.add_axes([0.36, 0.08, 0.60, 0.76])
                ax.set_xlim(-0.5, 10.5)
                ax.set_ylim(-1, 5.5)
                ax.grid(True, color=GRID_COLOR, ls="--", lw=0.5, alpha=0.5)
                ax.set_xlabel("x", fontsize=12, color=SUB)
                ax.set_ylabel("y", fontsize=12, color=SUB)

                ax.scatter(x_data, y_data, c=ACCENT, s=40, zorder=3, alpha=0.6,
                           edgecolors="white", linewidths=0.5)
                ax.plot(x_plot, y_true_plot, color=GRID_COLOR, lw=2, ls=":",
                        zorder=2, alpha=0.5, label="True pattern")

                alpha_m = min(1.0, t_frac * 2) if phase_name not in phases_done else 1.0

                if phase_name == "polynomial":
                    ax.plot(x_plot, poly3_pred, color=PURPLE, lw=2.5, alpha=alpha_m,
                            zorder=4, label="Polynomial (degree 3)")
                    ax.set_title("Polynomial Regression", fontsize=18,
                                 color=PURPLE, fontweight="bold", pad=10)
                elif phase_name == "tree":
                    ax.plot(x_plot, tree_pred, color=ORANGE, lw=2.5, alpha=alpha_m,
                            zorder=4, label="Decision tree")
                    ax.set_title("Decision Tree (Piecewise Constant)", fontsize=18,
                                 color=ORANGE, fontweight="bold", pad=10)
                elif phase_name == "mars":
                    ax.plot(x_plot, mars_pred, color=ACCENT2, lw=2.5, alpha=alpha_m,
                            zorder=4, label="MARS")
                    ax.set_title("MARS (Piecewise Linear)", fontsize=18,
                                 color=ACCENT2, fontweight="bold", pad=10)

                ax.legend(loc="upper right", fontsize=10, framealpha=0.9)
            else:
                # All three side by side
                alpha_all = min(1.0, t_frac * 2) if "all" not in phases_done else 1.0

                methods = [
                    (poly3_pred, "Polynomial", PURPLE),
                    (tree_pred, "Decision Tree", ORANGE),
                    (mars_pred, "MARS", ACCENT2),
                ]
                for pi, (pred, label, col) in enumerate(methods):
                    x0 = 0.35 + pi * 0.215
                    ax = fig.add_axes([x0, 0.08, 0.20, 0.70])
                    ax.set_xlim(-0.5, 10.5)
                    ax.set_ylim(-0.5, 5)
                    ax.set_xticks([])
                    ax.set_yticks([])
                    ax.grid(True, color=GRID_COLOR, ls="--", lw=0.5, alpha=0.3)
                    ax.set_title(label, fontsize=13, color=col,
                                 fontweight="bold", pad=5)

                    ax.scatter(x_data, y_data, c=ACCENT, s=15, alpha=0.4,
                               edgecolors="none")
                    ax.plot(x_plot, y_true_plot, color=GRID_COLOR, lw=1.5, ls=":")
                    ax.plot(x_plot, pred, color=col, lw=2.5, alpha=alpha_all)

                fig.text(0.43, 0.02, "Smooth but rigid", fontsize=11,
                         ha="center", color=PURPLE, fontweight="bold", alpha=alpha_all)
                fig.text(0.65, 0.02, "Adaptive but blocky", fontsize=11,
                         ha="center", color=ORANGE, fontweight="bold", alpha=alpha_all)
                fig.text(0.87, 0.02, "Adaptive AND smooth", fontsize=11,
                         ha="center", color=ACCENT2, fontweight="bold", alpha=alpha_all)

            frames.append(fig_to_pil(fig))
            durations.append(500)
        phases_done.add(phase_name)

    save_gif(frames, durations, "mars_slide05_comparison.gif")


# =====================================================================
# SLIDE 6 — PNG: Summary
# =====================================================================
def make_slide6():
    fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

    fig.text(0.5, 0.95, "MARS: Summary",
             fontsize=30, fontweight="bold", color=TEXT, ha="center")
    fig.text(0.5, 0.895,
             "A flexible, interpretable alternative for regression with non-linear patterns",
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
        (7.8, "\u2713  Interpretable: weighted", 14, TEXT, "normal"),
        (7.0, "    sum of hinge functions", 14, TEXT, "normal"),
        (5.9, "\u2713  Automatic knot selection", 14, TEXT, "normal"),
        (4.9, "\u2713  Continuous predictions", 14, TEXT, "normal"),
        (3.9, "\u2713  Handles interactions", 14, TEXT, "normal"),
        (2.9, "\u2713  Fast for moderate data", 14, TEXT, "normal"),
        (1.5, "\u2713  No feature scaling", 14, TEXT, "normal"),
        (0.7, "    needed", 14, TEXT, "normal"),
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
        (9.2, "Limitations", 22, ACCENT2, "bold"),
        (7.8, "\u2717  Piecewise linear only", 14, TEXT, "normal"),
        (6.8, "\u2717  Greedy search may miss", 14, TEXT, "normal"),
        (6.1, "    the global optimum", 14, TEXT, "normal"),
        (5.0, "\u2717  Less popular than", 14, TEXT, "normal"),
        (4.3, "    trees/forests/boosting", 14, TEXT, "normal"),
        (2.9, "Best for:", 15, ORANGE, "bold"),
        (2.0, "Regression problems with", 13, ORANGE, "normal"),
        (1.2, "clear regime changes", 13, ORANGE, "normal"),
        (0.4, "and need for interpretability", 13, ORANGE, "normal"),
    ]
    for yp, txt, fs, col, fw in right_lines:
        ax_r.text(5, yp, txt, fontsize=fs, color=col, ha="center", fontweight=fw)

    fig.text(0.5, 0.02,
             "MARS = the interpretable middle ground between linear regression and tree-based methods",
             fontsize=13, color=PURPLE, ha="center", fontweight="bold")

    save_png(fig, "mars_slide06_summary.png")


# =====================================================================
# Main
# =====================================================================
if __name__ == "__main__":
    print("Generating MARS slides...")
    print("\n[Slide 1] Intro (PNG)")
    make_slide1()
    print("\n[Slide 2] Knot fitting (GIF)")
    make_slide2()
    print("\n[Slide 3] Forward pass (GIF)")
    make_slide3()
    print("\n[Slide 4] Backward pruning (GIF)")
    make_slide4()
    print("\n[Slide 5] Comparison (GIF)")
    make_slide5()
    print("\n[Slide 6] Summary (PNG)")
    make_slide6()
    print("\nDone!")
