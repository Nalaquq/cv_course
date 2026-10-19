"""
Deep-dive slides on the SVM kernel trick (supplement to svm_slide09).

Slides:
  10. GIF — 1D → 2D lifting: the simplest possible kernel example
  11. GIF — Kernel math: worked numbers showing K(x,z) = φ(x)·φ(z)
  12. GIF — Three kernels, three boundaries: linear vs poly vs RBF
  13. GIF — RBF intuition: "similarity" as a heat map
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.colors import LinearSegmentedColormap
from sklearn.svm import SVC
from sklearn.datasets import make_moons
from PIL import Image

# ── Paths ─────────────────────────────────────────────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(SCRIPT_DIR, "demo_photos")

# ── Style ─────────────────────────────────────────────────────────────
BG       = "white"
TEXT     = "#222222"
SUB      = "#555555"
ACCENT   = "#3498db"
ACCENT2  = "#e74c3c"
GREEN    = "#27ae60"
ORANGE   = "#f39c12"
PURPLE   = "#9b59b6"
PANEL_BG = "#F8F9FA"
FIG_SIZE = (16, 9)
DPI      = 150

# ── Helpers ───────────────────────────────────────────────────────────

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


def draw_left_panel(fig, lines):
    ax = fig.add_axes([0.02, 0.06, 0.30, 0.78])
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.add_patch(FancyBboxPatch((0.1, 0.1), 9.8, 9.8,
                                boxstyle="round,pad=0.4",
                                facecolor=PANEL_BG, edgecolor=ACCENT, lw=2))
    for yp, txt, fs, col, fw in lines:
        ax.text(5, yp, txt, fontsize=fs, color=col, ha="center", fontweight=fw)
    return ax


# =====================================================================
# SLIDE 10 — GIF: 1D → 2D lifting  (simplest kernel intuition)
# =====================================================================
def make_slide10():
    """
    Points on a number line that can't be split by a threshold.
    Animate them lifting via φ(x) = x² until a horizontal line separates them.
    """
    inner_x = np.array([-0.4, -0.1,  0.2,  0.5,  0.7])
    outer_x = np.array([-2.3, -1.6, -1.1,  1.3,  1.8,  2.4])

    panel_info = [
        (9.3, "Lifting the Data",      17, ACCENT,  "bold"),
        (8.2, "In 1D, inner and outer",13, TEXT,    "normal"),
        (7.5, "points are mixed —",    13, TEXT,    "normal"),
        (6.8, "no threshold works.",   13, TEXT,    "normal"),
        (5.6, "The kernel adds a new", 13, TEXT,    "normal"),
        (4.9, "feature:  φ(x) = x²",  14, PURPLE,  "bold"),
        (4.1, "Squaring maps large",   13, TEXT,    "normal"),
        (3.4, "|x| (outer class)",     13, TEXT,    "normal"),
        (2.7, "to HIGH values,",       13, ACCENT2, "bold"),
        (2.0, "and small |x| (inner)", 13, TEXT,    "normal"),
        (1.3, "to LOW values.",        13, ACCENT,  "bold"),
        (0.4, "Now a flat line works!",12, GREEN,   "bold"),
    ]

    # t = 0 → points on x-axis (y=0)
    # t = 1 → points lifted to y = x²
    n_interp = 8   # animation frames for lifting

    phases_static = [
        ("1d",),
        ("1d", "fail_threshold"),
    ]
    # Interpolation frames: t from 0 → 1
    t_values = np.linspace(0, 1, n_interp)
    phases_lift = [(f"lift_{i}",) for i in range(n_interp)]
    phases_after = [
        ("lifted", "separator"),
        ("lifted", "separator", "labels"),
    ]

    frames, durations = [], []

    # ── static 1-D phases ────────────────────────────────────────────
    for phase_set in phases_static:
        fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)
        fig.text(0.5, 0.95,
                 "The Simplest Kernel: Squaring One Number",
                 fontsize=30, fontweight="bold", color=TEXT, ha="center")
        fig.text(0.5, 0.895,
                 "Inner (blue) and outer (red) points interleave on a number line — "
                 "no single cut separates them. A simple squaring fixes this.",
                 fontsize=15, color=SUB, ha="center")
        draw_left_panel(fig, panel_info)

        ax = fig.add_axes([0.35, 0.32, 0.60, 0.42])
        ax.set_xlim(-3.0, 3.0)
        ax.set_ylim(-0.5, 0.5)
        ax.set_facecolor(BG)
        ax.axhline(0, color="#cccccc", lw=1.2)
        ax.set_xlabel("x", fontsize=13, color=SUB)
        ax.tick_params(labelleft=False, left=False)
        for spine in ["top", "left", "right"]:
            ax.spines[spine].set_visible(False)
        ax.spines["bottom"].set_color("#cccccc")

        ax.scatter(inner_x, np.zeros_like(inner_x),
                   color=ACCENT,  s=120, zorder=5, label="Inner class")
        ax.scatter(outer_x, np.zeros_like(outer_x),
                   color=ACCENT2, s=120, marker="^", zorder=5, label="Outer class")
        ax.legend(loc="upper right", fontsize=11)

        if "fail_threshold" in phase_set:
            # A failed threshold attempt
            ax.axvline(-0.8, color=ACCENT2, lw=2, linestyle="--", alpha=0.7)
            ax.text(-0.8, 0.38, "cut here?", fontsize=11,
                    color=ACCENT2, ha="center",
                    bbox=dict(boxstyle="round,pad=0.2", facecolor="#fdecea",
                              edgecolor=ACCENT2, lw=1))
            ax.text(1.0, -0.4, "still mixed on the right!",
                    fontsize=11, color=ACCENT2, ha="center")

        frames.append(fig_to_pil(fig))
        durations.append(900 if "fail_threshold" not in phase_set else 1200)

    # ── lifting animation ─────────────────────────────────────────────
    for i, t in enumerate(t_values):
        fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)
        fig.text(0.5, 0.95,
                 "The Simplest Kernel: Squaring One Number",
                 fontsize=30, fontweight="bold", color=TEXT, ha="center")
        fig.text(0.5, 0.895,
                 "Watch the points lift — outer points fly up because "
                 r"large $|x|$ gives large $x^2$.",
                 fontsize=15, color=SUB, ha="center")
        draw_left_panel(fig, panel_info)

        ax = fig.add_axes([0.35, 0.14, 0.60, 0.72])
        ax.set_xlim(-3.0, 3.0)
        ax.set_ylim(-0.4, 6.5)
        ax.set_facecolor(BG)
        ax.set_xlabel("x  (original feature)", fontsize=12, color=SUB)
        ax.set_ylabel(r"$x^2$  (new feature)", fontsize=12, color=PURPLE)
        for spine in ax.spines.values():
            spine.set_color("#cccccc")
        ax.tick_params(colors=SUB)

        # Draw the parabola faintly
        xp = np.linspace(-3, 3, 300)
        ax.plot(xp, xp ** 2, color=PURPLE, lw=1.2, alpha=0.25 + 0.5 * t,
                linestyle=":")

        inner_y = t * inner_x ** 2
        outer_y = t * outer_x ** 2
        ax.scatter(inner_x, inner_y, color=ACCENT,  s=100, zorder=5)
        ax.scatter(outer_x, outer_y, color=ACCENT2, s=100, marker="^", zorder=5)

        # Progress label — top right, away from data
        ax.text(2.7, 6.1, f"φ(x) = x²", fontsize=13,
                color=PURPLE, fontweight="bold", ha="right",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="#f5eef8",
                          edgecolor=PURPLE, lw=1.2))

        frames.append(fig_to_pil(fig))
        durations.append(150)

    # ── after lifting ─────────────────────────────────────────────────
    for phase_set in phases_after:
        fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)
        fig.text(0.5, 0.95,
                 "The Simplest Kernel: Squaring One Number",
                 fontsize=30, fontweight="bold", color=TEXT, ha="center")
        fig.text(0.5, 0.895,
                 "After the mapping, a simple horizontal line perfectly separates the two classes.",
                 fontsize=15, color=SUB, ha="center")
        draw_left_panel(fig, panel_info)

        ax = fig.add_axes([0.35, 0.14, 0.60, 0.72])
        ax.set_xlim(-3.0, 3.0)
        ax.set_ylim(-0.4, 6.5)
        ax.set_facecolor(BG)
        ax.set_xlabel("x  (original feature)", fontsize=12, color=SUB)
        ax.set_ylabel(r"$x^2$  (new feature)", fontsize=12, color=PURPLE)
        for spine in ax.spines.values():
            spine.set_color("#cccccc")
        ax.tick_params(colors=SUB)

        xp = np.linspace(-3, 3, 300)
        ax.plot(xp, xp ** 2, color=PURPLE, lw=1.2, alpha=0.3, linestyle=":")

        ax.scatter(inner_x, inner_x ** 2, color=ACCENT,  s=100, zorder=5,
                   label="Inner class")
        ax.scatter(outer_x, outer_x ** 2, color=ACCENT2, s=100, marker="^",
                   zorder=5, label="Outer class")
        ax.legend(loc="upper center", fontsize=11, framealpha=0.9)

        if "separator" in phase_set:
            # The separating threshold in the lifted space
            threshold = 1.1
            ax.axhline(threshold, color=GREEN, lw=2.5, linestyle="--", zorder=4)
            ax.fill_between([-3, 3], threshold, 6.5, color=ACCENT2, alpha=0.06)
            ax.fill_between([-3, 3], -0.4, threshold, color=ACCENT, alpha=0.06)
            # Label the separator — placed at right edge, offset above the line
            ax.text(2.7, threshold + 0.3,
                    r"separator: $x^2 = 1.1$",
                    fontsize=12, color=GREEN, fontweight="bold", ha="right")

        if "labels" in phase_set:
            ax.text(-2.5, 5.6, "Outer class:\nhigh $x^2$",
                    fontsize=12, color=ACCENT2, fontweight="bold", ha="center")
            ax.text(0.0, 0.25, "Inner class:  low $x^2$",
                    fontsize=12, color=ACCENT, fontweight="bold", ha="center")
            # In 1D, this maps to |x| > ~1.05
            ax.text(2.7, 0.25,
                    "Same as $|x| > 1.05$\nin original space",
                    fontsize=11, color=GREEN, ha="right",
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="#eafaf1",
                              edgecolor=GREEN, lw=1.2))

        frames.append(fig_to_pil(fig))
        durations.append(1000)

    save_gif(frames, durations, "svm_slide10_1d_lifting.gif")


# =====================================================================
# SLIDE 11 — GIF: Kernel math — worked numbers
# =====================================================================
def make_slide11():
    """
    Show concretely that computing φ(x)·φ(z) in 3D gives the same
    answer as K(x,z) = (x·z)² computed directly in 2D.
    Progressive reveal of each arithmetic step.
    """
    panel_info = [
        (9.3, "The Kernel Trick",      17, ACCENT,  "bold"),
        (8.2, "The SVM only needs",    13, TEXT,    "normal"),
        (7.5, "dot products between",  13, TEXT,    "normal"),
        (6.8, "points — never the",    13, TEXT,    "normal"),
        (6.1, "coordinates themselves.",13,TEXT,    "normal"),
        (5.0, "A kernel K(x, z)",      13, TEXT,    "normal"),
        (4.3, "computes φ(x)·φ(z)",   13, TEXT,    "normal"),
        (3.6, "without ever computing",13, TEXT,    "normal"),
        (2.9, "φ explicitly.",         13, ACCENT2, "bold"),
        (1.8, "Result: we work in",    13, TEXT,    "normal"),
        (1.1, "high-D implicitly,",    13, TEXT,    "normal"),
        (0.4, "at low-D cost.",        13, GREEN,   "bold"),
    ]

    # Points:  x = [2, 1],  z = [1, 3]
    # Mapping φ([a,b]) = [a², √2·ab, b²]
    # φ(x) = [4, 2√2, 1]   (≈ [4, 2.83, 1])
    # φ(z) = [1, 3√2, 9]   (≈ [1, 4.24, 9])
    # φ(x)·φ(z) = 4·1 + 2√2·3√2 + 1·9 = 4 + 12 + 9 = 25
    # K(x,z) = (x·z)² = (2·1 + 1·3)² = 5² = 25  ✓

    sq2 = np.sqrt(2)

    phases = [
        ("points",),
        ("points", "phi_def"),
        ("points", "phi_def", "phi_x"),
        ("points", "phi_def", "phi_x", "phi_z"),
        ("points", "phi_def", "phi_x", "phi_z", "dot_explicit"),
        ("points", "phi_def", "phi_x", "phi_z", "dot_explicit", "kernel_formula"),
        ("points", "phi_def", "phi_x", "phi_z", "dot_explicit", "kernel_formula", "result"),
    ]

    frames, durations = [], []

    for phase_set in phases:
        fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

        fig.text(0.5, 0.95,
                 "Kernel Math: Same Answer, Much Less Work",
                 fontsize=30, fontweight="bold", color=TEXT, ha="center")
        fig.text(0.5, 0.895,
                 r"We verify: computing $\varphi(\mathbf{x}) \cdot \varphi(\mathbf{z})$ "
                 r"explicitly gives the same result as the kernel $K(\mathbf{x},\mathbf{z}) = (\mathbf{x} \cdot \mathbf{z})^2$.",
                 fontsize=15, color=SUB, ha="center")

        draw_left_panel(fig, panel_info)

        # Right side: pure text layout using fig.text + fig patches
        # Vertical layout plan (figure coords):
        #  0.84 — "Two points" heading
        #  0.78 — point definitions
        #  0.70 — φ definition heading
        #  0.64 — φ formula
        #  0.56 — φ(x) row
        #  0.49 — φ(z) row
        #  0.40 — dot product heading
        #  0.34 — explicit dot product
        #  0.27 — kernel formula heading
        #  0.21 — kernel formula
        #  0.13 — result box

        rx = 0.36   # left edge of right panel
        cx = 0.655  # centre of right panel

        # ── Two input points ─────────────────────────────────────────
        if "points" in phase_set:
            _box(fig, rx, 0.80, 0.60, 0.072, ACCENT, "#eaf4fb",
                 "Two input points in 2D:", 13, SUB, "normal")
            fig.text(cx, 0.78,
                     r"$\mathbf{x} = [2,\ 1]$          "
                     r"$\mathbf{z} = [1,\ 3]$",
                     fontsize=18, color=TEXT, fontweight="bold",
                     ha="center", va="top",
                     fontfamily="monospace")

        # ── Feature mapping definition ────────────────────────────────
        if "phi_def" in phase_set:
            _box(fig, rx, 0.69, 0.60, 0.055, PURPLE, "#f5eef8",
                 "Feature mapping  φ: ℝ² → ℝ³", 13, PURPLE, "bold")
            fig.text(cx, 0.665,
                     r"$\varphi([a,\ b]) = [a^2,\ \sqrt{2}\,ab,\ b^2]$",
                     fontsize=16, color=TEXT, ha="center", va="top")

        # ── Apply φ to x ──────────────────────────────────────────────
        if "phi_x" in phase_set:
            fig.text(cx, 0.597,
                     r"$\varphi(\mathbf{x}) = [2^2,\ \sqrt{2}\cdot2\cdot1,\ 1^2]"
                     r"\ =\ [4,\ 2\sqrt{2},\ 1]$",
                     fontsize=15, color=ACCENT, ha="center", va="top",
                     fontweight="bold")

        # ── Apply φ to z ──────────────────────────────────────────────
        if "phi_z" in phase_set:
            fig.text(cx, 0.540,
                     r"$\varphi(\mathbf{z}) = [1^2,\ \sqrt{2}\cdot1\cdot3,\ 3^2]"
                     r"\ =\ [1,\ 3\sqrt{2},\ 9]$",
                     fontsize=15, color=ACCENT2, ha="center", va="top",
                     fontweight="bold")

        # ── Explicit dot product ──────────────────────────────────────
        if "dot_explicit" in phase_set:
            _box(fig, rx, 0.475, 0.60, 0.055, ORANGE, "#fffbea",
                 "Explicit dot product in 3D:", 13, ORANGE, "bold")
            fig.text(cx, 0.45,
                     r"$\varphi(\mathbf{x})\cdot\varphi(\mathbf{z})"
                     r"\ =\ 4{\cdot}1\ +\ 2\sqrt{2}{\cdot}3\sqrt{2}\ +\ 1{\cdot}9"
                     r"\ =\ 4\ +\ 12\ +\ 9\ =\ \mathbf{25}$",
                     fontsize=15, color=TEXT, ha="center", va="top")

        # ── Kernel formula ────────────────────────────────────────────
        if "kernel_formula" in phase_set:
            _box(fig, rx, 0.365, 0.60, 0.055, GREEN, "#eafaf1",
                 "Kernel shortcut (stay in 2D):", 13, GREEN, "bold")
            fig.text(cx, 0.340,
                     r"$K(\mathbf{x},\mathbf{z})\ =\ (\mathbf{x}\cdot\mathbf{z})^2"
                     r"\ =\ (2{\cdot}1\ +\ 1{\cdot}3)^2\ =\ 5^2\ =\ \mathbf{25}$",
                     fontsize=15, color=TEXT, ha="center", va="top")

        # ── Result callout ────────────────────────────────────────────
        if "result" in phase_set:
            _box(fig, rx, 0.245, 0.60, 0.115, GREEN, "#d5f5e3",
                 None, 0, GREEN, "normal")
            fig.text(cx, 0.236,
                     "Same answer!  25 = 25",
                     fontsize=17, color=GREEN, fontweight="bold",
                     ha="center", va="top")
            fig.text(cx, 0.196,
                     "The kernel computed the 3D dot product",
                     fontsize=13, color=TEXT, ha="center", va="top")
            fig.text(cx, 0.170,
                     "using only 2D arithmetic — no 3D needed.",
                     fontsize=13, color=TEXT, ha="center", va="top")

        frames.append(fig_to_pil(fig))
        durations.append(1000)

    save_gif(frames, durations, "svm_slide11_kernel_math.gif")


def _box(fig, x, y, w, h, edge_color, face_color, label, label_fs, label_col, label_fw):
    """Draw a FancyBboxPatch in figure coords and optionally add a heading label."""
    from matplotlib.patches import FancyBboxPatch as FBP
    box = FBP((x, y - h), w, h,
              boxstyle="round,pad=0.01",
              facecolor=face_color, edgecolor=edge_color, lw=1.8,
              transform=fig.transFigure, clip_on=False)
    fig.patches.append(box)
    if label:
        fig.text(x + w / 2, y - 0.008, label,
                 fontsize=label_fs, color=label_col, fontweight=label_fw,
                 ha="center", va="top", transform=fig.transFigure)


# =====================================================================
# SLIDE 12 — GIF: Three kernels, three decision boundaries
# =====================================================================
def make_slide12():
    """
    Use sklearn SVC with linear / polynomial / RBF kernels on half-moon data.
    Show each boundary progressively, then all three together.
    """
    # Generate half-moon dataset (not linearly separable)
    rng = np.random.default_rng(0)
    X, y = make_moons(n_samples=120, noise=0.18, random_state=42)

    panel_info = [
        (9.3, "Three Kernels",         17, ACCENT,  "bold"),
        (8.2, "Different kernels give",13, TEXT,    "normal"),
        (7.5, "very different",        13, TEXT,    "normal"),
        (6.8, "decision boundaries.",  13, TEXT,    "normal"),
        (5.6, "Linear: straight line", 13, ACCENT,  "normal"),
        (5.0, "— fails here.",         13, ACCENT2, "bold"),
        (4.2, "Polynomial: curved",    13, ORANGE,  "normal"),
        (3.6, "— handles arcs.",       13, ORANGE,  "bold"),
        (2.8, "RBF: flexible blob",    13, GREEN,   "normal"),
        (2.1, "— follows the shape",   13, GREEN,   "bold"),
        (1.4, "of each class.",        13, GREEN,   "bold"),
        (0.4, "RBF is the default.",   12, PURPLE,  "normal"),
    ]

    # Fit three SVMs
    kernels = [
        ("Linear",      SVC(kernel="linear",  C=1.0),  ACCENT,  "-"),
        ("Polynomial",  SVC(kernel="poly",    C=1.0, degree=3, coef0=1), ORANGE, "--"),
        ("RBF",         SVC(kernel="rbf",     C=1.0, gamma="scale"), GREEN, "-"),
    ]
    for _, clf, _, _ in kernels:
        clf.fit(X, y)

    # Decision boundary mesh
    x0_min, x0_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
    x1_min, x1_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5
    xx, yy = np.meshgrid(np.linspace(x0_min, x0_max, 300),
                         np.linspace(x1_min, x1_max, 300))
    grid = np.c_[xx.ravel(), yy.ravel()]

    decisions = {}
    for name, clf, _, _ in kernels:
        decisions[name] = clf.decision_function(grid).reshape(xx.shape)

    # Phase list: show each kernel one at a time, then all three
    kernel_keys = [k[0] for k in kernels]
    phases = [
        ("data",),
        ("data", "Linear"),
        ("data", "Linear", "Polynomial"),
        ("data", "Linear", "Polynomial", "RBF"),
    ]

    frames, durations = [], []

    for phase_set in phases:
        fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)
        fig.text(0.5, 0.95,
                 "One Dataset, Three Kernels: How Boundaries Differ",
                 fontsize=30, fontweight="bold", color=TEXT, ha="center")
        fig.text(0.5, 0.895,
                 "The same half-moon data, fitted with three different SVM kernels. "
                 "The kernel choice controls the shape of the decision boundary.",
                 fontsize=15, color=SUB, ha="center")

        draw_left_panel(fig, panel_info)

        ax = fig.add_axes([0.35, 0.14, 0.60, 0.72])
        ax.set_xlim(x0_min, x0_max)
        ax.set_ylim(x1_min, x1_max)
        ax.set_facecolor(BG)
        ax.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)
        for spine in ax.spines.values():
            spine.set_color("#cccccc")

        # Data points (always shown)
        ax.scatter(X[y == 0, 0], X[y == 0, 1], color=ACCENT,  s=55,
                   zorder=5, alpha=0.85)
        ax.scatter(X[y == 1, 0], X[y == 1, 1], color=ACCENT2, s=55,
                   marker="^", zorder=5, alpha=0.85)

        legend_handles = []
        for name, clf, col, lstyle in kernels:
            if name not in phase_set:
                continue
            Z = decisions[name]
            ax.contour(xx, yy, Z, levels=[0], colors=[col],
                       linewidths=2.5, linestyles=[lstyle], zorder=4)
            ax.contourf(xx, yy, Z, levels=[-1, 0, 1],
                        colors=[col, col], alpha=0.05, zorder=2)
            legend_handles.append(
                plt.Line2D([0], [0], color=col, lw=2.5, linestyle=lstyle,
                           label=f"{name} kernel"))

        if legend_handles:
            ax.legend(handles=legend_handles, loc="lower right",
                      fontsize=11, framealpha=0.95)

        frames.append(fig_to_pil(fig))
        durations.append(1000)

    save_gif(frames, durations, "svm_slide12_kernel_comparison.gif")


# =====================================================================
# SLIDE 13 — GIF: RBF intuition as a similarity heat map
# =====================================================================
def make_slide13():
    """
    Show K(x, x₀) = exp(-γ ||x - x₀||²) as a coloured heat map.
    Then place a few training points and animate the SVM 'voting' idea.
    """
    gamma = 1.5

    panel_info = [
        (9.3, "RBF Kernel Intuition",  17, ACCENT,  "bold"),
        (8.2, "RBF stands for",        13, TEXT,    "normal"),
        (7.5, "\"Radial Basis",        13, TEXT,    "normal"),
        (6.8, "Function\".",           13, TEXT,    "normal"),
        (5.6, "K(x, z) = exp(−γ||x−z||²)", 12, PURPLE, "bold"),
        (4.7, "It measures how",       13, TEXT,    "normal"),
        (4.0, "SIMILAR two points",    13, TEXT,    "normal"),
        (3.3, "are by distance.",      13, TEXT,    "normal"),
        (2.2, "K = 1.0: identical",    12, GREEN,   "normal"),
        (1.7, "K ≈ 0: far apart",      12, ACCENT2, "normal"),
        (0.7, "Each support vector",   11, TEXT,    "normal"),
        (0.2, "\"votes\" by similarity.",10, TEXT,  "normal"),
    ]

    # ── Heat map centred on the query point ───────────────────────────
    x0_query = np.array([0.0, 0.0])
    res = 200
    gv = np.linspace(-3, 3, res)
    XX, YY = np.meshgrid(gv, gv)
    dist2 = (XX - x0_query[0]) ** 2 + (YY - x0_query[1]) ** 2
    K_map = np.exp(-gamma * dist2)

    # A few labelled training support vectors
    sv_pos = np.array([[ 0.4,  0.5], [ 0.9, -0.3], [-0.2,  0.8]])
    sv_neg = np.array([[-1.5,  0.5], [ 1.8, -1.2], [-0.8, -1.6]])

    # Build a custom green → white → red colormap
    cmap = LinearSegmentedColormap.from_list(
        "sim", ["#f0f0f0", "#c8e6c9", "#27ae60"], N=256)

    phases = [
        ("heatmap",),
        ("heatmap", "query"),
        ("heatmap", "query", "sv_pos"),
        ("heatmap", "query", "sv_pos", "sv_neg"),
        ("heatmap", "query", "sv_pos", "sv_neg", "formula"),
        ("heatmap", "query", "sv_pos", "sv_neg", "formula", "votes"),
    ]

    frames, durations = [], []

    for phase_set in phases:
        fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)
        fig.text(0.5, 0.95,
                 "RBF Kernel: Measuring Similarity by Distance",
                 fontsize=30, fontweight="bold", color=TEXT, ha="center")
        fig.text(0.5, 0.895,
                 r"$K(\mathbf{x},\,\mathbf{z}) = \exp\!\left(-\gamma\,\|\mathbf{x}-\mathbf{z}\|^2\right)$"
                 " — closer points score near 1, distant points score near 0.",
                 fontsize=15, color=SUB, ha="center")

        draw_left_panel(fig, panel_info)

        ax = fig.add_axes([0.35, 0.14, 0.58, 0.72])
        ax.set_xlim(-3, 3)
        ax.set_ylim(-3, 3)
        ax.set_aspect("equal")
        ax.set_facecolor(BG)
        ax.tick_params(colors=SUB, labelsize=10)
        for spine in ax.spines.values():
            spine.set_color("#cccccc")

        if "heatmap" in phase_set:
            ax.imshow(K_map, extent=[-3, 3, -3, 3], origin="lower",
                      cmap=cmap, vmin=0, vmax=1, zorder=1, aspect="auto")
            # Colour bar as a vertical strip on the right edge of the axes
            cb_ax = fig.add_axes([0.935, 0.14, 0.018, 0.72])
            import matplotlib.cm as mcm
            sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 1))
            sm.set_array([])
            cb = fig.colorbar(sm, cax=cb_ax)
            cb.set_label("K value", fontsize=11, color=SUB)
            cb.ax.tick_params(labelsize=9, colors=SUB)

            # Contour rings to aid reading
            ax.contour(XX, YY, K_map,
                       levels=[0.1, 0.3, 0.6, 0.9],
                       colors=["#aaaaaa"], linewidths=0.7, alpha=0.5,
                       zorder=2)

        if "query" in phase_set:
            ax.scatter(*x0_query, color=ORANGE, s=220, marker="*",
                       edgecolors="black", linewidths=1.0, zorder=6)
            # Label offset below-right of the star to avoid the colourbar
            ax.text(x0_query[0] + 0.15, x0_query[1] - 0.35,
                    "query\npoint $\\mathbf{x}$",
                    fontsize=11, color=ORANGE, fontweight="bold",
                    ha="left", va="top")

        if "sv_pos" in phase_set:
            for i, sv in enumerate(sv_pos):
                k_val = float(np.exp(-gamma * np.sum((sv - x0_query) ** 2)))
                ax.scatter(*sv, color=ACCENT, s=120, edgecolors="black",
                           linewidths=1.0, zorder=6)
                # Labels placed above or below depending on position to
                # avoid overlap with the query-point annotation
                v_offset = 0.28 if sv[1] >= x0_query[1] else -0.38
                va = "bottom" if sv[1] >= x0_query[1] else "top"
                ax.text(sv[0], sv[1] + v_offset,
                        f"K={k_val:.2f}",
                        fontsize=10, color=ACCENT, fontweight="bold",
                        ha="center", va=va)

        if "sv_neg" in phase_set:
            for sv in sv_neg:
                k_val = float(np.exp(-gamma * np.sum((sv - x0_query) ** 2)))
                ax.scatter(*sv, color=ACCENT2, s=120, marker="^",
                           edgecolors="black", linewidths=1.0, zorder=6)
                v_offset = 0.28 if sv[1] >= x0_query[1] else -0.38
                va = "bottom" if sv[1] >= x0_query[1] else "top"
                ax.text(sv[0], sv[1] + v_offset,
                        f"K={k_val:.2f}",
                        fontsize=10, color=ACCENT2, fontweight="bold",
                        ha="center", va=va)

        if "formula" in phase_set:
            ax.text(-2.8, 2.7,
                    r"$\gamma = 1.5$",
                    fontsize=12, color=PURPLE, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="#f5eef8",
                              edgecolor=PURPLE, lw=1.2))

        if "votes" in phase_set:
            ax.text(0.0, -2.6,
                    "Blue SVs are close → high K → strong +1 vote\n"
                    "Red SVs are far → low K → weak −1 vote\n"
                    "→ query point classified as Class +1",
                    fontsize=11, color=TEXT, ha="center",
                    bbox=dict(boxstyle="round,pad=0.4", facecolor="#eafaf1",
                              edgecolor=GREEN, lw=1.5))

        frames.append(fig_to_pil(fig))
        durations.append(1000)

    save_gif(frames, durations, "svm_slide13_rbf_heatmap.gif")


# =====================================================================
# MAIN
# =====================================================================
if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    print("Generating kernel deep-dive slides...")

    print("\nSlide 10 — 1D to 2D lifting")
    make_slide10()

    print("\nSlide 11 — Kernel math (worked numbers)")
    make_slide11()

    print("\nSlide 12 — Three kernels, three boundaries")
    make_slide12()

    print("\nSlide 13 — RBF heat map intuition")
    make_slide13()

    print("\nDone. All files saved to demo_photos/")
