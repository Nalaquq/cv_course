"""
PCA ↔ eigenvectors bridge slides.

The existing eigen_concept_* slides explain Av = λv.
The existing pca_cov_* slides build the covariance matrix.
These slides connect the two ideas explicitly.

Slides:
  pca_eigen_slide01_covariance.gif
      Data cloud → covariance matrix → eigenvectors drawn on the scatter plot.
      Punchline: "Those arrows ARE the principal components."

  pca_eigen_slide02_variance_explained.gif
      Eigenvalues as importance scores.  Bar chart shows PC1 captures ~91 %
      of the total variance; PC2 captures the rest.

  pca_eigen_slide03_reduction.gif
      Project data onto PC1 only.  Before/after comparison.
      Punchline: "2-D → 1-D while keeping most of the information."
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from PIL import Image

# ── Paths ─────────────────────────────────────────────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR    = os.path.join(SCRIPT_DIR, "demo_photos")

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

# ── Dataset (fixed seed, clearly correlated) ──────────────────────────
_rng      = np.random.default_rng(42)
_cov_true = np.array([[3.0, 2.0], [2.0, 2.0]])
_mean     = np.array([0.0, 0.0])          # keep mean-centred for simplicity
DATA      = _rng.multivariate_normal(_mean, _cov_true, 80)

# ── PCA on the dataset ────────────────────────────────────────────────
_n        = len(DATA)
COV       = (DATA.T @ DATA) / (_n - 1)   # 2×2 covariance matrix
_evals, _evecs = np.linalg.eigh(COV)     # ascending order
_idx      = np.argsort(_evals)[::-1]     # flip to descending
EVALS     = _evals[_idx]                 # [λ1, λ2],  λ1 > λ2
EVECS     = _evecs[:, _idx]              # columns are principal components
VAR_TOTAL = EVALS.sum()
VAR_PCT   = EVALS / VAR_TOTAL * 100      # [%PC1, %PC2]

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


def left_panel(fig, lines):
    ax = fig.add_axes([0.02, 0.06, 0.28, 0.78])
    ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.axis("off")
    ax.add_patch(FancyBboxPatch((0.1, 0.1), 9.8, 9.8,
                                boxstyle="round,pad=0.4",
                                facecolor=PANEL_BG, edgecolor=ACCENT, lw=2))
    for yp, txt, fs, col, fw in lines:
        ax.text(5, yp, txt, fontsize=fs, color=col, ha="center", fontweight=fw)


def scatter_ax(fig, rect, xlim=(-5.5, 5.5), ylim=(-5.5, 5.5)):
    ax = fig.add_axes(rect)
    ax.set_xlim(*xlim); ax.set_ylim(*ylim)
    ax.set_facecolor(BG)
    ax.axhline(0, color="#dddddd", lw=0.8, zorder=1)
    ax.axvline(0, color="#dddddd", lw=0.8, zorder=1)
    ax.tick_params(colors=SUB, labelsize=10)
    ax.set_xlabel(r"$x_1$", fontsize=12, color=SUB)
    ax.set_ylabel(r"$x_2$", fontsize=12, color=SUB)
    for spine in ax.spines.values():
        spine.set_color("#cccccc")
    return ax


def draw_pc_arrow(ax, evec, scale, color, label, label_side="right"):
    """Draw a bidirectional principal-component arrow and its label."""
    tip = evec * scale
    # Draw from -tip to +tip as two one-way arrows for a clean double-headed look
    for sign in (+1, -1):
        ax.annotate("", xy=sign * tip, xytext=(0, 0),
                    arrowprops=dict(arrowstyle="-|>",
                                   color=color, lw=2.5,
                                   mutation_scale=14),
                    zorder=6)
    # Label: placed beyond the positive tip, offset perpendicular
    perp = np.array([-evec[1], evec[0]])   # 90° rotation
    lbl_pos = tip * 1.18 + perp * 0.35
    ax.text(lbl_pos[0], lbl_pos[1], label,
            fontsize=13, color=color, fontweight="bold",
            ha="center", va="center", zorder=7)


# =====================================================================
# SLIDE 1 — GIF: Data → covariance matrix → eigenvectors
# =====================================================================
def make_slide1():
    lp_info = [
        (9.3, "The Connection",        17, ACCENT,  "bold"),
        (8.2, "Every dataset has a",   13, TEXT,    "normal"),
        (7.5, "covariance matrix C",   13, TEXT,    "normal"),
        (6.8, "that encodes how its",  13, TEXT,    "normal"),
        (6.1, "features move together.",13,TEXT,    "normal"),
        (5.0, "The eigenvectors of C", 14, ACCENT2, "bold"),
        (4.3, "are exactly the",       14, ACCENT2, "bold"),
        (3.6, "principal components!", 14, GREEN,   "bold"),
        (2.4, "They point in the",     12, TEXT,    "normal"),
        (1.8, "directions of greatest",12, TEXT,    "normal"),
        (1.2, "spread in the data.",   12, TEXT,    "normal"),
        (0.4, "Av = λv  →  PCA",      12, PURPLE,  "bold"),
    ]

    # Arrow scale: use √λ so arrow length ~ std-dev in that direction
    scale1 = np.sqrt(EVALS[0]) * 1.6
    scale2 = np.sqrt(EVALS[1]) * 1.6

    phases = [
        ("data",),
        ("data", "cov_matrix"),
        ("data", "cov_matrix", "ellipse"),
        ("data", "cov_matrix", "ellipse", "pc1"),
        ("data", "cov_matrix", "ellipse", "pc1", "pc2"),
        ("data", "cov_matrix", "ellipse", "pc1", "pc2", "callout"),
    ]

    frames, durations = [], []

    for phase_set in phases:
        fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)
        fig.text(0.5, 0.95,
                 "Eigenvectors of the Covariance Matrix = Principal Components",
                 fontsize=28, fontweight="bold", color=TEXT, ha="center")
        fig.text(0.5, 0.895,
                 "The directions in which the data spreads most are exactly the eigenvectors of C.",
                 fontsize=15, color=SUB, ha="center")
        left_panel(fig, lp_info)

        # ── Scatter plot (left half of right region) ──────────────────
        ax = scatter_ax(fig, [0.33, 0.14, 0.38, 0.72])

        if "data" in phase_set:
            ax.scatter(DATA[:, 0], DATA[:, 1],
                       color=ACCENT, s=35, alpha=0.65, zorder=3)

        # Confidence ellipse at 2-sigma
        if "ellipse" in phase_set:
            theta = np.linspace(0, 2 * np.pi, 300)
            # 2-sigma ellipse axes = 2*sqrt(eigenvalue)
            a, b = 2 * np.sqrt(EVALS[0]), 2 * np.sqrt(EVALS[1])
            angle = np.arctan2(EVECS[1, 0], EVECS[0, 0])
            ell_x = a * np.cos(theta)
            ell_y = b * np.sin(theta)
            cos_a, sin_a = np.cos(angle), np.sin(angle)
            ell_rx = cos_a * ell_x - sin_a * ell_y
            ell_ry = sin_a * ell_x + cos_a * ell_y
            ax.plot(ell_rx, ell_ry, color=PURPLE, lw=1.5,
                    linestyle=":", alpha=0.6, zorder=2)

        if "pc1" in phase_set:
            draw_pc_arrow(ax, EVECS[:, 0], scale1, GREEN, "PC 1")

        if "pc2" in phase_set:
            draw_pc_arrow(ax, EVECS[:, 1], scale2, ORANGE, "PC 2")

        if "callout" in phase_set:
            ax.text(0.0, -5.1,
                    "Long arrow = large λ  →  most spread",
                    fontsize=11, color=GREEN, fontweight="bold",
                    ha="center",
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="#eafaf1",
                              edgecolor=GREEN, lw=1.2))

        # ── Covariance matrix display (right half of right region) ────
        if "cov_matrix" in phase_set:
            cx = fig.add_axes([0.74, 0.26, 0.24, 0.48])
            cx.set_xlim(0, 10); cx.set_ylim(0, 10); cx.axis("off")

            cx.add_patch(FancyBboxPatch((0.2, 0.2), 9.6, 9.6,
                                        boxstyle="round,pad=0.3",
                                        facecolor="#f8f9fa",
                                        edgecolor=PURPLE, lw=2))

            cx.text(5, 9.3, "Covariance Matrix C",
                    fontsize=13, color=PURPLE, fontweight="bold", ha="center")
            cx.text(5, 8.5,
                    r"$C = \dfrac{1}{n-1}\,\tilde{X}^T \tilde{X}$",
                    fontsize=13, color=TEXT, ha="center")

            # 2×2 matrix values (computed from actual data)
            c00, c01 = COV[0, 0], COV[0, 1]
            c10, c11 = COV[1, 0], COV[1, 1]

            # Draw the matrix manually — matplotlib mathtext does not
            # support \begin{bmatrix}.  Use individual text calls and
            # bracket lines drawn as plot lines.
            cx.text(3.0, 7.5, "C  =", fontsize=14, color=TEXT, ha="right",
                    va="center")
            # Cell values
            cx.text(5.1, 8.0, f"{c00:.2f}", fontsize=13, color=TEXT,
                    ha="center", va="center", fontfamily="monospace")
            cx.text(7.2, 8.0, f"{c01:.2f}", fontsize=13, color=TEXT,
                    ha="center", va="center", fontfamily="monospace")
            cx.text(5.1, 6.9, f"{c10:.2f}", fontsize=13, color=TEXT,
                    ha="center", va="center", fontfamily="monospace")
            cx.text(7.2, 6.9, f"{c11:.2f}", fontsize=13, color=TEXT,
                    ha="center", va="center", fontfamily="monospace")
            # Left bracket  [
            from matplotlib.patches import FancyArrowPatch
            for (x1, y1, x2, y2) in [
                (3.6, 8.55, 3.6, 6.35),   # vertical bar
                (3.6, 8.55, 4.1, 8.55),   # top serif
                (3.6, 6.35, 4.1, 6.35),   # bottom serif
            ]:
                cx.plot([x1, x2], [y1, y2], color=TEXT, lw=2.0)
            # Right bracket  ]
            for (x1, y1, x2, y2) in [
                (8.7, 8.55, 8.7, 6.35),
                (8.7, 8.55, 8.2, 8.55),
                (8.7, 6.35, 8.2, 6.35),
            ]:
                cx.plot([x1, x2], [y1, y2], color=TEXT, lw=2.0)

            # Eigenvalue / eigenvector summary (only in later phases)
            if "pc1" in phase_set:
                cx.text(5, 4.9, "Eigenvectors  →  PCs",
                        fontsize=12, color=SUB, ha="center")
                cx.text(5, 4.1,
                        rf"$\lambda_1 = {EVALS[0]:.2f}$",
                        fontsize=13, color=GREEN, fontweight="bold", ha="center")
                cx.text(5, 3.3,
                        rf"$v_1 = [{EVECS[0,0]:.2f},\ {EVECS[1,0]:.2f}]$",
                        fontsize=12, color=GREEN, ha="center")

            if "pc2" in phase_set:
                cx.text(5, 2.3,
                        rf"$\lambda_2 = {EVALS[1]:.2f}$",
                        fontsize=13, color=ORANGE, fontweight="bold", ha="center")
                cx.text(5, 1.5,
                        rf"$v_2 = [{EVECS[0,1]:.2f},\ {EVECS[1,1]:.2f}]$",
                        fontsize=12, color=ORANGE, ha="center")

        frames.append(fig_to_pil(fig))
        durations.append(1000)

    save_gif(frames, durations, "pca_eigen_slide01_covariance.gif")


# =====================================================================
# SLIDE 2 — GIF: Eigenvalues as importance scores
# =====================================================================
def make_slide2():
    lp_info = [
        (9.3, "What Eigenvalues",      17, ACCENT,  "bold"),
        (9.0, "Tell Us",               17, ACCENT,  "bold"),
        (7.8, "Each eigenvalue = the", 13, TEXT,    "normal"),
        (7.1, "variance of the data",  13, TEXT,    "normal"),
        (6.4, "along that PC.",        13, TEXT,    "normal"),
        (5.3, "Big λ  →  PC captures",13, GREEN,   "bold"),
        (4.6, "a lot of the spread.",  13, GREEN,   "bold"),
        (3.5, "Small λ  →  that PC",  13, ORANGE,  "bold"),
        (2.8, "direction is mostly",   13, ORANGE,  "bold"),
        (2.1, "noise / redundant.",    13, ORANGE,  "bold"),
        (1.0, "Drop small-λ PCs",      13, TEXT,    "normal"),
        (0.3, "to reduce dimensions.", 13, ACCENT2, "bold"),
    ]

    pct1 = VAR_PCT[0]
    pct2 = VAR_PCT[1]

    phases = [
        ("scatter_pcs",),
        ("scatter_pcs", "bar_pct"),
        ("scatter_pcs", "bar_pct", "highlight_pc1"),
        ("scatter_pcs", "bar_pct", "highlight_pc1", "verdict"),
    ]

    scale1 = np.sqrt(EVALS[0]) * 1.6
    scale2 = np.sqrt(EVALS[1]) * 1.6

    frames, durations = [], []

    for phase_set in phases:
        fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)
        fig.text(0.5, 0.95,
                 "Eigenvalues = Importance Scores for Each Direction",
                 fontsize=28, fontweight="bold", color=TEXT, ha="center")
        fig.text(0.5, 0.895,
                 "The bigger the eigenvalue, the more variance — and therefore "
                 "information — lives in that principal component direction.",
                 fontsize=15, color=SUB, ha="center")
        left_panel(fig, lp_info)

        # ── Scatter + PC arrows ───────────────────────────────────────
        ax_sc = scatter_ax(fig, [0.33, 0.14, 0.34, 0.72])
        ax_sc.scatter(DATA[:, 0], DATA[:, 1],
                      color=ACCENT, s=30, alpha=0.55, zorder=3)
        draw_pc_arrow(ax_sc, EVECS[:, 0], scale1, GREEN, "PC 1")
        draw_pc_arrow(ax_sc, EVECS[:, 1], scale2, ORANGE, "PC 2")

        # Annotate eigenvalue on each arrow (at the tip)
        tip1 = EVECS[:, 0] * scale1
        tip2 = EVECS[:, 1] * scale2
        ax_sc.text(tip1[0] * 1.05, tip1[1] - 0.7,
                   rf"$\lambda_1={EVALS[0]:.2f}$",
                   fontsize=10, color=GREEN, ha="center")
        ax_sc.text(tip2[0] - 0.5, tip2[1] * 1.25,
                   rf"$\lambda_2={EVALS[1]:.2f}$",
                   fontsize=10, color=ORANGE, ha="center")

        # ── Bar chart ─────────────────────────────────────────────────
        if "bar_pct" in phase_set:
            ax_bar = fig.add_axes([0.71, 0.20, 0.26, 0.60])
            ax_bar.set_xlim(-0.5, 1.5)
            ax_bar.set_ylim(0, 105)
            ax_bar.set_facecolor(BG)
            ax_bar.set_xticks([0, 1])
            ax_bar.set_xticklabels(["PC 1", "PC 2"], fontsize=13,
                                   fontweight="bold")
            ax_bar.set_ylabel("Variance explained (%)", fontsize=11, color=SUB)
            ax_bar.tick_params(colors=SUB, labelsize=10)
            for spine in ["top", "right"]:
                ax_bar.spines[spine].set_visible(False)
            for spine in ["bottom", "left"]:
                ax_bar.spines[spine].set_color("#cccccc")

            bar_alpha = 1.0 if "highlight_pc1" not in phase_set else 0.35
            ax_bar.bar(0, pct1, color=GREEN,  width=0.55,
                       alpha=1.0, zorder=3)
            ax_bar.bar(1, pct2, color=ORANGE, width=0.55,
                       alpha=bar_alpha, zorder=3)

            # Percentage labels above each bar
            ax_bar.text(0, pct1 + 2.0, f"{pct1:.0f}%",
                        fontsize=14, color=GREEN, fontweight="bold", ha="center")
            ax_bar.text(1, pct2 + 2.0, f"{pct2:.0f}%",
                        fontsize=14, color=ORANGE, fontweight="bold",
                        ha="center",
                        alpha=1.0 if "highlight_pc1" not in phase_set else 0.4)

        if "highlight_pc1" in phase_set:
            # Dim PC2 bar already done above with alpha=0.35
            # Add a spotlight box around PC1 bar label area
            ax_bar.text(0, pct1 / 2,
                        "Most\ninfo\nhere",
                        fontsize=11, color="white", fontweight="bold",
                        ha="center", va="center", zorder=5)

        if "verdict" in phase_set:
            ax_bar.text(0.5, 98,
                        f"Keep PC 1 only\n→ lose just {pct2:.0f}% of info",
                        fontsize=11, color=GREEN, fontweight="bold",
                        ha="center", va="top",
                        bbox=dict(boxstyle="round,pad=0.4", facecolor="#eafaf1",
                                  edgecolor=GREEN, lw=1.5))

        frames.append(fig_to_pil(fig))
        durations.append(1000)

    save_gif(frames, durations, "pca_eigen_slide02_variance_explained.gif")


# =====================================================================
# SLIDE 3 — GIF: Dimensionality reduction — project onto PC1
# =====================================================================
def make_slide3():
    lp_info = [
        (9.3, "Dimensionality",        17, ACCENT,  "bold"),
        (9.0, "Reduction",             17, ACCENT,  "bold"),
        (7.8, "Multiply each point",   13, TEXT,    "normal"),
        (7.1, "by the PC1 direction:", 13, TEXT,    "normal"),
        (6.2, "score = x · v₁",        14, PURPLE,  "bold"),
        (5.2, "This gives one number", 13, TEXT,    "normal"),
        (4.5, "per data point —",      13, TEXT,    "normal"),
        (3.8, "its position along PC1.",13,TEXT,    "normal"),
        (2.7, "Result: 2-D data",      13, TEXT,    "normal"),
        (2.0, "becomes 1-D, keeping",  13, TEXT,    "normal"),
        (1.3, "most of the structure.", 13, GREEN,  "bold"),
        (0.4, "Same idea scales to",   11, SUB,     "normal"),
    ]

    pc1 = EVECS[:, 0]   # unit vector

    # 1-D projections (scalar coordinate along PC1)
    scores = DATA @ pc1

    # 2-D reconstruction of PC1-only projection (for overlay)
    reconstructed = np.outer(scores, pc1)

    # Colour points by their score for continuity
    score_norm = (scores - scores.min()) / (scores.max() - scores.min())

    phases = [
        ("2d",),
        ("2d", "pc1_axis"),
        ("2d", "pc1_axis", "proj_lines"),
        ("2d", "pc1_axis", "proj_lines", "proj_dots"),
        ("1d",),
        ("1d", "info_box"),
    ]

    frames, durations = [], []

    for phase_set in phases:
        fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)
        fig.text(0.5, 0.95,
                 "Projecting onto PC 1: From 2-D to 1-D",
                 fontsize=28, fontweight="bold", color=TEXT, ha="center")
        fig.text(0.5, 0.895,
                 r"Each point's coordinate along PC 1 is its dot product with $\mathbf{v_1}$."
                 r"  Drop the PC 2 coordinate → dimensionality reduced.",
                 fontsize=15, color=SUB, ha="center")
        left_panel(fig, lp_info)

        if "1d" in phase_set:
            # ── 1-D result view ───────────────────────────────────────
            ax = fig.add_axes([0.33, 0.35, 0.62, 0.30])
            ax.set_xlim(scores.min() - 0.5, scores.max() + 0.5)
            ax.set_ylim(-1.2, 1.2)
            ax.axhline(0, color="#aaaaaa", lw=1.5, zorder=1)
            ax.set_xlabel("Position along PC 1  (score = x · v₁)",
                          fontsize=12, color=SUB)
            ax.tick_params(labelleft=False, left=False, colors=SUB)
            for spine in ["top", "left", "right"]:
                ax.spines[spine].set_visible(False)
            ax.spines["bottom"].set_color("#cccccc")

            cmap = plt.cm.plasma
            for s, sn in zip(scores, score_norm):
                ax.scatter(s, 0, color=cmap(sn),
                           s=60, zorder=4, alpha=0.8)

            ax.text((scores.min() + scores.max()) / 2, 0.85,
                    "All data now lives on a single axis",
                    fontsize=13, color=PURPLE, fontweight="bold",
                    ha="center",
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="#f5eef8",
                              edgecolor=PURPLE, lw=1.5))

            if "info_box" in phase_set:
                # Side-by-side summary
                summary_ax = fig.add_axes([0.33, 0.10, 0.62, 0.20])
                summary_ax.set_xlim(0, 10)
                summary_ax.set_ylim(0, 4)
                summary_ax.axis("off")

                summary_ax.add_patch(FancyBboxPatch(
                    (0.1, 0.3), 4.3, 3.4,
                    boxstyle="round,pad=0.3",
                    facecolor="#eaf4fb", edgecolor=ACCENT, lw=1.8))
                summary_ax.text(2.3, 3.3, "Before  (2-D)",
                                fontsize=13, color=ACCENT,
                                fontweight="bold", ha="center")
                summary_ax.text(2.3, 2.5,
                                f"{DATA.shape[1]} features per point",
                                fontsize=12, color=TEXT, ha="center")
                summary_ax.text(2.3, 1.8, r"$(x_1,\ x_2)$",
                                fontsize=14, color=TEXT, ha="center")
                summary_ax.text(2.3, 1.1,
                                f"Captures 100% of variance",
                                fontsize=11, color=SUB, ha="center")

                summary_ax.add_patch(FancyBboxPatch(
                    (5.6, 0.3), 4.3, 3.4,
                    boxstyle="round,pad=0.3",
                    facecolor="#eafaf1", edgecolor=GREEN, lw=1.8))
                summary_ax.text(7.75, 3.3, "After  (1-D)",
                                fontsize=13, color=GREEN,
                                fontweight="bold", ha="center")
                summary_ax.text(7.75, 2.5,
                                "1 feature per point",
                                fontsize=12, color=TEXT, ha="center")
                summary_ax.text(7.75, 1.8,
                                r"$(\mathrm{score})$",
                                fontsize=14, color=TEXT, ha="center")
                summary_ax.text(7.75, 1.1,
                                f"Keeps {VAR_PCT[0]:.0f}% of variance",
                                fontsize=11, color=GREEN,
                                fontweight="bold", ha="center")

                # Arrow between the two boxes
                summary_ax.annotate(
                    "", xy=(5.5, 2.0), xytext=(4.5, 2.0),
                    arrowprops=dict(arrowstyle="-|>", color=PURPLE, lw=2.5,
                                   mutation_scale=18))
                summary_ax.text(5.0, 2.45, "PCA",
                                fontsize=13, color=PURPLE,
                                fontweight="bold", ha="center")

        else:
            # ── 2-D scatter view ──────────────────────────────────────
            ax = scatter_ax(fig, [0.33, 0.14, 0.62, 0.72])
            cmap = plt.cm.plasma

            if "2d" in phase_set:
                for pt, sn in zip(DATA, score_norm):
                    ax.scatter(pt[0], pt[1], color=cmap(sn),
                               s=45, alpha=0.75, zorder=3)

            if "pc1_axis" in phase_set:
                # Draw the PC1 axis as a line through the origin
                t = np.linspace(-6, 6, 200)
                pc1_line = np.outer(t, pc1)
                ax.plot(pc1_line[:, 0], pc1_line[:, 1],
                        color=GREEN, lw=2.5, zorder=4,
                        label="PC 1 axis")
                ax.legend(loc="upper left", fontsize=11, framealpha=0.9)

                # Arrow showing PC1 direction
                scale1 = np.sqrt(EVALS[0]) * 1.4
                ax.annotate("", xy=pc1 * scale1, xytext=(0, 0),
                            arrowprops=dict(arrowstyle="-|>", color=GREEN,
                                           lw=2.5, mutation_scale=14),
                            zorder=6)
                # Label offset to avoid tip overlap
                lbl = pc1 * scale1 * 1.18
                perp = np.array([-pc1[1], pc1[0]])
                ax.text(lbl[0] + perp[0] * 0.5, lbl[1] + perp[1] * 0.5,
                        r"$\mathbf{v_1}$",
                        fontsize=14, color=GREEN, fontweight="bold",
                        ha="center", va="center", zorder=7)

            if "proj_lines" in phase_set:
                for pt in DATA:
                    # foot of perpendicular from pt onto PC1 axis
                    foot = np.dot(pt, pc1) * pc1
                    ax.plot([pt[0], foot[0]], [pt[1], foot[1]],
                            color="#aaaaaa", lw=0.6, alpha=0.45, zorder=2)

            if "proj_dots" in phase_set:
                for pt, sn in zip(DATA, score_norm):
                    foot = np.dot(pt, pc1) * pc1
                    ax.scatter(foot[0], foot[1], color=cmap(sn),
                               s=30, zorder=5, alpha=0.9)

        frames.append(fig_to_pil(fig))
        durations.append(1000)

    save_gif(frames, durations, "pca_eigen_slide03_reduction.gif")


# =====================================================================
# MAIN
# =====================================================================
if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    print("Generating PCA ↔ eigenvectors bridge slides...")

    print("\nSlide 1 — Data → covariance → eigenvectors")
    make_slide1()

    print("\nSlide 2 — Eigenvalues as importance scores")
    make_slide2()

    print("\nSlide 3 — Projection and dimensionality reduction")
    make_slide3()

    print("\nDone. Files saved to demo_photos/")
