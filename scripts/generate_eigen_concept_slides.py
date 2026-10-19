"""
Slides explaining eigenvectors and eigenvalues from first principles.

Slide 1 (GIF): A vector multiplied by a matrix changes magnitude AND direction.
               Show (1,2) → result, display example matrix in clean LaTeX style.

Slide 2 (GIF): Animate several vectors being transformed — nearly all rotate.
               Conveys that rotation+scaling is the generic outcome.

Slide 3 (GIF): Reveal the two eigenvectors. Show that the matrix only rescales
               them along the same line. Display Av = λv and eigenvalues.
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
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

# ── Example matrix ────────────────────────────────────────────────────
#  A = [[1, 2],
#       [2, -2]]
#  Eigenvalues:  λ₁ = 2,  λ₂ = -3
#  Eigenvectors: v₁ ∝ [2, 1],  v₂ ∝ [1, -2]  (unit-normalised below)
A = np.array([[1.0, 2.0],
              [2.0, -2.0]])

eig_vals = np.array([2.0, -3.0])
eig_vecs = np.array([[2.0, 1.0],
                     [1.0, -2.0]])  # columns, NOT unit-length yet
# Unit-normalise
eig_vecs = eig_vecs / np.linalg.norm(eig_vecs, axis=0)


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


def draw_arrow(ax, origin, vec, color, lw=2.5, alpha=1.0,
               mutation_scale=18, zorder=4):
    ax.annotate("",
                xy=(origin[0] + vec[0], origin[1] + vec[1]),
                xytext=(origin[0], origin[1]),
                arrowprops=dict(arrowstyle="-|>", color=color,
                                lw=lw, mutation_scale=mutation_scale,
                                alpha=alpha),
                zorder=zorder)


def draw_info_panel(fig, lines, x0=0.02, y0=0.04, w=0.30, h=0.82):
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
                va="center", fontweight=fw, wrap=True)
    return ax


def _draw_bracket(ax, x, y_top, y_bot, direction, color, lw=2.0, alpha=1.0):
    bw = 0.18
    sd = 1 if direction == "left" else -1
    ax.plot([x + sd * bw, x, x, x + sd * bw],
            [y_top, y_top, y_bot, y_bot],
            color=color, lw=lw, alpha=alpha, clip_on=False,
            transform=ax.transData)


def draw_matrix_latex(fig, cx_fig, cy_fig, mat, color=ACCENT,
                      fontsize=22, alpha=1.0):
    """
    Render a 2×2 matrix using fig.text() in a clean LaTeX bracket style.
    cx_fig, cy_fig : figure-space centre of the matrix block.
    Returns approximate (left, right, top, bottom) in figure coords.
    """
    rows, cols = mat.shape
    # Spacing in figure coords
    col_gap = 0.045
    row_gap = 0.055
    total_w = (cols - 1) * col_gap
    total_h = (rows - 1) * row_gap

    for r in range(rows):
        for c in range(cols):
            fx = cx_fig + (c - (cols - 1) / 2) * col_gap
            fy = cy_fig + ((rows - 1) / 2 - r) * row_gap
            val = mat[r, c]
            txt = f"{int(val):+d}" if val == int(val) else f"{val:+.2f}"
            fig.text(fx, fy, txt,
                     fontsize=fontsize, color=color, fontweight="bold",
                     fontfamily="monospace", ha="center", va="center",
                     alpha=alpha)

    # Brackets — drawn as short line segments via a transparent axes
    # We use a helper axes that covers the whole figure
    return (cx_fig - total_w / 2 - 0.04,
            cx_fig + total_w / 2 + 0.04,
            cy_fig + total_h / 2 + 0.03,
            cy_fig - total_h / 2 - 0.03)


def draw_col_vec_fig(fig, cx_fig, cy_fig, values, color,
                     fontsize=22, alpha=1.0, row_gap=0.055):
    """Render a column vector using fig.text()."""
    n = len(values)
    total_h = (n - 1) * row_gap
    for i, v in enumerate(values):
        fy = cy_fig + (n - 1) / 2 * row_gap - i * row_gap
        txt = f"{int(v):+d}" if v == int(v) else f"{v:.2f}"
        fig.text(cx_fig, fy, txt,
                 fontsize=fontsize, color=color, fontweight="bold",
                 fontfamily="monospace", ha="center", va="center",
                 alpha=alpha)
    return (cy_fig + total_h / 2 + 0.03,
            cy_fig - total_h / 2 - 0.03)


# =====================================================================
# SLIDE 1 — GIF: A vector transformed by a matrix
# =====================================================================
def make_slide1():
    """
    Phase 1: Show the original vector (1, 2) on a coordinate plane.
    Phase 2: Show the example matrix A.
    Phase 3: Animate the vector transforming to A @ [1,2] = [5, -2].
    Phase 4: Highlight that both magnitude and direction changed.
    """
    v_orig = np.array([1.0, 2.0])
    v_new = A @ v_orig   # [5, -2]

    phases = [
        ("show_vec",    10),
        ("show_matrix", 8),
        ("transform",   20),
        ("annotate",    8),
        ("hold",        6),
    ]

    frames, durations, phases_done = [], [], set()

    for phase_name, n_frames in phases:
        for fi in range(n_frames):
            t = fi / max(n_frames - 1, 1)
            fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

            # ── Title ──
            fig.text(0.5, 0.95,
                     "A Matrix Transforms a Vector",
                     fontsize=30, fontweight="bold", color=TEXT, ha="center")
            fig.text(0.5, 0.895,
                     "Multiplying by a matrix changes a vector's "
                     "magnitude and direction",
                     fontsize=16, color=SUB, ha="center", style="italic")

            # ── Info panel ──
            info = [
                (9.3, "The Matrix", 17, ACCENT, "bold"),
                (8.5, r"$A$  =  [ +1  +2 ]", 14, TEXT, "normal"),
                (7.9, r"         [ +2  −2 ]", 14, TEXT, "normal"),
                (6.9, "The Operation", 17, ACCENT, "bold"),
                (6.0, r"$A\,\vec{v} = \vec{v}\,'$", 20, ACCENT2, "bold"),
                (4.8, "Input vector:", 14, TEXT, "normal"),
                (4.1, r"$\vec{v} = [1,\ 2]$", 15, ACCENT, "bold"),
                (3.0, "Output vector:", 14, TEXT, "normal"),
                (2.3, r"$\vec{v}\,' = [5,\ -2]$", 15, ACCENT2, "bold"),
                (1.1, "Both magnitude and", 13, SUB, "normal"),
                (0.4, "direction changed!", 13, ACCENT2, "bold"),
            ]
            draw_info_panel(fig, info)

            # ── Coordinate axes ──
            ax = fig.add_axes([0.34, 0.10, 0.63, 0.80])
            ax.set_xlim(-1.5, 7.0)
            ax.set_ylim(-4.0, 4.5)
            ax.set_aspect("equal")
            ax.axhline(0, color=GRID_COLOR, lw=1.0, zorder=1)
            ax.axvline(0, color=GRID_COLOR, lw=1.0, zorder=1)
            ax.grid(True, color=GRID_COLOR, ls="--", lw=0.5, alpha=0.4)
            ax.set_xlabel(r"$x$", fontsize=14, color=SUB)
            ax.set_ylabel(r"$y$", fontsize=14, color=SUB)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

            origin = np.array([0.0, 0.0])

            # ── Phase: show original vector ──
            alpha_orig = 1.0
            if phase_name == "show_vec" and "show_vec" not in phases_done:
                alpha_orig = min(1.0, t * 2.5)

            # During and after transform, interpolate vector
            if "transform" in phases_done:
                cur_vec = v_new.copy()
                alpha_new = 1.0
            elif phase_name == "transform":
                cur_vec = v_orig + t * (v_new - v_orig)
                alpha_new = min(1.0, t * 3)
            else:
                cur_vec = v_orig.copy()
                alpha_new = 0.0

            # Draw original vector (fades out during transform)
            if "show_vec" in phases_done or (phase_name == "show_vec"):
                fade_orig = alpha_orig
                if phase_name == "transform":
                    fade_orig = max(0.0, 1.0 - t * 2)
                elif "transform" in phases_done:
                    fade_orig = 0.0

                if fade_orig > 0.01:
                    draw_arrow(ax, origin, v_orig, ACCENT,
                               lw=3.0, alpha=fade_orig, mutation_scale=22)
                    ax.text(v_orig[0] + 0.15, v_orig[1] + 0.25,
                            r"$\vec{v} = [1,\ 2]$",
                            fontsize=14, color=ACCENT, fontweight="bold",
                            alpha=fade_orig)

            # Draw transforming / transformed vector
            if phase_name == "transform" or "transform" in phases_done:
                draw_arrow(ax, origin, cur_vec, ACCENT2,
                           lw=3.0, alpha=alpha_new, mutation_scale=22)

            # Label the new vector once transform is complete
            if "transform" in phases_done:
                ax.text(v_new[0] + 0.2, v_new[1] - 0.4,
                        r"$\vec{v}\,' = [5,\ -2]$",
                        fontsize=14, color=ACCENT2, fontweight="bold")

            # ── Phase: annotate ──
            if "transform" in phases_done:
                ann_alpha = 1.0
                if phase_name == "annotate" and "annotate" not in phases_done:
                    ann_alpha = min(1.0, t * 2.5)

                # Magnitude annotation
                mag_orig = np.linalg.norm(v_orig)
                mag_new = np.linalg.norm(v_new)
                ax.text(-1.2, 3.8,
                        rf"$|\vec{{v}}| = {mag_orig:.2f}$",
                        fontsize=14, color=ACCENT, fontweight="bold",
                        alpha=ann_alpha)
                ax.text(-1.2, 3.1,
                        rf"$|\vec{{v}}\,'| = {mag_new:.2f}$",
                        fontsize=14, color=ACCENT2, fontweight="bold",
                        alpha=ann_alpha)

                # Angle annotation
                angle_orig = np.degrees(np.arctan2(v_orig[1], v_orig[0]))
                angle_new = np.degrees(np.arctan2(v_new[1], v_new[0]))
                ax.text(-1.2, 2.4,
                        rf"$\theta_{{orig}} = {angle_orig:.1f}°$",
                        fontsize=13, color=ACCENT,
                        alpha=ann_alpha)
                ax.text(-1.2, 1.7,
                        rf"$\theta_{{new}} = {angle_new:.1f}°$",
                        fontsize=13, color=ACCENT2,
                        alpha=ann_alpha)

                # "Changed!" callout box
                if "annotate" in phases_done or (
                        phase_name == "annotate" and t > 0.5):
                    ca = 1.0 if "annotate" in phases_done else min(
                        1.0, (t - 0.5) * 4)
                    box_x, box_y, box_w, box_h = -1.35, 0.45, 3.2, 1.1
                    box = FancyBboxPatch(
                        (box_x, box_y), box_w, box_h,
                        boxstyle="round,pad=0.12",
                        facecolor="#FFF3CD", edgecolor=ORANGE, lw=2,
                        alpha=0.9 * ca)
                    ax.add_patch(box)
                    ax.text(box_x + box_w / 2, box_y + box_h / 2 + 0.18,
                            "Magnitude &",
                            fontsize=13, color=ORANGE, fontweight="bold",
                            ha="center", va="center", alpha=ca)
                    ax.text(box_x + box_w / 2, box_y + box_h / 2 - 0.18,
                            "direction changed!",
                            fontsize=13, color=ORANGE, fontweight="bold",
                            ha="center", va="center", alpha=ca)

            frames.append(fig_to_pil(fig))
            durations.append(500 if phase_name != "transform" else 60)

        phases_done.add(phase_name)

    save_gif(frames, durations, "eigen_concept_slide01_transform.gif")


# =====================================================================
# SLIDE 2 — GIF: Most vectors change direction AND magnitude
# =====================================================================
def make_slide2():
    """
    Show 8 unit vectors spread around the origin.
    Animate each one being transformed by A.
    Emphasise that almost all change direction.
    """
    n_vecs = 8
    angles = np.linspace(0, 2 * np.pi, n_vecs, endpoint=False)
    origins = [np.array([0.0, 0.0])] * n_vecs
    vecs_orig = np.array([[np.cos(a), np.sin(a)] for a in angles])
    vecs_new = (A @ vecs_orig.T).T

    phases = [
        ("show_orig",  10),
        ("transform",  25),
        ("highlight",   8),
        ("hold",        6),
    ]

    # Pick a muted colour palette for the 8 vectors
    VEC_COLORS = [
        ACCENT, ACCENT2, GREEN, ORANGE, PURPLE,
        "#16A085", "#C0392B", "#8E44AD",
    ]

    frames, durations, phases_done = [], [], set()

    for phase_name, n_frames in phases:
        for fi in range(n_frames):
            t = fi / max(n_frames - 1, 1)
            fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

            # ── Title ──
            fig.text(0.5, 0.95,
                     "Almost Every Vector Changes Direction",
                     fontsize=30, fontweight="bold", color=TEXT, ha="center")
            fig.text(0.5, 0.895,
                     "Apply the same matrix to many vectors — "
                     "nearly all rotate and scale",
                     fontsize=16, color=SUB, ha="center", style="italic")

            # ── Info panel ──
            info = [
                (9.3, "Observation", 17, ACCENT, "bold"),
                (8.1, "8 unit vectors spread", 13, TEXT, "normal"),
                (7.4, "around the origin.", 13, TEXT, "normal"),
                (6.3, "After multiplying each", 13, TEXT, "normal"),
                (5.6, "by matrix A:", 13, TEXT, "normal"),
                (4.9, r"$A$ = [ +1  +2 ]", 13, ACCENT, "bold"),
                (4.2, r"      [ +2  −2 ]", 13, ACCENT, "bold"),
                (3.3, "...almost all end up", 13, ACCENT2, "normal"),
                (2.6, "pointing in a new", 13, ACCENT2, "normal"),
                (1.9, "direction.", 13, ACCENT2, "normal"),
                (0.7, "Are there ANY that", 13, GREEN, "bold"),
                (0.0, "DON'T rotate?", 13, GREEN, "bold"),
            ]
            draw_info_panel(fig, info)

            # ── Axes ──
            ax = fig.add_axes([0.34, 0.10, 0.63, 0.80])
            ax.set_xlim(-5.5, 6.5)
            ax.set_ylim(-6.5, 5.5)
            ax.set_aspect("equal")
            ax.axhline(0, color=GRID_COLOR, lw=1.0, zorder=1)
            ax.axvline(0, color=GRID_COLOR, lw=1.0, zorder=1)
            ax.grid(True, color=GRID_COLOR, ls="--", lw=0.5, alpha=0.4)
            ax.set_xlabel(r"$x$", fontsize=14, color=SUB)
            ax.set_ylabel(r"$y$", fontsize=14, color=SUB)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

            origin = np.array([0.0, 0.0])

            for i in range(n_vecs):
                col = VEC_COLORS[i]
                vo = vecs_orig[i]
                vn = vecs_new[i]

                if phase_name == "show_orig" and "show_orig" not in phases_done:
                    a_in = min(1.0, t * 2.5)
                else:
                    a_in = 1.0

                if phase_name == "transform" and "transform" not in phases_done:
                    cur = vo + t * (vn - vo)
                    a_out = a_in
                elif "transform" in phases_done:
                    cur = vn.copy()
                    a_out = 1.0
                else:
                    cur = vo.copy()
                    a_out = a_in

                # Faded dashed original vector during/after transform
                if phase_name == "transform" or "transform" in phases_done:
                    fade = max(0.0, 1.0 - t * 2) if (
                        phase_name == "transform" and
                        "transform" not in phases_done) else 0.15
                    if fade > 0.01:
                        ax.annotate(
                            "", xy=(vo[0], vo[1]), xytext=(0, 0),
                            arrowprops=dict(arrowstyle="-|>", color=col,
                                            lw=1.5, mutation_scale=12,
                                            linestyle="dashed",
                                            alpha=fade),
                            zorder=3)

                draw_arrow(ax, origin, cur, col, lw=2.5,
                           alpha=a_out, mutation_scale=16, zorder=4)

            # ── Highlight phase: call out near-eigenvector directions ──
            if "transform" in phases_done:
                hl_alpha = 1.0
                if phase_name == "highlight" and "highlight" not in phases_done:
                    hl_alpha = min(1.0, t * 2.5)

                ax.text(0.3, 4.8,
                        "Most vectors rotated!",
                        fontsize=15, color=ACCENT2, fontweight="bold",
                        alpha=hl_alpha)
                ax.text(0.3, 4.0,
                        r"Are there special directions that don't rotate?",
                        fontsize=13, color=GREEN, fontstyle="italic",
                        alpha=hl_alpha)

            frames.append(fig_to_pil(fig))
            durations.append(500 if phase_name != "transform" else 80)

        phases_done.add(phase_name)

    save_gif(frames, durations, "eigen_concept_slide02_many_vecs.gif")


# =====================================================================
# SLIDE 3 — GIF: Eigenvectors — special directions
# =====================================================================
def make_slide3():
    """
    Phase 1: Show the two unit eigenvectors on the plot.
    Phase 2: Transform eigenvector 1 — it stays on the same line, only scaled.
    Phase 3: Transform eigenvector 2 — same thing.
    Phase 4: Reveal eigenvalue equation Av = λv.
    Phase 5: Summary callout.
    """
    v1 = eig_vecs[:, 0]   # unit eigenvec for λ=2
    v2 = eig_vecs[:, 1]   # unit eigenvec for λ=-3
    lam1, lam2 = eig_vals  # 2.0, -3.0

    # Transformed eigenvectors = λ * v  (by definition)
    v1_new = lam1 * v1
    v2_new = lam2 * v2

    phases = [
        ("show_eigvecs",  10),
        ("transform_v1",  20),
        ("transform_v2",  20),
        ("equation",       8),
        ("summary",        8),
        ("hold",           6),
    ]

    frames, durations, phases_done = [], [], set()

    for phase_name, n_frames in phases:
        for fi in range(n_frames):
            t = fi / max(n_frames - 1, 1)
            fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

            # ── Title ──
            fig.text(0.5, 0.95,
                     "Eigenvectors: Special Directions",
                     fontsize=30, fontweight="bold", color=TEXT, ha="center")
            fig.text(0.5, 0.895,
                     "Some directions only get scaled — they never rotate",
                     fontsize=16, color=SUB, ha="center", style="italic")

            # ── Info panel ──
            info = [
                (9.3, "Definition", 17, ACCENT, "bold"),
                (8.3, r"$A \vec{v} = \lambda \vec{v}$",
                 22, ACCENT2, "bold"),
                (7.1, r"$A$ = matrix", 13, TEXT, "normal"),
                (6.4, r"$\vec{v}$ = eigenvector", 13, GREEN, "bold"),
                (5.7, r"$\lambda$ = eigenvalue (scalar)", 13, ORANGE, "bold"),
                (4.5, "For our matrix:", 14, ACCENT, "bold"),
                (3.7, r"$\lambda_1 = 2$", 14, GREEN, "bold"),
                (3.1, "$\\vec{v}_1$ \u2248 [0.89, 0.45]",
                 12, GREEN, "normal"),
                (2.2, r"$\lambda_2 = -3$", 14, PURPLE, "bold"),
                (1.6, "$\\vec{v}_2$ \u2248 [0.45, \u22120.89]",
                 12, PURPLE, "normal"),
                (0.4, "Negative \u03bb: flips direction", 12, ACCENT2, "normal"),
            ]
            draw_info_panel(fig, info)

            # ── Axes ──
            ax = fig.add_axes([0.34, 0.10, 0.63, 0.80])
            ax.set_xlim(-3.5, 3.5)
            ax.set_ylim(-3.5, 3.5)
            ax.set_aspect("equal")
            ax.axhline(0, color=GRID_COLOR, lw=1.0, zorder=1)
            ax.axvline(0, color=GRID_COLOR, lw=1.0, zorder=1)
            ax.grid(True, color=GRID_COLOR, ls="--", lw=0.5, alpha=0.4)
            ax.set_xlabel(r"$x$", fontsize=14, color=SUB)
            ax.set_ylabel(r"$y$", fontsize=14, color=SUB)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

            origin = np.array([0.0, 0.0])

            # ── Phase show_eigvecs ──
            show_alpha = 1.0
            if phase_name == "show_eigvecs" and "show_eigvecs" not in phases_done:
                show_alpha = min(1.0, t * 2.5)

            # Always draw the eigenvector lines (the infinite line through origin)
            # as faint guides
            for k in range(2):
                vk = eig_vecs[:, k]
                col = GREEN if k == 0 else PURPLE
                ax.plot([-3.5 * vk[0], 3.5 * vk[0]],
                        [-3.5 * vk[1], 3.5 * vk[1]],
                        color=col, ls="--", lw=1.0, alpha=0.3 * show_alpha,
                        zorder=2)

            # Draw unit eigenvectors
            draw_arrow(ax, origin, v1, GREEN, lw=3.0,
                       alpha=show_alpha, mutation_scale=20)
            draw_arrow(ax, origin, v2, PURPLE, lw=3.0,
                       alpha=show_alpha, mutation_scale=20)

            # Labels for unit eigenvectors (shown when not yet transforming that vec)
            if "show_eigvecs" in phases_done or phase_name == "show_eigvecs":
                if "transform_v1" not in phases_done and not (
                        phase_name == "transform_v1"):
                    ax.text(v1[0] + 0.12, v1[1] + 0.18,
                            r"$\vec{v}_1$  (unit)",
                            fontsize=13, color=GREEN, fontweight="bold",
                            alpha=show_alpha)
                if "transform_v2" not in phases_done and not (
                        phase_name == "transform_v2"):
                    ax.text(v2[0] + 0.12, v2[1] - 0.28,
                            r"$\vec{v}_2$  (unit)",
                            fontsize=13, color=PURPLE, fontweight="bold",
                            alpha=show_alpha)

            # ── Phase transform_v1 ──
            if "show_eigvecs" in phases_done:
                if phase_name == "transform_v1" and "transform_v1" not in phases_done:
                    cur_v1 = v1 + t * (v1_new - v1)
                    ta = min(1.0, t * 3)
                elif "transform_v1" in phases_done:
                    cur_v1 = v1_new.copy()
                    ta = 1.0
                else:
                    cur_v1 = v1.copy()
                    ta = show_alpha

                if phase_name == "transform_v1" or "transform_v1" in phases_done:
                    # Dashed original during transform
                    fade_v1 = (max(0.0, 1.0 - t * 2)
                               if (phase_name == "transform_v1" and
                                   "transform_v1" not in phases_done)
                               else 0.2)
                    if fade_v1 > 0.01:
                        draw_arrow(ax, origin, v1, GREEN, lw=1.5,
                                   alpha=fade_v1, mutation_scale=14)

                    draw_arrow(ax, origin, cur_v1, GREEN, lw=3.5,
                               alpha=ta, mutation_scale=22)

                    # Show "same direction" label once transform settles
                    if "transform_v1" in phases_done or (
                            phase_name == "transform_v1" and t > 0.7):
                        la = 1.0 if "transform_v1" in phases_done else min(
                            1.0, (t - 0.7) * 5)
                        ax.text(v1_new[0] + 0.12, v1_new[1] + 0.22,
                                r"$A\vec{v}_1 = 2\,\vec{v}_1$",
                                fontsize=13, color=GREEN, fontweight="bold",
                                alpha=la)

            # ── Phase transform_v2 ──
            if "transform_v1" in phases_done:
                if phase_name == "transform_v2" and "transform_v2" not in phases_done:
                    cur_v2 = v2 + t * (v2_new - v2)
                    ta2 = min(1.0, t * 3)
                elif "transform_v2" in phases_done:
                    cur_v2 = v2_new.copy()
                    ta2 = 1.0
                else:
                    cur_v2 = v2.copy()
                    ta2 = show_alpha

                if phase_name == "transform_v2" or "transform_v2" in phases_done:
                    fade_v2 = (max(0.0, 1.0 - t * 2)
                               if (phase_name == "transform_v2" and
                                   "transform_v2" not in phases_done)
                               else 0.2)
                    if fade_v2 > 0.01:
                        draw_arrow(ax, origin, v2, PURPLE, lw=1.5,
                                   alpha=fade_v2, mutation_scale=14)

                    draw_arrow(ax, origin, cur_v2, PURPLE, lw=3.5,
                               alpha=ta2, mutation_scale=22)

                    if "transform_v2" in phases_done or (
                            phase_name == "transform_v2" and t > 0.7):
                        la2 = 1.0 if "transform_v2" in phases_done else min(
                            1.0, (t - 0.7) * 5)
                        ax.text(v2_new[0] - 0.15, v2_new[1] - 0.35,
                                r"$A\vec{v}_2 = -3\,\vec{v}_2$",
                                fontsize=13, color=PURPLE, fontweight="bold",
                                ha="right", alpha=la2)

            # ── Phase equation ──
            if "transform_v2" in phases_done:
                eq_alpha = 1.0
                if phase_name == "equation" and "equation" not in phases_done:
                    eq_alpha = min(1.0, t * 2.5)

                ax.text(0.0, -2.5,
                        r"$A \vec{v} = \lambda \vec{v}$",
                        fontsize=22, color=ACCENT2, fontweight="bold",
                        ha="center", alpha=eq_alpha,
                        bbox=dict(boxstyle="round,pad=0.4",
                                  facecolor="#FFF3CD",
                                  edgecolor=ORANGE, lw=2,
                                  alpha=0.9 * eq_alpha))

            # ── Phase summary ──
            if "equation" in phases_done:
                sum_alpha = 1.0
                if phase_name == "summary" and "summary" not in phases_done:
                    sum_alpha = min(1.0, t * 2.5)

                ax.text(0.0, 3.1,
                        "Same line — only scaled!",
                        fontsize=15, color=ACCENT, fontweight="bold",
                        ha="center", alpha=sum_alpha)

            frames.append(fig_to_pil(fig))
            durations.append(
                500 if phase_name not in ("transform_v1", "transform_v2")
                else 70)

        phases_done.add(phase_name)

    save_gif(frames, durations, "eigen_concept_slide03_eigenvectors.gif")


# =====================================================================
# SLIDE 4 — PNG: Equation summary with LaTeX-style column vectors
# =====================================================================
def make_slide4():
    """
    Static summary slide showing the full Av = λv equation in clean
    matrix/vector notation for both eigenpairs.
    """
    fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

    # ── Title ──
    fig.text(0.5, 0.95,
             r"$A \vec{v} = \lambda \vec{v}$  \u2014 The Eigenvalue Equation",
             fontsize=30, fontweight="bold", color=TEXT, ha="center")
    fig.text(0.5, 0.895,
             "For a square matrix, eigenvectors are the directions "
             "it only stretches or flips",
             fontsize=16, color=SUB, ha="center", style="italic")

    # ── Left info panel ──
    info = [
        (9.3, "Key Concepts", 17, ACCENT, "bold"),
        (8.2, r"$A$ = square matrix", 13, TEXT, "normal"),
        (7.5, r"$\vec{v}$ = eigenvector", 13, GREEN, "bold"),
        (6.8, "  direction preserved", 13, SUB, "normal"),
        (6.1, r"$\lambda$ = eigenvalue", 13, ORANGE, "bold"),
        (5.4, "  scale factor", 13, SUB, "normal"),
        (4.3, r"$\lambda > 1$: stretches", 12, TEXT, "normal"),
        (3.7, r"$0 < \lambda < 1$: shrinks", 12, TEXT, "normal"),
        (3.1, r"$\lambda < 0$: flips + scales", 12, ACCENT2, "normal"),
        (2.0, "Find eigenvalues by", 13, ACCENT, "bold"),
        (1.3, r"$\det(A - \lambda I) = 0$", 15, ACCENT, "bold"),
        (0.3, "(characteristic equation)", 12, SUB, "normal"),
    ]
    draw_info_panel(fig, info)

    # ── Right side: two equation blocks, one per eigenpair ──
    # We use a transparent axes for data-coordinate drawing
    ax = fig.add_axes([0.34, 0.08, 0.63, 0.82])
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")

    # ── Section label: Eigenpair 1 ──
    ax.text(5.0, 9.4, "Eigenpair 1", fontsize=18, color=GREEN,
            fontweight="bold", ha="center")

    # Matrix A values
    A_vals = [["+1", "+2"], ["+2", "−2"]]

    def draw_2x2_matrix_ax(ax, cx, cy, vals, color, fontsize=22,
                            row_gap=1.0, col_gap=1.0, alpha=1.0):
        """Draw 2×2 matrix with bracket lines inside an axes."""
        # bracket lines
        bw = 0.18
        top = cy + row_gap / 2 + 0.35
        bot = cy - row_gap / 2 - 0.35
        lft = cx - col_gap / 2 - 0.55
        rgt = cx + col_gap / 2 + 0.55
        # left bracket
        ax.plot([lft + bw, lft, lft, lft + bw],
                [top, top, bot, bot],
                color=color, lw=2.5, alpha=alpha)
        # right bracket
        ax.plot([rgt - bw, rgt, rgt, rgt - bw],
                [top, top, bot, bot],
                color=color, lw=2.5, alpha=alpha)
        for r, row in enumerate(vals):
            for c, v in enumerate(row):
                x = cx + (c - 0.5) * col_gap
                y = cy + (0.5 - r) * row_gap
                ax.text(x, y, v, fontsize=fontsize,
                        fontfamily="monospace", color=color,
                        fontweight="bold", ha="center", va="center",
                        alpha=alpha)

    def draw_col_vec_ax(ax, cx, cy, vals, color, fontsize=22,
                        row_gap=1.0, alpha=1.0):
        """Draw column vector with brackets inside an axes."""
        n = len(vals)
        bw = 0.18
        top = cy + (n - 1) * row_gap / 2 + 0.35
        bot = cy - (n - 1) * row_gap / 2 - 0.35
        lft = cx - 0.55
        rgt = cx + 0.55
        ax.plot([lft + bw, lft, lft, lft + bw],
                [top, top, bot, bot],
                color=color, lw=2.5, alpha=alpha)
        ax.plot([rgt - bw, rgt, rgt, rgt - bw],
                [top, top, bot, bot],
                color=color, lw=2.5, alpha=alpha)
        for i, v in enumerate(vals):
            y = cy + ((n - 1) / 2 - i) * row_gap
            ax.text(cx, y, v, fontsize=fontsize,
                    fontfamily="monospace", color=color,
                    fontweight="bold", ha="center", va="center",
                    alpha=alpha)

    # ── Eigenpair 1: A v1 = 2 v1 ──
    # Row centred at y=8.0
    y_row1 = 8.0

    draw_2x2_matrix_ax(ax, cx=1.3, cy=y_row1, vals=A_vals,
                       color=ACCENT, fontsize=19, row_gap=1.0, col_gap=0.9)

    # v1 unit vector ≈ [0.89, 0.45]
    v1 = eig_vecs[:, 0]
    v2 = eig_vecs[:, 1]
    lam1, lam2 = eig_vals
    v1_str = [f"{v1[0]:+.2f}", f"{v1[1]:+.2f}"]
    draw_col_vec_ax(ax, cx=2.8, cy=y_row1, vals=v1_str,
                    color=GREEN, fontsize=19, row_gap=1.0)

    ax.text(3.75, y_row1, r"$=$", fontsize=28, color=TEXT,
            ha="center", va="center")

    ax.text(4.5, y_row1, r"$2$", fontsize=28, color=ORANGE,
            fontweight="bold", ha="center", va="center")

    ax.text(5.15, y_row1, r"$\times$", fontsize=24, color=TEXT,
            ha="center", va="center")

    draw_col_vec_ax(ax, cx=5.85, cy=y_row1, vals=v1_str,
                    color=GREEN, fontsize=19, row_gap=1.0)

    # Result vector = 2 * v1
    v1_res = lam1 * v1
    v1_res_str = [f"{v1_res[0]:+.2f}", f"{v1_res[1]:+.2f}"]
    ax.text(6.85, y_row1, r"$=$", fontsize=28, color=TEXT,
            ha="center", va="center")
    draw_col_vec_ax(ax, cx=7.7, cy=y_row1, vals=v1_res_str,
                    color=GREEN, fontsize=19, row_gap=1.0)

    ax.text(5.0, 6.8,
            r"$\lambda_1 = 2$  —  stretches along $\vec{v}_1$",
            fontsize=16, color=GREEN, fontweight="bold", ha="center")

    # ── Divider ──
    ax.axhline(6.3, color=GRID_COLOR, lw=1.5, xmin=0.0, xmax=1.0, ls="--")

    # ── Eigenpair 2 label ──
    ax.text(5.0, 5.9, "Eigenpair 2", fontsize=18, color=PURPLE,
            fontweight="bold", ha="center")

    # ── Eigenpair 2: A v2 = -3 v2 ──
    y_row2 = 4.8

    draw_2x2_matrix_ax(ax, cx=1.3, cy=y_row2, vals=A_vals,
                       color=ACCENT, fontsize=19, row_gap=1.0, col_gap=0.9)

    v2_str = [f"{v2[0]:+.2f}", f"{v2[1]:+.2f}"]
    draw_col_vec_ax(ax, cx=2.8, cy=y_row2, vals=v2_str,
                    color=PURPLE, fontsize=19, row_gap=1.0)

    ax.text(3.75, y_row2, r"$=$", fontsize=28, color=TEXT,
            ha="center", va="center")

    ax.text(4.5, y_row2, r"$-3$", fontsize=26, color=ORANGE,
            fontweight="bold", ha="center", va="center")

    ax.text(5.3, y_row2, r"$\times$", fontsize=24, color=TEXT,
            ha="center", va="center")

    draw_col_vec_ax(ax, cx=6.0, cy=y_row2, vals=v2_str,
                    color=PURPLE, fontsize=19, row_gap=1.0)

    v2_res = lam2 * v2
    v2_res_str = [f"{v2_res[0]:+.2f}", f"{v2_res[1]:+.2f}"]
    ax.text(7.05, y_row2, r"$=$", fontsize=28, color=TEXT,
            ha="center", va="center")
    draw_col_vec_ax(ax, cx=7.95, cy=y_row2, vals=v2_res_str,
                    color=PURPLE, fontsize=19, row_gap=1.0)

    ax.text(5.0, 3.6,
            r"$\lambda_2 = -3$  —  flips and stretches along $\vec{v}_2$",
            fontsize=16, color=PURPLE, fontweight="bold", ha="center")

    # ── Bottom highlight box ──
    box = FancyBboxPatch((0.4, 0.4), 9.2, 2.8,
                         boxstyle="round,pad=0.2",
                         facecolor="#F0FFF4", edgecolor=GREEN, lw=2.5)
    ax.add_patch(box)
    ax.text(5.0, 2.8,
            "Key insight: eigenvectors define the natural",
            fontsize=15, color=TEXT, fontweight="bold", ha="center")
    ax.text(5.0, 2.0,
            r"coordinate system for matrix $A$.",
            fontsize=15, color=TEXT, ha="center")
    ax.text(5.0, 1.1,
            r"PCA finds the eigenvectors of the covariance matrix.",
            fontsize=14, color=ACCENT, fontstyle="italic", ha="center")

    out = os.path.join(OUT_DIR, "eigen_concept_slide04_summary.png")
    fig.savefig(out, dpi=DPI, facecolor=BG,
                bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)
    print(f"  Saved: {out}")


# =====================================================================
if __name__ == "__main__":
    print("Generating eigen concept slides...")
    print("\n[Slide 1] Vector transformed by matrix (GIF)")
    make_slide1()
    print("\n[Slide 2] Many vectors — almost all rotate (GIF)")
    make_slide2()
    print("\n[Slide 3] Eigenvectors revealed (GIF)")
    make_slide3()
    print("\n[Slide 4] Equation summary (PNG)")
    make_slide4()
    print("\nDone!")
