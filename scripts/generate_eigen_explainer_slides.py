"""
Generate slides + GIFs explaining eigenvalues & eigenvectors visually.

Slide 1 (PNG): Buoy photo with x,y coordinate axes and basis vectors.
Slide 2 (GIF): Flip — reverse the x-eigenvector (eigenvalue = -1).
Slide 3 (GIF): Shear — change y-component but leave x alone.
Slide 4 (GIF): Eigenvalue scaling — stretch along x and y axes.

Math overlay is baked into each GIF frame; the surrounding static
text lives on the PNG slides that bookend them in the deck.
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from PIL import Image

# ── Paths ────────────────────────────────────────────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
IMG_PATH = os.path.join(SCRIPT_DIR, "demo_photos",
                        "Buoy #2 Patrick SOFAR Deployment.JPG")
OUT_DIR = os.path.join(SCRIPT_DIR, "demo_photos")

# ── Style ────────────────────────────────────────────────────────────
TEXT_COLOR = "#222222"
SUBTITLE_COLOR = "#555555"
ACCENT = "#3498db"
ACCENT2 = "#e74c3c"
GREEN = "#27ae60"
ORANGE = "#f39c12"
GRID_COLOR = "#cccccc"
BG_COLOR = "white"
PANEL_BG = "#f8f9fa"
FIG_SIZE = (20, 11.25)   # 16:9
DPI = 150
N_ANIM = 20              # animation frames
N_HOLD = 12              # hold-at-end frames


def load_buoy(size=200):
    img = Image.open(IMG_PATH).convert("RGB")
    img = img.crop((2800, 900, 4400, 2500))
    img = img.resize((size, size), Image.LANCZOS)
    return np.array(img)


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
    out = os.path.join(OUT_DIR, name)
    frames[0].save(out, save_all=True, append_images=frames[1:],
                   duration=durations, loop=0, optimize=True)
    print(f"  Saved: {out}")


def draw_eigen_arrow(ax, origin, vec, color, label, fontsize=14):
    """Draw a bold eigenvector arrow with label."""
    ax.annotate("", xy=(origin[0]+vec[0], origin[1]+vec[1]),
                xytext=origin,
                arrowprops=dict(arrowstyle="-|>", color=color,
                                lw=3, mutation_scale=20))
    tx = origin[0] + vec[0] * 1.15
    ty = origin[1] + vec[1] * 1.15
    ax.text(tx, ty, label, fontsize=fontsize, color=color,
            ha="center", va="center", fontweight="bold")


# =====================================================================
# Slide 1 — Static PNG: Buoy with basis vectors (eigenvectors of I)
# =====================================================================
def make_slide1():
    buoy = load_buoy(200)
    h, w = buoy.shape[:2]

    fig = plt.figure(figsize=FIG_SIZE, facecolor=BG_COLOR)
    fig.text(0.5, 0.96, "What Are Eigenvectors & Eigenvalues?",
             fontsize=32, fontweight="bold", color=TEXT_COLOR,
             ha="center", va="top")
    fig.text(0.5, 0.915,
             "An eigenvector is a direction that a matrix only stretches "
             "(or flips) — never rotates.",
             fontsize=17, color=SUBTITLE_COLOR, ha="center", va="top")

    # --- left panel: math explanation ---
    ax_m = fig.add_axes([0.03, 0.12, 0.38, 0.74])
    ax_m.set_xlim(0, 10); ax_m.set_ylim(0, 10); ax_m.axis("off")
    bg = FancyBboxPatch((0.1, 0.1), 9.8, 9.8, boxstyle="round,pad=0.4",
                        facecolor=PANEL_BG, edgecolor=ACCENT, lw=2, alpha=0.95)
    ax_m.add_patch(bg)

    lines = [
        (9.0, r"$A \vec{v} = \lambda \vec{v}$", 26, ACCENT),
        (7.6, r"$A$ = transformation matrix", 16, TEXT_COLOR),
        (6.6, r"$\vec{v}$ = eigenvector  (direction unchanged)", 16, TEXT_COLOR),
        (5.6, r"$\lambda$ = eigenvalue  (how much it scales)", 16, TEXT_COLOR),
        (4.0, "Think of it like this:", 17, ACCENT),
        (3.0, "The image sits on x,y axes.", 15, TEXT_COLOR),
        (2.2, "Each axis is an eigenvector of the", 15, TEXT_COLOR),
        (1.4, "identity matrix with eigenvalue = 1.", 15, TEXT_COLOR),
    ]
    for y, txt, fs, col in lines:
        ax_m.text(5, y, txt, fontsize=fs, color=col,
                  ha="center", va="center", fontfamily="sans-serif")

    # --- right panel: image with coordinate axes and basis arrows ---
    ax_v = fig.add_axes([0.44, 0.12, 0.54, 0.74])
    cx, cy = w / 2, h / 2
    pad = 40
    ax_v.set_xlim(-pad, w + pad)
    ax_v.set_ylim(-pad, h + pad)
    ax_v.set_aspect("equal")
    ax_v.grid(True, color=GRID_COLOR, ls="--", lw=0.5)
    ax_v.set_xlabel("x", fontsize=14)
    ax_v.set_ylabel("y", fontsize=14)
    for sp in ax_v.spines.values():
        sp.set_edgecolor("#999")

    ax_v.imshow(buoy, extent=(0, w, 0, h), alpha=0.7, zorder=1)

    # eigenvector arrows from centre
    arrow_len = w * 0.45
    draw_eigen_arrow(ax_v, (cx, cy), (arrow_len, 0), ACCENT2,
                     r"$\vec{e}_x$  ($\lambda=1$)", 15)
    draw_eigen_arrow(ax_v, (cx, cy), (0, arrow_len), GREEN,
                     r"$\vec{e}_y$  ($\lambda=1$)", 15)

    # --- bottom bar ---
    fig.text(0.5, 0.05,
             "Next: change the eigenvalues to flip, shear, and stretch the image",
             fontsize=15, color=ACCENT, ha="center", va="center",
             fontstyle="italic")

    out = os.path.join(OUT_DIR, "eigen_01_intro.png")
    fig.savefig(out, dpi=DPI, facecolor=BG_COLOR,
                bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)
    print(f"  Saved: {out}")


# =====================================================================
# Helper: render one GIF frame for a 2×2 linear transform
# =====================================================================
def render_frame(buoy, t, matrix_2x2, title, subtitle,
                 math_lines, eigen_label, vec_x, vec_y,
                 lam_x_str, lam_y_str):
    """Return a PIL frame for progress *t* ∈ [0, 1]."""
    h, w = buoy.shape[:2]

    # interpolate from identity to target matrix
    I = np.eye(2)
    M = (1 - t) * I + t * matrix_2x2

    # transform image with PIL (affine: use 2×2 + translation)
    # PIL affine expects (a, b, c, d, e, f) for  x' = a*x + b*y + c
    # We transform about the image centre.
    cx, cy = w / 2, h / 2
    # output size — allow growth
    out_w = int(w * 1.6)
    out_h = int(h * 1.6)
    ocx, ocy = out_w / 2, out_h / 2

    # inverse mapping: src = M_inv @ (dst - out_centre) + img_centre
    M_inv = np.linalg.inv(M)
    a, b = M_inv[0]
    d, e = M_inv[1]
    c_coeff = cx - a * ocx - b * ocy
    f_coeff = cy - d * ocx - e * ocy

    pil_img = Image.fromarray(buoy)
    transformed = pil_img.transform(
        (out_w, out_h), Image.AFFINE,
        (a, b, c_coeff, d, e, f_coeff), Image.BICUBIC,
        fillcolor=(255, 255, 255))
    trans_arr = np.array(transformed)

    # --- build figure ---
    fig = plt.figure(figsize=FIG_SIZE, facecolor=BG_COLOR)

    # title / subtitle
    fig.text(0.5, 0.96, title, fontsize=30, fontweight="bold",
             color=TEXT_COLOR, ha="center", va="top")
    fig.text(0.5, 0.915, subtitle, fontsize=16, color=SUBTITLE_COLOR,
             ha="center", va="top")

    # --- left: math panel ---
    ax_m = fig.add_axes([0.03, 0.12, 0.35, 0.74])
    ax_m.set_xlim(0, 10); ax_m.set_ylim(0, 10); ax_m.axis("off")
    bg = FancyBboxPatch((0.1, 0.1), 9.8, 9.8, boxstyle="round,pad=0.4",
                        facecolor=PANEL_BG, edgecolor=ACCENT, lw=2, alpha=0.95)
    ax_m.add_patch(bg)

    ax_m.text(5, 9.2, "Transformation Matrix", fontsize=18,
              fontweight="bold", color=ACCENT, ha="center", va="top")

    # current matrix values
    m00, m01 = M[0]
    m10, m11 = M[1]
    mat_str = (f"[{m00:+.2f}  {m01:+.2f}]\n"
               f"[{m10:+.2f}  {m11:+.2f}]")
    ax_m.text(5, 7.2, mat_str, fontsize=22, color=TEXT_COLOR,
              ha="center", va="center", fontfamily="monospace")

    # math lines (static explanation)
    y0 = 5.2
    for i, line in enumerate(math_lines):
        ax_m.text(5, y0 - i * 0.9, line, fontsize=15,
                  color=TEXT_COLOR, ha="center", va="center",
                  fontfamily="sans-serif")

    # eigen label
    ax_m.text(5, 0.8, eigen_label, fontsize=14, fontweight="bold",
              color=ACCENT, ha="center", va="center")

    # --- right: image with vectors ---
    ax_v = fig.add_axes([0.42, 0.12, 0.56, 0.74])
    pad = 40
    ax_v.set_xlim(-pad, out_w + pad)
    ax_v.set_ylim(-pad, out_h + pad)
    ax_v.set_aspect("equal")
    ax_v.grid(True, color=GRID_COLOR, ls="--", lw=0.5)
    ax_v.set_xlabel("x", fontsize=14)
    ax_v.set_ylabel("y", fontsize=14)
    for sp in ax_v.spines.values():
        sp.set_edgecolor("#999")

    ax_v.imshow(trans_arr, extent=(0, out_w, 0, out_h), zorder=1)

    # draw current eigenvectors (transformed basis vectors)
    arrow_base = w * 0.4
    cur_vx = M @ np.array(vec_x) * arrow_base
    cur_vy = M @ np.array(vec_y) * arrow_base

    draw_eigen_arrow(ax_v, (ocx, ocy), cur_vx, ACCENT2,
                     lam_x_str, 14)
    draw_eigen_arrow(ax_v, (ocx, ocy), cur_vy, GREEN,
                     lam_y_str, 14)

    # bottom bar
    fig.text(0.5, 0.05, f"progress: {t*100:.0f}%",
             fontsize=13, color=SUBTITLE_COLOR, ha="center", va="center")

    return fig_to_pil(fig)


def make_gif(buoy, matrix_2x2, name, title, subtitle,
             math_lines, eigen_label, vec_x, vec_y,
             lam_x_str, lam_y_str):
    """Animate from identity to *matrix_2x2* and save as GIF."""
    frames = []
    durations = []

    for i in range(N_ANIM):
        t = i / (N_ANIM - 1)
        frames.append(render_frame(
            buoy, t, matrix_2x2, title, subtitle,
            math_lines, eigen_label, vec_x, vec_y,
            lam_x_str, lam_y_str))
        durations.append(80)

    # hold final
    for _ in range(N_HOLD):
        frames.append(frames[-1].copy())
        durations.append(150)

    save_gif(frames, durations, name)


# =====================================================================
# Slide 2 — GIF: Flip (reflect across y-axis, λ_x = -1)
# =====================================================================
def make_slide2_flip(buoy):
    M = np.array([[-1, 0],
                  [ 0, 1]], dtype=float)
    make_gif(
        buoy, M,
        name="eigen_02_flip.gif",
        title="Flip: Eigenvalue = −1",
        subtitle="Reversing the x-eigenvector mirrors the image",
        math_lines=[
            r"$\vec{e}_x$ eigenvalue: 1 → −1",
            r"$\vec{e}_y$ eigenvalue: stays 1",
            "",
            "Negative eigenvalue =",
            "flip along that axis",
        ],
        eigen_label="λx = −1,  λy = 1",
        vec_x=[1, 0], vec_y=[0, 1],
        lam_x_str=r"$\vec{e}_x$  $\lambda$=−1",
        lam_y_str=r"$\vec{e}_y$  $\lambda$=1",
    )


# =====================================================================
# Slide 3 — GIF: Shear (not a pure eigenvector change, but shows
#            what happens when you modify one basis direction)
# =====================================================================
def make_slide3_shear(buoy):
    M = np.array([[1, 0.6],
                  [0, 1  ]], dtype=float)
    make_gif(
        buoy, M,
        name="eigen_03_shear.gif",
        title="Shear: Changing One Vector, Not the Other",
        subtitle="The x-axis stays fixed — it is an eigenvector (λ=1). "
                 "The y-axis tilts — it is NOT an eigenvector.",
        math_lines=[
            "x-direction unchanged (eigenvector)",
            "y-direction tilted by shear",
            "",
            "Shear matrix has only ONE",
            "independent eigenvector!",
        ],
        eigen_label="λx = 1  (only eigenvector direction)",
        vec_x=[1, 0], vec_y=[0, 1],
        lam_x_str=r"$\vec{e}_x$ (eigenvec)",
        lam_y_str=r"y (not eigenvec)",
    )


# =====================================================================
# Slide 4 — GIF: Eigenvalue scaling (stretch x and y independently)
# =====================================================================
def make_slide4_scale(buoy):
    M = np.array([[1.8, 0],
                  [0, 0.5]], dtype=float)
    make_gif(
        buoy, M,
        name="eigen_04_scale.gif",
        title="Eigenvalues Control the Stretch",
        subtitle="Each eigenvalue scales its eigenvector direction independently",
        math_lines=[
            r"$\lambda_x$ = 1.8  →  stretch x by 1.8×",
            r"$\lambda_y$ = 0.5  →  shrink y to 0.5×",
            "",
            "λ > 1: stretch  |  λ < 1: shrink",
            "λ = 0: collapse that direction",
        ],
        eigen_label="λx = 1.8,  λy = 0.5",
        vec_x=[1, 0], vec_y=[0, 1],
        lam_x_str=r"$\vec{e}_x$  $\lambda$=1.8",
        lam_y_str=r"$\vec{e}_y$  $\lambda$=0.5",
    )


# =====================================================================
# Main
# =====================================================================
if __name__ == "__main__":
    print("Generating eigen explainer slides ...")
    buoy = load_buoy(200)
    make_slide1()
    make_slide2_flip(buoy)
    make_slide3_shear(buoy)
    make_slide4_scale(buoy)
    print("Done!")
