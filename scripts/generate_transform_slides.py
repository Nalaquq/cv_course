"""
Generate 6 geometric-transform slides for the CV course.

Each slide shows a specific 2D transform applied to the buoy image,
with the transformation matrix on the left and a coordinate-plane
visualisation on the right.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from PIL import Image

# ── Paths ───────────────────────────────────────────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
IMG_PATH = os.path.join(SCRIPT_DIR, "demo_photos",
                        "Buoy #2 Patrick SOFAR Deployment.JPG")
OUT_DIR = os.path.join(SCRIPT_DIR, "demo_photos")

# ── Style constants ─────────────────────────────────────────────────
TEXT_COLOR = "#222222"
SUBTITLE_COLOR = "#555555"
ACCENT = "#3498db"
ACCENT2 = "#e74c3c"
GRID_COLOR = "#cccccc"
BG_COLOR = "white"
PANEL_BG = "#f8f9fa"
FIG_SIZE = (20, 11.25)  # 16:9
DPI = 150


def load_buoy(size=200):
    """Load the buoy photo, crop to the buoy region, resize."""
    img = Image.open(IMG_PATH).convert("RGB")
    img = img.crop((2800, 900, 4400, 2500))
    img = img.resize((size, size), Image.LANCZOS)
    return np.array(img)


def apply_transform_pil(img_arr, matrix_3x3, out_size=None):
    """Apply a 3x3 projective transform via PIL (inverse mapping).

    *matrix_3x3* is the **forward** transform; PIL needs the inverse.
    """
    img = Image.fromarray(img_arr)
    if out_size is None:
        out_size = img.size
    inv = np.linalg.inv(matrix_3x3)
    coeffs = inv.flatten()[:8]
    transformed = img.transform(out_size, Image.PERSPECTIVE,
                                coeffs, Image.BICUBIC)
    return np.array(transformed)


def _draw_matrix_text(ax, rows, y_centre=5.2, fontsize=18):
    """Draw a matrix as multi-line monospace text with bracket characters.

    Parameters
    ----------
    ax       : Axes with xlim/ylim = (0,10).
    rows     : list of lists — each inner list is one row of the matrix.
    y_centre : vertical centre of the matrix in axes coords.
    fontsize : font size for the entries.
    """
    n = len(rows)
    line_h = 1.2
    y_top = y_centre + (n - 1) / 2 * line_h

    # Draw bracket characters
    bracket_fs = fontsize + 8
    ax.text(2.0, y_centre, "[", fontsize=bracket_fs, fontfamily="monospace",
            color=TEXT_COLOR, ha="center", va="center", fontweight="bold")
    ax.text(8.0, y_centre, "]", fontsize=bracket_fs, fontfamily="monospace",
            color=TEXT_COLOR, ha="center", va="center", fontweight="bold")

    for i, row in enumerate(rows):
        y = y_top - i * line_h
        txt = "   ".join(str(v) for v in row)
        ax.text(5.0, y, txt, fontsize=fontsize, fontfamily="monospace",
                color=TEXT_COLOR, ha="center", va="center")


# ── Slide generator ─────────────────────────────────────────────────

def generate_slide(name, title, subtitle, math_lines, param_line,
                   properties, orig_extent, trans_extent,
                   transformed_arr, buoy_arr, annotation_fn=None):
    """
    Create one slide and save it as a PNG.

    Parameters
    ----------
    name            : str   — file-name fragment.
    title           : str   — bold title.
    subtitle        : str   — DOF / what's preserved.
    math_lines      : list  — lines of text for the math panel (plain strings).
    param_line      : str   — parameter values line.
    properties      : list  — property strings for the bottom bar.
    orig_extent     : tuple — (left, right, bottom, top) for original image.
    trans_extent    : tuple — (left, right, bottom, top) for transformed image.
    transformed_arr : ndarray — transformed image.
    buoy_arr        : ndarray — original buoy image.
    annotation_fn   : callable — optional extra drawing on the vis axes.
    """
    fig = plt.figure(figsize=FIG_SIZE, facecolor=BG_COLOR)

    # ── Title & subtitle ────────────────────────────────────────────
    fig.text(0.5, 0.96, title, fontsize=30, fontweight="bold",
             color=TEXT_COLOR, ha="center", va="top",
             fontfamily="sans-serif")
    fig.text(0.5, 0.915, subtitle, fontsize=16, color=SUBTITLE_COLOR,
             ha="center", va="top", fontfamily="sans-serif")

    # ── Main grid: left (math) | right (vis) ────────────────────────
    gs = gridspec.GridSpec(1, 2, figure=fig,
                           left=0.04, right=0.96, top=0.88, bottom=0.13,
                           width_ratios=[2, 3], wspace=0.08)

    # ── Left panel: matrix / math ───────────────────────────────────
    ax_math = fig.add_subplot(gs[0, 0])
    ax_math.set_xlim(0, 10)
    ax_math.set_ylim(0, 10)
    ax_math.axis("off")

    bg = FancyBboxPatch((0.1, 0.1), 9.8, 9.8, boxstyle="round,pad=0.4",
                        facecolor=PANEL_BG, edgecolor=ACCENT,
                        linewidth=2, alpha=0.95)
    ax_math.add_patch(bg)

    ax_math.text(5, 9.2, "Transformation Matrix", fontsize=18,
                 fontweight="bold", color=ACCENT, ha="center", va="top",
                 fontfamily="sans-serif")

    # Math lines (formula description, rendered as multi-line text)
    # Centre the block vertically in the panel (between title at ~9 and
    # param_line at ~1.5).
    n_lines = len(math_lines)
    block_height = (n_lines - 1) * 1.2
    y_top = 5.5 + block_height / 2          # centre around y=5.5
    for i, line in enumerate(math_lines):
        ax_math.text(5, y_top - i * 1.2, line, fontsize=17,
                     color=TEXT_COLOR, ha="center", va="center",
                     fontfamily="monospace")

    # Parameter values
    ax_math.text(5, 1.5, param_line, fontsize=14,
                 color=ACCENT, ha="center", va="center",
                 fontfamily="sans-serif", fontweight="bold")

    # ── Right panel: coordinate visualisation ───────────────────────
    ax_vis = fig.add_subplot(gs[0, 1])
    ax_vis.set_facecolor("white")

    all_x = [orig_extent[0], orig_extent[1], trans_extent[0], trans_extent[1]]
    all_y = [orig_extent[2], orig_extent[3], trans_extent[2], trans_extent[3]]
    pad = 60
    x_lo, x_hi = min(all_x) - pad, max(all_x) + pad
    y_lo, y_hi = min(all_y) - pad, max(all_y) + pad
    ax_vis.set_xlim(x_lo, x_hi)
    ax_vis.set_ylim(y_lo, y_hi)
    ax_vis.set_aspect("equal")
    ax_vis.set_xlabel("x", fontsize=14, color=TEXT_COLOR)
    ax_vis.set_ylabel("y", fontsize=14, color=TEXT_COLOR)
    ax_vis.tick_params(colors=TEXT_COLOR, labelsize=10)
    ax_vis.grid(True, color=GRID_COLOR, linewidth=0.5, linestyle="--")

    for spine in ax_vis.spines.values():
        spine.set_edgecolor("#999999")

    # Original (semi-transparent)
    ax_vis.imshow(buoy_arr, extent=orig_extent, alpha=0.35, zorder=1)
    # Transformed (solid)
    ax_vis.imshow(transformed_arr, extent=trans_extent, alpha=1.0, zorder=2)

    # Labels
    ox = (orig_extent[0] + orig_extent[1]) / 2
    oy = orig_extent[3] + 12
    ax_vis.text(ox, oy, "Original", fontsize=12, color=SUBTITLE_COLOR,
                ha="center", va="bottom", fontweight="bold")

    tx_c = (trans_extent[0] + trans_extent[1]) / 2
    ty_c = trans_extent[3] + 12
    ax_vis.text(tx_c, ty_c, "Transformed", fontsize=12, color=ACCENT2,
                ha="center", va="bottom", fontweight="bold")

    # Arrow between centres
    oc = ((orig_extent[0] + orig_extent[1]) / 2,
          (orig_extent[2] + orig_extent[3]) / 2)
    tc = ((trans_extent[0] + trans_extent[1]) / 2,
          (trans_extent[2] + trans_extent[3]) / 2)
    if abs(oc[0] - tc[0]) > 5 or abs(oc[1] - tc[1]) > 5:
        arrow = FancyArrowPatch(oc, tc, arrowstyle="-|>",
                                mutation_scale=18, color=ACCENT,
                                linewidth=2, zorder=5)
        ax_vis.add_patch(arrow)

    if annotation_fn is not None:
        annotation_fn(ax_vis)

    # ── Bottom bar: properties ──────────────────────────────────────
    prop_text = "    |    ".join(properties)
    fig.text(0.5, 0.06, prop_text, fontsize=14, color=TEXT_COLOR,
             ha="center", va="center", fontfamily="sans-serif",
             bbox=dict(boxstyle="round,pad=0.5", facecolor="#eaf2f8",
                       edgecolor=ACCENT, linewidth=1.5))

    fig.text(0.5, 0.02,
             "Which features survive this transform?  "
             r"$\rightarrow$  SIFT / SURF / ORB",
             fontsize=12, color=ACCENT, ha="center", va="center",
             fontfamily="sans-serif", fontstyle="italic")

    # ── Save ────────────────────────────────────────────────────────
    out_path = os.path.join(OUT_DIR, f"transform_{name}_slide.png")
    fig.savefig(out_path, dpi=DPI, facecolor=BG_COLOR,
                bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)
    print(f"  Saved: {out_path}")


# ── Individual transform definitions ───────────────────────────────

def make_slides():
    buoy = load_buoy(200)
    h, w = buoy.shape[:2]
    orig_ext = (0, w, 0, h)

    # ── 1. Translation ──────────────────────────────────────────────
    tx, ty = 120, 80
    trans_ext = (tx, w + tx, ty, h + ty)

    generate_slide(
        name="translation",
        title="Translation",
        subtitle="2 DOF  —  preserves distances, angles, area, orientation",
        math_lines=[
            "x' = x + tx",
            "y' = y + ty",
        ],
        param_line=f"tx = {tx},  ty = {ty}",
        properties=["Preserves: distances, angles, area",
                     "Lost: absolute position",
                     "DOF: 2 (tx, ty)"],
        orig_extent=orig_ext,
        trans_extent=trans_ext,
        transformed_arr=buoy,
        buoy_arr=buoy,
    )

    # ── 2. Euclidean (Rigid) ────────────────────────────────────────
    theta = np.radians(25)
    c, s = np.cos(theta), np.sin(theta)
    tx_e, ty_e = 80, 40
    M_euc = np.array([[c, -s, tx_e],
                       [s,  c, ty_e],
                       [0,  0,  1]], dtype=float)

    euc_img = apply_transform_pil(buoy, M_euc, out_size=(w, h))
    euc_ext = (tx_e, tx_e + w, ty_e, ty_e + h)

    generate_slide(
        name="euclidean",
        title="Euclidean (Rigid-Body) Transform",
        subtitle="3 DOF  —  preserves distances and angles",
        math_lines=[
            "x' =  cos\u03b8 * x  -  sin\u03b8 * y  +  tx",
            "y' =  sin\u03b8 * x  +  cos\u03b8 * y  +  ty",
        ],
        param_line=f"\u03b8 = 25\u00b0,  tx = {tx_e},  ty = {ty_e}",
        properties=["Preserves: distances, angles, area",
                     "Lost: orientation / position",
                     "DOF: 3 (\u03b8, tx, ty)"],
        orig_extent=orig_ext,
        trans_extent=euc_ext,
        transformed_arr=euc_img,
        buoy_arr=buoy,
    )

    # ── 3. Similarity ───────────────────────────────────────────────
    scale_s = 1.4
    theta_s = np.radians(15)
    cs, ss = np.cos(theta_s), np.sin(theta_s)
    tx_s, ty_s = 60, 30
    M_sim = np.array([[scale_s * cs, -scale_s * ss, tx_s],
                       [scale_s * ss,  scale_s * cs, ty_s],
                       [0,            0,             1]], dtype=float)

    new_w_s, new_h_s = int(w * scale_s), int(h * scale_s)
    sim_img = apply_transform_pil(buoy, M_sim, out_size=(new_w_s, new_h_s))
    sim_ext = (tx_s, tx_s + new_w_s, ty_s, ty_s + new_h_s)

    generate_slide(
        name="similarity",
        title="Similarity Transform",
        subtitle="4 DOF  —  preserves angles (shape), changes size",
        math_lines=[
            "x' = s*(cos\u03b8 * x - sin\u03b8 * y) + tx",
            "y' = s*(sin\u03b8 * x + cos\u03b8 * y) + ty",
        ],
        param_line=f"s = {scale_s},  \u03b8 = 15\u00b0,  tx = {tx_s},  ty = {ty_s}",
        properties=["Preserves: angles, ratios of lengths",
                     "Lost: absolute distances, area",
                     "DOF: 4 (s, \u03b8, tx, ty)"],
        orig_extent=orig_ext,
        trans_extent=sim_ext,
        transformed_arr=sim_img,
        buoy_arr=buoy,
    )

    # ── 4. Affine ───────────────────────────────────────────────────
    M_aff = np.array([[1.1, 0.3, 50],
                       [0.2, 0.9, 30],
                       [0,   0,   1]], dtype=float)

    aff_img = apply_transform_pil(buoy, M_aff,
                                  out_size=(int(w * 1.4), int(h * 1.3)))
    aff_ext = (50, 50 + int(w * 1.4), 30, 30 + int(h * 1.3))

    generate_slide(
        name="affine",
        title="Affine Transform",
        subtitle="6 DOF  —  preserves parallelism of lines",
        math_lines=[
            "x' = a11*x + a12*y + tx",
            "y' = a21*x + a22*y + ty",
            "",
            "a11=1.1  a12=0.3  tx=50",
            "a21=0.2  a22=0.9  ty=30",
        ],
        param_line="6 free parameters (2\u00d73 matrix)",
        properties=["Preserves: parallelism, ratios on lines",
                     "Lost: angles, lengths",
                     "DOF: 6 (2\u00d73 matrix)"],
        orig_extent=orig_ext,
        trans_extent=aff_ext,
        transformed_arr=aff_img,
        buoy_arr=buoy,
    )

    # ── 5. Projective (Homography) ──────────────────────────────────
    M_proj = np.array([[1.2,   0.15,  30],
                        [0.1,   1.1,   20],
                        [0.0005, 0.0003, 1]], dtype=float)

    proj_img = apply_transform_pil(buoy, M_proj,
                                   out_size=(int(w * 1.3), int(h * 1.3)))
    proj_ext = (30, 30 + int(w * 1.3), 20, 20 + int(h * 1.3))

    generate_slide(
        name="projective",
        title="Projective Transform (Homography)",
        subtitle="8 DOF  —  preserves straight lines only",
        math_lines=[
            "w  = h31*x + h32*y + 1",
            "",
            "x' = (h11*x + h12*y + h13) / w",
            "y' = (h21*x + h22*y + h23) / w",
        ],
        param_line="8 free parameters (3\u00d73 matrix, up to scale)",
        properties=["Preserves: straight lines, cross-ratio",
                     "Lost: parallelism, angles, lengths",
                     "DOF: 8 (3\u00d73 matrix, up to scale)"],
        orig_extent=orig_ext,
        trans_extent=proj_ext,
        transformed_arr=proj_img,
        buoy_arr=buoy,
    )

    # ── 6. Scaling ──────────────────────────────────────────────────
    sx, sy = 1.6, 0.8
    M_scale = np.array([[sx, 0,  0],
                         [0,  sy, 0],
                         [0,  0,  1]], dtype=float)

    new_w_sc = int(w * sx)
    new_h_sc = int(h * sy)
    scale_img = apply_transform_pil(buoy, M_scale,
                                    out_size=(new_w_sc, new_h_sc))
    scale_ext = (0, new_w_sc, 0, new_h_sc)

    generate_slide(
        name="scaling",
        title="Scaling Transform",
        subtitle="2 DOF  —  changes size, preserves axis orientation",
        math_lines=[
            "x' = sx * x",
            "y' = sy * y",
        ],
        param_line=f"sx = {sx},  sy = {sy}",
        properties=["Preserves: axis alignment, angles (if sx=sy)",
                     "Lost: distances, area",
                     "DOF: 2 (sx, sy)"],
        orig_extent=orig_ext,
        trans_extent=scale_ext,
        transformed_arr=scale_img,
        buoy_arr=buoy,
    )


if __name__ == "__main__":
    print("Generating transform slides ...")
    make_slides()
    print("Done!")
