"""
PCA covariance matrix slides.

Slide 1 (GIF): Transpose of X̃ — elements animate from (i,j) to (j,i).
Slide 2 (GIF): X̃ᵀ · X̃ — each of the 4 elements computed with row×col highlight.
Slide 3 (GIF): Interpret the result — diagonal = variance, off-diagonal = covariance.
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from PIL import Image

# ── Paths ─────────────────────────────────────────────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(SCRIPT_DIR, "demo_photos")
os.makedirs(OUT_DIR, exist_ok=True)

# ── Style ─────────────────────────────────────────────────────────────
BG      = "white"
TEXT    = "#222222"
SUB     = "#555555"
ACCENT  = "#3498db"
ACCENT2 = "#e74c3c"
GREEN   = "#27ae60"
ORANGE  = "#f39c12"
PURPLE  = "#9b59b6"
PANEL_BG   = "#F8F9FA"
GRID_COLOR = "#CCCCCC"
FIG_SIZE = (16, 9)
DPI = 150

# ── Data ──────────────────────────────────────────────────────────────
# Mean-centred matrix X̃ (3×2): heights in col-0, weights in col-1
#   heights centred: -20,  0, +20    weights centred: -10, +10, 0
X_tilde = np.array([[-20., -10.],
                    [  0.,  10.],
                    [ 20.,   0.]])

XT = X_tilde.T          # (2×3)
C  = XT @ X_tilde       # (2×2) = [[800,200],[200,200]]

# Feature colour: col-0 (height) = GREEN, col-1 (weight) = PURPLE
F_COLORS = [GREEN, PURPLE]
F_NAMES  = ["height", "weight"]
P_COLORS = [ACCENT2, GREEN, PURPLE]   # person colours (rows of X̃)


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


def draw_info_panel(fig, lines, x0=0.02, y0=0.04, w=0.27, h=0.82):
    ax = fig.add_axes([x0, y0, w, h])
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.add_patch(FancyBboxPatch(
        (0.1, 0.1), 9.8, 9.8, boxstyle="round,pad=0.4",
        facecolor=PANEL_BG, edgecolor=ACCENT, lw=2))
    for yp, txt, fs, col, fw in lines:
        ax.text(5, yp, txt, fontsize=fs, color=col,
                ha="center", va="center", fontweight=fw)
    return ax


def _brk(ax, x, yt, yb, side, color=TEXT, lw=2.5, alpha=1.0):
    bw = 0.20
    d = 1 if side == "left" else -1
    ax.plot([x + d*bw, x, x, x + d*bw], [yt, yt, yb, yb],
            color=color, lw=lw, alpha=alpha, clip_on=False)


def draw_mat(ax, cx, top_y, rows, colors,
             fs=18, rg=1.2, cg=1.6, alpha=1.0,
             hl_row=None, hl_col=None, hl_color="#FFEAA7"):
    """
    Draw a matrix.  rows: list[list[str]].  colors: list of row colours.
    hl_row / hl_col: index to highlight with a faint band.
    """
    nr = len(rows)
    nc = len(rows[0])
    bot_y = top_y - (nr - 1) * rg
    hw = (nc - 1) * cg / 2

    _brk(ax, cx - hw - 0.80, top_y + 0.55, bot_y - 0.55, "left",  alpha=alpha)
    _brk(ax, cx + hw + 0.80, top_y + 0.55, bot_y - 0.55, "right", alpha=alpha)

    # Optional row highlight band
    if hl_row is not None:
        hy = top_y - hl_row * rg
        ax.add_patch(FancyBboxPatch(
            (cx - hw - 0.65, hy - 0.48), 2*hw + 1.30, 0.96,
            boxstyle="round,pad=0.04",
            facecolor=hl_color, edgecolor="none", alpha=0.45, zorder=0))

    # Optional column highlight band
    if hl_col is not None:
        hx = cx + (hl_col - (nc - 1) / 2) * cg
        ax.add_patch(FancyBboxPatch(
            (hx - 0.50, bot_y - 0.48), 1.00, (nr - 1) * rg + 0.96,
            boxstyle="round,pad=0.04",
            facecolor=hl_color, edgecolor="none", alpha=0.45, zorder=0))

    for r, row in enumerate(rows):
        col = colors[r % len(colors)]
        y   = top_y - r * rg
        for c, val in enumerate(row):
            x = cx + (c - (nc - 1) / 2) * cg
            ax.text(x, y, val,
                    fontsize=fs, color=col, fontweight="bold",
                    ha="center", va="center",
                    fontfamily="monospace", alpha=alpha)


# =====================================================================
# SLIDE 1 — GIF: Transpose of X̃
# =====================================================================
def make_slide1():
    """
    Phase 1 (show_xtilde): Fade in X̃ with row-colour coding and labels.
    Phase 2 (explain):     Show what 'transpose' means (swap rows/cols).
    Phase 3 (fly):         Each element animates from (i,j) to (j,i).
    Phase 4 (show_xt):     Brackets for X̃ᵀ appear; column/row labels settle.
    Phase 5 (hold).
    """
    # --- element layout constants ---
    # X̃ (3×2): cx=3.8, top_y=7.8, rg=1.3, cg=1.6
    CX_X  = 3.8;  TOP_X  = 7.8;  RG = 1.3;  CG = 1.6
    # X̃ᵀ (2×3): cx=10.5, top_y=7.15 (centred to same mid-y as X̃)
    # X̃ mid_y  = 7.8 - (3-1)/2*1.3 = 7.8 - 1.3 = 6.5
    # X̃ᵀ mid_y = top - (2-1)/2*1.3 = top - 0.65 => top = 6.5+0.65 = 7.15
    CX_T  = 10.5; TOP_T  = 7.15

    # All 6 elements: value, feature-colour, (src_row, src_col), (dst_row, dst_col)
    # dst in X̃ᵀ: (j, i) where (i,j) is position in X̃
    elements = [
        ("-20", GREEN,  0, 0,  0, 0),
        ("-10", PURPLE, 0, 1,  1, 0),
        ("  0", GREEN,  1, 0,  0, 1),
        ("+10", PURPLE, 1, 1,  1, 1),
        ("+20", GREEN,  2, 0,  0, 2),
        ("  0", PURPLE, 2, 1,  1, 2),
    ]

    def elem_xy(cx, top, rg, cg, nr_cols, row, col):
        """Data-coords of element at (row, col) in a matrix."""
        hw = (nr_cols - 1) * cg / 2
        return (cx + (col - (nr_cols - 1) / 2) * cg,
                top - row * rg)

    phases = [
        ("show_xtilde", 10),
        ("explain",      8),
        ("fly",         25),
        ("show_xt",     10),
        ("hold",         6),
    ]
    frames, durations, phases_done = [], [], set()

    for phase_name, n_frames in phases:
        for fi in range(n_frames):
            t = fi / max(n_frames - 1, 1)
            fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

            fig.text(0.5, 0.95, "The Transpose: Swapping Rows and Columns",
                     fontsize=30, fontweight="bold", color=TEXT, ha="center")
            fig.text(0.5, 0.895,
                     r"$\tilde{X}^T$ flips the matrix: row $i$, col $j$"
                     r"  $\longrightarrow$  row $j$, col $i$",
                     fontsize=16, color=SUB, ha="center", style="italic")

            info = [
                (9.3, "Transpose",              17, ACCENT,  "bold"),
                (8.2, "$\\tilde{X}$ is 3\u00d72",    14, TEXT, "normal"),
                (7.4, "(3 people, 2 features)", 13, TEXT,    "normal"),
                (6.2, "$\\tilde{X}^T$ is 2\u00d73",  14, ACCENT2, "bold"),
                (5.4, "(2 features, 3 people)", 13, ACCENT2, "normal"),
                (4.2, "Each column of",         13, TEXT,    "normal"),
                (3.5, r"$\tilde{X}^T$ is a row of $\tilde{X}$.", 13, TEXT, "normal"),
                (2.3, "Colour = feature:",      13, SUB,     "normal"),
                (1.6, "green = height",         13, GREEN,   "bold"),
                (0.8, "purple = weight",        13, PURPLE,  "bold"),
            ]
            draw_info_panel(fig, info)

            ax = fig.add_axes([0.30, 0.04, 0.68, 0.84])
            ax.set_xlim(0, 14)
            ax.set_ylim(0, 10)
            ax.axis("off")

            # ── X̃ brackets & labels ───────────────────────────────
            ax_alpha = 1.0
            if phase_name == "show_xtilde" and "show_xtilde" not in phases_done:
                ax_alpha = min(1.0, t * 2.5)

            # During fly: fade X̃ brackets out; after fly: restore at 0.55
            # so the original matrix stays visible for comparison.
            brk_X_alpha = ax_alpha
            if phase_name == "fly":
                brk_X_alpha = max(0.0, 1.0 - t * 2)
            elif "fly" in phases_done:
                brk_X_alpha = 0.55

            if brk_X_alpha > 0.01:
                hw_x = (2 - 1) * CG / 2
                bot_x = TOP_X - (3 - 1) * RG
                _brk(ax, CX_X - hw_x - 0.80, TOP_X + 0.55, bot_x - 0.55,
                     "left",  alpha=brk_X_alpha)
                _brk(ax, CX_X + hw_x + 0.80, TOP_X + 0.55, bot_x - 0.55,
                     "right", alpha=brk_X_alpha)

                # Column headers for X̃
                ax.text(CX_X - CG/2, TOP_X + 1.1, "height", fontsize=12,
                        color=GREEN, ha="center", fontweight="bold",
                        fontstyle="italic", alpha=brk_X_alpha)
                ax.text(CX_X + CG/2, TOP_X + 1.1, "weight", fontsize=12,
                        color=PURPLE, ha="center", fontweight="bold",
                        fontstyle="italic", alpha=brk_X_alpha)

                # Row labels (person colours) for X̃
                for r, (col, name) in enumerate(zip(P_COLORS, ["P1","P2","P3"])):
                    y = TOP_X - r * RG
                    ax.text(CX_X - CG/2 - 1.3, y, name, fontsize=12,
                            color=col, ha="center", va="center",
                            fontweight="bold", fontstyle="italic",
                            alpha=brk_X_alpha)

                ax.text(CX_X, TOP_X + 1.75, r"$\tilde{X}$", fontsize=22,
                        color=ACCENT, fontweight="bold", ha="center",
                        alpha=brk_X_alpha)

            # ── X̃ᵀ brackets (appear after fly) ────────────────────
            brk_T_alpha = 0.0
            if phase_name == "show_xt" and "show_xt" not in phases_done:
                brk_T_alpha = min(1.0, t * 2.5)
            elif "show_xt" in phases_done:
                brk_T_alpha = 1.0

            if brk_T_alpha > 0.01:
                hw_t = (3 - 1) * CG / 2
                bot_t = TOP_T - (2 - 1) * RG
                _brk(ax, CX_T - hw_t - 0.80, TOP_T + 0.55, bot_t - 0.55,
                     "left",  alpha=brk_T_alpha)
                _brk(ax, CX_T + hw_t + 0.80, TOP_T + 0.55, bot_t - 0.55,
                     "right", alpha=brk_T_alpha)

                # Row headers for X̃ᵀ (features are now rows)
                for r, (col, name) in enumerate(zip(F_COLORS, F_NAMES)):
                    y = TOP_T - r * RG
                    ax.text(CX_T - hw_t - 1.4, y, name, fontsize=12,
                            color=col, ha="center", va="center",
                            fontweight="bold", fontstyle="italic",
                            alpha=brk_T_alpha)

                # Column headers for X̃ᵀ (persons are now columns)
                for c, (col, name) in enumerate(zip(P_COLORS, ["P1","P2","P3"])):
                    x = CX_T + (c - 1) * CG
                    ax.text(x, TOP_T + 1.1, name, fontsize=11,
                            color=col, ha="center", fontweight="bold",
                            fontstyle="italic", alpha=brk_T_alpha)

                ax.text(CX_T, TOP_T + 1.75, r"$\tilde{X}^T$", fontsize=22,
                        color=ACCENT2, fontweight="bold", ha="center",
                        alpha=brk_T_alpha)

            # ── Animate elements ───────────────────────────────────
            for val, col, si, sj, di, dj in elements:
                src = elem_xy(CX_X, TOP_X, RG, CG, 2, si, sj)
                dst = elem_xy(CX_T, TOP_T, RG, CG, 3, di, dj)

                if phase_name == "show_xtilde" and "show_xtilde" not in phases_done:
                    px, py, a = src[0], src[1], ax_alpha
                elif phase_name == "fly" and "fly" not in phases_done:
                    px = src[0] + t * (dst[0] - src[0])
                    py = src[1] + t * (dst[1] - src[1])
                    a  = 1.0
                elif "fly" in phases_done:
                    px, py, a = dst[0], dst[1], 1.0
                else:
                    px, py, a = src[0], src[1], 1.0

                ax.text(px, py, val, fontsize=19, color=col,
                        fontweight="bold", ha="center", va="center",
                        fontfamily="monospace", alpha=a)

            # After fly: also draw each element at its original X̃ position
            # so both matrices are visible side-by-side for comparison.
            if "fly" in phases_done:
                for val, col, si, sj, di, dj in elements:
                    sx, sy = elem_xy(CX_X, TOP_X, RG, CG, 2, si, sj)
                    ax.text(sx, sy, val, fontsize=19, color=col,
                            fontweight="bold", ha="center", va="center",
                            fontfamily="monospace", alpha=0.5)

            # ── Explain label (between phases) ─────────────────────
            if "show_xtilde" in phases_done and "fly" not in phases_done:
                ex_a = 1.0
                if phase_name == "explain" and "explain" not in phases_done:
                    ex_a = min(1.0, t * 2.5)
                ax.annotate("",
                            xy=(8.5, 7.0), xytext=(5.8, 7.0),
                            arrowprops=dict(arrowstyle="-|>", color=ACCENT,
                                            lw=2.5, mutation_scale=20,
                                            alpha=ex_a))
                ax.text(7.15, 7.45, "transpose", fontsize=14,
                        color=ACCENT, ha="center", fontweight="bold",
                        alpha=ex_a)
                ax.text(7.15, 6.55,
                        r"$(i,j) \rightarrow (j,i)$",
                        fontsize=13, color=ACCENT, ha="center", alpha=ex_a)

            frames.append(fig_to_pil(fig))
            durations.append(500 if phase_name != "fly" else 70)

        phases_done.add(phase_name)

    save_gif(frames, durations, "pca_cov_slide01_transpose.gif")


# =====================================================================
# SLIDE 2 — GIF: X̃ᵀ · X̃ — compute each element
# =====================================================================
def make_slide2():
    """
    Show the full matrix multiplication X̃ᵀ (2×3) · X̃ (3×2) = C (2×2).
    For each of the 4 result elements, highlight the relevant row and
    column and show the dot-product arithmetic below.
    """
    rows_XT = [
        ["-20", "  0", "+20"],
        ["-10", "+10", "  0"],
    ]
    rows_X = [
        ["-20", "-10"],
        ["  0", "+10"],
        ["+20", "  0"],
    ]
    rows_C = [
        ["800", "200"],
        ["200", "200"],
    ]

    # Layout (xlim 0..14):
    # X̃ᵀ (2×3, cg=1.3): cx=3.0, hw=1.3 → left=1.0, right=5.0
    # ×  at x=5.8
    # X̃  (3×2, cg=1.3): cx=7.5, hw=0.65→ left=6.05, right=8.95
    # =  at x=9.8
    # C  (2×2, cg=1.5): cx=12.0,hw=0.75→ left=10.45, right=13.55
    CX_XT, TOP_XT, RG_XT, CG_XT = 3.0, 8.0, 1.2, 1.3
    CX_X,  TOP_X,  RG_X,  CG_X  = 7.5, 8.0, 1.2, 1.3
    CX_C,  TOP_C,  RG_C,  CG_C  = 12.0, 8.0, 1.2, 1.5
    FS = 17

    # Computation strings for each C[i,j]
    computations = {
        (0, 0): [
            r"$(-20){\times}(-20) + (0){\times}(0) + (+20){\times}(+20)$",
            r"$= 400 + 0 + 400$",
            r"$= \mathbf{800}$",
        ],
        (0, 1): [
            r"$(-20){\times}(-10) + (0){\times}(+10) + (+20){\times}(0)$",
            r"$= 200 + 0 + 0$",
            r"$= \mathbf{200}$",
        ],
        (1, 0): [
            r"$(-10){\times}(-20) + (+10){\times}(0) + (0){\times}(+20)$",
            r"$= 200 + 0 + 0$",
            r"$= \mathbf{200}$",
        ],
        (1, 1): [
            r"$(-10){\times}(-10) + (+10){\times}(+10) + (0){\times}(0)$",
            r"$= 100 + 100 + 0$",
            r"$= \mathbf{200}$",
        ],
    }

    # Which C elements are revealed after each compute phase
    revealed_after = {
        "compute_00": {(0, 0)},
        "compute_01": {(0, 0), (0, 1)},
        "compute_10": {(0, 0), (0, 1), (1, 0)},
        "compute_11": {(0, 0), (0, 1), (1, 0), (1, 1)},
    }

    phases = [
        ("show_mats",   10),
        ("compute_00",  12),
        ("compute_01",  12),
        ("compute_10",  12),
        ("compute_11",  12),
        ("full_result",  8),
        ("hold",         6),
    ]
    frames, durations, phases_done = [], [], set()

    for phase_name, n_frames in phases:
        for fi in range(n_frames):
            t = fi / max(n_frames - 1, 1)
            fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

            fig.text(0.5, 0.95,
                     r"Computing $\tilde{X}^T \cdot \tilde{X}$",
                     fontsize=30, fontweight="bold", color=TEXT, ha="center")
            fig.text(0.5, 0.895,
                     "Each element of the result is a dot product "
                     "of one row and one column",
                     fontsize=16, color=SUB, ha="center", style="italic")

            info = [
                (9.3, "Matrix multiply",       17, ACCENT,  "bold"),
                (8.2, "$\\tilde{X}^T$ is 2\u00d73",  13, TEXT, "normal"),
                (7.5, "$\\tilde{X}$ is 3\u00d72",    13, TEXT, "normal"),
                (6.5, "Result is 2\u00d72",    14, ACCENT2, "bold"),
                (5.5, "For each entry C[i,j]:", 13, TEXT,   "normal"),
                (4.8, "take row i of",         13, TEXT,    "normal"),
                (4.1, "$\\tilde{X}^T$  \u00d7",  13, GREEN, "normal"),
                (3.4, "col j of",              13, TEXT,    "normal"),
                (2.7, r"$\tilde{X}$",          13, PURPLE,  "normal"),
                (1.5, "and sum the",           13, TEXT,    "normal"),
                (0.8, "products.",             13, TEXT,    "normal"),
            ]
            draw_info_panel(fig, info)

            ax = fig.add_axes([0.30, 0.04, 0.68, 0.84])
            ax.set_xlim(0, 14)
            ax.set_ylim(0, 10)
            ax.axis("off")

            # ── Determine active computation ───────────────────────
            active = None
            if phase_name.startswith("compute_") and phase_name not in phases_done:
                active = (int(phase_name[-2]), int(phase_name[-1]))

            hl_color_row = "#D5F5E3"   # light green for row highlight
            hl_color_col = "#E8DAEF"   # light purple for col highlight

            # ── X̃ᵀ ───────────────────────────────────────────────
            a_mat = 1.0
            if phase_name == "show_mats" and "show_mats" not in phases_done:
                a_mat = min(1.0, t * 2.5)

            hl_r_XT = active[0] if active else None
            draw_mat(ax, CX_XT, TOP_XT, rows_XT,
                     colors=F_COLORS,
                     fs=FS, rg=RG_XT, cg=CG_XT,
                     alpha=a_mat, hl_row=hl_r_XT, hl_color=hl_color_row)

            ax.text(CX_XT, TOP_XT + 0.95, r"$\tilde{X}^T$",
                    fontsize=18, color=ACCENT, fontweight="bold",
                    ha="center", alpha=a_mat)
            ax.text(CX_XT - CG_XT, TOP_XT + 0.45, "height", fontsize=10,
                    color=GREEN, ha="center", fontstyle="italic", alpha=a_mat)
            ax.text(CX_XT - CG_XT, TOP_XT + 0.45 - RG_XT, "weight",
                    fontsize=10, color=PURPLE, ha="center",
                    fontstyle="italic", alpha=a_mat)

            # ── × operator ────────────────────────────────────────
            ax.text(5.8, TOP_XT - RG_XT / 2, r"$\times$",
                    fontsize=28, color=TEXT, ha="center", va="center",
                    alpha=a_mat)

            # ── X̃ ─────────────────────────────────────────────────
            hl_c_X = active[1] if active else None
            draw_mat(ax, CX_X, TOP_X, rows_X,
                     colors=P_COLORS,
                     fs=FS, rg=RG_X, cg=CG_X,
                     alpha=a_mat, hl_col=hl_c_X, hl_color=hl_color_col)

            ax.text(CX_X, TOP_X + 0.95, r"$\tilde{X}$",
                    fontsize=18, color=ACCENT, fontweight="bold",
                    ha="center", alpha=a_mat)
            ax.text(CX_X - CG_X / 2, TOP_X + 0.45, "h\u0303", fontsize=10,
                    color=GREEN, ha="center", fontstyle="italic", alpha=a_mat)
            ax.text(CX_X + CG_X / 2, TOP_X + 0.45, "w\u0303", fontsize=10,
                    color=PURPLE, ha="center", fontstyle="italic", alpha=a_mat)

            # ── = operator ─────────────────────────────────────────
            ax.text(9.8, TOP_XT - RG_XT / 2, r"$=$",
                    fontsize=28, color=TEXT, ha="center", va="center",
                    alpha=a_mat)

            # ── C result matrix ────────────────────────────────────
            # Determine which cells are revealed
            revealed = set()
            for pname in phases_done:
                if pname in revealed_after:
                    revealed |= revealed_after[pname]
            if phase_name in revealed_after and t > 0.85:
                revealed |= revealed_after[phase_name]

            # Brackets always visible after show_mats
            hw_c = (2 - 1) * CG_C / 2
            bot_c = TOP_C - (2 - 1) * RG_C
            _brk(ax, CX_C - hw_c - 0.80, TOP_C + 0.55, bot_c - 0.55,
                 "left",  alpha=a_mat)
            _brk(ax, CX_C + hw_c + 0.80, TOP_C + 0.55, bot_c - 0.55,
                 "right", alpha=a_mat)
            ax.text(CX_C, TOP_C + 0.95, r"$C$",
                    fontsize=18, color=ACCENT2, fontweight="bold",
                    ha="center", alpha=a_mat)

            # Highlight the active result cell
            if active:
                ci, cj = active
                hx = CX_C + (cj - 0.5) * CG_C
                hy = TOP_C - ci * RG_C
                ax.add_patch(FancyBboxPatch(
                    (hx - 0.50, hy - 0.48), 1.0, 0.96,
                    boxstyle="round,pad=0.04",
                    facecolor=ORANGE, edgecolor="none",
                    alpha=0.35, zorder=0))

            for ci in range(2):
                for cj in range(2):
                    x = CX_C + (cj - 0.5) * CG_C
                    y = TOP_C - ci * RG_C
                    if (ci, cj) in revealed:
                        val = rows_C[ci][cj]
                        col = ORANGE if (ci == cj) else ACCENT2
                        ax.text(x, y, val, fontsize=FS, color=col,
                                fontweight="bold", ha="center", va="center",
                                fontfamily="monospace")
                    else:
                        ax.text(x, y, "?", fontsize=FS, color="#CCCCCC",
                                ha="center", va="center",
                                fontfamily="monospace", alpha=a_mat)

            # ── Arithmetic for active cell ─────────────────────────
            # Computation area occupies y=0.4..4.6 — well below the
            # X̃ bracket bottom at y=5.05, so nothing overlaps.
            if active and "show_mats" in phases_done:
                ci, cj = active
                a_box = min(1.0, t * 3)

                # Light background box to visually separate from matrices
                ax.add_patch(FancyBboxPatch(
                    (0.5, 0.35), 13.0, 4.3,
                    boxstyle="round,pad=0.15",
                    facecolor="#EBF5FB", edgecolor=ACCENT, lw=1.5,
                    alpha=0.55 * a_box, zorder=0))

                # Label: which entry is being computed
                lbl = (f"C[{ci},{cj}]  =  "
                       f"row {ci} of X\u0303\u1d40  "
                       f"\u00b7  col {cj} of X\u0303")
                ax.text(7.0, 4.1, lbl, fontsize=13, color=ACCENT,
                        ha="center", fontweight="bold",
                        alpha=a_box)

                # Arithmetic lines
                lines = computations[active]
                y_comp = 3.2
                for k, line in enumerate(lines):
                    a_line = min(1.0, max(0.0, t * 3 - k * 0.6))
                    ax.text(7.0, y_comp - k * 0.85, line,
                            fontsize=14, color=TEXT, ha="center",
                            va="center", alpha=a_line)

            frames.append(fig_to_pil(fig))
            durations.append(500 if not phase_name.startswith("compute_") else 100)

        phases_done.add(phase_name)

    save_gif(frames, durations, "pca_cov_slide02_matmul.gif")


# =====================================================================
# SLIDE 3 — GIF: Interpret the covariance matrix
# =====================================================================
def make_slide3():
    """
    3-panel layout:
      Left   (0.02–0.29): info panel with formulae definitions.
      Centre (0.31–0.61): C matrix with accumulating cell highlights.
      Right  (0.63–0.98): explanation panel — shows one phase at a time
                          to avoid callout overlap.
    """
    rows_C = [
        ["800", "200"],
        ["200", "200"],
    ]

    phases = [
        ("show_C",   10),
        ("diag_00",  12),
        ("diag_11",  12),
        ("offdiag",  12),
        ("summary",   8),
        ("hold",      6),
    ]
    frames, durations, phases_done = [], [], set()

    # Matrix layout inside ax_mat (xlim=0..10, ylim=0..10)
    CX_C, TOP_C = 5.0, 8.0
    RG_C, CG_C  = 2.0, 2.5
    FS_C = 26
    hw_C = (2 - 1) * CG_C / 2   # = 1.25

    for phase_name, n_frames in phases:
        for fi in range(n_frames):
            t = fi / max(n_frames - 1, 1)
            fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

            fig.text(0.5, 0.95,
                     r"The Covariance Matrix $C = \tilde{X}^T \tilde{X}$",
                     fontsize=30, fontweight="bold", color=TEXT, ha="center")
            fig.text(0.5, 0.895,
                     "Diagonal = variance of a feature   |   "
                     "Off-diagonal = covariance between features",
                     fontsize=15, color=SUB, ha="center", style="italic")

            # ── Left info panel ────────────────────────────────────
            info = [
                (9.3, "Covariance Matrix",     17, ACCENT,  "bold"),
                (8.1, r"$C = \tilde{X}^T \tilde{X}$", 16, ACCENT2, "bold"),
                (7.0, "Diagonal entries:",     14, TEXT,    "bold"),
                (6.2, r"$C[i,i] = \sum \tilde{x}_i^2$", 13, ORANGE, "normal"),
                (5.4, "= variance of",         12, TEXT,    "normal"),
                (4.8, "feature i",             12, ORANGE,  "bold"),
                (3.7, "Off-diagonal entries:", 14, TEXT,    "bold"),
                (2.9, r"$C[i,j] = \sum \tilde{x}_i \tilde{x}_j$", 12, PURPLE, "normal"),
                (2.1, "= covariance of",       12, TEXT,    "normal"),
                (1.5, "features i, j",         12, PURPLE,  "bold"),
                (0.6, "(divide by n\u22121 for sample)", 10, SUB, "normal"),
            ]
            draw_info_panel(fig, info)

            # ── Centre: C matrix (centred at figure x=0.50) ───────
            ax_mat = fig.add_axes([0.35, 0.10, 0.30, 0.78])
            ax_mat.set_xlim(0, 10)
            ax_mat.set_ylim(0, 10)
            ax_mat.axis("off")

            a_C = 1.0
            if phase_name == "show_C" and "show_C" not in phases_done:
                a_C = min(1.0, t * 2.5)

            # Accumulating cell highlights
            if "show_C" in phases_done:
                a_d0 = 1.0
                if phase_name == "diag_00" and "diag_00" not in phases_done:
                    a_d0 = min(1.0, t * 2.5)
                x00 = CX_C - CG_C / 2
                y00 = TOP_C
                ax_mat.add_patch(FancyBboxPatch(
                    (x00 - 0.72, y00 - 0.68), 1.44, 1.36,
                    boxstyle="round,pad=0.08",
                    facecolor=ORANGE, edgecolor=ORANGE, lw=2.5,
                    alpha=0.35 * a_d0, zorder=0))

            if "diag_00" in phases_done:
                a_d1 = 1.0
                if phase_name == "diag_11" and "diag_11" not in phases_done:
                    a_d1 = min(1.0, t * 2.5)
                x11 = CX_C + CG_C / 2
                y11 = TOP_C - RG_C
                ax_mat.add_patch(FancyBboxPatch(
                    (x11 - 0.72, y11 - 0.68), 1.44, 1.36,
                    boxstyle="round,pad=0.08",
                    facecolor=PURPLE, edgecolor=PURPLE, lw=2.5,
                    alpha=0.30 * a_d1, zorder=0))

            if "diag_11" in phases_done:
                a_od = 1.0
                if phase_name == "offdiag" and "offdiag" not in phases_done:
                    a_od = min(1.0, t * 2.5)
                for ci2, cj2 in [(0, 1), (1, 0)]:
                    xod = CX_C + (cj2 - 0.5) * CG_C
                    yod = TOP_C - ci2 * RG_C
                    ax_mat.add_patch(FancyBboxPatch(
                        (xod - 0.72, yod - 0.68), 1.44, 1.36,
                        boxstyle="round,pad=0.08",
                        facecolor=ACCENT, edgecolor=ACCENT, lw=2.5,
                        alpha=0.28 * a_od, zorder=0))

            draw_mat(ax_mat, CX_C, TOP_C, rows_C,
                     colors=[GREEN, PURPLE],
                     fs=FS_C, rg=RG_C, cg=CG_C, alpha=a_C)

            # Row labels
            for k, (col, name) in enumerate(zip(F_COLORS, F_NAMES)):
                y = TOP_C - k * RG_C
                ax_mat.text(CX_C - hw_C - 1.6, y, name,
                            fontsize=13, color=col, ha="center", va="center",
                            fontweight="bold", fontstyle="italic", alpha=a_C)

            # Column labels
            for k, (col, name) in enumerate(zip(F_COLORS, F_NAMES)):
                x = CX_C + (k - 0.5) * CG_C
                ax_mat.text(x, TOP_C + 1.0, name,
                            fontsize=13, color=col, ha="center",
                            fontweight="bold", fontstyle="italic", alpha=a_C)

            ax_mat.text(CX_C, TOP_C + 1.8, r"$C$", fontsize=24,
                        color=ACCENT2, fontweight="bold", ha="center",
                        alpha=a_C)

            # ── Right: explanation panel (one phase at a time) ─────
            ax_exp = fig.add_axes([0.67, 0.04, 0.31, 0.82])
            ax_exp.set_xlim(0, 10)
            ax_exp.set_ylim(0, 10)
            ax_exp.axis("off")
            ax_exp.add_patch(FancyBboxPatch(
                (0.1, 0.1), 9.8, 9.8, boxstyle="round,pad=0.4",
                facecolor=PANEL_BG, edgecolor=GRID_COLOR, lw=1.5))

            # Determine which explanation block is active
            if "summary" in phases_done or phase_name == "summary":
                exp = "summary"
            elif "offdiag" in phases_done or phase_name == "offdiag":
                exp = "offdiag"
            elif "diag_11" in phases_done or phase_name == "diag_11":
                exp = "diag_11"
            elif "diag_00" in phases_done or phase_name == "diag_00":
                exp = "diag_00"
            else:
                exp = "show_C"

            exp_a = (min(1.0, t * 2.5)
                     if (phase_name == exp and phase_name not in phases_done)
                     else 1.0)

            def xt(y, txt, fs=13, col=TEXT, fw="normal"):
                ax_exp.text(5, y, txt, fontsize=fs, color=col,
                            ha="center", va="center",
                            fontweight=fw, alpha=exp_a)

            def hline(y):
                ax_exp.axhline(y, xmin=0.06, xmax=0.94,
                               color=GRID_COLOR, lw=1, alpha=exp_a)

            if exp == "show_C":
                xt(5.5, "Explore each entry", 15, SUB)
                xt(4.7, "of C in the slides", 15, SUB)
                xt(3.9, "that follow.", 15, SUB)

            elif exp == "diag_00":
                xt(9.2, "Diagonal: C[0,0]",            15, ORANGE, "bold")
                xt(8.2, r"$\mathbf{C[0,0] = 800}$",    21, ORANGE, "bold")
                xt(7.2, "= variance of height",         14, TEXT)
                hline(6.55)
                xt(6.1, r"$(-20)^2 + 0^2 + (+20)^2$",  13, TEXT)
                xt(5.3, r"$= 400 + 0 + 400 = 800$",    13, TEXT)
                hline(4.65)
                xt(4.2, "Interpretation:",              13, TEXT, "bold")
                xt(3.5, "Height varies a lot",          13, TEXT)
                xt(2.8, "between people.",              13, TEXT)
                xt(1.8, "Large diagonal = high",        12, SUB)
                xt(1.1, "variance in that feature.",    12, SUB)

            elif exp == "diag_11":
                xt(9.2, "Diagonal: C[1,1]",             15, PURPLE, "bold")
                xt(8.2, r"$\mathbf{C[1,1] = 200}$",     21, PURPLE, "bold")
                xt(7.2, "= variance of weight",          14, TEXT)
                hline(6.55)
                xt(6.1, r"$(-10)^2 + (+10)^2 + 0^2$",   13, TEXT)
                xt(5.3, r"$= 100 + 100 + 0 = 200$",     13, TEXT)
                hline(4.65)
                xt(4.2, "Interpretation:",               13, TEXT, "bold")
                xt(3.5, "Weight is less spread",         13, TEXT)
                xt(2.8, "than height  (200 < 800).",     13, TEXT)

            elif exp == "offdiag":
                xt(9.2, "Off-diagonal: C[0,1]",                   15, ACCENT, "bold")
                xt(8.2, r"$\mathbf{C[0,1] = C[1,0] = 200}$",      16, ACCENT, "bold")
                xt(7.2, "= covariance(height, weight)",            13, TEXT)
                hline(6.55)
                xt(6.1, r"$(-20)(-10)+(0)(+10)+(+20)(0)$",        12, TEXT)
                xt(5.3, r"$= 200 + 0 + 0 = 200$",                 13, TEXT)
                hline(4.65)
                xt(4.2, "Interpretation:",                         13, TEXT, "bold")
                xt(3.5, "Positive: taller people",                 13, TEXT)
                xt(2.8, "tend to weigh more.",                     13, TEXT)
                xt(1.8, "Symmetric: C[0,1] = C[1,0]",             12, SUB)

            elif exp == "summary":
                xt(9.2, "Summary",                    17, ACCENT,  "bold")
                hline(8.65)
                xt(8.1, "C[0,0] = 800",               14, ORANGE,  "bold")
                xt(7.4, "var(height)  \u2192  high spread",  12, TEXT)
                hline(6.85)
                xt(6.3, "C[1,1] = 200",               14, PURPLE,  "bold")
                xt(5.6, "var(weight)  \u2192  less spread",  12, TEXT)
                hline(5.05)
                xt(4.5, "C[0,1] = C[1,0] = 200",      14, ACCENT,  "bold")
                xt(3.8, "cov(h,w)  \u2192  positively",     12, TEXT)
                xt(3.2, "correlated",                  12, TEXT)
                hline(2.65)
                xt(2.0, "Next: eigenvectors of C",     13, ACCENT,  "bold")
                xt(1.3, "give the PCA axes.",          13, ACCENT)

            frames.append(fig_to_pil(fig))
            durations.append(500)

        phases_done.add(phase_name)

    save_gif(frames, durations, "pca_cov_slide03_interpret.gif")


# =====================================================================
if __name__ == "__main__":
    print("Generating PCA covariance slides...")
    print("\n[Slide 1] Transpose of X̃ (GIF)")
    make_slide1()
    print("\n[Slide 2] X̃ᵀ · X̃ matrix multiplication (GIF)")
    make_slide2()
    print("\n[Slide 3] Interpret covariance matrix (GIF)")
    make_slide3()
    print("\nDone!")
