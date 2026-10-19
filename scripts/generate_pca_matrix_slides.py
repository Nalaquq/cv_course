"""
PCA concept slides — dataset matrix and mean-centering.

Slide 1 (GIF): A 3×2 matrix of (height, weight) pairs, with each row
               mapping to one point on a scatter plot.

Slide 2 (GIF): Mean-centering — subtract column means E(h) and E(w)
               from the original matrix to produce the centred matrix.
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

# ── Dataset ───────────────────────────────────────────────────────────
heights = [150, 170, 190]   # cm
weights = [ 50,  70,  60]   # kg
E_h, E_w = 170, 60          # column means
c_h = [h - E_h for h in heights]   # [-20,   0, +20]
c_w = [w - E_w for w in weights]   # [-10, +10,   0]

# One distinct colour per person (row)
P_COLORS = [ACCENT2, GREEN, PURPLE]
P_NAMES  = ["Person 1", "Person 2", "Person 3"]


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
    """Draw one square bracket arm."""
    bw = 0.20
    d = 1 if side == "left" else -1
    ax.plot([x + d*bw, x, x, x + d*bw],
            [yt, yt, yb, yb],
            color=color, lw=lw, alpha=alpha, clip_on=False)


def draw_mat(ax, cx, top_y, rows, colors,
             fs=20, rg=1.3, cg=2.4, alpha=1.0, hl_row=None):
    """
    Draw a matrix (list of lists of strings) centred at (cx, top_y).
    colors : list of colours, one per row.
    hl_row : row index to highlight with a faint background band.
    """
    nr = len(rows)
    nc = len(rows[0])
    bot_y = top_y - (nr - 1) * rg
    hw = (nc - 1) * cg / 2

    _brk(ax, cx - hw - 0.80, top_y + 0.55, bot_y - 0.55,
         "left",  color=TEXT, alpha=alpha)
    _brk(ax, cx + hw + 0.80, top_y + 0.55, bot_y - 0.55,
         "right", color=TEXT, alpha=alpha)

    for r, row in enumerate(rows):
        col = colors[r % len(colors)]
        y   = top_y - r * rg

        if hl_row == r:
            ax.add_patch(FancyBboxPatch(
                (cx - hw - 0.65, y - 0.48), 2*hw + 1.30, 0.96,
                boxstyle="round,pad=0.05",
                facecolor=col, edgecolor="none",
                alpha=0.18 * alpha, zorder=0))

        for c, val in enumerate(row):
            x = cx + (c - (nc - 1) / 2) * cg
            ax.text(x, y, val,
                    fontsize=fs, color=col, fontweight="bold",
                    ha="center", va="center",
                    fontfamily="monospace", alpha=alpha)


# =====================================================================
# SLIDE 1 — GIF: 3×2 data matrix ↔ scatter plot
# =====================================================================
def make_slide1():
    """
    Phase 1: Fade in the 3×2 symbolic matrix (h1,w1 / h2,w2 / h3,w3).
    Phase 2: Swap symbols for actual numbers.
    Phase 3: Fade in the scatter plot, highlighting each row→point pair.
    Phase 4: Hold.
    """
    symbolic = [
        [r"$h_1$", r"$w_1$"],
        [r"$h_2$", r"$w_2$"],
        [r"$h_3$", r"$w_3$"],
    ]
    numeric = [
        ["150", " 50"],
        ["170", " 70"],
        ["190", " 60"],
    ]

    phases = [
        ("symbolic",  10),
        ("numeric",    8),
        ("scatter",   15),
        ("hold",       6),
    ]

    frames, durations, phases_done = [], [], set()

    for phase_name, n_frames in phases:
        for fi in range(n_frames):
            t = fi / max(n_frames - 1, 1)
            fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

            # ── Title ──────────────────────────────────────────────
            fig.text(0.5, 0.95,
                     "Data as a Matrix",
                     fontsize=30, fontweight="bold", color=TEXT, ha="center")
            fig.text(0.5, 0.895,
                     "Each row is one person; columns are height (cm) "
                     "and weight (kg)",
                     fontsize=16, color=SUB, ha="center", style="italic")

            # ── Info panel ─────────────────────────────────────────
            info = [
                (9.3, "The Dataset",          17, ACCENT,  "bold"),
                (8.2, "3 people, 2 features", 13, TEXT,    "normal"),
                (7.5, "each (height, weight)", 13, TEXT,   "normal"),
                (6.3, "Matrix shape: 3 \u00d7 2",  14, ACCENT, "bold"),
                (5.4, "3 rows = 3 people",    13, TEXT,    "normal"),
                (4.7, "2 columns = 2 features", 13, TEXT,  "normal"),
                (3.5, "Each row is also",     13, SUB,     "normal"),
                (2.8, "one point in",         13, SUB,     "normal"),
                (2.1, "2-D space.",           13, SUB,     "normal"),
                (1.0, "Row colour = point",   13, TEXT,    "bold"),
                (0.3, "colour on the plot.",  13, TEXT,    "normal"),
            ]
            draw_info_panel(fig, info)

            # ── Matrix canvas ──────────────────────────────────────
            ax_mat = fig.add_axes([0.29, 0.04, 0.32, 0.84])
            ax_mat.set_xlim(0, 10)
            ax_mat.set_ylim(0, 10)
            ax_mat.axis("off")

            # Column headers
            ax_mat.text(5 - 2.4/2, 9.5, "height",
                        fontsize=14, color=SUB, ha="center",
                        fontweight="bold", fontstyle="italic")
            ax_mat.text(5 + 2.4/2, 9.5, "weight",
                        fontsize=14, color=SUB, ha="center",
                        fontweight="bold", fontstyle="italic")

            # Determine what to show in the matrix
            if phase_name == "symbolic" and "symbolic" not in phases_done:
                a = min(1.0, t * 2.5)
                draw_mat(ax_mat, 5, 8.3, symbolic, P_COLORS, alpha=a)

            elif phase_name == "numeric" and "numeric" not in phases_done:
                # Cross-fade: symbolic fades out, numeric fades in
                a_sym = max(0.0, 1.0 - t * 3)
                a_num = min(1.0, t * 2.5)
                if a_sym > 0.01:
                    draw_mat(ax_mat, 5, 8.3, symbolic, P_COLORS, alpha=a_sym)
                draw_mat(ax_mat, 5, 8.3, numeric,  P_COLORS, alpha=a_num)

            else:
                # numeric fully shown
                draw_mat(ax_mat, 5, 8.3, numeric, P_COLORS)

            # Row labels on the left
            for r in range(3):
                col = P_COLORS[r]
                y_data = 8.3 - r * 1.3
                ax_mat.text(0.8, y_data, P_NAMES[r],
                            fontsize=12, color=col, fontweight="bold",
                            ha="center", va="center", fontstyle="italic")

            # ── Scatter plot (right side) ───────────────────────────
            ax_sc = fig.add_axes([0.63, 0.14, 0.35, 0.70])
            ax_sc.set_xlim(130, 210)
            ax_sc.set_ylim(30, 90)
            ax_sc.grid(True, color=GRID_COLOR, ls="--", lw=0.5, alpha=0.4)
            ax_sc.set_xlabel("Height (cm)", fontsize=13, color=SUB)
            ax_sc.set_ylabel("Weight (kg)", fontsize=13, color=SUB)
            ax_sc.spines["top"].set_visible(False)
            ax_sc.spines["right"].set_visible(False)
            ax_sc.set_title("Scatter plot", fontsize=14,
                            color=ACCENT, fontweight="bold", pad=8)

            if "numeric" in phases_done or (
                    phase_name == "numeric" and "numeric" in phases_done):
                # Fade in points row by row during "scatter" phase
                for r in range(3):
                    col = P_COLORS[r]
                    h_val = heights[r]
                    w_val = weights[r]

                    if phase_name == "scatter" and "scatter" not in phases_done:
                        # stagger: person r fades in at t = r/3 .. (r+1)/3
                        start = r / 3.0
                        pt_t  = max(0.0, min(1.0, (t - start) * 4))
                    else:
                        pt_t = 1.0

                    if pt_t > 0.01:
                        ax_sc.scatter(h_val, w_val,
                                      s=160, color=col, zorder=5,
                                      edgecolors="white", linewidths=1.2,
                                      alpha=pt_t)
                        ax_sc.text(h_val + 1.5, w_val + 1.5,
                                   P_NAMES[r],
                                   fontsize=11, color=col, fontweight="bold",
                                   alpha=pt_t)

            frames.append(fig_to_pil(fig))
            durations.append(500)

        phases_done.add(phase_name)

    save_gif(frames, durations, "pca_matrix_slide01_dataset.gif")


# =====================================================================
# SLIDE 2 — GIF: Mean-centering
# =====================================================================
def make_slide2():
    """
    Phase 1: Show the original X matrix with numeric values.
    Phase 2: Reveal the column means E(h)=170, E(w)=60 — shown as a
             matrix of means to subtract.
    Phase 3: Reveal the mean-centred result matrix.
    Phase 4: Highlight what mean-centring achieves (spread around 0).
    Phase 5: Hold.
    """
    # Row strings for each matrix
    rows_X = [
        ["150", " 50"],
        ["170", " 70"],
        ["190", " 60"],
    ]
    rows_M = [
        ["170", "60"],
        ["170", "60"],
        ["170", "60"],
    ]
    rows_C = [
        [" -20", " -10"],
        ["   0", " +10"],
        [" +20", "   0"],
    ]

    phases = [
        ("show_X",      8),
        ("show_minus",  8),
        ("show_means",  8),
        ("show_eq",     8),
        ("show_result", 10),
        ("highlight",    8),
        ("hold",         6),
    ]

    frames, durations, phases_done = [], [], set()

    for phase_name, n_frames in phases:
        for fi in range(n_frames):
            t = fi / max(n_frames - 1, 1)
            fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

            # ── Title ──────────────────────────────────────────────
            fig.text(0.5, 0.95,
                     "Step 1: Mean-Centering the Data",
                     fontsize=30, fontweight="bold", color=TEXT, ha="center")
            fig.text(0.5, 0.895,
                     "Subtract the column mean from every element — "
                     "so the data is centred around zero",
                     fontsize=16, color=SUB, ha="center", style="italic")

            # ── Info panel ─────────────────────────────────────────
            info = [
                (9.3, "Why centre?",              17, ACCENT,  "bold"),
                (8.3, "PCA finds directions of",  13, TEXT,    "normal"),
                (7.6, "maximum variance.",        13, TEXT,    "normal"),
                (6.5, "Variance is measured",     13, TEXT,    "normal"),
                (5.8, "relative to the mean,",    13, TEXT,    "normal"),
                (5.1, "so we remove it first.",   13, TEXT,    "normal"),
                (3.9, "For each column:",         14, ACCENT,  "bold"),
                (3.1, "E(h) = 170 cm",            14, GREEN,   "bold"),
                (2.4, "E(w) =  60 kg",            14, PURPLE,  "bold"),
                (1.2, "Subtract these from",      13, SUB,     "normal"),
                (0.5, "every row.",               13, SUB,     "normal"),
            ]
            draw_info_panel(fig, info)

            # ── Equation canvas ────────────────────────────────────
            # Layout (xlim 0..14, all matrices: fs=18, rg=1.2, cg=1.6):
            #   X (cx=2.2)  −  means (cx=7.0)  =  X̃ (cx=12.0)
            #
            # Bracket extents (hw=0.8, brk_pad=0.8):
            #   X   : left=0.6,  right=3.8
            #   −   : x=4.8   (gap 1.0 from X right)
            #   M   : left=5.4, right=8.6  (gap 0.6 from −)
            #   =   : x=9.5   (gap 0.9 from M right)
            #   X̃   : left=10.4, right=13.6 (gap 0.9 from =)
            ax = fig.add_axes([0.30, 0.04, 0.68, 0.84])
            ax.set_xlim(0, 14)
            ax.set_ylim(0, 10)
            ax.axis("off")

            # Shared matrix parameters
            FS, RG, CG = 18, 1.2, 1.6   # fontsize, row_gap, col_gap
            TOP_Y = 8.1                  # top row y for all matrices
            # With rg=1.2, nr=3:  bot_y = 8.1 - 2*1.2 = 5.7
            # Bracket bottom = 5.7 - 0.55 = 5.15  (well above box at y=1.8)

            CX_X = 2.2   # X matrix centre
            CX_M = 7.0   # means matrix centre
            CX_C = 12.0  # centred result matrix centre

            # ── X matrix ───────────────────────────────────────────
            alpha_X = 1.0
            if phase_name == "show_X" and "show_X" not in phases_done:
                alpha_X = min(1.0, t * 2.5)

            ax.text(CX_X, 9.6, r"$X$", fontsize=18, color=ACCENT,
                    fontweight="bold", ha="center", va="center",
                    alpha=alpha_X)
            ax.text(CX_X - CG/2, 9.2, "height", fontsize=12, color=SUB,
                    ha="center", fontstyle="italic", alpha=alpha_X)
            ax.text(CX_X + CG/2, 9.2, "weight", fontsize=12, color=SUB,
                    ha="center", fontstyle="italic", alpha=alpha_X)

            draw_mat(ax, cx=CX_X, top_y=TOP_Y, rows=rows_X,
                     colors=P_COLORS, fs=FS, rg=RG, cg=CG,
                     alpha=alpha_X)

            # ── Minus sign ─────────────────────────────────────────
            if "show_X" in phases_done:
                a_op = 1.0
                if phase_name == "show_minus" and "show_minus" not in phases_done:
                    a_op = min(1.0, t * 3)
                ax.text(4.8, TOP_Y - RG, r"$-$", fontsize=36, color=TEXT,
                        ha="center", va="center", alpha=a_op)

            # ── Means matrix ────────────────────────────────────────
            if "show_minus" in phases_done:
                a_m = 1.0
                if phase_name == "show_means" and "show_means" not in phases_done:
                    a_m = min(1.0, t * 2.5)

                ax.text(CX_M, 9.6, "means", fontsize=15, color=SUB,
                        ha="center", va="center",
                        fontweight="bold", alpha=a_m)
                ax.text(CX_M - CG/2, 9.2, "E(h)", fontsize=12,
                        color=GREEN, ha="center", fontstyle="italic",
                        fontweight="bold", alpha=a_m)
                ax.text(CX_M + CG/2, 9.2, "E(w)", fontsize=12,
                        color=PURPLE, ha="center", fontstyle="italic",
                        fontweight="bold", alpha=a_m)

                draw_mat(ax, cx=CX_M, top_y=TOP_Y, rows=rows_M,
                         colors=[SUB, SUB, SUB], fs=FS, rg=RG, cg=CG,
                         alpha=a_m)

            # ── Equals sign ─────────────────────────────────────────
            if "show_means" in phases_done:
                a_eq = 1.0
                if phase_name == "show_eq" and "show_eq" not in phases_done:
                    a_eq = min(1.0, t * 3)
                ax.text(9.5, TOP_Y - RG, r"$=$", fontsize=36, color=TEXT,
                        ha="center", va="center", alpha=a_eq)

            # ── Centred result matrix ───────────────────────────────
            if "show_eq" in phases_done:
                a_r = 1.0
                if phase_name == "show_result" and "show_result" not in phases_done:
                    a_r = min(1.0, t * 2.5)

                ax.text(CX_C, 9.6, r"$\tilde{X}$", fontsize=18,
                        color=ACCENT2, fontweight="bold",
                        ha="center", va="center", alpha=a_r)
                ax.text(CX_C - CG/2, 9.2, r"$\tilde{h}$", fontsize=12,
                        color=SUB, ha="center", fontstyle="italic",
                        alpha=a_r)
                ax.text(CX_C + CG/2, 9.2, r"$\tilde{w}$", fontsize=12,
                        color=SUB, ha="center", fontstyle="italic",
                        alpha=a_r)

                draw_mat(ax, cx=CX_C, top_y=TOP_Y, rows=rows_C,
                         colors=P_COLORS, fs=FS, rg=RG, cg=CG,
                         alpha=a_r)

            # ── Highlight: centred data straddles zero ──────────────
            if "show_result" in phases_done:
                a_hl = 1.0
                if phase_name == "highlight" and "highlight" not in phases_done:
                    a_hl = min(1.0, t * 2.5)

                box = FancyBboxPatch(
                    (0.3, 0.3), 13.4, 1.7,
                    boxstyle="round,pad=0.2",
                    facecolor="#F0FFF4", edgecolor=GREEN, lw=2.5,
                    alpha=0.95 * a_hl)
                ax.add_patch(box)
                ax.text(7.0, 1.45,
                        "The centred columns now sum to zero —"
                        " data is spread symmetrically around the origin.",
                        fontsize=14, color=TEXT, ha="center", va="center",
                        fontweight="bold", alpha=a_hl)
                ax.text(7.0, 0.70,
                        r"Column sums:  $\sum \tilde{h} = 0$"
                        r"          $\sum \tilde{w} = 0$",
                        fontsize=13, color=GREEN, ha="center", va="center",
                        alpha=a_hl)

            frames.append(fig_to_pil(fig))
            durations.append(500)

        phases_done.add(phase_name)

    save_gif(frames, durations, "pca_matrix_slide02_mean_center.gif")


# =====================================================================
if __name__ == "__main__":
    print("Generating PCA matrix slides...")
    print("\n[Slide 1] Dataset matrix + scatter plot (GIF)")
    make_slide1()
    print("\n[Slide 2] Mean-centering operation (GIF)")
    make_slide2()
    print("\nDone!")
