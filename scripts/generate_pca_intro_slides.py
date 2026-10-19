"""
Generate introductory PCA slides with a simple 9-point example.

Intuition chain:
  1. GIF — 9 points (circles & triangles) in original x1/x2 space,
           draw 45° dashed line as new axis, then perpendicular axis.
  2. GIF — Data in transformed coordinate space; show variation difference.
  3. GIF — Project data onto new x-axis only → 1D plot with clear separation.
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
# 9 points: 4 triangles (class A) in lower-left, 5 circles (class B) upper-right.
# Arranged so variance along x1 ≈ variance along x2,
# but after 45° rotation, most variance is along the new x-axis.

triangles_xy = np.array([
    [1.0, 2.2],
    [2.0, 0.8],
    [1.2, 1.5],
    [2.5, 2.5],
])

circles_xy = np.array([
    [4.0, 5.2],
    [5.2, 3.8],
    [4.3, 4.6],
    [5.5, 5.5],
    [5.2, 4.8],
])

all_pts = np.vstack([triangles_xy, circles_xy])
n_tri = len(triangles_xy)
n_cir = len(circles_xy)

# Rotation by -45° to align principal axis with horizontal
theta = np.pi / 4
R = np.array([[np.cos(theta), np.sin(theta)],
              [-np.sin(theta), np.cos(theta)]])

# Center, rotate, then shift for nice display
center = all_pts.mean(axis=0)
pts_centered = all_pts - center
pts_rotated = (R @ pts_centered.T).T
# Shift rotated coords so they're nicely centered for plotting
rot_center = pts_rotated.mean(axis=0)
pts_rot_display = pts_rotated - rot_center + np.array([3.5, 3.5])

tri_rot = pts_rot_display[:n_tri]
cir_rot = pts_rot_display[n_tri:]

# 1D projection: just the new x-coordinate (before display shift)
proj_tri = pts_rotated[:n_tri, 0]
proj_cir = pts_rotated[n_tri:, 0]


# =====================================================================
# SLIDE 1 — GIF: Original data → draw new axes
# =====================================================================
def make_slide1():
    """Show 9 points in x1/x2, then draw 45° principal axis,
    then draw perpendicular axis."""

    phases = [
        ("show_points", 8),
        ("draw_pc1", 10),
        ("draw_pc2", 8),
        ("hold", 6),
    ]

    frames = []
    durations = []
    phases_done = set()

    for phase_name, n_frames in phases:
        for fi in range(n_frames):
            t = fi / max(n_frames - 1, 1)
            fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

            fig.text(0.5, 0.95,
                     "PCA: A Simple Example",
                     fontsize=30, fontweight="bold", color=TEXT, ha="center")
            fig.text(0.5, 0.895,
                     "Can we find one axis that captures most of the variation?",
                     fontsize=16, color=SUB, ha="center", style="italic")

            info = [
                (9.3, "The Setup", 17, ACCENT, "bold"),
                (8.2, "9 data points with", 13, TEXT, "normal"),
                (7.5, "2 features: x\u2081 and x\u2082", 13, TEXT, "normal"),
                (6.3, "Equal variation along", 13, TEXT, "normal"),
                (5.6, "both axes.", 13, TEXT, "normal"),
                (4.4, "Goal: reduce from", 13, ACCENT2, "bold"),
                (3.7, "2 dimensions to 1,", 13, ACCENT2, "normal"),
                (3.0, "keeping most of the", 13, ACCENT2, "normal"),
                (2.3, "variation.", 13, ACCENT2, "normal"),
                (1.1, "Can we draw a single", 13, PURPLE, "bold"),
                (0.4, "line to project onto?", 13, PURPLE, "normal"),
            ]
            draw_info_panel(fig, info)

            # Main scatter plot
            ax = fig.add_axes([0.38, 0.14, 0.56, 0.72])
            ax.set_xlim(-0.5, 7.0)
            ax.set_ylim(-0.5, 7.0)
            ax.set_aspect("equal")
            ax.grid(True, color=GRID_COLOR, ls="--", lw=0.5, alpha=0.3)
            ax.set_xlabel(r"$x_1$", fontsize=14, color=SUB)
            ax.set_ylabel(r"$x_2$", fontsize=14, color=SUB)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

            # Fade-in for points
            alpha_pts = 1.0
            if phase_name == "show_points" and "show_points" not in phases_done:
                alpha_pts = min(1.0, t * 2)

            # Triangles
            ax.scatter(triangles_xy[:, 0], triangles_xy[:, 1],
                       marker="^", s=120, c=ACCENT2, zorder=5,
                       edgecolors="white", linewidths=0.8, alpha=alpha_pts,
                       label="Triangles")
            # Circles
            ax.scatter(circles_xy[:, 0], circles_xy[:, 1],
                       marker="o", s=120, c=ACCENT, zorder=5,
                       edgecolors="white", linewidths=0.8, alpha=alpha_pts,
                       label="Circles")

            ax.legend(loc="upper left", fontsize=11, framealpha=0.9)

            # --- Draw PC1: 45° dashed line ---
            if "show_points" in phases_done:
                alpha_line = 1.0
                if phase_name == "draw_pc1" and "draw_pc1" not in phases_done:
                    # Animate the line growing from center outward
                    length = t * 5.0
                    alpha_line = min(1.0, t * 2)
                else:
                    length = 5.0

                cx, cy = center[0], center[1]
                dx = length * np.cos(np.pi / 4)
                dy = length * np.sin(np.pi / 4)
                ax.plot([cx - dx, cx + dx], [cy - dy, cy + dy],
                        color=GREEN, ls="--", lw=2.5, alpha=alpha_line,
                        zorder=3)

                # Label for PC1 — offset below the line
                if "draw_pc1" in phases_done or (phase_name == "draw_pc1" and t > 0.7):
                    label_alpha = 1.0 if "draw_pc1" in phases_done else min(1.0, (t - 0.7) * 5)
                    ax.text(cx + 2.8, cy + 1.6, "New axis 1 (PC1)",
                            fontsize=13, color=GREEN, fontweight="bold",
                            alpha=label_alpha, rotation=45, ha="center",
                            va="bottom")

            # --- Draw PC2: perpendicular line ---
            if "draw_pc1" in phases_done:
                alpha_line2 = 1.0
                if phase_name == "draw_pc2" and "draw_pc2" not in phases_done:
                    length2 = t * 3.0
                    alpha_line2 = min(1.0, t * 2)
                else:
                    length2 = 3.0

                cx, cy = center[0], center[1]
                dx2 = length2 * np.cos(3 * np.pi / 4)
                dy2 = length2 * np.sin(3 * np.pi / 4)
                ax.plot([cx - dx2, cx + dx2], [cy - dy2, cy + dy2],
                        color=ORANGE, ls="--", lw=2.0, alpha=alpha_line2,
                        zorder=3)

                if "draw_pc2" in phases_done or (phase_name == "draw_pc2" and t > 0.7):
                    label_alpha2 = 1.0 if "draw_pc2" in phases_done else min(1.0, (t - 0.7) * 5)
                    ax.text(cx - 1.0, cy + 2.5, "New axis 2\n(PC2)",
                            fontsize=12, color=ORANGE, fontweight="bold",
                            alpha=label_alpha2, rotation=-45, ha="center",
                            va="bottom")

            frames.append(fig_to_pil(fig))
            durations.append(500)

        phases_done.add(phase_name)

    save_gif(frames, durations, "pca_slide01_original_data.gif")


# =====================================================================
# SLIDE 2 — GIF: Data in transformed coordinate space
# =====================================================================
def make_slide2():
    """Show the same 9 points after rotation into the new coordinate
    system. Clearly more variation along new x-axis than y-axis."""

    phases = [
        ("show_transformed", 10),
        ("show_spread", 10),
        ("hold", 6),
    ]

    frames = []
    durations = []
    phases_done = set()

    for phase_name, n_frames in phases:
        for fi in range(n_frames):
            t = fi / max(n_frames - 1, 1)
            fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

            fig.text(0.5, 0.95,
                     "Data in the New Coordinate System",
                     fontsize=30, fontweight="bold", color=TEXT, ha="center")
            fig.text(0.5, 0.895,
                     "After rotating the axes by 45\u00b0, "
                     "variation is concentrated along the new x-axis",
                     fontsize=16, color=SUB, ha="center", style="italic")

            info = [
                (9.3, "What Changed?", 17, ACCENT, "bold"),
                (8.2, "Same 9 data points,", 13, TEXT, "normal"),
                (7.5, "new coordinate axes.", 13, TEXT, "normal"),
                (6.3, "Now the x-axis (PC1)", 13, GREEN, "bold"),
                (5.6, "captures most of the", 13, GREEN, "normal"),
                (4.9, "spread in the data.", 13, GREEN, "normal"),
                (3.7, "The y-axis (PC2) has", 13, ORANGE, "bold"),
                (3.0, "much less variation.", 13, ORANGE, "normal"),
                (1.8, "If we must pick one", 13, PURPLE, "bold"),
                (1.1, "axis, we'd pick PC1 —", 13, PURPLE, "normal"),
                (0.4, "it separates the groups!", 13, PURPLE, "normal"),
            ]
            draw_info_panel(fig, info)

            # Main scatter plot in rotated coordinates
            ax = fig.add_axes([0.38, 0.14, 0.56, 0.72])

            # Compute display limits from rotated data
            all_rot = pts_rot_display
            x_margin = 1.5
            y_margin = 2.0
            ax.set_xlim(all_rot[:, 0].min() - x_margin,
                        all_rot[:, 0].max() + x_margin)
            ax.set_ylim(all_rot[:, 1].min() - y_margin,
                        all_rot[:, 1].max() + y_margin)
            ax.set_aspect("equal")
            ax.grid(True, color=GRID_COLOR, ls="--", lw=0.5, alpha=0.3)
            ax.set_xlabel("New axis 1 (PC1)", fontsize=14, color=GREEN,
                          fontweight="bold")
            ax.set_ylabel("New axis 2 (PC2)", fontsize=14, color=ORANGE,
                          fontweight="bold")
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

            alpha_pts = 1.0
            if phase_name == "show_transformed" and "show_transformed" not in phases_done:
                alpha_pts = min(1.0, t * 2)

            # Triangles
            ax.scatter(tri_rot[:, 0], tri_rot[:, 1],
                       marker="^", s=120, c=ACCENT2, zorder=5,
                       edgecolors="white", linewidths=0.8, alpha=alpha_pts,
                       label="Triangles")
            # Circles
            ax.scatter(cir_rot[:, 0], cir_rot[:, 1],
                       marker="o", s=120, c=ACCENT, zorder=5,
                       edgecolors="white", linewidths=0.8, alpha=alpha_pts,
                       label="Circles")

            ax.legend(loc="upper left", fontsize=11, framealpha=0.9)

            # --- Show spread indicators ---
            if "show_transformed" in phases_done:
                alpha_s = 1.0
                if phase_name == "show_spread" and "show_spread" not in phases_done:
                    alpha_s = min(1.0, t * 2)

                # Horizontal spread bracket (PC1 direction)
                y_bracket = all_rot[:, 1].min() - 1.2
                x_min_data = all_rot[:, 0].min()
                x_max_data = all_rot[:, 0].max()
                ax.annotate("", xy=(x_max_data, y_bracket),
                            xytext=(x_min_data, y_bracket),
                            arrowprops=dict(arrowstyle="<->", color=GREEN,
                                            lw=2.5, alpha=alpha_s))
                ax.text((x_min_data + x_max_data) / 2, y_bracket - 0.4,
                        "Large spread along PC1",
                        fontsize=12, color=GREEN, fontweight="bold",
                        ha="center", alpha=alpha_s)

                # Vertical spread bracket (PC2 direction)
                x_bracket = all_rot[:, 0].max() + 0.8
                y_min_data = all_rot[:, 1].min()
                y_max_data = all_rot[:, 1].max()
                ax.annotate("", xy=(x_bracket, y_max_data),
                            xytext=(x_bracket, y_min_data),
                            arrowprops=dict(arrowstyle="<->", color=ORANGE,
                                            lw=2.5, alpha=alpha_s))
                ax.text(x_bracket + 0.4,
                        (y_min_data + y_max_data) / 2,
                        "Small\nspread\nalong\nPC2",
                        fontsize=11, color=ORANGE, fontweight="bold",
                        va="center", alpha=alpha_s)

            frames.append(fig_to_pil(fig))
            durations.append(500)

        phases_done.add(phase_name)

    save_gif(frames, durations, "pca_slide02_transformed.gif")


# =====================================================================
# SLIDE 3 — GIF: Project onto PC1 → 1D separation
# =====================================================================
def make_slide3():
    """Show the projection of the data onto PC1 as a 1D number line.
    Circles and triangles clearly separate."""

    phases = [
        ("show_2d", 8),
        ("project_lines", 10),
        ("show_1d", 10),
        ("hold", 6),
    ]

    frames = []
    durations = []
    phases_done = set()

    for phase_name, n_frames in phases:
        for fi in range(n_frames):
            t = fi / max(n_frames - 1, 1)
            fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

            fig.text(0.5, 0.95,
                     "Projecting onto the Principal Component",
                     fontsize=30, fontweight="bold", color=TEXT, ha="center")
            fig.text(0.5, 0.895,
                     "Drop PC2, keep only PC1 — the data reduces "
                     "from 2D to 1D",
                     fontsize=16, color=SUB, ha="center", style="italic")

            info = [
                (9.3, "Dimensionality", 17, ACCENT, "bold"),
                (8.6, "Reduction", 17, ACCENT, "bold"),
                (7.3, "We started with", 13, TEXT, "normal"),
                (6.6, "2 features (x\u2081, x\u2082).", 13, TEXT, "normal"),
                (5.4, "PCA found a new axis", 13, GREEN, "bold"),
                (4.7, "(PC1) that captures", 13, GREEN, "normal"),
                (4.0, "the most variation.", 13, GREEN, "normal"),
                (2.8, "Project all points", 13, PURPLE, "bold"),
                (2.1, "onto PC1 \u2192 1D data.", 13, PURPLE, "normal"),
                (0.9, "Circles and triangles", 13, ACCENT2, "bold"),
                (0.2, "are clearly separated!", 13, ACCENT2, "bold"),
            ]
            draw_info_panel(fig, info)

            # Top: 2D scatter with projection lines
            ax_top = fig.add_axes([0.38, 0.42, 0.56, 0.42])
            all_rot = pts_rot_display
            x_margin = 1.5
            y_margin = 2.0
            ax_top.set_xlim(all_rot[:, 0].min() - x_margin,
                            all_rot[:, 0].max() + x_margin)
            ax_top.set_ylim(all_rot[:, 1].min() - y_margin,
                            all_rot[:, 1].max() + y_margin)
            ax_top.set_aspect("equal")
            ax_top.grid(True, color=GRID_COLOR, ls="--", lw=0.5, alpha=0.3)
            ax_top.set_xlabel("PC1", fontsize=13, color=GREEN, fontweight="bold")
            ax_top.set_ylabel("PC2", fontsize=13, color=ORANGE, fontweight="bold")
            ax_top.spines["top"].set_visible(False)
            ax_top.spines["right"].set_visible(False)

            # Always show the 2D points
            ax_top.scatter(tri_rot[:, 0], tri_rot[:, 1],
                           marker="^", s=100, c=ACCENT2, zorder=5,
                           edgecolors="white", linewidths=0.8)
            ax_top.scatter(cir_rot[:, 0], cir_rot[:, 1],
                           marker="o", s=100, c=ACCENT, zorder=5,
                           edgecolors="white", linewidths=0.8)

            # --- Draw projection lines (vertical drop to x-axis) ---
            if "show_2d" in phases_done:
                alpha_proj = 1.0
                if phase_name == "project_lines" and "project_lines" not in phases_done:
                    alpha_proj = min(1.0, t * 2)
                    # Animate lines dropping down
                    drop_frac = min(1.0, t * 1.5)
                else:
                    drop_frac = 1.0

                y_axis_pos = ax_top.get_ylim()[0] + 0.3  # near bottom of plot

                for i in range(len(all_rot)):
                    px, py = all_rot[i]
                    target_y = y_axis_pos
                    current_y = py - drop_frac * (py - target_y)
                    color = ACCENT2 if i < n_tri else ACCENT
                    ax_top.plot([px, px], [py, current_y],
                                color=color, ls=":", lw=1.2,
                                alpha=0.5 * alpha_proj, zorder=2)

                    if drop_frac > 0.9:
                        marker = "^" if i < n_tri else "o"
                        ax_top.scatter(px, target_y, marker=marker, s=80,
                                       c=color, zorder=6, edgecolors="black",
                                       linewidths=0.8,
                                       alpha=alpha_proj * min(1.0, (drop_frac - 0.9) * 10))

                # Draw the PC1 axis line at the bottom of the 2D plot
                ax_top.axhline(y_axis_pos, color=GREEN, lw=2,
                               alpha=0.6 * alpha_proj, zorder=1)

            # Bottom: 1D number line
            if "project_lines" in phases_done:
                alpha_1d = 1.0
                if phase_name == "show_1d" and "show_1d" not in phases_done:
                    alpha_1d = min(1.0, t * 2)

                ax_bot = fig.add_axes([0.38, 0.10, 0.56, 0.20])
                all_proj = pts_rotated[:, 0]  # raw rotated x-coords
                p_margin = 1.0
                ax_bot.set_xlim(all_proj.min() - p_margin,
                                all_proj.max() + p_margin)
                ax_bot.set_ylim(-0.8, 0.8)
                ax_bot.set_yticks([])
                ax_bot.axhline(0, color=GREEN, lw=2, alpha=0.6)
                ax_bot.set_xlabel("PC1 (one dimension)", fontsize=13,
                                  color=GREEN, fontweight="bold")
                ax_bot.set_title("Projected onto PC1: 2D → 1D",
                                 fontsize=14, fontweight="bold",
                                 color=PURPLE, pad=6)
                ax_bot.spines["top"].set_visible(False)
                ax_bot.spines["right"].set_visible(False)
                ax_bot.spines["left"].set_visible(False)

                # Triangles on the 1D line
                ax_bot.scatter(proj_tri, np.zeros(n_tri),
                               marker="^", s=120, c=ACCENT2, zorder=5,
                               edgecolors="white", linewidths=0.8,
                               alpha=alpha_1d, label="Triangles")
                # Circles on the 1D line
                ax_bot.scatter(proj_cir, np.zeros(n_cir),
                               marker="o", s=120, c=ACCENT, zorder=5,
                               edgecolors="white", linewidths=0.8,
                               alpha=alpha_1d, label="Circles")

                ax_bot.legend(loc="upper right", fontsize=10, framealpha=0.9)

                # Bracket showing separation
                if phase_name in ("show_1d", "hold") and t > 0.5:
                    sep_alpha = min(1.0, (t - 0.5) * 4) if phase_name == "show_1d" else 1.0
                    tri_max = proj_tri.max()
                    cir_min = proj_cir.min()
                    mid_gap = (tri_max + cir_min) / 2
                    ax_bot.axvline(mid_gap, color=PURPLE, ls="--", lw=2,
                                   alpha=0.7 * sep_alpha, zorder=3)
                    ax_bot.text(mid_gap, 0.55, "Clear\nseparation!",
                                fontsize=12, color=PURPLE, fontweight="bold",
                                ha="center", va="bottom", alpha=sep_alpha)

            frames.append(fig_to_pil(fig))
            durations.append(500)

        phases_done.add(phase_name)

    save_gif(frames, durations, "pca_slide03_projection.gif")


# =====================================================================
# Main
# =====================================================================
if __name__ == "__main__":
    print("Generating PCA introductory slides...")
    print("\n[Slide 1] Original data with new axes (GIF)")
    make_slide1()
    print("\n[Slide 2] Transformed coordinate space (GIF)")
    make_slide2()
    print("\n[Slide 3] Projection onto PC1 (GIF)")
    make_slide3()
    print("\nDone!")
