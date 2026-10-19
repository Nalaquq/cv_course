"""
Generate Cost Landscape slide — improved version.

Fixes:
  - Title no longer cut off at top
  - Adds note that real networks have millions of weights (not just 2)
  - Cleaner layout with proper margins
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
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


def save_gif(frames, durations, name):
    target = frames[0].size
    frames = [f.resize(target, Image.LANCZOS) if f.size != target else f
              for f in frames]
    durations[-1] = 60_000
    out = os.path.join(OUT_DIR, name)
    frames[0].save(out, save_all=True, append_images=frames[1:],
                   duration=durations, loop=1, optimize=True)
    print(f"  Saved: {out}")


def draw_info_panel(fig, lines, x0=0.02, y0=0.06, w=0.30, h=0.78):
    ax = fig.add_axes([x0, y0, w, h])
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.add_patch(FancyBboxPatch((0.1, 0.1), 9.8, 9.8,
                                boxstyle="round,pad=0.4",
                                facecolor=PANEL_BG, edgecolor=ACCENT, lw=2))
    for yp, txt, fs, col, fw in lines:
        ax.text(5, yp, txt, fontsize=fs, color=col, ha="center",
                fontweight=fw, wrap=True)
    return ax


# ── Slide generation ────────────────────────────────────────────────

def make_cost_landscape():
    frames, durs = [], []
    phases = ["surface", "ball", "arrow", "reality"]

    # Build a more interesting surface with a local minimum
    x = np.linspace(-3, 3, 60)
    y = np.linspace(-3, 3, 60)
    X, Y = np.meshgrid(x, y)
    Z = X ** 2 + Y ** 2  # simple bowl

    for pi, phase_up_to in enumerate(phases):
        phases_done = phases[:pi + 1]
        fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

        # ── Title — lowered from 0.97 to 0.93 to avoid clipping ──
        fig.text(0.5, 0.93, "The Cost Landscape",
                 fontsize=32, fontweight="bold", color=TEXT, ha="center",
                 va="center")
        fig.text(0.5, 0.88,
                 "Imagine cost as a hilly surface — we want the lowest valley",
                 fontsize=17, color=SUB, ha="center", style="italic")

        # ── Info panel ──
        if "reality" not in phases_done:
            draw_info_panel(fig, [
                (9.0, "The Landscape", 17, ACCENT, "bold"),
                (7.6, "Each point =", 13, TEXT, "normal"),
                (6.9, "a set of weights", 13, TEXT, "normal"),
                (5.7, "Height = cost", 13, ACCENT2, "bold"),
                (4.8, "(how wrong)", 13, TEXT, "normal"),
                (3.4, "Goal: find the", 13, TEXT, "normal"),
                (2.7, "lowest valley", 14, GREEN, "bold"),
            ])
        else:
            # Reality check panel
            draw_info_panel(fig, [
                (9.2, "In Reality", 17, ACCENT2, "bold"),
                (7.8, "A real network has", 12, TEXT, "normal"),
                (7.0, "millions of weights", 13, ACCENT2, "bold"),
                (5.8, "We show 2 weights", 12, TEXT, "normal"),
                (5.0, "for visualization", 12, TEXT, "normal"),
                (3.6, "The true landscape is", 12, TEXT, "normal"),
                (2.8, "millions of", 13, PURPLE, "bold"),
                (2.1, "dimensions", 13, PURPLE, "bold"),
                (0.8, "Same idea, just\nway more hills!", 11, GREEN, "bold"),
            ])

        # ── 3D surface ──
        ax = fig.add_axes([0.34, 0.04, 0.62, 0.80], projection="3d")

        if "surface" in phases_done:
            ax.plot_surface(X, Y, Z, cmap="coolwarm", alpha=0.7,
                            edgecolor="none")
            ax.set_xlabel("Weight 1", fontsize=10, color=SUB, labelpad=8)
            ax.set_ylabel("Weight 2", fontsize=10, color=SUB, labelpad=8)
            ax.set_zlabel("Cost", fontsize=10, color=SUB, labelpad=8)

        if "ball" in phases_done:
            bx, by = 2.0, 2.0
            bz = bx ** 2 + by ** 2
            ax.scatter([bx], [by], [bz], color=ACCENT2, s=200, zorder=10,
                       depthshade=False)
            ax.text(bx, by, bz + 2.5, "Start here\n(high cost!)",
                    fontsize=11, color=ACCENT2, ha="center", fontweight="bold")

        if "arrow" in phases_done:
            ax.quiver(2.0, 2.0, 8.5, -1.5, -1.5, -5.5,
                      color=GREEN, arrow_length_ratio=0.15, lw=2.5)
            ax.text(0.5, 0.5, 2, "Go downhill!",
                    fontsize=12, color=GREEN, ha="center", fontweight="bold")

        if "reality" in phases_done:
            # Add dimension callout on the 3D plot
            ax.text2D(0.50, 0.02,
                      "Real: 784 x 128 + 128 x 64 + 64 x 10 = 109,386 weights",
                      fontsize=11, color=PURPLE, ha="center",
                      fontweight="bold", transform=ax.transAxes,
                      bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                                edgecolor=PURPLE, alpha=0.9))

        ax.view_init(elev=30, azim=-60)

        # ── Bottom note ──
        fig.text(0.50, 0.01,
                 "This shows only 2 weights — a simplified picture of a much higher-dimensional space",
                 fontsize=11, color=SUB, ha="center", style="italic",
                 alpha=0.7)

        frames.append(fig_to_pil(fig))
        durs.append(2500)

    save_gif(frames, durs, "cost_landscape.gif")


# ── Entry point ─────────────────────────────────────────────────────
if __name__ == "__main__":
    print("Generating cost landscape slide...")
    make_cost_landscape()
    print("Done.")
