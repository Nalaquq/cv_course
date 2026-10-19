"""
Generate slides + GIFs explaining Nearest Neighbor vs k-NN classification.

Slides:
  1. PNG  — What is Nearest Neighbor? (1-NN concept)
  2. GIF  — 1-NN in action: classify a query by its single closest neighbor
  3. GIF  — k-NN in action: classify by majority vote of k neighbors
  4. GIF  — Why k matters: different k values change the prediction
  5. GIF  — Decision boundaries: 1-NN is jagged, k-NN is smooth
  6. PNG  — Summary: 1-NN vs k-NN trade-offs
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, FancyArrowPatch
from matplotlib.lines import Line2D
from PIL import Image

# ── Paths ────────────────────────────────────────────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(SCRIPT_DIR, "demo_photos")
os.makedirs(OUT_DIR, exist_ok=True)

# ── Style (matches course slides) ────────────────────────────────────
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

# Class colours
CLASS_A_COLOR = ACCENT       # blue  = Class A
CLASS_B_COLOR = ACCENT2      # red   = Class B
QUERY_COLOR = ORANGE         # orange = query point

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
    """Draw a left-side info panel with text lines."""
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


# ── Synthetic data ───────────────────────────────────────────────────
np.random.seed(42)

# Class A: cluster around (3, 7) and (7, 3)
cA1 = np.random.randn(12, 2) * 0.9 + [3, 7]
cA2 = np.random.randn(10, 2) * 0.8 + [7, 3]
class_a = np.vstack([cA1, cA2])

# Class B: cluster around (7, 7) and (3, 3)
cB1 = np.random.randn(12, 2) * 0.9 + [7, 7]
cB2 = np.random.randn(10, 2) * 0.8 + [3, 3]
class_b = np.vstack([cB1, cB2])

# Query point placed in an interesting spot — near the boundary
QUERY = np.array([5.0, 5.2])

# Precompute distances from query to all points
all_pts = np.vstack([class_a, class_b])
all_labels = np.array([0] * len(class_a) + [1] * len(class_b))
dists = np.sqrt(np.sum((all_pts - QUERY) ** 2, axis=1))
sorted_idx = np.argsort(dists)


# =====================================================================
# SLIDE 1 — PNG: What is Nearest Neighbor?
# =====================================================================
def make_slide1():
    fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

    fig.text(0.5, 0.95, "Nearest Neighbor Classification",
             fontsize=30, fontweight="bold", color=TEXT, ha="center")
    fig.text(0.5, 0.895,
             "The simplest classifier: assign the label of the closest training point",
             fontsize=16, color=SUB, ha="center", style="italic")

    info = [
        (9.3, "Core Idea", 17, ACCENT, "bold"),
        (8.3, "Given a new point,", 13, TEXT, "normal"),
        (7.6, "find the training point", 13, TEXT, "normal"),
        (6.9, "closest to it.", 13, TEXT, "normal"),
        (5.7, "Assign the same label", 13, GREEN, "bold"),
        (5.0, "as that neighbor.", 13, GREEN, "bold"),
        (3.8, "Also called:", 14, ACCENT2, "bold"),
        (3.0, "1-NN", 16, ACCENT2, "bold"),
        (2.0, "No training step!", 13, PURPLE, "bold"),
        (1.2, "Just store the data", 13, PURPLE, "normal"),
        (0.5, "and look up at test time.", 13, PURPLE, "normal"),
    ]
    draw_info_panel(fig, info)

    # Right side: simple diagram
    ax = fig.add_axes([0.36, 0.08, 0.60, 0.76])
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.set_aspect("equal")
    ax.grid(True, color=GRID_COLOR, ls="--", lw=0.5, alpha=0.5)
    ax.set_xlabel("Feature 1", fontsize=12, color=SUB)
    ax.set_ylabel("Feature 2", fontsize=12, color=SUB)

    # Plot training data
    ax.scatter(class_a[:, 0], class_a[:, 1], c=CLASS_A_COLOR, s=80,
               zorder=3, label="Class A", edgecolors="white", linewidths=0.5)
    ax.scatter(class_b[:, 0], class_b[:, 1], c=CLASS_B_COLOR, s=80,
               zorder=3, label="Class B", edgecolors="white", linewidths=0.5)

    # Query point
    ax.scatter(*QUERY, c=QUERY_COLOR, s=200, marker="*", zorder=5,
               edgecolors="black", linewidths=1.0, label="Query ?")

    # Nearest neighbor line
    nn_idx = sorted_idx[0]
    nn_pt = all_pts[nn_idx]
    nn_label = all_labels[nn_idx]
    nn_color = CLASS_A_COLOR if nn_label == 0 else CLASS_B_COLOR
    nn_name = "A" if nn_label == 0 else "B"

    ax.plot([QUERY[0], nn_pt[0]], [QUERY[1], nn_pt[1]],
            color=nn_color, ls="--", lw=2, zorder=4)
    ax.scatter(nn_pt[0], nn_pt[1], s=200, facecolors="none",
               edgecolors=nn_color, linewidths=3, zorder=6)

    ax.text(QUERY[0] + 0.3, QUERY[1] - 0.6,
            f"Predicted: Class {nn_name}",
            fontsize=14, color=nn_color, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                      edgecolor=nn_color, alpha=0.9))

    ax.legend(loc="upper left", fontsize=11, framealpha=0.9)
    save_png(fig, "knn_slide01_nearest_neighbor.png")


# =====================================================================
# SLIDE 2 — GIF: 1-NN in action (animated search)
# =====================================================================
def make_slide2():
    phases = [
        ("show_data", 6),
        ("show_query", 4),
        ("search", 12),
        ("found", 8),
    ]

    frames = []
    durations = []
    phases_done = set()

    for phase_name, n_frames in phases:
        for fi in range(n_frames):
            t = fi / max(n_frames - 1, 1)
            fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

            fig.text(0.5, 0.95, "1-NN: Finding the Nearest Neighbor",
                     fontsize=30, fontweight="bold", color=TEXT, ha="center")
            fig.text(0.5, 0.895,
                     "Measure distance to every training point, pick the closest",
                     fontsize=16, color=SUB, ha="center", style="italic")

            # Info panel
            info = [
                (9.3, "Algorithm", 17, ACCENT, "bold"),
                (8.3, "1. Receive query point", 13, TEXT, "normal"),
                (7.4, "2. Compute distance to", 13, TEXT, "normal"),
                (6.7, "   every training point", 13, TEXT, "normal"),
                (5.7, "3. Find the closest one", 13, TEXT, "normal"),
                (4.7, "4. Return its label", 13, GREEN, "bold"),
                (3.3, "Distance metric:", 14, ACCENT2, "bold"),
                (2.4, "Euclidean (L2)", 13, ACCENT2, "normal"),
                (1.2, r"$d = \sqrt{\sum (x_i - y_i)^2}$", 16, TEXT, "normal"),
            ]
            draw_info_panel(fig, info)

            ax = fig.add_axes([0.36, 0.08, 0.60, 0.76])
            ax.set_xlim(0, 10)
            ax.set_ylim(0, 10)
            ax.set_aspect("equal")
            ax.grid(True, color=GRID_COLOR, ls="--", lw=0.5, alpha=0.5)
            ax.set_xlabel("Feature 1", fontsize=12, color=SUB)
            ax.set_ylabel("Feature 2", fontsize=12, color=SUB)

            # Training data
            alpha_data = 1.0
            if phase_name == "show_data" and "show_data" not in phases_done:
                alpha_data = min(1.0, t * 2)
            ax.scatter(class_a[:, 0], class_a[:, 1], c=CLASS_A_COLOR, s=80,
                       zorder=3, alpha=alpha_data, edgecolors="white", linewidths=0.5)
            ax.scatter(class_b[:, 0], class_b[:, 1], c=CLASS_B_COLOR, s=80,
                       zorder=3, alpha=alpha_data, edgecolors="white", linewidths=0.5)

            # Query point
            if phase_name != "show_data" or "show_data" in phases_done:
                alpha_q = 1.0
                if phase_name == "show_query" and "show_query" not in phases_done:
                    alpha_q = min(1.0, t * 2)
                ax.scatter(*QUERY, c=QUERY_COLOR, s=250, marker="*", zorder=5,
                           edgecolors="black", linewidths=1.0, alpha=alpha_q)
                ax.text(QUERY[0] + 0.35, QUERY[1] + 0.35, "?",
                        fontsize=18, color=QUERY_COLOR, fontweight="bold",
                        alpha=alpha_q)

            # Search animation: growing circle
            if phase_name == "search":
                max_dist = dists[sorted_idx[0]] * 1.1
                # Show expanding radius
                radius = max_dist * 2.5 * t  # overshoot then shrink
                if t > 0.7:
                    # Shrink to exact nearest
                    shrink_t = (t - 0.7) / 0.3
                    radius = max_dist * 2.5 * 0.7 * (1 - shrink_t) + max_dist * shrink_t
                circle = plt.Circle(QUERY, radius, fill=False,
                                    edgecolor=ORANGE, lw=2, ls="--",
                                    alpha=0.7, zorder=4)
                ax.add_patch(circle)

                # Highlight points inside circle
                for idx in range(len(all_pts)):
                    if dists[idx] <= radius:
                        c = CLASS_A_COLOR if all_labels[idx] == 0 else CLASS_B_COLOR
                        ax.scatter(all_pts[idx, 0], all_pts[idx, 1],
                                   s=150, facecolors="none", edgecolors=c,
                                   linewidths=2, zorder=6, alpha=0.8)

            if "search" in phases_done:
                # Show the found nearest neighbor
                nn_idx = sorted_idx[0]
                nn_pt = all_pts[nn_idx]
                nn_label = all_labels[nn_idx]
                nn_color = CLASS_A_COLOR if nn_label == 0 else CLASS_B_COLOR
                nn_name = "A" if nn_label == 0 else "B"

                alpha_found = 1.0
                if phase_name == "found" and "found" not in phases_done:
                    alpha_found = min(1.0, t * 2)

                # Line from query to nearest
                ax.plot([QUERY[0], nn_pt[0]], [QUERY[1], nn_pt[1]],
                        color=nn_color, ls="--", lw=2.5, zorder=4,
                        alpha=alpha_found)
                # Circle the nearest
                ax.scatter(nn_pt[0], nn_pt[1], s=250, facecolors="none",
                           edgecolors=nn_color, linewidths=3, zorder=6,
                           alpha=alpha_found)
                # Distance label
                d_val = dists[nn_idx]
                mid = (QUERY + nn_pt) / 2
                ax.text(mid[0] + 0.3, mid[1] + 0.3,
                        f"d = {d_val:.2f}", fontsize=12, color=SUB,
                        alpha=alpha_found,
                        bbox=dict(boxstyle="round,pad=0.2", fc="white",
                                  ec=GRID_COLOR, alpha=0.8 * alpha_found))

                # Result label
                ax.text(QUERY[0] + 0.4, QUERY[1] - 0.7,
                        f"Predicted: Class {nn_name}",
                        fontsize=15, color=nn_color, fontweight="bold",
                        alpha=alpha_found,
                        bbox=dict(boxstyle="round,pad=0.3", fc="white",
                                  ec=nn_color, alpha=0.9 * alpha_found))

            # Legend
            legend_elements = [
                Line2D([0], [0], marker='o', color='w', markerfacecolor=CLASS_A_COLOR,
                       markersize=10, label='Class A'),
                Line2D([0], [0], marker='o', color='w', markerfacecolor=CLASS_B_COLOR,
                       markersize=10, label='Class B'),
                Line2D([0], [0], marker='*', color='w', markerfacecolor=QUERY_COLOR,
                       markersize=14, label='Query'),
            ]
            ax.legend(handles=legend_elements, loc="upper left", fontsize=11,
                      framealpha=0.9)

            frames.append(fig_to_pil(fig))
            durations.append(500)

        phases_done.add(phase_name)

    save_gif(frames, durations, "knn_slide02_1nn_search.gif")


# =====================================================================
# SLIDE 3 — GIF: k-NN in action (k=5, majority vote)
# =====================================================================
def make_slide3():
    K = 5
    k_neighbors = sorted_idx[:K]
    k_labels = all_labels[k_neighbors]
    count_a = np.sum(k_labels == 0)
    count_b = np.sum(k_labels == 1)
    winner = "A" if count_a > count_b else "B"
    winner_color = CLASS_A_COLOR if count_a > count_b else CLASS_B_COLOR

    phases = [
        ("show_data", 4),
        ("show_query", 3),
        ("find_k", 10),
        ("vote", 8),
        ("result", 6),
    ]

    frames = []
    durations = []
    phases_done = set()

    for phase_name, n_frames in phases:
        for fi in range(n_frames):
            t = fi / max(n_frames - 1, 1)
            fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

            fig.text(0.5, 0.95, "k-NN: Majority Vote of k Neighbors",
                     fontsize=30, fontweight="bold", color=TEXT, ha="center")
            fig.text(0.5, 0.895,
                     "Instead of 1 neighbor, find the k closest and let them vote",
                     fontsize=16, color=SUB, ha="center", style="italic")

            info = [
                (9.3, "Algorithm (k=5)", 17, ACCENT, "bold"),
                (8.3, "1. Receive query point", 13, TEXT, "normal"),
                (7.4, "2. Find the k=5 closest", 13, TEXT, "normal"),
                (6.7, "   training points", 13, TEXT, "normal"),
                (5.7, "3. Each neighbor votes", 13, TEXT, "normal"),
                (5.0, "   with its label", 13, TEXT, "normal"),
                (3.8, "4. Majority wins!", 14, GREEN, "bold"),
                (2.5, "Why not just 1?", 14, ACCENT2, "bold"),
                (1.6, "One noisy point can", 13, ACCENT2, "normal"),
                (0.9, "fool 1-NN. Voting is", 13, ACCENT2, "normal"),
                (0.2, "more robust.", 13, ACCENT2, "normal"),
            ]
            draw_info_panel(fig, info)

            ax = fig.add_axes([0.36, 0.08, 0.60, 0.76])
            ax.set_xlim(0, 10)
            ax.set_ylim(0, 10)
            ax.set_aspect("equal")
            ax.grid(True, color=GRID_COLOR, ls="--", lw=0.5, alpha=0.5)
            ax.set_xlabel("Feature 1", fontsize=12, color=SUB)
            ax.set_ylabel("Feature 2", fontsize=12, color=SUB)

            # Training data
            alpha_data = 1.0
            if phase_name == "show_data" and "show_data" not in phases_done:
                alpha_data = min(1.0, t * 2)
            ax.scatter(class_a[:, 0], class_a[:, 1], c=CLASS_A_COLOR, s=80,
                       zorder=3, alpha=alpha_data, edgecolors="white", linewidths=0.5)
            ax.scatter(class_b[:, 0], class_b[:, 1], c=CLASS_B_COLOR, s=80,
                       zorder=3, alpha=alpha_data, edgecolors="white", linewidths=0.5)

            # Query
            if phase_name != "show_data" or "show_data" in phases_done:
                alpha_q = 1.0
                if phase_name == "show_query" and "show_query" not in phases_done:
                    alpha_q = min(1.0, t * 2)
                ax.scatter(*QUERY, c=QUERY_COLOR, s=250, marker="*", zorder=5,
                           edgecolors="black", linewidths=1.0, alpha=alpha_q)
                ax.text(QUERY[0] + 0.35, QUERY[1] + 0.35, "?",
                        fontsize=18, color=QUERY_COLOR, fontweight="bold",
                        alpha=alpha_q)

            # Find k neighbors: expanding circle that stops at the k-th
            if phase_name == "find_k":
                k_dist = dists[sorted_idx[K - 1]]
                # Grow radius up to k-th neighbor distance
                radius = k_dist * 2.0 * t
                if t > 0.6:
                    shrink_t = (t - 0.6) / 0.4
                    radius = k_dist * 2.0 * 0.6 * (1 - shrink_t) + (k_dist + 0.15) * shrink_t

                circle = plt.Circle(QUERY, radius, fill=False,
                                    edgecolor=ORANGE, lw=2, ls="--",
                                    alpha=0.7, zorder=4)
                ax.add_patch(circle)

                # Highlight neighbors found so far
                for rank in range(K):
                    idx = sorted_idx[rank]
                    if dists[idx] <= radius:
                        c = CLASS_A_COLOR if all_labels[idx] == 0 else CLASS_B_COLOR
                        ax.scatter(all_pts[idx, 0], all_pts[idx, 1],
                                   s=180, facecolors="none", edgecolors=c,
                                   linewidths=2.5, zorder=6)
                        ax.plot([QUERY[0], all_pts[idx, 0]],
                                [QUERY[1], all_pts[idx, 1]],
                                color=c, ls=":", lw=1.5, alpha=0.5, zorder=4)

            # After finding k: show all connections and circle
            if "find_k" in phases_done:
                k_dist = dists[sorted_idx[K - 1]]
                circle = plt.Circle(QUERY, k_dist + 0.15, fill=True,
                                    facecolor=ORANGE, alpha=0.06,
                                    edgecolor=ORANGE, lw=2, ls="--",
                                    zorder=2)
                ax.add_patch(circle)

                for rank in range(K):
                    idx = sorted_idx[rank]
                    c = CLASS_A_COLOR if all_labels[idx] == 0 else CLASS_B_COLOR
                    ax.plot([QUERY[0], all_pts[idx, 0]],
                            [QUERY[1], all_pts[idx, 1]],
                            color=c, ls="--", lw=2, alpha=0.6, zorder=4)
                    ax.scatter(all_pts[idx, 0], all_pts[idx, 1],
                               s=200, facecolors="none", edgecolors=c,
                               linewidths=3, zorder=6)

            # Vote tally
            if phase_name == "vote" or "vote" in phases_done:
                alpha_v = 1.0
                if phase_name == "vote" and "vote" not in phases_done:
                    alpha_v = min(1.0, t * 2)

                # Tally box
                tally_x = 7.2
                tally_y = 9.2
                ax.text(tally_x, tally_y, "Vote Tally:", fontsize=14,
                        color=TEXT, fontweight="bold", alpha=alpha_v)
                ax.text(tally_x, tally_y - 0.7,
                        f"Class A: {count_a} vote{'s' if count_a != 1 else ''}",
                        fontsize=13, color=CLASS_A_COLOR, fontweight="bold",
                        alpha=alpha_v)
                ax.text(tally_x, tally_y - 1.3,
                        f"Class B: {count_b} vote{'s' if count_b != 1 else ''}",
                        fontsize=13, color=CLASS_B_COLOR, fontweight="bold",
                        alpha=alpha_v)

            # Result
            if "vote" in phases_done:
                alpha_r = 1.0
                if phase_name == "result" and "result" not in phases_done:
                    alpha_r = min(1.0, t * 2)
                ax.text(QUERY[0] + 0.4, QUERY[1] - 0.8,
                        f"Predicted: Class {winner}",
                        fontsize=15, color=winner_color, fontweight="bold",
                        alpha=alpha_r,
                        bbox=dict(boxstyle="round,pad=0.3", fc="white",
                                  ec=winner_color, alpha=0.9 * alpha_r))

            legend_elements = [
                Line2D([0], [0], marker='o', color='w', markerfacecolor=CLASS_A_COLOR,
                       markersize=10, label='Class A'),
                Line2D([0], [0], marker='o', color='w', markerfacecolor=CLASS_B_COLOR,
                       markersize=10, label='Class B'),
                Line2D([0], [0], marker='*', color='w', markerfacecolor=QUERY_COLOR,
                       markersize=14, label='Query'),
            ]
            ax.legend(handles=legend_elements, loc="upper left", fontsize=11,
                      framealpha=0.9)

            frames.append(fig_to_pil(fig))
            durations.append(500)

        phases_done.add(phase_name)

    save_gif(frames, durations, "knn_slide03_knn_vote.gif")


# =====================================================================
# SLIDE 4 — GIF: Why k matters (k=1 vs k=3 vs k=5 vs k=7)
# =====================================================================
def make_slide4():
    """Show the same query classified under different k values."""
    k_values = [1, 3, 5, 7]

    # Precompute results for each k
    results = []
    for k in k_values:
        k_idx = sorted_idx[:k]
        k_lab = all_labels[k_idx]
        ca = np.sum(k_lab == 0)
        cb = np.sum(k_lab == 1)
        winner = "A" if ca >= cb else "B"
        winner_col = CLASS_A_COLOR if ca >= cb else CLASS_B_COLOR
        results.append((k, ca, cb, winner, winner_col, k_idx))

    # Phases: one per k value, plus an intro and a summary
    phase_list = [("intro", 5)] + [(f"k{k}", 8) for k in k_values] + [("summary", 8)]

    frames = []
    durations = []
    phases_done = set()

    for phase_name, n_frames in phase_list:
        for fi in range(n_frames):
            t = fi / max(n_frames - 1, 1)
            fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

            fig.text(0.5, 0.95, "How Does k Change the Prediction?",
                     fontsize=30, fontweight="bold", color=TEXT, ha="center")
            fig.text(0.5, 0.895,
                     "Different k values can lead to different classifications",
                     fontsize=16, color=SUB, ha="center", style="italic")

            info = [
                (9.3, "Choosing k", 17, ACCENT, "bold"),
                (8.2, "Small k (e.g. 1):", 13, ACCENT2, "bold"),
                (7.4, "Sensitive to noise,", 13, TEXT, "normal"),
                (6.7, "complex boundaries", 13, TEXT, "normal"),
                (5.5, "Large k (e.g. 7):", 13, GREEN, "bold"),
                (4.7, "Smoother boundaries,", 13, TEXT, "normal"),
                (4.0, "less noise-sensitive", 13, TEXT, "normal"),
                (2.8, "Too large k:", 13, ACCENT2, "bold"),
                (2.0, "May wash out local", 13, TEXT, "normal"),
                (1.3, "structure entirely", 13, TEXT, "normal"),
            ]
            draw_info_panel(fig, info)

            ax = fig.add_axes([0.36, 0.08, 0.60, 0.76])
            ax.set_xlim(0, 10)
            ax.set_ylim(0, 10)
            ax.set_aspect("equal")
            ax.grid(True, color=GRID_COLOR, ls="--", lw=0.5, alpha=0.5)
            ax.set_xlabel("Feature 1", fontsize=12, color=SUB)
            ax.set_ylabel("Feature 2", fontsize=12, color=SUB)

            # Training data
            ax.scatter(class_a[:, 0], class_a[:, 1], c=CLASS_A_COLOR, s=80,
                       zorder=3, edgecolors="white", linewidths=0.5)
            ax.scatter(class_b[:, 0], class_b[:, 1], c=CLASS_B_COLOR, s=80,
                       zorder=3, edgecolors="white", linewidths=0.5)

            # Query
            ax.scatter(*QUERY, c=QUERY_COLOR, s=250, marker="*", zorder=5,
                       edgecolors="black", linewidths=1.0)

            # Show current k value
            current_k_idx = None
            for ki, k in enumerate(k_values):
                if phase_name == f"k{k}":
                    current_k_idx = ki
                    break

            # Draw connections for the active k
            if current_k_idx is not None:
                k, ca, cb, winner, winner_col, k_idx = results[current_k_idx]
                alpha_k = min(1.0, t * 2)

                k_dist = dists[sorted_idx[k - 1]]
                circle = plt.Circle(QUERY, k_dist + 0.15, fill=True,
                                    facecolor=ORANGE, alpha=0.06 * alpha_k,
                                    edgecolor=ORANGE, lw=2, ls="--",
                                    zorder=2)
                ax.add_patch(circle)

                for idx in k_idx:
                    c = CLASS_A_COLOR if all_labels[idx] == 0 else CLASS_B_COLOR
                    ax.plot([QUERY[0], all_pts[idx, 0]],
                            [QUERY[1], all_pts[idx, 1]],
                            color=c, ls="--", lw=2, alpha=0.5 * alpha_k, zorder=4)
                    ax.scatter(all_pts[idx, 0], all_pts[idx, 1],
                               s=200, facecolors="none", edgecolors=c,
                               linewidths=3, zorder=6, alpha=alpha_k)

                # K label and result
                ax.text(7.2, 9.5, f"k = {k}", fontsize=22,
                        color=ORANGE, fontweight="bold", alpha=alpha_k)
                ax.text(7.2, 8.7,
                        f"A: {ca}  |  B: {cb}",
                        fontsize=14, color=TEXT, alpha=alpha_k)
                ax.text(7.2, 8.0,
                        f"Winner: Class {winner}",
                        fontsize=15, color=winner_col, fontweight="bold",
                        alpha=alpha_k)

            # Summary phase: show all results as a table
            if phase_name == "summary":
                alpha_s = min(1.0, t * 2)
                # Table at top right
                for ri, (k, ca, cb, winner, winner_col, _) in enumerate(results):
                    y_row = 9.2 - ri * 0.8
                    ax.text(7.0, y_row,
                            f"k={k}:  A={ca}  B={cb}",
                            fontsize=13, color=TEXT, alpha=alpha_s,
                            fontfamily="monospace")
                    ax.text(9.2, y_row,
                            f"\u2192 {winner}",
                            fontsize=13, color=winner_col, fontweight="bold",
                            alpha=alpha_s)

            legend_elements = [
                Line2D([0], [0], marker='o', color='w', markerfacecolor=CLASS_A_COLOR,
                       markersize=10, label='Class A'),
                Line2D([0], [0], marker='o', color='w', markerfacecolor=CLASS_B_COLOR,
                       markersize=10, label='Class B'),
                Line2D([0], [0], marker='*', color='w', markerfacecolor=QUERY_COLOR,
                       markersize=14, label='Query'),
            ]
            ax.legend(handles=legend_elements, loc="lower left", fontsize=11,
                      framealpha=0.9)

            frames.append(fig_to_pil(fig))
            durations.append(500)

        phases_done.add(phase_name)

    save_gif(frames, durations, "knn_slide04_k_comparison.gif")


# =====================================================================
# SLIDE 5 — GIF: Decision boundaries (1-NN jagged vs k-NN smooth)
# =====================================================================
def make_slide5():
    """Side-by-side decision boundaries for k=1 and k=7."""

    # Build a grid for classification
    grid_res = 120
    xx, yy = np.meshgrid(np.linspace(0, 10, grid_res),
                          np.linspace(0, 10, grid_res))
    grid_pts = np.c_[xx.ravel(), yy.ravel()]

    def knn_predict(grid, k):
        preds = np.zeros(len(grid), dtype=int)
        for i, pt in enumerate(grid):
            d = np.sqrt(np.sum((all_pts - pt) ** 2, axis=1))
            idx = np.argsort(d)[:k]
            labels = all_labels[idx]
            preds[i] = 0 if np.sum(labels == 0) >= np.sum(labels == 1) else 1
        return preds.reshape(xx.shape)

    pred_1 = knn_predict(grid_pts, 1)
    pred_7 = knn_predict(grid_pts, 7)

    phases = [
        ("show_1nn", 10),
        ("show_knn", 10),
        ("both", 8),
    ]

    frames = []
    durations = []
    phases_done = set()

    for phase_name, n_frames in phases:
        for fi in range(n_frames):
            t = fi / max(n_frames - 1, 1)
            fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

            fig.text(0.5, 0.95, "Decision Boundaries: 1-NN vs k-NN",
                     fontsize=30, fontweight="bold", color=TEXT, ha="center")
            fig.text(0.5, 0.895,
                     "Higher k produces smoother, more generalizable boundaries",
                     fontsize=16, color=SUB, ha="center", style="italic")

            if phase_name in ("show_1nn", "show_knn") and phase_name not in phases_done:
                # Single large plot
                ax = fig.add_axes([0.08, 0.08, 0.84, 0.76])
                ax.set_xlim(0, 10)
                ax.set_ylim(0, 10)
                ax.set_aspect("equal")
                ax.grid(True, color=GRID_COLOR, ls="--", lw=0.5, alpha=0.3)

                alpha_bg = min(1.0, t * 2)
                if phase_name == "show_1nn":
                    pred = pred_1
                    title = "1-NN (k = 1) — Jagged Boundaries"
                else:
                    pred = pred_7
                    title = "k-NN (k = 7) — Smooth Boundaries"

                ax.set_title(title, fontsize=20, fontweight="bold",
                             color=ACCENT, pad=10)

                # Coloured regions
                from matplotlib.colors import ListedColormap
                cmap_bg = ListedColormap([CLASS_A_COLOR + "22", CLASS_B_COLOR + "22"])
                ax.contourf(xx, yy, pred, levels=[-0.5, 0.5, 1.5],
                            cmap=cmap_bg, alpha=alpha_bg, zorder=1)
                ax.contour(xx, yy, pred, levels=[0.5],
                           colors=[TEXT], linewidths=2, alpha=alpha_bg, zorder=2)

                ax.scatter(class_a[:, 0], class_a[:, 1], c=CLASS_A_COLOR, s=60,
                           zorder=3, edgecolors="white", linewidths=0.5)
                ax.scatter(class_b[:, 0], class_b[:, 1], c=CLASS_B_COLOR, s=60,
                           zorder=3, edgecolors="white", linewidths=0.5)
            else:
                # Side-by-side
                alpha_both = 1.0
                if phase_name == "both" and "both" not in phases_done:
                    alpha_both = min(1.0, t * 2)

                for pi, (pred, k_label) in enumerate([(pred_1, "1-NN (k=1)"),
                                                       (pred_7, "k-NN (k=7)")]):
                    x0 = 0.06 + pi * 0.48
                    ax = fig.add_axes([x0, 0.08, 0.42, 0.76])
                    ax.set_xlim(0, 10)
                    ax.set_ylim(0, 10)
                    ax.set_aspect("equal")
                    ax.grid(True, color=GRID_COLOR, ls="--", lw=0.5, alpha=0.3)
                    ax.set_title(k_label, fontsize=18, fontweight="bold",
                                 color=ACCENT if pi == 0 else GREEN, pad=8)

                    from matplotlib.colors import ListedColormap
                    cmap_bg = ListedColormap([CLASS_A_COLOR + "22", CLASS_B_COLOR + "22"])
                    ax.contourf(xx, yy, pred, levels=[-0.5, 0.5, 1.5],
                                cmap=cmap_bg, alpha=alpha_both, zorder=1)
                    ax.contour(xx, yy, pred, levels=[0.5],
                               colors=[TEXT], linewidths=2,
                               alpha=alpha_both, zorder=2)

                    ax.scatter(class_a[:, 0], class_a[:, 1], c=CLASS_A_COLOR, s=40,
                               zorder=3, edgecolors="white", linewidths=0.5)
                    ax.scatter(class_b[:, 0], class_b[:, 1], c=CLASS_B_COLOR, s=40,
                               zorder=3, edgecolors="white", linewidths=0.5)

                # Annotations below
                fig.text(0.27, 0.03, "Noisy, overfits to individual points",
                         fontsize=13, color=ACCENT2, ha="center",
                         fontweight="bold", alpha=alpha_both)
                fig.text(0.73, 0.03, "Smoother, more robust to noise",
                         fontsize=13, color=GREEN, ha="center",
                         fontweight="bold", alpha=alpha_both)

            frames.append(fig_to_pil(fig))
            durations.append(500)

        phases_done.add(phase_name)

    save_gif(frames, durations, "knn_slide05_decision_boundaries.gif")


# =====================================================================
# SLIDE 6 — PNG: Summary comparison
# =====================================================================
def make_slide6():
    fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

    fig.text(0.5, 0.95, "1-NN vs k-NN: Summary",
             fontsize=30, fontweight="bold", color=TEXT, ha="center")
    fig.text(0.5, 0.895,
             "Choosing k is a bias-variance trade-off",
             fontsize=16, color=SUB, ha="center", style="italic")

    # Two panels side by side
    # Left: 1-NN
    ax_l = fig.add_axes([0.04, 0.08, 0.43, 0.74])
    ax_l.set_xlim(0, 10)
    ax_l.set_ylim(0, 10)
    ax_l.axis("off")
    bg_l = FancyBboxPatch((0.1, 0.1), 9.8, 9.8,
                           boxstyle="round,pad=0.4",
                           facecolor=PANEL_BG, edgecolor=ACCENT, lw=2)
    ax_l.add_patch(bg_l)

    left_lines = [
        (9.2, "1-NN", 22, ACCENT, "bold"),
        (8.1, "k = 1", 16, ACCENT, "normal"),
        (6.8, "Just use the single", 14, TEXT, "normal"),
        (6.1, "closest neighbor", 14, TEXT, "normal"),
        (4.8, "Pros:", 15, GREEN, "bold"),
        (4.0, "Simple, fast lookup", 13, TEXT, "normal"),
        (3.3, "Captures local detail", 13, TEXT, "normal"),
        (2.0, "Cons:", 15, ACCENT2, "bold"),
        (1.2, "Noisy, jagged boundaries", 13, TEXT, "normal"),
        (0.5, "Overfits easily", 13, TEXT, "normal"),
    ]
    for yp, txt, fs, col, fw in left_lines:
        ax_l.text(5, yp, txt, fontsize=fs, color=col, ha="center",
                  fontweight=fw)

    # Right: k-NN
    ax_r = fig.add_axes([0.53, 0.08, 0.43, 0.74])
    ax_r.set_xlim(0, 10)
    ax_r.set_ylim(0, 10)
    ax_r.axis("off")
    bg_r = FancyBboxPatch((0.1, 0.1), 9.8, 9.8,
                           boxstyle="round,pad=0.4",
                           facecolor=PANEL_BG, edgecolor=GREEN, lw=2)
    ax_r.add_patch(bg_r)

    right_lines = [
        (9.2, "k-NN", 22, GREEN, "bold"),
        (8.1, "k = 3, 5, 7, ...", 16, GREEN, "normal"),
        (6.8, "Majority vote of the", 14, TEXT, "normal"),
        (6.1, "k closest neighbors", 14, TEXT, "normal"),
        (4.8, "Pros:", 15, GREEN, "bold"),
        (4.0, "Robust to noise", 13, TEXT, "normal"),
        (3.3, "Smoother boundaries", 13, TEXT, "normal"),
        (2.0, "Cons:", 15, ACCENT2, "bold"),
        (1.2, "Must choose k", 13, TEXT, "normal"),
        (0.5, "Slower for large datasets", 13, TEXT, "normal"),
    ]
    for yp, txt, fs, col, fw in right_lines:
        ax_r.text(5, yp, txt, fontsize=fs, color=col, ha="center",
                  fontweight=fw)

    # Bottom bar
    fig.text(0.5, 0.02,
             "Rule of thumb: start with k = \u221aN (where N = number of training points), "
             "then tune via cross-validation",
             fontsize=13, color=PURPLE, ha="center", fontweight="bold")

    save_png(fig, "knn_slide06_summary.png")


# =====================================================================
# Main
# =====================================================================
if __name__ == "__main__":
    print("Generating k-NN explainer slides...")
    print("\n[Slide 1] Nearest Neighbor concept (PNG)")
    make_slide1()
    print("\n[Slide 2] 1-NN search animation (GIF)")
    make_slide2()
    print("\n[Slide 3] k-NN majority vote (GIF)")
    make_slide3()
    print("\n[Slide 4] k comparison (GIF)")
    make_slide4()
    print("\n[Slide 5] Decision boundaries (GIF)")
    make_slide5()
    print("\n[Slide 6] Summary (PNG)")
    make_slide6()
    print("\nDone!")
