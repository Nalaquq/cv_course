"""
Generate slides + GIFs explaining Random Forest.

Slides:
  1. PNG  — Why one tree isn't enough (variance problem)
  2. GIF  — Bagging: training on random subsets
  3. GIF  — Random feature selection at each split
  4. GIF  — Combining predictions: ensemble vote/average
  5. GIF  — Single tree vs forest decision boundaries
  6. PNG  — Summary
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.lines import Line2D
from matplotlib.colors import ListedColormap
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

CLASS_A_COLOR = ACCENT
CLASS_B_COLOR = ACCENT2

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


# ── Synthetic data ───────────────────────────────────────────────────
np.random.seed(42)
cA1 = np.random.randn(20, 2) * 0.8 + [3, 7]
cA2 = np.random.randn(15, 2) * 0.7 + [7, 3]
class_a = np.vstack([cA1, cA2])

cB1 = np.random.randn(20, 2) * 0.8 + [7, 7]
cB2 = np.random.randn(15, 2) * 0.7 + [3, 3]
class_b = np.vstack([cB1, cB2])

all_pts = np.vstack([class_a, class_b])
all_labels = np.array([0] * len(class_a) + [1] * len(class_b))


# ── Simple tree for visualization ────────────────────────────────────
def gini(labels):
    if len(labels) == 0:
        return 0.0
    p = np.mean(labels == 0)
    return 1 - p**2 - (1 - p)**2


def build_tree(X, y, max_depth=3, depth=0, feature_subset=None):
    node = {"pred": 0 if np.mean(y == 0) >= 0.5 else 1, "n": len(y)}
    if depth >= max_depth or len(y) < 4 or gini(y) < 0.05:
        return node
    features = feature_subset if feature_subset is not None else range(X.shape[1])
    best_g, best_f, best_t = 999, 0, 0
    for f in features:
        for t in np.percentile(X[:, f], np.linspace(10, 90, 15)):
            left, right = y[X[:, f] <= t], y[X[:, f] > t]
            if len(left) == 0 or len(right) == 0:
                continue
            g = (len(left) * gini(left) + len(right) * gini(right)) / len(y)
            if g < best_g:
                best_g, best_f, best_t = g, f, t
    if best_g >= gini(y):
        return node
    node["f"], node["t"] = best_f, best_t
    mask = X[:, best_f] <= best_t
    node["left"] = build_tree(X[mask], y[mask], max_depth, depth + 1, feature_subset)
    node["right"] = build_tree(X[~mask], y[~mask], max_depth, depth + 1, feature_subset)
    return node


def predict(node, X):
    if "f" not in node:
        return np.full(len(X), node["pred"])
    preds = np.zeros(len(X), dtype=int)
    mask = X[:, node["f"]] <= node["t"]
    preds[mask] = predict(node["left"], X[mask])
    preds[~mask] = predict(node["right"], X[~mask])
    return preds


# =====================================================================
# SLIDE 1 — PNG: Why one tree isn't enough
# =====================================================================
def make_slide1():
    fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

    fig.text(0.5, 0.95, "The Problem with a Single Decision Tree",
             fontsize=30, fontweight="bold", color=TEXT, ha="center")
    fig.text(0.5, 0.895,
             "Small changes in the data can produce a completely different tree",
             fontsize=16, color=SUB, ha="center", style="italic")

    info = [
        (9.3, "High Variance", 17, ACCENT, "bold"),
        (8.2, "A single tree is", 13, TEXT, "normal"),
        (7.4, "unstable: remove a", 13, TEXT, "normal"),
        (6.7, "few points and the", 13, TEXT, "normal"),
        (6.0, "whole structure changes.", 13, TEXT, "normal"),
        (4.6, "The fix?", 15, GREEN, "bold"),
        (3.6, "Train many trees on", 13, GREEN, "normal"),
        (2.9, "different data subsets", 13, GREEN, "normal"),
        (2.2, "and combine them.", 13, GREEN, "normal"),
        (0.8, "This is a Random Forest.", 14, PURPLE, "bold"),
    ]
    draw_info_panel(fig, info)

    # Show 3 different trees from 3 data subsets
    grid_res = 80
    xx, yy = np.meshgrid(np.linspace(0, 10, grid_res),
                          np.linspace(0, 10, grid_res))
    grid_pts = np.c_[xx.ravel(), yy.ravel()]
    cmap_bg = ListedColormap([CLASS_A_COLOR + "22", CLASS_B_COLOR + "22"])

    for pi in range(3):
        np.random.seed(pi + 10)
        idx = np.random.choice(len(all_pts), size=len(all_pts), replace=True)
        subset_X = all_pts[idx]
        subset_y = all_labels[idx]
        tree = build_tree(subset_X, subset_y, max_depth=3)
        preds = predict(tree, grid_pts).reshape(xx.shape)

        x0 = 0.35 + pi * 0.215
        ax = fig.add_axes([x0, 0.08, 0.20, 0.70])
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"Tree {pi + 1}\n(different subset)", fontsize=11,
                     color=ACCENT if pi == 0 else ACCENT2 if pi == 1 else GREEN,
                     fontweight="bold", pad=5)

        ax.contourf(xx, yy, preds, levels=[-0.5, 0.5, 1.5],
                    cmap=cmap_bg, zorder=1)
        ax.contour(xx, yy, preds, levels=[0.5],
                   colors=[TEXT], linewidths=1.5, zorder=2)
        ax.scatter(class_a[:, 0], class_a[:, 1], c=CLASS_A_COLOR, s=20,
                   zorder=3, edgecolors="white", linewidths=0.3)
        ax.scatter(class_b[:, 0], class_b[:, 1], c=CLASS_B_COLOR, s=20,
                   zorder=3, edgecolors="white", linewidths=0.3)

    fig.text(0.65, 0.02,
             "Each tree sees a slightly different world \u2192 each draws different boundaries",
             fontsize=13, color=PURPLE, ha="center", fontweight="bold")

    save_png(fig, "rf_slide01_variance_problem.png")


# =====================================================================
# SLIDE 2 — GIF: Bagging
# =====================================================================
def make_slide2():
    phases = [
        ("original", 6),
        ("sample1", 8),
        ("sample2", 8),
        ("sample3", 8),
        ("all_bags", 6),
    ]

    n_total = len(all_pts)
    np.random.seed(42)
    bags = [np.random.choice(n_total, size=n_total, replace=True) for _ in range(3)]

    frames, durations, phases_done = [], [], set()

    for phase_name, n_frames in phases:
        for fi in range(n_frames):
            t = fi / max(n_frames - 1, 1)
            fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

            fig.text(0.5, 0.95, "Bagging: Bootstrap Aggregating",
                     fontsize=30, fontweight="bold", color=TEXT, ha="center")
            fig.text(0.5, 0.895,
                     "Randomly sample (with replacement) to create diverse training sets",
                     fontsize=16, color=SUB, ha="center", style="italic")

            info = [
                (9.3, "Bagging", 17, ACCENT, "bold"),
                (8.2, "1. Take the original", 13, TEXT, "normal"),
                (7.4, "   training data (N points)", 13, TEXT, "normal"),
                (6.3, "2. Randomly draw N points", 13, TEXT, "normal"),
                (5.6, "   with replacement", 13, TEXT, "normal"),
                (4.5, "3. Some points appear", 13, ORANGE, "bold"),
                (3.8, "   multiple times, some", 13, ORANGE, "normal"),
                (3.1, "   are left out", 13, ORANGE, "normal"),
                (1.9, "4. Repeat to create", 13, GREEN, "bold"),
                (1.2, "   many bootstrap samples", 13, GREEN, "normal"),
            ]
            draw_info_panel(fig, info)

            if phase_name == "original" or (phase_name == "all_bags" and "original" in phases_done):
                if phase_name != "all_bags":
                    ax = fig.add_axes([0.36, 0.08, 0.60, 0.76])
                    ax.set_xlim(0, 10)
                    ax.set_ylim(0, 10)
                    ax.set_aspect("equal")
                    ax.grid(True, color=GRID_COLOR, ls="--", lw=0.5, alpha=0.5)
                    ax.set_title("Original Dataset", fontsize=18, color=ACCENT,
                                 fontweight="bold", pad=10)
                    ax.set_xlabel("Feature 1", fontsize=12, color=SUB)
                    ax.set_ylabel("Feature 2", fontsize=12, color=SUB)

                    alpha_d = min(1.0, t * 2) if phase_name == "original" and "original" not in phases_done else 1.0
                    ax.scatter(class_a[:, 0], class_a[:, 1], c=CLASS_A_COLOR, s=80,
                               zorder=3, alpha=alpha_d, edgecolors="white", linewidths=0.5)
                    ax.scatter(class_b[:, 0], class_b[:, 1], c=CLASS_B_COLOR, s=80,
                               zorder=3, alpha=alpha_d, edgecolors="white", linewidths=0.5)

                    ax.text(5, 0.5, f"N = {n_total} points", fontsize=14,
                            ha="center", color=TEXT, fontweight="bold",
                            bbox=dict(boxstyle="round,pad=0.3", fc=PANEL_BG, ec=ACCENT))

            # Show individual bootstrap samples
            for si in range(3):
                sample_phase = f"sample{si + 1}"
                if phase_name == sample_phase or (sample_phase in phases_done and phase_name != "all_bags"):
                    if phase_name == sample_phase:
                        ax = fig.add_axes([0.36, 0.08, 0.60, 0.76])
                        ax.set_xlim(0, 10)
                        ax.set_ylim(0, 10)
                        ax.set_aspect("equal")
                        ax.grid(True, color=GRID_COLOR, ls="--", lw=0.5, alpha=0.5)
                        ax.set_xlabel("Feature 1", fontsize=12, color=SUB)
                        ax.set_ylabel("Feature 2", fontsize=12, color=SUB)

                        colors = [ACCENT, GREEN, ORANGE]
                        ax.set_title(f"Bootstrap Sample {si + 1}", fontsize=18,
                                     color=colors[si], fontweight="bold", pad=10)

                        alpha_s = min(1.0, t * 2) if sample_phase not in phases_done else 1.0
                        bag = bags[si]
                        bag_pts = all_pts[bag]
                        bag_labels = all_labels[bag]

                        # Count duplicates
                        unique, counts = np.unique(bag, return_counts=True)
                        for idx, count in zip(unique, counts):
                            c = CLASS_A_COLOR if all_labels[idx] == 0 else CLASS_B_COLOR
                            size = 60 + count * 40
                            ax.scatter(all_pts[idx, 0], all_pts[idx, 1], c=c,
                                       s=size, zorder=3, alpha=alpha_s,
                                       edgecolors="white", linewidths=0.5)
                            if count > 1:
                                ax.text(all_pts[idx, 0] + 0.15, all_pts[idx, 1] + 0.15,
                                        f"\u00d7{count}", fontsize=8, color=SUB,
                                        alpha=alpha_s)

                        # Show which points are missing
                        missing = set(range(n_total)) - set(bag)
                        n_missing = len(missing)
                        ax.text(5, 0.5,
                                f"N = {n_total} drawn  |  {n_missing} unique missing (~37%)",
                                fontsize=12, ha="center", color=TEXT,
                                bbox=dict(boxstyle="round,pad=0.3", fc=PANEL_BG, ec=colors[si]))

            # Show all 3 bags side by side
            if phase_name == "all_bags":
                alpha_a = min(1.0, t * 2) if "all_bags" not in phases_done else 1.0
                colors = [ACCENT, GREEN, ORANGE]
                for si in range(3):
                    x0 = 0.35 + si * 0.215
                    ax = fig.add_axes([x0, 0.08, 0.20, 0.70])
                    ax.set_xlim(0, 10)
                    ax.set_ylim(0, 10)
                    ax.set_aspect("equal")
                    ax.set_xticks([])
                    ax.set_yticks([])
                    ax.set_title(f"Sample {si + 1}", fontsize=12,
                                 color=colors[si], fontweight="bold", pad=5)

                    bag = bags[si]
                    unique, counts = np.unique(bag, return_counts=True)
                    for idx, count in zip(unique, counts):
                        c = CLASS_A_COLOR if all_labels[idx] == 0 else CLASS_B_COLOR
                        size = 30 + count * 20
                        ax.scatter(all_pts[idx, 0], all_pts[idx, 1], c=c,
                                   s=size, zorder=3, alpha=alpha_a,
                                   edgecolors="white", linewidths=0.3)

                fig.text(0.65, 0.02,
                         "Each sample is different \u2192 each tree learns something different",
                         fontsize=13, color=PURPLE, ha="center", fontweight="bold",
                         alpha=alpha_a)

            frames.append(fig_to_pil(fig))
            durations.append(500)
        phases_done.add(phase_name)

    save_gif(frames, durations, "rf_slide02_bagging.gif")


# =====================================================================
# SLIDE 3 — GIF: Random feature selection
# =====================================================================
def make_slide3():
    phases = [
        ("all_features", 6),
        ("random_select", 10),
        ("why", 8),
    ]

    frames, durations, phases_done = [], [], set()
    feature_names = ["$x_1$ (width)", "$x_2$ (height)", "$x_3$ (color)",
                     "$x_4$ (texture)", "$x_5$ (shape)", "$x_6$ (edge)"]

    # Predefined random subsets for 3 splits
    np.random.seed(42)
    subsets = [np.random.choice(6, size=3, replace=False) for _ in range(3)]

    for phase_name, n_frames in phases:
        for fi in range(n_frames):
            t = fi / max(n_frames - 1, 1)
            fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

            fig.text(0.5, 0.95, "Random Feature Selection",
                     fontsize=30, fontweight="bold", color=TEXT, ha="center")
            fig.text(0.5, 0.895,
                     "At each split, only consider a random subset of features",
                     fontsize=16, color=SUB, ha="center", style="italic")

            info = [
                (9.3, "Feature Randomness", 17, ACCENT, "bold"),
                (8.1, "Normal tree: considers", 13, TEXT, "normal"),
                (7.3, "ALL features at each split", 13, TEXT, "normal"),
                (6.1, "Random Forest:", 14, GREEN, "bold"),
                (5.3, "Only considers a random", 13, GREEN, "normal"),
                (4.6, "subset of features", 13, GREEN, "normal"),
                (3.3, "Typically:", 14, ORANGE, "bold"),
                (2.5, r"$\sqrt{p}$ features for", 13, ORANGE, "normal"),
                (1.8, "classification (p = total)", 13, ORANGE, "normal"),
                (0.7, "Decorrelates the trees!", 13, PURPLE, "bold"),
            ]
            draw_info_panel(fig, info)

            ax = fig.add_axes([0.36, 0.06, 0.58, 0.78])
            ax.set_xlim(0, 10)
            ax.set_ylim(0, 10)
            ax.axis("off")

            # Draw feature boxes
            if phase_name == "all_features" or "all_features" in phases_done:
                alpha_f = min(1.0, t * 2) if phase_name == "all_features" and "all_features" not in phases_done else 1.0

                ax.text(5, 9.5, "All 6 Features Available", fontsize=16,
                        ha="center", color=TEXT, fontweight="bold", alpha=alpha_f)

                for i, name in enumerate(feature_names):
                    col = i % 3
                    row = i // 3
                    bx = 1.5 + col * 3.0
                    by = 7.8 - row * 1.4
                    box = FancyBboxPatch((bx - 1.2, by - 0.4), 2.4, 0.8,
                                        boxstyle="round,pad=0.2",
                                        facecolor=PANEL_BG, edgecolor=ACCENT,
                                        lw=1.5, alpha=alpha_f)
                    ax.add_patch(box)
                    ax.text(bx, by, name, fontsize=12, ha="center", va="center",
                            color=TEXT, alpha=alpha_f)

            # Show random selection for 3 splits
            if phase_name == "random_select" or "random_select" in phases_done:
                alpha_r = min(1.0, t * 2) if phase_name == "random_select" and "random_select" not in phases_done else 1.0

                ax.text(5, 5.3, "At Each Split: Pick 3 Random Features",
                        fontsize=15, ha="center", color=GREEN, fontweight="bold",
                        alpha=alpha_r)

                split_colors = [ACCENT, ACCENT2, ORANGE]
                for si in range(3):
                    split_t = min(1.0, max(0, (t - si * 0.3) / 0.3)) if phase_name == "random_select" else 1.0
                    if split_t <= 0:
                        continue

                    by = 4.0 - si * 1.5
                    ax.text(0.5, by, f"Split {si + 1}:", fontsize=12,
                            color=split_colors[si], fontweight="bold",
                            alpha=alpha_r * split_t)

                    for ji, j in enumerate(subsets[si]):
                        bx = 3.0 + ji * 2.8
                        box = FancyBboxPatch((bx - 1.1, by - 0.35), 2.2, 0.7,
                                            boxstyle="round,pad=0.2",
                                            facecolor=split_colors[si] + "22",
                                            edgecolor=split_colors[si],
                                            lw=2, alpha=alpha_r * split_t)
                        ax.add_patch(box)
                        ax.text(bx, by, feature_names[j], fontsize=11,
                                ha="center", va="center", color=TEXT,
                                fontweight="bold", alpha=alpha_r * split_t)

            if phase_name == "why" or "why" in phases_done:
                alpha_w = min(1.0, t * 2) if phase_name == "why" and "why" not in phases_done else 1.0
                ax.text(5, 0.5,
                        "Different trees focus on different features \u2192 diverse ensemble",
                        fontsize=14, ha="center", color=PURPLE, fontweight="bold",
                        alpha=alpha_w,
                        bbox=dict(boxstyle="round,pad=0.4", fc=PURPLE + "11",
                                  ec=PURPLE, alpha=0.8 * alpha_w))

            frames.append(fig_to_pil(fig))
            durations.append(500)
        phases_done.add(phase_name)

    save_gif(frames, durations, "rf_slide03_feature_random.gif")


# =====================================================================
# SLIDE 4 — GIF: Combining predictions
# =====================================================================
def make_slide4():
    phases = [
        ("trees", 8),
        ("predictions", 10),
        ("vote", 10),
        ("result", 6),
    ]

    # Build 5 trees with different bootstrap samples
    np.random.seed(42)
    n_trees = 5
    trees = []
    tree_preds = []
    query = np.array([[5.0, 5.2]])

    for i in range(n_trees):
        idx = np.random.choice(len(all_pts), size=len(all_pts), replace=True)
        t = build_tree(all_pts[idx], all_labels[idx], max_depth=3)
        trees.append(t)
        tree_preds.append(predict(t, query)[0])

    count_a = sum(1 for p in tree_preds if p == 0)
    count_b = sum(1 for p in tree_preds if p == 1)
    final_pred = 0 if count_a >= count_b else 1

    frames, durations, phases_done = [], [], set()

    for phase_name, n_frames in phases:
        for fi in range(n_frames):
            t = fi / max(n_frames - 1, 1)
            fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

            fig.text(0.5, 0.95, "Combining Predictions: Majority Vote",
                     fontsize=30, fontweight="bold", color=TEXT, ha="center")
            fig.text(0.5, 0.895,
                     "Each tree votes independently, the majority wins",
                     fontsize=16, color=SUB, ha="center", style="italic")

            info = [
                (9.3, "Ensemble Voting", 17, ACCENT, "bold"),
                (8.2, "Each tree makes its", 13, TEXT, "normal"),
                (7.4, "own prediction", 13, TEXT, "normal"),
                (6.2, "Classification:", 14, GREEN, "bold"),
                (5.4, "Majority vote", 13, GREEN, "normal"),
                (4.2, "Regression:", 14, ORANGE, "bold"),
                (3.4, "Average of all trees", 13, ORANGE, "normal"),
                (2.0, "More trees = more", 13, PURPLE, "bold"),
                (1.2, "stable predictions", 13, PURPLE, "normal"),
            ]
            draw_info_panel(fig, info)

            ax = fig.add_axes([0.36, 0.06, 0.58, 0.78])
            ax.set_xlim(0, 10)
            ax.set_ylim(0, 10)
            ax.axis("off")

            tree_colors = [ACCENT, ACCENT2, GREEN, ORANGE, PURPLE]

            # Draw tree icons
            if phase_name == "trees" or "trees" in phases_done:
                alpha_t = min(1.0, t * 2) if phase_name == "trees" and "trees" not in phases_done else 1.0
                for i in range(n_trees):
                    cx = 1.0 + i * 2.0
                    cy = 8.5
                    # Simple tree icon
                    triangle_x = [cx - 0.5, cx + 0.5, cx]
                    triangle_y = [cy - 0.5, cy - 0.5, cy + 0.5]
                    ax.fill(triangle_x, triangle_y, color=tree_colors[i],
                            alpha=0.3 * alpha_t, zorder=3)
                    ax.plot(triangle_x + [triangle_x[0]],
                            triangle_y + [triangle_y[0]],
                            color=tree_colors[i], lw=2, alpha=alpha_t, zorder=4)
                    ax.plot([cx, cx], [cy - 0.5, cy - 0.9],
                            color=tree_colors[i], lw=3, alpha=alpha_t, zorder=3)
                    ax.text(cx, cy - 1.3, f"Tree {i + 1}", fontsize=10,
                            ha="center", color=tree_colors[i],
                            fontweight="bold", alpha=alpha_t)

            # Show individual predictions
            if phase_name == "predictions" or "predictions" in phases_done:
                alpha_p = min(1.0, t * 2) if phase_name == "predictions" and "predictions" not in phases_done else 1.0

                ax.text(5, 6.5, "Query point: (5.0, 5.2)", fontsize=14,
                        ha="center", color=ORANGE, fontweight="bold", alpha=alpha_p)

                for i in range(n_trees):
                    pred_t = min(1.0, max(0, (t - i * 0.15) / 0.2)) if phase_name == "predictions" else 1.0
                    if pred_t <= 0:
                        continue
                    cx = 1.0 + i * 2.0
                    pred_label = "A" if tree_preds[i] == 0 else "B"
                    pred_color = CLASS_A_COLOR if tree_preds[i] == 0 else CLASS_B_COLOR
                    ax.text(cx, 5.5, f"Class {pred_label}",
                            fontsize=13, ha="center", color=pred_color,
                            fontweight="bold", alpha=alpha_p * pred_t,
                            bbox=dict(boxstyle="round,pad=0.3", fc="white",
                                      ec=pred_color, alpha=0.8 * alpha_p * pred_t))

                    # Arrow from tree to prediction
                    ax.annotate("", xy=(cx, 5.9), xytext=(cx, 6.8),
                                arrowprops=dict(arrowstyle="->,head_width=0.15",
                                                color=SUB, lw=1.2,
                                                alpha=0.6 * alpha_p * pred_t))

            # Vote tally
            if phase_name == "vote" or "vote" in phases_done:
                alpha_v = min(1.0, t * 2) if phase_name == "vote" and "vote" not in phases_done else 1.0

                ax.text(5, 4.2, "Vote Tally", fontsize=18, ha="center",
                        color=TEXT, fontweight="bold", alpha=alpha_v)

                # Tally bars
                bar_y = 3.2
                ax.barh(bar_y + 0.4, count_a * 0.8, height=0.5,
                        left=2.5, color=CLASS_A_COLOR, alpha=0.7 * alpha_v)
                ax.text(2.3, bar_y + 0.4, f"A: {count_a}", fontsize=14,
                        ha="right", va="center", color=CLASS_A_COLOR,
                        fontweight="bold", alpha=alpha_v)

                ax.barh(bar_y - 0.4, count_b * 0.8, height=0.5,
                        left=2.5, color=CLASS_B_COLOR, alpha=0.7 * alpha_v)
                ax.text(2.3, bar_y - 0.4, f"B: {count_b}", fontsize=14,
                        ha="right", va="center", color=CLASS_B_COLOR,
                        fontweight="bold", alpha=alpha_v)

            # Final result
            if "vote" in phases_done:
                alpha_r = min(1.0, t * 2) if phase_name == "result" and "result" not in phases_done else 1.0
                winner = "A" if final_pred == 0 else "B"
                winner_color = CLASS_A_COLOR if final_pred == 0 else CLASS_B_COLOR
                ax.text(5, 1.5, f"Forest Prediction: Class {winner}",
                        fontsize=20, ha="center", color=winner_color,
                        fontweight="bold", alpha=alpha_r,
                        bbox=dict(boxstyle="round,pad=0.5", fc="white",
                                  ec=winner_color, lw=2, alpha=0.9 * alpha_r))

            frames.append(fig_to_pil(fig))
            durations.append(500)
        phases_done.add(phase_name)

    save_gif(frames, durations, "rf_slide04_ensemble_vote.gif")


# =====================================================================
# SLIDE 5 — GIF: Single tree vs forest boundaries
# =====================================================================
def make_slide5():
    grid_res = 100
    xx, yy = np.meshgrid(np.linspace(0, 10, grid_res),
                          np.linspace(0, 10, grid_res))
    grid_pts = np.c_[xx.ravel(), yy.ravel()]

    # Single tree
    single_tree = build_tree(all_pts, all_labels, max_depth=4)
    pred_single = predict(single_tree, grid_pts).reshape(xx.shape)

    # Forest (10 trees)
    np.random.seed(42)
    n_trees = 10
    forest_preds = np.zeros((len(grid_pts), n_trees))
    for i in range(n_trees):
        idx = np.random.choice(len(all_pts), size=len(all_pts), replace=True)
        t = build_tree(all_pts[idx], all_labels[idx], max_depth=3)
        forest_preds[:, i] = predict(t, grid_pts)
    pred_forest = (np.mean(forest_preds, axis=1) >= 0.5).astype(int).reshape(xx.shape)

    cmap_bg = ListedColormap([CLASS_A_COLOR + "22", CLASS_B_COLOR + "22"])

    phases = [
        ("single", 10),
        ("forest", 10),
        ("side_by_side", 8),
    ]

    frames, durations, phases_done = [], [], set()

    for phase_name, n_frames in phases:
        for fi in range(n_frames):
            t = fi / max(n_frames - 1, 1)
            fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

            fig.text(0.5, 0.95, "Single Tree vs Random Forest",
                     fontsize=30, fontweight="bold", color=TEXT, ha="center")
            fig.text(0.5, 0.895,
                     "The forest produces smoother, more robust decision boundaries",
                     fontsize=16, color=SUB, ha="center", style="italic")

            if phase_name != "side_by_side" and "side_by_side" not in phases_done:
                ax = fig.add_axes([0.08, 0.08, 0.84, 0.76])
                ax.set_xlim(0, 10)
                ax.set_ylim(0, 10)
                ax.set_aspect("equal")
                ax.grid(True, color=GRID_COLOR, ls="--", lw=0.5, alpha=0.3)

                alpha_bg = min(1.0, t * 2) if phase_name not in phases_done else 1.0

                if phase_name == "single":
                    pred = pred_single
                    title = "Single Decision Tree"
                    tc = ACCENT2
                else:
                    pred = pred_forest
                    title = "Random Forest (10 trees)"
                    tc = GREEN

                ax.set_title(title, fontsize=20, fontweight="bold", color=tc, pad=10)
                ax.contourf(xx, yy, pred, levels=[-0.5, 0.5, 1.5],
                            cmap=cmap_bg, alpha=alpha_bg, zorder=1)
                ax.contour(xx, yy, pred, levels=[0.5],
                           colors=[TEXT], linewidths=2, alpha=alpha_bg, zorder=2)
                ax.scatter(class_a[:, 0], class_a[:, 1], c=CLASS_A_COLOR, s=60,
                           zorder=3, edgecolors="white", linewidths=0.5)
                ax.scatter(class_b[:, 0], class_b[:, 1], c=CLASS_B_COLOR, s=60,
                           zorder=3, edgecolors="white", linewidths=0.5)
            else:
                alpha_both = min(1.0, t * 2) if "side_by_side" not in phases_done else 1.0
                for pi, (pred, label, tc) in enumerate([
                    (pred_single, "Single Tree", ACCENT2),
                    (pred_forest, "Random Forest (10 trees)", GREEN)
                ]):
                    x0 = 0.06 + pi * 0.48
                    ax = fig.add_axes([x0, 0.08, 0.42, 0.76])
                    ax.set_xlim(0, 10)
                    ax.set_ylim(0, 10)
                    ax.set_aspect("equal")
                    ax.grid(True, color=GRID_COLOR, ls="--", lw=0.5, alpha=0.3)
                    ax.set_title(label, fontsize=16, fontweight="bold", color=tc, pad=8)

                    ax.contourf(xx, yy, pred, levels=[-0.5, 0.5, 1.5],
                                cmap=cmap_bg, alpha=alpha_both, zorder=1)
                    ax.contour(xx, yy, pred, levels=[0.5],
                               colors=[TEXT], linewidths=2, alpha=alpha_both, zorder=2)
                    ax.scatter(class_a[:, 0], class_a[:, 1], c=CLASS_A_COLOR, s=40,
                               zorder=3, edgecolors="white", linewidths=0.5)
                    ax.scatter(class_b[:, 0], class_b[:, 1], c=CLASS_B_COLOR, s=40,
                               zorder=3, edgecolors="white", linewidths=0.5)

                fig.text(0.27, 0.03, "Jagged, high variance",
                         fontsize=13, color=ACCENT2, ha="center", fontweight="bold",
                         alpha=alpha_both)
                fig.text(0.73, 0.03, "Smooth, low variance",
                         fontsize=13, color=GREEN, ha="center", fontweight="bold",
                         alpha=alpha_both)

            frames.append(fig_to_pil(fig))
            durations.append(500)
        phases_done.add(phase_name)

    save_gif(frames, durations, "rf_slide05_boundaries.gif")


# =====================================================================
# SLIDE 6 — PNG: Summary
# =====================================================================
def make_slide6():
    fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

    fig.text(0.5, 0.95, "Random Forest: Summary",
             fontsize=30, fontweight="bold", color=TEXT, ha="center")
    fig.text(0.5, 0.895,
             "Many diverse trees working together outperform any single tree",
             fontsize=16, color=SUB, ha="center", style="italic")

    # Left: How it works
    ax_l = fig.add_axes([0.04, 0.08, 0.43, 0.74])
    ax_l.set_xlim(0, 10)
    ax_l.set_ylim(0, 10)
    ax_l.axis("off")
    bg_l = FancyBboxPatch((0.1, 0.1), 9.8, 9.8,
                           boxstyle="round,pad=0.4",
                           facecolor=PANEL_BG, edgecolor=GREEN, lw=2)
    ax_l.add_patch(bg_l)

    left_lines = [
        (9.2, "How It Works", 22, GREEN, "bold"),
        (7.8, "1. Bootstrap samples", 14, TEXT, "normal"),
        (6.9, "   (bagging)", 14, TEXT, "normal"),
        (5.9, "2. Random feature subsets", 14, TEXT, "normal"),
        (4.9, "3. Build many trees", 14, TEXT, "normal"),
        (3.9, "4. Aggregate predictions", 14, TEXT, "normal"),
        (2.5, "Strengths:", 15, GREEN, "bold"),
        (1.6, "\u2713 Reduces overfitting", 13, TEXT, "normal"),
        (0.7, "\u2713 Handles high dimensions", 13, TEXT, "normal"),
    ]
    for yp, txt, fs, col, fw in left_lines:
        ax_l.text(5, yp, txt, fontsize=fs, color=col, ha="center", fontweight=fw)

    # Right: Key properties
    ax_r = fig.add_axes([0.53, 0.08, 0.43, 0.74])
    ax_r.set_xlim(0, 10)
    ax_r.set_ylim(0, 10)
    ax_r.axis("off")
    bg_r = FancyBboxPatch((0.1, 0.1), 9.8, 9.8,
                           boxstyle="round,pad=0.4",
                           facecolor=PANEL_BG, edgecolor=ACCENT, lw=2)
    ax_r.add_patch(bg_r)

    right_lines = [
        (9.2, "Key Properties", 22, ACCENT, "bold"),
        (7.8, "Parallel training", 14, TEXT, "normal"),
        (6.9, "(trees are independent)", 14, SUB, "normal"),
        (5.9, "Feature importance", 14, TEXT, "normal"),
        (4.9, "(built-in ranking)", 14, SUB, "normal"),
        (3.5, "Limitations:", 15, ACCENT2, "bold"),
        (2.5, "\u2717 Less interpretable", 13, TEXT, "normal"),
        (1.6, "\u2717 Large memory for", 13, TEXT, "normal"),
        (0.8, "   many trees", 13, TEXT, "normal"),
    ]
    for yp, txt, fs, col, fw in right_lines:
        ax_r.text(5, yp, txt, fontsize=fs, color=col, ha="center", fontweight=fw)

    fig.text(0.5, 0.02,
             "Random Forests are one of the most reliable out-of-the-box classifiers in machine learning",
             fontsize=13, color=PURPLE, ha="center", fontweight="bold")

    save_png(fig, "rf_slide06_summary.png")


# =====================================================================
# Main
# =====================================================================
if __name__ == "__main__":
    print("Generating Random Forest slides...")
    print("\n[Slide 1] Variance problem (PNG)")
    make_slide1()
    print("\n[Slide 2] Bagging (GIF)")
    make_slide2()
    print("\n[Slide 3] Random feature selection (GIF)")
    make_slide3()
    print("\n[Slide 4] Ensemble vote (GIF)")
    make_slide4()
    print("\n[Slide 5] Boundaries comparison (GIF)")
    make_slide5()
    print("\n[Slide 6] Summary (PNG)")
    make_slide6()
    print("\nDone!")
