"""
Generate slides + GIFs explaining Decision Trees for classification and regression.

Slides:
  1. PNG  — What is a Decision Tree?
  2. GIF  — How a single split works (threshold on a feature)
  3. GIF  — Gini impurity intuition
  4. GIF  — Building a tree step-by-step on 2D data
  5. GIF  — Decision boundaries from a tree
  6. GIF  — Overfitting: deep vs pruned tree
  7. GIF  — Regression trees: piecewise-constant fit
  8. PNG  — Summary: pros and cons
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
from matplotlib.lines import Line2D
from matplotlib.colors import ListedColormap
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

# Two-class 2D data with a structure trees can capture
cA1 = np.random.randn(20, 2) * 0.8 + [3, 7]
cA2 = np.random.randn(15, 2) * 0.7 + [7, 3]
class_a = np.vstack([cA1, cA2])

cB1 = np.random.randn(20, 2) * 0.8 + [7, 7]
cB2 = np.random.randn(15, 2) * 0.7 + [3, 3]
class_b = np.vstack([cB1, cB2])

all_pts = np.vstack([class_a, class_b])
all_labels = np.array([0] * len(class_a) + [1] * len(class_b))


# ── Simple decision tree implementation for visualization ─────────
class SimpleNode:
    def __init__(self, depth=0):
        self.feature = None
        self.threshold = None
        self.left = None
        self.right = None
        self.prediction = None
        self.depth = depth
        self.gini = None
        self.n_samples = 0


def gini(labels):
    if len(labels) == 0:
        return 0.0
    p = np.mean(labels == 0)
    return 1 - p**2 - (1 - p)**2


def best_split(X, y):
    best_g = 999
    best_f = 0
    best_t = 0
    for f in range(X.shape[1]):
        thresholds = np.percentile(X[:, f], np.linspace(10, 90, 20))
        for t in thresholds:
            left = y[X[:, f] <= t]
            right = y[X[:, f] > t]
            if len(left) == 0 or len(right) == 0:
                continue
            g = (len(left) * gini(left) + len(right) * gini(right)) / len(y)
            if g < best_g:
                best_g = g
                best_f = f
                best_t = t
    return best_f, best_t, best_g


def build_tree(X, y, max_depth=4, depth=0):
    node = SimpleNode(depth)
    node.n_samples = len(y)
    node.gini = gini(y)
    node.prediction = 0 if np.mean(y == 0) >= 0.5 else 1

    if depth >= max_depth or len(y) < 4 or gini(y) < 0.05:
        return node

    f, t, g = best_split(X, y)
    if g >= node.gini:
        return node

    node.feature = f
    node.threshold = t
    left_mask = X[:, f] <= t
    node.left = build_tree(X[left_mask], y[left_mask], max_depth, depth + 1)
    node.right = build_tree(X[~left_mask], y[~left_mask], max_depth, depth + 1)
    return node


def predict_tree(node, X):
    if node.feature is None:
        return np.full(len(X), node.prediction)
    preds = np.zeros(len(X), dtype=int)
    left_mask = X[:, node.feature] <= node.threshold
    if node.left:
        preds[left_mask] = predict_tree(node.left, X[left_mask])
    if node.right:
        preds[~left_mask] = predict_tree(node.right, X[~left_mask])
    return preds


# Build trees at different depths
tree_deep = build_tree(all_pts, all_labels, max_depth=6)
tree_pruned = build_tree(all_pts, all_labels, max_depth=2)


# =====================================================================
# SLIDE 1 — PNG: What is a Decision Tree?
# =====================================================================
def make_slide1():
    fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

    fig.text(0.5, 0.95, "Decision Trees",
             fontsize=30, fontweight="bold", color=TEXT, ha="center")
    fig.text(0.5, 0.895,
             "A flowchart-like model that makes predictions through a series of yes/no questions",
             fontsize=16, color=SUB, ha="center", style="italic")

    info = [
        (9.3, "Core Idea", 17, ACCENT, "bold"),
        (8.3, "Ask a series of", 13, TEXT, "normal"),
        (7.6, "yes/no questions about", 13, TEXT, "normal"),
        (6.9, "the input features.", 13, TEXT, "normal"),
        (5.7, "Each question splits", 13, GREEN, "bold"),
        (5.0, "the data into groups.", 13, GREEN, "bold"),
        (3.8, "At the end:", 14, ACCENT2, "bold"),
        (3.0, "Make a prediction", 14, ACCENT2, "normal"),
        (2.0, "Works for both", 13, PURPLE, "bold"),
        (1.2, "classification and", 13, PURPLE, "normal"),
        (0.5, "regression!", 13, PURPLE, "normal"),
    ]
    draw_info_panel(fig, info)

    # Right side: draw a simple tree diagram
    ax = fig.add_axes([0.36, 0.06, 0.60, 0.78])
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")

    # Root node
    def draw_node(ax, x, y, text, color, is_leaf=False):
        w, h = (2.2, 0.8) if not is_leaf else (1.6, 0.7)
        style = "round,pad=0.3"
        fc = PANEL_BG if not is_leaf else color + "33"
        ec = color
        box = FancyBboxPatch((x - w/2, y - h/2), w, h,
                             boxstyle=style, facecolor=fc,
                             edgecolor=ec, lw=2)
        ax.add_patch(box)
        ax.text(x, y, text, fontsize=11, ha="center", va="center",
                color=TEXT, fontweight="bold")

    def draw_edge(ax, x1, y1, x2, y2, label=""):
        ax.annotate("", xy=(x2, y2 + 0.35), xytext=(x1, y1 - 0.35),
                    arrowprops=dict(arrowstyle="->,head_width=0.2",
                                    color=SUB, lw=1.5))
        if label:
            mx, my = (x1 + x2) / 2, (y1 + y2) / 2
            offset = -0.4 if x2 < x1 else 0.4
            ax.text(mx + offset, my, label, fontsize=10, color=SUB,
                    ha="center", style="italic")

    # Tree structure
    draw_node(ax, 5, 9, r"$x_1$ < 5.0 ?", ACCENT)
    draw_edge(ax, 5, 9, 2.5, 7, "Yes")
    draw_edge(ax, 5, 9, 7.5, 7, "No")

    draw_node(ax, 2.5, 7, r"$x_2$ < 5.0 ?", ACCENT)
    draw_edge(ax, 2.5, 7, 1.2, 5, "Yes")
    draw_edge(ax, 2.5, 7, 3.8, 5, "No")

    draw_node(ax, 7.5, 7, r"$x_2$ < 5.0 ?", ACCENT)
    draw_edge(ax, 7.5, 7, 6.2, 5, "Yes")
    draw_edge(ax, 7.5, 7, 8.8, 5, "No")

    # Leaf nodes
    draw_node(ax, 1.2, 5, "Class B", CLASS_B_COLOR, is_leaf=True)
    draw_node(ax, 3.8, 5, "Class A", CLASS_A_COLOR, is_leaf=True)
    draw_node(ax, 6.2, 5, "Class A", CLASS_A_COLOR, is_leaf=True)
    draw_node(ax, 8.8, 5, "Class B", CLASS_B_COLOR, is_leaf=True)

    # Annotations
    ax.text(5, 3.2, "Each path from root to leaf = one decision rule",
            fontsize=13, ha="center", color=PURPLE, fontweight="bold")
    ax.text(5, 2.2, 'Example: IF $x_1$ < 5.0 AND $x_2$ \u2265 5.0  \u2192  Class A',
            fontsize=12, ha="center", color=TEXT,
            bbox=dict(boxstyle="round,pad=0.4", fc=PANEL_BG, ec=GREEN, lw=1.5))

    # Bottom bar
    fig.text(0.5, 0.01,
             "Decision trees are the building block for Random Forests, XGBoost, and many modern ML methods",
             fontsize=13, color=PURPLE, ha="center", fontweight="bold")

    save_png(fig, "dt_slide01_intro.png")


# =====================================================================
# SLIDE 2 — GIF: How a single split works
# =====================================================================
def make_slide2():
    # Use just feature x1 for clarity
    feature_vals = all_pts[:, 0]
    threshold = 5.0

    phases = [
        ("show_data", 6),
        ("show_threshold", 10),
        ("split_result", 8),
    ]

    frames, durations, phases_done = [], [], set()

    for phase_name, n_frames in phases:
        for fi in range(n_frames):
            t = fi / max(n_frames - 1, 1)
            fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

            fig.text(0.5, 0.95, "How a Split Works",
                     fontsize=30, fontweight="bold", color=TEXT, ha="center")
            fig.text(0.5, 0.895,
                     "Find the feature value that best separates the classes",
                     fontsize=16, color=SUB, ha="center", style="italic")

            info = [
                (9.3, "Splitting", 17, ACCENT, "bold"),
                (8.2, "Pick a feature", 13, TEXT, "normal"),
                (7.4, "(e.g. Feature 1)", 13, TEXT, "normal"),
                (6.3, "Try different", 13, TEXT, "normal"),
                (5.6, "threshold values", 13, TEXT, "normal"),
                (4.4, "Measure how well", 13, GREEN, "bold"),
                (3.7, "each split separates", 13, GREEN, "bold"),
                (3.0, "the classes", 13, GREEN, "bold"),
                (1.8, "Pick the best one!", 14, ACCENT2, "bold"),
            ]
            draw_info_panel(fig, info)

            ax = fig.add_axes([0.36, 0.08, 0.60, 0.76])
            ax.set_xlim(0, 10)
            ax.set_ylim(0, 10)
            ax.set_aspect("equal")
            ax.grid(True, color=GRID_COLOR, ls="--", lw=0.5, alpha=0.5)
            ax.set_xlabel("Feature 1", fontsize=12, color=SUB)
            ax.set_ylabel("Feature 2", fontsize=12, color=SUB)

            # Data
            alpha_data = min(1.0, t * 2) if phase_name == "show_data" and "show_data" not in phases_done else 1.0
            ax.scatter(class_a[:, 0], class_a[:, 1], c=CLASS_A_COLOR, s=80,
                       zorder=3, alpha=alpha_data, edgecolors="white", linewidths=0.5)
            ax.scatter(class_b[:, 0], class_b[:, 1], c=CLASS_B_COLOR, s=80,
                       zorder=3, alpha=alpha_data, edgecolors="white", linewidths=0.5)

            # Animated threshold line sweeping
            if phase_name == "show_threshold":
                # Sweep from left to right, then settle at best
                sweep_range = np.linspace(1.0, 9.0, 8)
                if t < 0.7:
                    idx = int(t / 0.7 * (len(sweep_range) - 1))
                    current_thresh = sweep_range[min(idx, len(sweep_range) - 1)]
                    line_color = ORANGE
                    line_alpha = 0.8
                else:
                    settle_t = (t - 0.7) / 0.3
                    prev_thresh = sweep_range[-1]
                    current_thresh = prev_thresh + (threshold - prev_thresh) * settle_t
                    line_color = GREEN
                    line_alpha = 1.0

                ax.axvline(current_thresh, color=line_color, lw=3,
                           ls="--", alpha=line_alpha, zorder=4)
                ax.text(current_thresh + 0.2, 9.5,
                        f"threshold = {current_thresh:.1f}",
                        fontsize=13, color=line_color, fontweight="bold")

                # Show counts on each side
                left_a = np.sum((class_a[:, 0] <= current_thresh))
                left_b = np.sum((class_b[:, 0] <= current_thresh))
                right_a = np.sum((class_a[:, 0] > current_thresh))
                right_b = np.sum((class_b[:, 0] > current_thresh))
                ax.text(current_thresh - 1.5, 0.8,
                        f"A:{left_a} B:{left_b}",
                        fontsize=12, color=TEXT, ha="center",
                        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=GRID_COLOR))
                ax.text(current_thresh + 1.5, 0.8,
                        f"A:{right_a} B:{right_b}",
                        fontsize=12, color=TEXT, ha="center",
                        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=GRID_COLOR))

            # Final split result
            if "show_threshold" in phases_done:
                alpha_r = min(1.0, t * 2) if phase_name == "split_result" and "split_result" not in phases_done else 1.0

                ax.axvline(threshold, color=GREEN, lw=3, ls="--", zorder=4, alpha=alpha_r)
                ax.text(threshold + 0.2, 9.5,
                        f"Best split: $x_1$ = {threshold:.1f}",
                        fontsize=14, color=GREEN, fontweight="bold", alpha=alpha_r)

                # Shade regions
                ax.axvspan(0, threshold, alpha=0.06 * alpha_r, color=CLASS_A_COLOR, zorder=1)
                ax.axvspan(threshold, 10, alpha=0.06 * alpha_r, color=CLASS_B_COLOR, zorder=1)

                ax.text(2.5, 0.5, "Mostly A", fontsize=14, color=CLASS_A_COLOR,
                        ha="center", fontweight="bold", alpha=alpha_r)
                ax.text(7.5, 0.5, "Mostly B", fontsize=14, color=CLASS_B_COLOR,
                        ha="center", fontweight="bold", alpha=alpha_r)

            legend_elements = [
                Line2D([0], [0], marker='o', color='w', markerfacecolor=CLASS_A_COLOR,
                       markersize=10, label='Class A'),
                Line2D([0], [0], marker='o', color='w', markerfacecolor=CLASS_B_COLOR,
                       markersize=10, label='Class B'),
            ]
            ax.legend(handles=legend_elements, loc="upper left", fontsize=11, framealpha=0.9)

            frames.append(fig_to_pil(fig))
            durations.append(500)
        phases_done.add(phase_name)

    save_gif(frames, durations, "dt_slide02_single_split.gif")


# =====================================================================
# SLIDE 3 — GIF: Gini impurity intuition
# =====================================================================
def make_slide3():
    phases = [
        ("pure", 6),
        ("mixed_25", 6),
        ("mixed_50", 6),
        ("formula", 8),
        ("curve", 10),
    ]

    frames, durations, phases_done = [], [], set()

    for phase_name, n_frames in phases:
        for fi in range(n_frames):
            t = fi / max(n_frames - 1, 1)
            fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

            fig.text(0.5, 0.95, "Gini Impurity: Measuring Split Quality",
                     fontsize=30, fontweight="bold", color=TEXT, ha="center")
            fig.text(0.5, 0.895,
                     "How mixed are the classes in a group? Lower = better",
                     fontsize=16, color=SUB, ha="center", style="italic")

            info = [
                (9.3, "Gini Impurity", 17, ACCENT, "bold"),
                (8.2, "Measures how often", 13, TEXT, "normal"),
                (7.4, "a randomly chosen", 13, TEXT, "normal"),
                (6.7, "sample would be", 13, TEXT, "normal"),
                (6.0, "misclassified.", 13, TEXT, "normal"),
                (4.7, "Gini = 0", 14, GREEN, "bold"),
                (3.9, "All same class (pure)", 13, GREEN, "normal"),
                (2.7, "Gini = 0.5", 14, ACCENT2, "bold"),
                (1.9, "Perfectly mixed", 13, ACCENT2, "normal"),
                (0.7, "Goal: minimize Gini", 13, PURPLE, "bold"),
            ]
            draw_info_panel(fig, info)

            ax = fig.add_axes([0.36, 0.14, 0.58, 0.68])

            if phase_name in ("pure", "mixed_25", "mixed_50") or \
               (phase_name == "formula" and "curve" not in phases_done and "formula" not in phases_done):
                # Show ball diagrams
                ax.set_xlim(0, 10)
                ax.set_ylim(0, 10)
                ax.axis("off")

                scenarios = []
                if "pure" in phases_done or phase_name == "pure":
                    scenarios.append(("Pure Group", 0, 10, 0.0, GREEN))
                if "mixed_25" in phases_done or phase_name == "mixed_25":
                    scenarios.append(("25% Mixed", 3, 7, 0.375, ORANGE))
                if "mixed_50" in phases_done or phase_name == "mixed_50":
                    scenarios.append(("50/50 Mixed", 5, 5, 0.5, ACCENT2))

                n_scenarios = len(scenarios)
                for si, (label, n_b, n_a, gini_val, col) in enumerate(scenarios):
                    if n_scenarios == 1:
                        cx = 5
                    elif n_scenarios == 2:
                        cx = 3 + si * 4
                    else:
                        cx = 2 + si * 3

                    # Draw balls in a grid
                    ball_positions = []
                    for i in range(10):
                        bx = cx - 1.0 + (i % 5) * 0.45
                        by = 5.5 - (i // 5) * 0.5
                        ball_positions.append((bx, by))

                    alpha_s = 1.0
                    if phase_name == ("pure" if si == 0 else "mixed_25" if si == 1 else "mixed_50"):
                        if phase_name not in phases_done:
                            alpha_s = min(1.0, t * 2)

                    for bi, (bx, by) in enumerate(ball_positions):
                        c = CLASS_B_COLOR if bi < n_b else CLASS_A_COLOR
                        ax.scatter(bx, by, c=c, s=120, zorder=3, alpha=alpha_s,
                                   edgecolors="white", linewidths=0.5)

                    ax.text(cx, 7.0, label, fontsize=13, ha="center",
                            color=col, fontweight="bold", alpha=alpha_s)
                    ax.text(cx, 4.2, f"Gini = {gini_val:.3f}", fontsize=14,
                            ha="center", color=col, fontweight="bold", alpha=alpha_s,
                            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=col,
                                      alpha=0.8 * alpha_s))

            if phase_name == "formula":
                alpha_f = min(1.0, t * 2) if "formula" not in phases_done else 1.0
                fig.text(0.65, 0.09,
                         r"Gini = 1 $-$ $p_A^2$ $-$ $p_B^2$",
                         fontsize=20, ha="center", color=TEXT,
                         fontweight="bold", alpha=alpha_f)

            if phase_name == "curve":
                ax.clear()
                ax.set_xlim(-0.02, 1.02)
                ax.set_ylim(-0.02, 0.55)
                ax.grid(True, color=GRID_COLOR, ls="--", lw=0.5, alpha=0.5)
                ax.set_xlabel("Proportion of Class A ($p_A$)", fontsize=13, color=SUB)
                ax.set_ylabel("Gini Impurity", fontsize=13, color=SUB)
                ax.set_title("Gini Impurity Curve", fontsize=18, color=ACCENT,
                             fontweight="bold", pad=10)

                p = np.linspace(0, 1, 200)
                g = 1 - p**2 - (1 - p)**2

                # Animate the curve drawing
                n_show = max(1, int(t * len(p)))
                ax.plot(p[:n_show], g[:n_show], color=ACCENT, lw=3, zorder=3)

                if t > 0.3:
                    ax.scatter([0, 1], [0, 0], c=GREEN, s=120, zorder=5)
                    ax.text(0.05, 0.03, "Pure A\nGini=0", fontsize=10, color=GREEN)
                    ax.text(0.82, 0.03, "Pure B\nGini=0", fontsize=10, color=GREEN)
                if t > 0.6:
                    ax.scatter([0.5], [0.5], c=ACCENT2, s=120, zorder=5)
                    ax.text(0.52, 0.47, "50/50\nGini=0.5", fontsize=10, color=ACCENT2)

                fig.text(0.65, 0.09,
                         r"Gini = 1 $-$ $p_A^2$ $-$ $p_B^2$",
                         fontsize=20, ha="center", color=TEXT, fontweight="bold")

            frames.append(fig_to_pil(fig))
            durations.append(500)
        phases_done.add(phase_name)

    save_gif(frames, durations, "dt_slide03_gini_impurity.gif")


# =====================================================================
# SLIDE 4 — GIF: Building a tree step-by-step
# =====================================================================
def make_slide4():
    # Show step-by-step how splits are chosen
    # Split 1: x1 < 5.0
    # Split 2 (left): x2 < 5.0
    # Split 3 (right): x2 < 5.0
    splits = [
        (0, 5.0, "Feature 1 < 5.0?", "vertical"),
        (1, 5.0, "Feature 2 < 5.0? (left)", "horizontal_left"),
        (1, 5.0, "Feature 2 < 5.0? (right)", "horizontal_right"),
    ]

    phases = [
        ("data", 5),
        ("split1", 10),
        ("split2", 10),
        ("split3", 10),
        ("labels", 8),
    ]

    frames, durations, phases_done = [], [], set()

    for phase_name, n_frames in phases:
        for fi in range(n_frames):
            t = fi / max(n_frames - 1, 1)
            fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

            fig.text(0.5, 0.95, "Building a Decision Tree Step by Step",
                     fontsize=30, fontweight="bold", color=TEXT, ha="center")
            fig.text(0.5, 0.895,
                     "Each split divides the space into more specific regions",
                     fontsize=16, color=SUB, ha="center", style="italic")

            info = [
                (9.3, "Process", 17, ACCENT, "bold"),
                (8.2, "1. Start with all data", 13, TEXT, "normal"),
                (7.2, "2. Find the best split", 13, TEXT, "normal"),
                (6.2, "3. Split the data", 13, TEXT, "normal"),
                (5.2, "4. Repeat for each", 13, TEXT, "normal"),
                (4.5, "   subgroup", 13, TEXT, "normal"),
                (3.3, "5. Stop when groups", 13, GREEN, "bold"),
                (2.6, "   are pure enough", 13, GREEN, "bold"),
                (1.3, "This is called", 13, PURPLE, "normal"),
                (0.6, "recursive partitioning", 13, PURPLE, "bold"),
            ]
            draw_info_panel(fig, info)

            ax = fig.add_axes([0.36, 0.08, 0.60, 0.76])
            ax.set_xlim(0, 10)
            ax.set_ylim(0, 10)
            ax.set_aspect("equal")
            ax.grid(True, color=GRID_COLOR, ls="--", lw=0.5, alpha=0.5)
            ax.set_xlabel("Feature 1", fontsize=12, color=SUB)
            ax.set_ylabel("Feature 2", fontsize=12, color=SUB)

            # Data
            ax.scatter(class_a[:, 0], class_a[:, 1], c=CLASS_A_COLOR, s=80,
                       zorder=3, edgecolors="white", linewidths=0.5)
            ax.scatter(class_b[:, 0], class_b[:, 1], c=CLASS_B_COLOR, s=80,
                       zorder=3, edgecolors="white", linewidths=0.5)

            # Split 1: vertical at x1=5
            if phase_name == "split1" or "split1" in phases_done:
                alpha_s = min(1.0, t * 2) if phase_name == "split1" and "split1" not in phases_done else 1.0
                ax.axvline(5.0, color=ORANGE, lw=3, ls="-", alpha=alpha_s, zorder=4)
                ax.text(5.15, 9.5, "Split 1: $x_1$ = 5.0",
                        fontsize=12, color=ORANGE, fontweight="bold", alpha=alpha_s)

            # Split 2: horizontal at x2=5 (left side only)
            if phase_name == "split2" or "split2" in phases_done:
                alpha_s = min(1.0, t * 2) if phase_name == "split2" and "split2" not in phases_done else 1.0
                ax.plot([0, 5], [5, 5], color=GREEN, lw=3, ls="-", alpha=alpha_s, zorder=4)
                ax.text(0.3, 5.3, "Split 2: $x_2$ = 5.0",
                        fontsize=11, color=GREEN, fontweight="bold", alpha=alpha_s)

            # Split 3: horizontal at x2=5 (right side only)
            if phase_name == "split3" or "split3" in phases_done:
                alpha_s = min(1.0, t * 2) if phase_name == "split3" and "split3" not in phases_done else 1.0
                ax.plot([5, 10], [5, 5], color=PURPLE, lw=3, ls="-", alpha=alpha_s, zorder=4)
                ax.text(5.3, 5.3, "Split 3: $x_2$ = 5.0",
                        fontsize=11, color=PURPLE, fontweight="bold", alpha=alpha_s)

            # Region labels
            if "split3" in phases_done:
                alpha_l = min(1.0, t * 2) if phase_name == "labels" and "labels" not in phases_done else 1.0
                regions = [
                    (2.5, 2.5, "B", CLASS_B_COLOR),
                    (2.5, 7.5, "A", CLASS_A_COLOR),
                    (7.5, 2.5, "A", CLASS_A_COLOR),
                    (7.5, 7.5, "B", CLASS_B_COLOR),
                ]
                for rx, ry, label, color in regions:
                    ax.text(rx, ry, f"Class {label}", fontsize=18, ha="center",
                            va="center", color=color, fontweight="bold", alpha=alpha_l,
                            bbox=dict(boxstyle="round,pad=0.4", fc="white",
                                      ec=color, alpha=0.7 * alpha_l))

            legend_elements = [
                Line2D([0], [0], marker='o', color='w', markerfacecolor=CLASS_A_COLOR,
                       markersize=10, label='Class A'),
                Line2D([0], [0], marker='o', color='w', markerfacecolor=CLASS_B_COLOR,
                       markersize=10, label='Class B'),
            ]
            ax.legend(handles=legend_elements, loc="upper left", fontsize=11, framealpha=0.9)

            frames.append(fig_to_pil(fig))
            durations.append(500)
        phases_done.add(phase_name)

    save_gif(frames, durations, "dt_slide04_build_tree.gif")


# =====================================================================
# SLIDE 5 — GIF: Decision boundaries from a tree
# =====================================================================
def make_slide5():
    grid_res = 120
    xx, yy = np.meshgrid(np.linspace(0, 10, grid_res),
                          np.linspace(0, 10, grid_res))
    grid_pts = np.c_[xx.ravel(), yy.ravel()]
    pred_deep = predict_tree(tree_deep, grid_pts).reshape(xx.shape)
    pred_pruned = predict_tree(tree_pruned, grid_pts).reshape(xx.shape)

    phases = [
        ("data_only", 5),
        ("shallow", 10),
        ("deep", 10),
        ("side_by_side", 8),
    ]

    frames, durations, phases_done = [], [], set()
    cmap_bg = ListedColormap([CLASS_A_COLOR + "22", CLASS_B_COLOR + "22"])

    for phase_name, n_frames in phases:
        for fi in range(n_frames):
            t = fi / max(n_frames - 1, 1)
            fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

            fig.text(0.5, 0.95, "Decision Boundaries: Axis-Aligned Splits",
                     fontsize=30, fontweight="bold", color=TEXT, ha="center")
            fig.text(0.5, 0.895,
                     "Trees create rectangular decision regions",
                     fontsize=16, color=SUB, ha="center", style="italic")

            if phase_name != "side_by_side" and "side_by_side" not in phases_done:
                ax = fig.add_axes([0.08, 0.08, 0.84, 0.76])
                ax.set_xlim(0, 10)
                ax.set_ylim(0, 10)
                ax.set_aspect("equal")
                ax.grid(True, color=GRID_COLOR, ls="--", lw=0.5, alpha=0.3)
                ax.set_xlabel("Feature 1", fontsize=12, color=SUB)
                ax.set_ylabel("Feature 2", fontsize=12, color=SUB)

                ax.scatter(class_a[:, 0], class_a[:, 1], c=CLASS_A_COLOR, s=60,
                           zorder=3, edgecolors="white", linewidths=0.5)
                ax.scatter(class_b[:, 0], class_b[:, 1], c=CLASS_B_COLOR, s=60,
                           zorder=3, edgecolors="white", linewidths=0.5)

                if phase_name == "shallow" or ("shallow" in phases_done and "deep" not in phases_done):
                    pred = pred_pruned
                    title = "Shallow Tree (depth = 2)"
                    alpha_bg = min(1.0, t * 2) if phase_name == "shallow" and "shallow" not in phases_done else 1.0
                elif phase_name == "deep" or "deep" in phases_done:
                    pred = pred_deep
                    title = "Deep Tree (depth = 6)"
                    alpha_bg = min(1.0, t * 2) if phase_name == "deep" and "deep" not in phases_done else 1.0
                else:
                    pred = None
                    title = "Training Data"
                    alpha_bg = 0

                ax.set_title(title, fontsize=20, fontweight="bold", color=ACCENT, pad=10)

                if pred is not None:
                    ax.contourf(xx, yy, pred, levels=[-0.5, 0.5, 1.5],
                                cmap=cmap_bg, alpha=alpha_bg, zorder=1)
                    ax.contour(xx, yy, pred, levels=[0.5],
                               colors=[TEXT], linewidths=2, alpha=alpha_bg, zorder=2)
            else:
                alpha_both = min(1.0, t * 2) if phase_name == "side_by_side" and "side_by_side" not in phases_done else 1.0
                for pi, (pred, label) in enumerate([(pred_pruned, "Shallow (depth=2)"),
                                                      (pred_deep, "Deep (depth=6)")]):
                    x0 = 0.06 + pi * 0.48
                    ax = fig.add_axes([x0, 0.08, 0.42, 0.76])
                    ax.set_xlim(0, 10)
                    ax.set_ylim(0, 10)
                    ax.set_aspect("equal")
                    ax.grid(True, color=GRID_COLOR, ls="--", lw=0.5, alpha=0.3)
                    ax.set_title(label, fontsize=18, fontweight="bold",
                                 color=GREEN if pi == 0 else ACCENT2, pad=8)

                    ax.contourf(xx, yy, pred, levels=[-0.5, 0.5, 1.5],
                                cmap=cmap_bg, alpha=alpha_both, zorder=1)
                    ax.contour(xx, yy, pred, levels=[0.5],
                               colors=[TEXT], linewidths=2, alpha=alpha_both, zorder=2)
                    ax.scatter(class_a[:, 0], class_a[:, 1], c=CLASS_A_COLOR, s=40,
                               zorder=3, edgecolors="white", linewidths=0.5)
                    ax.scatter(class_b[:, 0], class_b[:, 1], c=CLASS_B_COLOR, s=40,
                               zorder=3, edgecolors="white", linewidths=0.5)

                fig.text(0.27, 0.03, "Simpler, may underfit",
                         fontsize=13, color=GREEN, ha="center", fontweight="bold", alpha=alpha_both)
                fig.text(0.73, 0.03, "Complex, may overfit",
                         fontsize=13, color=ACCENT2, ha="center", fontweight="bold", alpha=alpha_both)

            frames.append(fig_to_pil(fig))
            durations.append(500)
        phases_done.add(phase_name)

    save_gif(frames, durations, "dt_slide05_boundaries.gif")


# =====================================================================
# SLIDE 6 — GIF: Overfitting demo
# =====================================================================
def make_slide6():
    # Generate training and test data
    np.random.seed(99)
    train_x = np.sort(np.random.uniform(0, 10, 30))
    noise = np.random.randn(30) * 0.8
    train_y = np.sin(train_x * 0.8) * 2 + noise

    test_x = np.sort(np.random.uniform(0, 10, 20))
    test_y = np.sin(test_x * 0.8) * 2 + np.random.randn(20) * 0.8

    true_x = np.linspace(0, 10, 200)
    true_y = np.sin(true_x * 0.8) * 2

    # Simple regression tree predictions
    def tree_predict_reg(train_x, train_y, test_x, max_leaf_size):
        preds = np.zeros(len(test_x))
        for i, x in enumerate(test_x):
            # Find the leaf this point falls in
            mask = np.ones(len(train_x), dtype=bool)
            tx_sorted = np.sort(train_x)
            # Simple: just average points in the nearest bucket
            bucket_size = max(1, max_leaf_size)
            idx = np.argmin(np.abs(train_x - x))
            start = max(0, idx - bucket_size // 2)
            end = min(len(train_x), start + bucket_size)
            preds[i] = np.mean(train_y[start:end])
        return preds

    phases = [
        ("show_data", 5),
        ("overfit", 10),
        ("good_fit", 10),
        ("comparison", 8),
    ]

    frames, durations, phases_done = [], [], set()

    for phase_name, n_frames in phases:
        for fi in range(n_frames):
            t = fi / max(n_frames - 1, 1)
            fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

            fig.text(0.5, 0.95, "Overfitting in Decision Trees",
                     fontsize=30, fontweight="bold", color=TEXT, ha="center")
            fig.text(0.5, 0.895,
                     "A tree that is too deep memorizes noise instead of learning the pattern",
                     fontsize=16, color=SUB, ha="center", style="italic")

            info = [
                (9.3, "Overfitting", 17, ACCENT, "bold"),
                (8.2, "Deep trees can have", 13, TEXT, "normal"),
                (7.4, "one leaf per point", 13, TEXT, "normal"),
                (6.3, "Memorizes training", 13, ACCENT2, "bold"),
                (5.6, "data perfectly", 13, ACCENT2, "bold"),
                (4.3, "But fails on new data!", 13, ACCENT2, "normal"),
                (3.0, "Solution:", 14, GREEN, "bold"),
                (2.2, "Limit tree depth", 13, GREEN, "normal"),
                (1.4, "or prune branches", 13, GREEN, "normal"),
            ]
            draw_info_panel(fig, info)

            ax = fig.add_axes([0.36, 0.08, 0.60, 0.76])
            ax.set_xlim(-0.5, 10.5)
            ax.set_ylim(-4, 5)
            ax.grid(True, color=GRID_COLOR, ls="--", lw=0.5, alpha=0.5)
            ax.set_xlabel("x", fontsize=12, color=SUB)
            ax.set_ylabel("y", fontsize=12, color=SUB)

            # Training data
            ax.scatter(train_x, train_y, c=ACCENT, s=60, zorder=3,
                       edgecolors="white", linewidths=0.5, label="Training data")

            # True function
            ax.plot(true_x, true_y, color=GRID_COLOR, lw=2, ls=":", zorder=2,
                    label="True pattern")

            if phase_name == "overfit" or ("overfit" in phases_done and "good_fit" not in phases_done):
                alpha_o = min(1.0, t * 2) if phase_name == "overfit" and "overfit" not in phases_done else 1.0
                pred_over = tree_predict_reg(train_x, train_y, true_x, 1)
                ax.plot(true_x, pred_over, color=ACCENT2, lw=2.5, alpha=alpha_o,
                        zorder=4, label="Deep tree (leaf=1)")
                ax.set_title("Deep Tree: Memorizes Every Point", fontsize=18,
                             color=ACCENT2, fontweight="bold", pad=10)

            if phase_name == "good_fit" or "good_fit" in phases_done:
                alpha_g = min(1.0, t * 2) if phase_name == "good_fit" and "good_fit" not in phases_done else 1.0
                pred_good = tree_predict_reg(train_x, train_y, true_x, 8)
                ax.plot(true_x, pred_good, color=GREEN, lw=2.5, alpha=alpha_g,
                        zorder=4, label="Shallow tree (leaf=8)")
                if "overfit" in phases_done and "comparison" not in phases_done:
                    pred_over = tree_predict_reg(train_x, train_y, true_x, 1)
                    ax.plot(true_x, pred_over, color=ACCENT2, lw=2, alpha=0.4, zorder=3)
                ax.set_title("Shallow Tree: Captures the Pattern", fontsize=18,
                             color=GREEN, fontweight="bold", pad=10)

            if phase_name == "comparison":
                alpha_c = min(1.0, t * 2) if "comparison" not in phases_done else 1.0
                pred_over = tree_predict_reg(train_x, train_y, true_x, 1)
                pred_good = tree_predict_reg(train_x, train_y, true_x, 8)
                ax.plot(true_x, pred_over, color=ACCENT2, lw=2, alpha=0.5 * alpha_c,
                        zorder=3, label="Deep (overfits)")
                ax.plot(true_x, pred_good, color=GREEN, lw=2.5, alpha=alpha_c,
                        zorder=4, label="Shallow (generalizes)")
                ax.set_title("Comparison: Depth Matters", fontsize=18,
                             color=ACCENT, fontweight="bold", pad=10)

            ax.legend(loc="upper right", fontsize=10, framealpha=0.9)

            frames.append(fig_to_pil(fig))
            durations.append(500)
        phases_done.add(phase_name)

    save_gif(frames, durations, "dt_slide06_overfitting.gif")


# =====================================================================
# SLIDE 7 — GIF: Regression trees
# =====================================================================
def make_slide7():
    np.random.seed(77)
    reg_x = np.sort(np.random.uniform(0, 10, 50))
    reg_y = np.sin(reg_x * 0.7) * 3 + reg_x * 0.3 + np.random.randn(50) * 0.6

    # Simple piecewise constant fit
    def piecewise_fit(x, y, n_splits):
        boundaries = np.linspace(x.min(), x.max(), n_splits + 1)
        pred_x = np.linspace(x.min(), x.max(), 300)
        pred_y = np.zeros(300)
        for i in range(n_splits):
            mask_train = (x >= boundaries[i]) & (x < boundaries[i + 1] + 0.01)
            mask_pred = (pred_x >= boundaries[i]) & (pred_x < boundaries[i + 1] + 0.01)
            if np.sum(mask_train) > 0:
                pred_y[mask_pred] = np.mean(y[mask_train])
        return pred_x, pred_y, boundaries

    phases = [
        ("data", 5),
        ("split2", 8),
        ("split4", 8),
        ("split8", 8),
        ("explain", 6),
    ]

    frames, durations, phases_done = [], [], set()

    for phase_name, n_frames in phases:
        for fi in range(n_frames):
            t = fi / max(n_frames - 1, 1)
            fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

            fig.text(0.5, 0.95, "Regression Trees: Predicting Numbers",
                     fontsize=30, fontweight="bold", color=TEXT, ha="center")
            fig.text(0.5, 0.895,
                     "Instead of class labels, predict a continuous value (the average in each region)",
                     fontsize=16, color=SUB, ha="center", style="italic")

            info = [
                (9.3, "Regression Tree", 17, ACCENT, "bold"),
                (8.2, "Same splitting logic", 13, TEXT, "normal"),
                (7.4, "as classification", 13, TEXT, "normal"),
                (6.3, "But each leaf predicts", 13, GREEN, "bold"),
                (5.6, "the average y-value", 13, GREEN, "bold"),
                (4.5, "Result: piecewise", 13, TEXT, "normal"),
                (3.8, "constant function", 13, TEXT, "normal"),
                (2.5, "More splits =", 13, ACCENT2, "bold"),
                (1.7, "more detail", 13, ACCENT2, "normal"),
                (0.7, "(but risk overfitting)", 13, SUB, "normal"),
            ]
            draw_info_panel(fig, info)

            ax = fig.add_axes([0.36, 0.08, 0.60, 0.76])
            ax.set_xlim(-0.5, 10.5)
            ax.set_ylim(reg_y.min() - 1.5, reg_y.max() + 1.5)
            ax.grid(True, color=GRID_COLOR, ls="--", lw=0.5, alpha=0.5)
            ax.set_xlabel("x", fontsize=12, color=SUB)
            ax.set_ylabel("y", fontsize=12, color=SUB)

            ax.scatter(reg_x, reg_y, c=ACCENT, s=50, zorder=3,
                       edgecolors="white", linewidths=0.5, label="Data")

            if phase_name == "split2" or ("split2" in phases_done and "split4" not in phases_done and phase_name != "split4"):
                alpha_s = min(1.0, t * 2) if phase_name == "split2" and "split2" not in phases_done else 1.0
                px, py, bounds = piecewise_fit(reg_x, reg_y, 2)
                ax.plot(px, py, color=ORANGE, lw=3, alpha=alpha_s, zorder=4,
                        label="2 regions")
                for b in bounds[1:-1]:
                    ax.axvline(b, color=ORANGE, lw=1.5, ls=":", alpha=0.5 * alpha_s)
                ax.set_title("2 Regions (1 split)", fontsize=18,
                             color=ORANGE, fontweight="bold", pad=10)

            if phase_name == "split4" or ("split4" in phases_done and "split8" not in phases_done and phase_name != "split8"):
                alpha_s = min(1.0, t * 2) if phase_name == "split4" and "split4" not in phases_done else 1.0
                px, py, bounds = piecewise_fit(reg_x, reg_y, 4)
                ax.plot(px, py, color=GREEN, lw=3, alpha=alpha_s, zorder=4,
                        label="4 regions")
                for b in bounds[1:-1]:
                    ax.axvline(b, color=GREEN, lw=1.5, ls=":", alpha=0.5 * alpha_s)
                ax.set_title("4 Regions (3 splits)", fontsize=18,
                             color=GREEN, fontweight="bold", pad=10)

            if phase_name == "split8" or "split8" in phases_done:
                alpha_s = min(1.0, t * 2) if phase_name == "split8" and "split8" not in phases_done else 1.0
                px, py, bounds = piecewise_fit(reg_x, reg_y, 8)
                ax.plot(px, py, color=ACCENT2, lw=3, alpha=alpha_s, zorder=4,
                        label="8 regions")
                for b in bounds[1:-1]:
                    ax.axvline(b, color=ACCENT2, lw=1.5, ls=":", alpha=0.3 * alpha_s)
                ax.set_title("8 Regions (7 splits)", fontsize=18,
                             color=ACCENT2, fontweight="bold", pad=10)

            if phase_name == "explain":
                alpha_e = min(1.0, t * 2) if "explain" not in phases_done else 1.0
                px, py, bounds = piecewise_fit(reg_x, reg_y, 8)
                ax.plot(px, py, color=ACCENT2, lw=3, alpha=0.7, zorder=4)
                ax.set_title("Each leaf = average of points in that region",
                             fontsize=16, color=ACCENT, fontweight="bold", pad=10)

            ax.legend(loc="upper left", fontsize=10, framealpha=0.9)

            frames.append(fig_to_pil(fig))
            durations.append(500)
        phases_done.add(phase_name)

    save_gif(frames, durations, "dt_slide07_regression_tree.gif")


# =====================================================================
# SLIDE 8 — PNG: Summary
# =====================================================================
def make_slide8():
    fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

    fig.text(0.5, 0.95, "Decision Trees: Summary",
             fontsize=30, fontweight="bold", color=TEXT, ha="center")
    fig.text(0.5, 0.895,
             "Simple, interpretable, and the foundation for powerful ensemble methods",
             fontsize=16, color=SUB, ha="center", style="italic")

    # Left panel: Pros
    ax_l = fig.add_axes([0.04, 0.08, 0.43, 0.74])
    ax_l.set_xlim(0, 10)
    ax_l.set_ylim(0, 10)
    ax_l.axis("off")
    bg_l = FancyBboxPatch((0.1, 0.1), 9.8, 9.8,
                           boxstyle="round,pad=0.4",
                           facecolor=PANEL_BG, edgecolor=GREEN, lw=2)
    ax_l.add_patch(bg_l)

    left_lines = [
        (9.2, "Strengths", 22, GREEN, "bold"),
        (7.8, "\u2713  Easy to understand", 14, TEXT, "normal"),
        (6.8, "\u2713  Handles both classification", 14, TEXT, "normal"),
        (6.1, "    and regression", 14, TEXT, "normal"),
        (5.1, "\u2713  No feature scaling needed", 14, TEXT, "normal"),
        (4.1, "\u2713  Handles non-linear", 14, TEXT, "normal"),
        (3.4, "    relationships", 14, TEXT, "normal"),
        (2.4, "\u2713  Interpretable: you can", 14, TEXT, "normal"),
        (1.7, "    explain every prediction", 14, TEXT, "normal"),
    ]
    for yp, txt, fs, col, fw in left_lines:
        ax_l.text(5, yp, txt, fontsize=fs, color=col, ha="center", fontweight=fw)

    # Right panel: Cons
    ax_r = fig.add_axes([0.53, 0.08, 0.43, 0.74])
    ax_r.set_xlim(0, 10)
    ax_r.set_ylim(0, 10)
    ax_r.axis("off")
    bg_r = FancyBboxPatch((0.1, 0.1), 9.8, 9.8,
                           boxstyle="round,pad=0.4",
                           facecolor=PANEL_BG, edgecolor=ACCENT2, lw=2)
    ax_r.add_patch(bg_r)

    right_lines = [
        (9.2, "Weaknesses", 22, ACCENT2, "bold"),
        (7.8, "\u2717  Prone to overfitting", 14, TEXT, "normal"),
        (6.8, "\u2717  High variance: small data", 14, TEXT, "normal"),
        (6.1, "    changes \u2192 different tree", 14, TEXT, "normal"),
        (5.1, "\u2717  Axis-aligned splits only", 14, TEXT, "normal"),
        (4.1, "\u2717  Greedy: each split is", 14, TEXT, "normal"),
        (3.4, "    locally optimal, not global", 14, TEXT, "normal"),
        (2.4, "\u2717  Single trees are often", 14, TEXT, "normal"),
        (1.7, "    outperformed by ensembles", 14, TEXT, "normal"),
    ]
    for yp, txt, fs, col, fw in right_lines:
        ax_r.text(5, yp, txt, fontsize=fs, color=col, ha="center", fontweight=fw)

    fig.text(0.5, 0.02,
             "Next: combining many trees into Random Forests and Gradient Boosting for much better performance",
             fontsize=13, color=PURPLE, ha="center", fontweight="bold")

    save_png(fig, "dt_slide08_summary.png")


# =====================================================================
# Main
# =====================================================================
if __name__ == "__main__":
    print("Generating Decision Tree slides...")
    print("\n[Slide 1] Intro (PNG)")
    make_slide1()
    print("\n[Slide 2] Single split (GIF)")
    make_slide2()
    print("\n[Slide 3] Gini impurity (GIF)")
    make_slide3()
    print("\n[Slide 4] Building tree step-by-step (GIF)")
    make_slide4()
    print("\n[Slide 5] Decision boundaries (GIF)")
    make_slide5()
    print("\n[Slide 6] Overfitting (GIF)")
    make_slide6()
    print("\n[Slide 7] Regression trees (GIF)")
    make_slide7()
    print("\n[Slide 8] Summary (PNG)")
    make_slide8()
    print("\nDone!")
