"""
Generate a GIF slide explaining detection evaluation metrics:
IoU, Precision, Recall, PR curve, AP, and mAP.

Output: scripts/demo_photos/detection_metrics.gif
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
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


# =====================================================================
# SLIDE 1 — IoU (Intersection over Union)
# =====================================================================
def make_iou_slide():
    frames, durs = [], []
    phases = ["show_boxes", "show_areas", "compute_iou", "threshold"]

    for pi, phase_up_to in enumerate(phases):
        phases_done = phases[:pi + 1]
        fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

        # ── Title ──
        fig.text(0.5, 0.95, "IoU: Intersection over Union",
                 fontsize=32, fontweight="bold", color=TEXT, ha="center")
        fig.text(0.5, 0.895,
                 "How well does a predicted box match the ground truth?",
                 fontsize=17, color=SUB, ha="center", style="italic")

        # ── Info panel ──
        panel_lines = [
            (9.0, "What is IoU?", 17, ACCENT, "bold"),
            (7.8, "Measures overlap", 13, TEXT, "normal"),
            (7.1, "between two boxes", 13, TEXT, "normal"),
            (5.9, "IoU = 1.0 → perfect", 13, GREEN, "bold"),
            (5.2, "IoU = 0.0 → no overlap", 13, ACCENT2, "bold"),
        ]
        if "threshold" in phases_done:
            panel_lines += [
                (3.8, "Common thresholds:", 13, ORANGE, "bold"),
                (3.1, "IoU ≥ 0.5 → match", 13, TEXT, "normal"),
                (2.4, "IoU ≥ 0.75 → strict", 13, TEXT, "normal"),
                (1.4, "COCO uses multiple", 12, SUB, "normal"),
                (0.7, "thresholds: 0.5:0.05:0.95", 12, SUB, "normal"),
            ]
        else:
            panel_lines += [
                (3.8, "Foundation metric", 13, ORANGE, "bold"),
                (3.1, "for all detection", 13, TEXT, "normal"),
                (2.4, "evaluation", 13, TEXT, "normal"),
            ]
        draw_info_panel(fig, panel_lines)

        # ── Main area ──
        ax = fig.add_axes([0.36, 0.14, 0.60, 0.72])
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        ax.axis("off")

        # Ground truth box
        gt = Rectangle((1.5, 3.0), 4.0, 4.0, linewidth=3,
                        edgecolor=GREEN, facecolor="none", linestyle="-")
        ax.add_patch(gt)
        ax.text(3.5, 7.3, "Ground Truth", fontsize=14, ha="center",
                color=GREEN, fontweight="bold")

        # Predicted box
        pred = Rectangle((3.0, 2.0), 4.0, 4.0, linewidth=3,
                          edgecolor=ACCENT, facecolor="none", linestyle="--")
        ax.add_patch(pred)
        ax.text(5.0, 6.3, "Prediction", fontsize=14, ha="center",
                color=ACCENT, fontweight="bold")

        if "show_areas" in phases_done:
            # Intersection (overlap region)
            inter = Rectangle((3.0, 3.0), 2.5, 3.0,
                               facecolor=ORANGE, alpha=0.4, edgecolor=ORANGE, lw=2)
            ax.add_patch(inter)
            ax.text(4.25, 4.5, "Intersection", fontsize=12, ha="center",
                    va="center", color=ORANGE, fontweight="bold")

            # Union label
            ax.text(2.0, 2.3, "Union = A + B − Intersection",
                    fontsize=12, ha="left", color=SUB, style="italic")

        if "compute_iou" in phases_done:
            # Compute actual values
            inter_area = 2.5 * 3.0  # 7.5
            union_area = 4.0 * 4.0 + 4.0 * 4.0 - inter_area  # 24.5
            iou_val = inter_area / union_area

            # Formula box
            ax.text(7.5, 9.0, "IoU Formula", fontsize=15, ha="center",
                    color=TEXT, fontweight="bold")
            ax.add_patch(FancyBboxPatch((5.8, 7.5), 3.5, 1.2,
                         boxstyle="round,pad=0.2",
                         facecolor=PANEL_BG, edgecolor=ACCENT, lw=2))
            ax.text(7.55, 8.1, "IoU = Intersection / Union",
                    fontsize=13, ha="center", va="center",
                    color=TEXT, fontweight="bold")

            # Numeric example
            ax.add_patch(FancyBboxPatch((5.8, 5.5), 3.5, 1.7,
                         boxstyle="round,pad=0.2",
                         facecolor="lightyellow", edgecolor=ORANGE, lw=2))
            ax.text(7.55, 6.7, f"Intersection = {inter_area:.1f}",
                    fontsize=12, ha="center", color=ORANGE, fontweight="bold")
            ax.text(7.55, 6.1, f"Union = {union_area:.1f}",
                    fontsize=12, ha="center", color=SUB, fontweight="bold")
            ax.text(7.55, 5.4,
                    f"IoU = {inter_area:.1f} / {union_area:.1f} = {iou_val:.2f}",
                    fontsize=13, ha="center", color=GREEN,
                    fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.2",
                              facecolor="white", edgecolor=GREEN))

        if "threshold" in phases_done:
            # Show threshold examples as small diagrams
            examples = [
                ("High IoU ≥ 0.75", 0.85, GREEN),
                ("Medium IoU ≥ 0.5", 0.55, ORANGE),
                ("Low IoU < 0.5", 0.20, ACCENT2),
            ]
            for j, (label, iou, color) in enumerate(examples):
                bx = 6.0 + j * 1.5
                by = 2.0
                # Small box pair
                size = 0.8
                offset = size * (1 - iou) * 0.8
                ax.add_patch(Rectangle((bx, by), size, size,
                             facecolor="none", edgecolor=GREEN, lw=1.5))
                ax.add_patch(Rectangle((bx + offset, by + offset * 0.3),
                             size, size,
                             facecolor="none", edgecolor=ACCENT, lw=1.5,
                             linestyle="--"))
                ax.text(bx + size / 2 + offset / 2, by - 0.4,
                        f"IoU={iou:.2f}",
                        fontsize=10, ha="center", color=color,
                        fontweight="bold")
                ax.text(bx + size / 2 + offset / 2, by - 0.8,
                        label.split("IoU")[0].strip(),
                        fontsize=9, ha="center", color=color)

        # ── Formula bar ──
        fig.text(0.65, 0.05,
                 "IoU = |A ∩ B| / |A ∪ B|          "
                 "Higher IoU = better localization",
                 fontsize=14, color=TEXT, ha="center",
                 bbox=dict(boxstyle="round,pad=0.3", facecolor=PANEL_BG,
                           edgecolor=ACCENT))

        frames.append(fig_to_pil(fig))
        durs.append(4000)

    save_gif(frames, durs, "detection_metrics_01_iou.gif")


# =====================================================================
# SLIDE 2 — TP, FP, FN in Object Detection
# =====================================================================
def make_tp_fp_fn_slide():
    frames, durs = [], []
    phases = ["scene", "true_pos", "false_pos", "false_neg", "summary"]

    for pi, phase_up_to in enumerate(phases):
        phases_done = phases[:pi + 1]
        fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

        fig.text(0.5, 0.95, "TP, FP, FN in Object Detection",
                 fontsize=32, fontweight="bold", color=TEXT, ha="center")
        fig.text(0.5, 0.895,
                 "Classifying each prediction as correct or incorrect",
                 fontsize=17, color=SUB, ha="center", style="italic")

        # ── Info panel ──
        panel_lines = [
            (9.0, "Detection Outcomes", 16, ACCENT, "bold"),
            (7.8, "True Positive (TP):", 12, GREEN, "bold"),
            (7.1, "Correct detection", 12, TEXT, "normal"),
            (6.4, "IoU ≥ threshold", 12, TEXT, "normal"),
            (5.2, "False Positive (FP):", 12, ACCENT2, "bold"),
            (4.5, "Wrong detection", 12, TEXT, "normal"),
            (3.8, "No matching GT box", 12, TEXT, "normal"),
            (2.6, "False Negative (FN):", 12, ORANGE, "bold"),
            (1.9, "Missed object", 12, TEXT, "normal"),
            (1.2, "GT box with no match", 12, TEXT, "normal"),
        ]
        draw_info_panel(fig, panel_lines)

        # ── Main area — a "scene" with GT and predicted boxes ──
        ax = fig.add_axes([0.36, 0.14, 0.60, 0.72])
        ax.set_xlim(0, 12)
        ax.set_ylim(0, 10)
        ax.axis("off")
        ax.set_facecolor("#FAFAFA")
        ax.add_patch(FancyBboxPatch((0.05, 0.05), 11.9, 9.9,
                     boxstyle="round,pad=0.3",
                     facecolor="#FAFAFA", edgecolor=GRID_COLOR, lw=1))

        ax.text(6.0, 9.5, "Image with 3 objects (ground truth in green)",
                fontsize=13, ha="center", color=SUB, style="italic")

        # Ground truth boxes (always shown)
        gt_boxes = [
            (0.5, 5.0, 3.0, 3.5, "Cat"),      # left
            (4.5, 4.0, 3.0, 3.5, "Dog"),       # middle
            (8.5, 5.5, 3.0, 3.0, "Bird"),      # right
        ]
        for x, y, w, h, label in gt_boxes:
            ax.add_patch(Rectangle((x, y), w, h, linewidth=2.5,
                         edgecolor=GREEN, facecolor=GREEN, alpha=0.08))
            ax.text(x + w / 2, y + h + 0.2, label,
                    fontsize=11, ha="center", color=GREEN, fontweight="bold")

        # TP: prediction that matches "Cat" GT
        if "true_pos" in phases_done:
            ax.add_patch(Rectangle((0.7, 5.2), 2.8, 3.2, linewidth=2.5,
                         edgecolor=ACCENT, facecolor="none", linestyle="--"))
            ax.text(2.1, 4.5, "TP ✓", fontsize=16, ha="center",
                    color=GREEN, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.2",
                              facecolor="white", edgecolor=GREEN, alpha=0.9))
            ax.text(2.1, 3.8, "IoU = 0.82", fontsize=10, ha="center",
                    color=GREEN)

        # FP: prediction in empty area
        if "false_pos" in phases_done:
            ax.add_patch(Rectangle((4.0, 0.5), 2.5, 2.5, linewidth=2.5,
                         edgecolor=ACCENT2, facecolor=ACCENT2, alpha=0.08,
                         linestyle="--"))
            ax.text(5.25, 1.75, "FP ✗", fontsize=16, ha="center",
                    color=ACCENT2, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.2",
                              facecolor="white", edgecolor=ACCENT2, alpha=0.9))
            ax.text(5.25, 0.3, "No GT match", fontsize=10, ha="center",
                    color=ACCENT2)

        # FN: missed "Bird"
        if "false_neg" in phases_done:
            ax.text(10.0, 5.0, "FN !", fontsize=16, ha="center",
                    color=ORANGE, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.2",
                              facecolor="white", edgecolor=ORANGE, alpha=0.9))
            ax.text(10.0, 4.3, "Missed!", fontsize=10, ha="center",
                    color=ORANGE)
            # X over the bird GT
            ax.plot([8.5, 11.5], [5.5, 8.5], color=ORANGE, lw=2, alpha=0.5)
            ax.plot([8.5, 11.5], [8.5, 5.5], color=ORANGE, lw=2, alpha=0.5)

        # Summary counts
        if "summary" in phases_done:
            ax.add_patch(FancyBboxPatch((3.0, 0.2), 6.0, 1.2,
                         boxstyle="round,pad=0.2",
                         facecolor="lightyellow", edgecolor=ORANGE, lw=2))
            ax.text(6.0, 0.8,
                    "TP = 1     FP = 1     FN = 2  (Dog + Bird missed)",
                    fontsize=13, ha="center", va="center",
                    color=TEXT, fontweight="bold")

        # ── Formula bar ──
        fig.text(0.65, 0.05,
                 "A detection is TP if IoU ≥ threshold AND correct class     "
                 "Otherwise → FP or FN",
                 fontsize=14, color=TEXT, ha="center",
                 bbox=dict(boxstyle="round,pad=0.3", facecolor=PANEL_BG,
                           edgecolor=ACCENT))

        frames.append(fig_to_pil(fig))
        durs.append(4000)

    save_gif(frames, durs, "detection_metrics_02_tp_fp_fn.gif")


# =====================================================================
# SLIDE 3 — Precision & Recall
# =====================================================================
def make_precision_recall_slide():
    frames, durs = [], []
    phases = ["precision_def", "recall_def", "tradeoff", "example"]

    for pi, phase_up_to in enumerate(phases):
        phases_done = phases[:pi + 1]
        fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

        fig.text(0.5, 0.95, "Precision & Recall",
                 fontsize=32, fontweight="bold", color=TEXT, ha="center")
        fig.text(0.5, 0.895,
                 "Two complementary ways to measure detection quality",
                 fontsize=17, color=SUB, ha="center", style="italic")

        # ── Info panel ──
        panel_lines = [
            (9.0, "Key Intuition", 17, ACCENT, "bold"),
            (7.8, "Precision:", 14, GREEN, "bold"),
            (7.1, "\"Of what I detected,", 12, TEXT, "normal"),
            (6.4, "  how much is correct?\"", 12, TEXT, "normal"),
            (5.2, "Recall:", 14, ACCENT, "bold"),
            (4.5, "\"Of what exists,", 12, TEXT, "normal"),
            (3.8, "  how much did I find?\"", 12, TEXT, "normal"),
            (2.4, "Both range [0, 1]", 13, ORANGE, "bold"),
            (1.4, "Perfect detector:", 12, SUB, "normal"),
            (0.7, "P = 1.0, R = 1.0", 12, SUB, "normal"),
        ]
        draw_info_panel(fig, panel_lines)

        # ── Main area ──
        ax = fig.add_axes([0.36, 0.14, 0.60, 0.72])
        ax.set_xlim(0, 12)
        ax.set_ylim(0, 10)
        ax.axis("off")

        # ── Precision formula ──
        if "precision_def" in phases_done:
            ax.add_patch(FancyBboxPatch((0.3, 7.5), 5.0, 2.0,
                         boxstyle="round,pad=0.3",
                         facecolor="white", edgecolor=GREEN, lw=2.5))
            ax.text(2.8, 9.0, "Precision", fontsize=18, ha="center",
                    color=GREEN, fontweight="bold")
            ax.text(2.8, 8.3, "TP", fontsize=16, ha="center",
                    color=GREEN, fontweight="bold")
            ax.plot([1.6, 4.0], [8.05, 8.05], color=TEXT, lw=2)
            ax.text(2.8, 7.7, "TP + FP", fontsize=16, ha="center",
                    color=TEXT, fontweight="bold")

        # ── Recall formula ──
        if "recall_def" in phases_done:
            ax.add_patch(FancyBboxPatch((6.3, 7.5), 5.0, 2.0,
                         boxstyle="round,pad=0.3",
                         facecolor="white", edgecolor=ACCENT, lw=2.5))
            ax.text(8.8, 9.0, "Recall", fontsize=18, ha="center",
                    color=ACCENT, fontweight="bold")
            ax.text(8.8, 8.3, "TP", fontsize=16, ha="center",
                    color=ACCENT, fontweight="bold")
            ax.plot([7.6, 10.0], [8.05, 8.05], color=TEXT, lw=2)
            ax.text(8.8, 7.7, "TP + FN", fontsize=16, ha="center",
                    color=TEXT, fontweight="bold")

        # ── Tradeoff illustration ──
        if "tradeoff" in phases_done:
            ax.text(6.0, 6.8, "The Precision–Recall Tradeoff",
                    fontsize=15, ha="center", color=ORANGE, fontweight="bold")

            # Left: conservative detector
            ax.add_patch(FancyBboxPatch((0.5, 4.0), 4.5, 2.3,
                         boxstyle="round,pad=0.2",
                         facecolor=PANEL_BG, edgecolor=GREEN, lw=1.5))
            ax.text(2.75, 5.9, "Conservative Detector", fontsize=12,
                    ha="center", color=GREEN, fontweight="bold")
            ax.text(2.75, 5.3, "High confidence threshold",
                    fontsize=11, ha="center", color=SUB)
            ax.text(2.75, 4.7, "Precision ↑   Recall ↓",
                    fontsize=13, ha="center", color=TEXT, fontweight="bold")
            ax.text(2.75, 4.2, "Few detections, mostly correct",
                    fontsize=10, ha="center", color=SUB, style="italic")

            # Right: aggressive detector
            ax.add_patch(FancyBboxPatch((6.5, 4.0), 5.0, 2.3,
                         boxstyle="round,pad=0.2",
                         facecolor=PANEL_BG, edgecolor=ACCENT2, lw=1.5))
            ax.text(9.0, 5.9, "Aggressive Detector", fontsize=12,
                    ha="center", color=ACCENT2, fontweight="bold")
            ax.text(9.0, 5.3, "Low confidence threshold",
                    fontsize=11, ha="center", color=SUB)
            ax.text(9.0, 4.7, "Precision ↓   Recall ↑",
                    fontsize=13, ha="center", color=TEXT, fontweight="bold")
            ax.text(9.0, 4.2, "Many detections, some wrong",
                    fontsize=10, ha="center", color=SUB, style="italic")

            # Arrow between
            ax.annotate("", xy=(6.3, 5.1), xytext=(5.2, 5.1),
                        arrowprops=dict(arrowstyle="<->", color=ORANGE,
                                        lw=2.5))

        # ── Concrete example ──
        if "example" in phases_done:
            ax.add_patch(FancyBboxPatch((0.5, 0.3), 11.0, 3.2,
                         boxstyle="round,pad=0.3",
                         facecolor="lightyellow", edgecolor=ORANGE, lw=2))
            ax.text(6.0, 3.1, "Example: 10 objects in image, model makes 8 predictions",
                    fontsize=13, ha="center", color=TEXT, fontweight="bold")
            ax.text(6.0, 2.4,
                    "TP = 6  (correct detections)     "
                    "FP = 2  (false alarms)     "
                    "FN = 4  (missed objects)",
                    fontsize=12, ha="center", color=SUB)
            ax.text(3.5, 1.3,
                    "Precision = 6 / (6+2) = 0.75",
                    fontsize=14, ha="center", color=GREEN, fontweight="bold")
            ax.text(8.5, 1.3,
                    "Recall = 6 / (6+4) = 0.60",
                    fontsize=14, ha="center", color=ACCENT, fontweight="bold")
            ax.text(6.0, 0.6,
                    "75% of detections correct  ·  found 60% of all objects",
                    fontsize=11, ha="center", color=SUB, style="italic")

        # ── Formula bar ──
        fig.text(0.65, 0.05,
                 "Precision = TP/(TP+FP)          Recall = TP/(TP+FN)",
                 fontsize=14, color=TEXT, ha="center",
                 bbox=dict(boxstyle="round,pad=0.3", facecolor=PANEL_BG,
                           edgecolor=ACCENT))

        frames.append(fig_to_pil(fig))
        durs.append(4000)

    save_gif(frames, durs, "detection_metrics_03_precision_recall.gif")


# =====================================================================
# SLIDE 4 — PR Curve and AP
# =====================================================================
def make_pr_curve_slide():
    frames, durs = [], []
    phases = ["ranked_list", "pr_curve", "ap_area", "map_explain"]

    # Simulated ranked detections (sorted by confidence)
    # 1=TP, 0=FP for 10 detections, 8 total GT objects
    detections = [1, 1, 0, 1, 0, 1, 1, 0, 1, 0]
    n_gt = 8
    precisions = []
    recalls = []
    tp_accum = 0
    for i, d in enumerate(detections):
        tp_accum += d
        precisions.append(tp_accum / (i + 1))
        recalls.append(tp_accum / n_gt)

    # Interpolated PR curve (11-point or all-point)
    rec_interp = np.linspace(0, 1, 101)
    prec_interp = np.zeros_like(rec_interp)
    for i, r in enumerate(rec_interp):
        prec_at_r = [precisions[j] for j in range(len(recalls)) if recalls[j] >= r]
        prec_interp[i] = max(prec_at_r) if prec_at_r else 0.0

    ap_val = np.mean(prec_interp)

    for pi, phase_up_to in enumerate(phases):
        phases_done = phases[:pi + 1]
        fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

        fig.text(0.5, 0.95, "AP & mAP: Summarizing Detection Performance",
                 fontsize=30, fontweight="bold", color=TEXT, ha="center")
        fig.text(0.5, 0.895,
                 "From ranked detections to a single performance number",
                 fontsize=17, color=SUB, ha="center", style="italic")

        # ── Info panel ──
        if "map_explain" in phases_done:
            panel_lines = [
                (9.0, "mAP Explained", 17, ACCENT, "bold"),
                (7.8, "AP is per-class", 13, TEXT, "normal"),
                (6.8, "mAP = mean AP", 13, GREEN, "bold"),
                (6.1, "across all classes", 13, TEXT, "normal"),
                (4.8, "COCO mAP:", 13, ORANGE, "bold"),
                (4.1, "Average over IoU", 12, TEXT, "normal"),
                (3.4, "thresholds too", 12, TEXT, "normal"),
                (2.4, "mAP@0.5 = PASCAL", 12, ACCENT, "bold"),
                (1.6, "mAP@[.5:.95]", 12, ACCENT, "bold"),
                (0.9, "  = COCO primary", 12, TEXT, "normal"),
            ]
        else:
            panel_lines = [
                (9.0, "How AP Works", 17, ACCENT, "bold"),
                (7.8, "1. Rank detections", 13, TEXT, "normal"),
                (7.1, "   by confidence ↓", 13, TEXT, "normal"),
                (5.9, "2. Walk down list,", 13, TEXT, "normal"),
                (5.2, "   compute P & R", 13, TEXT, "normal"),
                (4.2, "3. Plot PR curve", 13, GREEN, "bold"),
                (3.2, "4. AP = area under", 13, ORANGE, "bold"),
                (2.5, "   the PR curve", 13, TEXT, "normal"),
                (1.4, "Higher AP = better", 12, SUB, "normal"),
                (0.7, "at all thresholds", 12, SUB, "normal"),
            ]
        draw_info_panel(fig, panel_lines)

        # ── Main area ──
        if "ranked_list" in phases_done and "pr_curve" not in phases_done:
            # Show the ranked list as a table
            ax = fig.add_axes([0.36, 0.14, 0.60, 0.72])
            ax.set_xlim(0, 12)
            ax.set_ylim(0, 10)
            ax.axis("off")

            ax.text(6.0, 9.4, "Ranked Detections (by confidence)",
                    fontsize=15, ha="center", color=TEXT, fontweight="bold")

            # Table headers
            headers = ["Rank", "Conf", "TP/FP", "Prec", "Recall"]
            hx = [1.0, 3.0, 5.0, 7.5, 10.0]
            for h, x in zip(headers, hx):
                ax.text(x, 8.8, h, fontsize=12, ha="center",
                        color=ACCENT, fontweight="bold")
            ax.plot([0.3, 11.5], [8.5, 8.5], color=GRID_COLOR, lw=1.5)

            confs = [0.95, 0.90, 0.85, 0.80, 0.70, 0.65, 0.55, 0.45, 0.35, 0.25]
            for i in range(len(detections)):
                y = 8.0 - i * 0.75
                tp_str = "TP" if detections[i] else "FP"
                tp_col = GREEN if detections[i] else ACCENT2
                ax.text(hx[0], y, str(i + 1), fontsize=11, ha="center", color=TEXT)
                ax.text(hx[1], y, f"{confs[i]:.2f}", fontsize=11, ha="center",
                        color=TEXT)
                ax.text(hx[2], y, tp_str, fontsize=11, ha="center",
                        color=tp_col, fontweight="bold")
                ax.text(hx[3], y, f"{precisions[i]:.2f}", fontsize=11,
                        ha="center", color=GREEN, fontweight="bold")
                ax.text(hx[4], y, f"{recalls[i]:.2f}", fontsize=11,
                        ha="center", color=ACCENT, fontweight="bold")

        else:
            # PR curve plot
            ax_plot = fig.add_axes([0.40, 0.16, 0.55, 0.68])

            if "pr_curve" in phases_done:
                # Raw PR points
                ax_plot.plot(recalls, precisions, "o-", color=ACCENT,
                             lw=2, markersize=6, label="Raw P-R points",
                             zorder=3)
                for i in range(len(recalls)):
                    col = GREEN if detections[i] else ACCENT2
                    ax_plot.plot(recalls[i], precisions[i], "o", color=col,
                                markersize=8, zorder=4)

            if "ap_area" in phases_done:
                # Interpolated curve and shaded area
                ax_plot.fill_between(rec_interp, prec_interp, alpha=0.15,
                                     color=ORANGE, zorder=1)
                ax_plot.plot(rec_interp, prec_interp, color=ORANGE, lw=2.5,
                             label="Interpolated", zorder=2, linestyle="--")

                ax_plot.text(0.45, 0.35, f"AP = {ap_val:.3f}",
                             fontsize=20, ha="center", va="center",
                             color=ORANGE, fontweight="bold",
                             bbox=dict(boxstyle="round,pad=0.3",
                                       facecolor="lightyellow",
                                       edgecolor=ORANGE))

            if "map_explain" in phases_done:
                # mAP box
                ax_plot.text(0.70, 0.15,
                             "mAP = mean of AP\n  across all classes",
                             fontsize=13, ha="center", va="center",
                             color=TEXT, fontweight="bold",
                             transform=ax_plot.transAxes,
                             bbox=dict(boxstyle="round,pad=0.4",
                                       facecolor=PANEL_BG,
                                       edgecolor=GREEN, lw=2))

            ax_plot.set_xlabel("Recall", fontsize=14, color=TEXT)
            ax_plot.set_ylabel("Precision", fontsize=14, color=TEXT)
            ax_plot.set_xlim(0, 1.05)
            ax_plot.set_ylim(0, 1.05)
            ax_plot.set_title("Precision–Recall Curve", fontsize=15,
                              fontweight="bold", color=TEXT, pad=10)
            ax_plot.grid(True, alpha=0.2)
            ax_plot.legend(fontsize=11, loc="upper right")

        # ── Formula bar ──
        fig.text(0.65, 0.05,
                 "AP = ∫ Precision(r) dr          "
                 "mAP = (1/C) Σ AP_c",
                 fontsize=14, color=TEXT, ha="center",
                 bbox=dict(boxstyle="round,pad=0.3", facecolor=PANEL_BG,
                           edgecolor=ACCENT))

        frames.append(fig_to_pil(fig))
        durs.append(5000)

    save_gif(frames, durs, "detection_metrics_04_ap_map.gif")


# =====================================================================
# SLIDE 5 — F1 Score and Metrics Summary
# =====================================================================
def make_summary_slide():
    frames, durs = [], []
    phases = ["f1_score", "confusion", "all_metrics"]

    for pi, phase_up_to in enumerate(phases):
        phases_done = phases[:pi + 1]
        fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

        fig.text(0.5, 0.95, "F1 Score & Metrics Overview",
                 fontsize=32, fontweight="bold", color=TEXT, ha="center")
        fig.text(0.5, 0.895,
                 "Bringing it all together for model evaluation",
                 fontsize=17, color=SUB, ha="center", style="italic")

        # ── Info panel ──
        panel_lines = [
            (9.0, "F1 Score", 17, ACCENT, "bold"),
            (7.8, "Harmonic mean of", 13, TEXT, "normal"),
            (7.1, "Precision & Recall", 13, TEXT, "normal"),
            (5.9, "Balances both", 13, GREEN, "bold"),
            (5.2, "into one number", 13, TEXT, "normal"),
            (3.8, "F1 = 1.0 → perfect", 13, GREEN, "bold"),
            (3.1, "F1 = 0.0 → worst", 13, ACCENT2, "bold"),
            (1.8, "Useful when you", 12, SUB, "normal"),
            (1.1, "need a single metric", 12, SUB, "normal"),
        ]
        draw_info_panel(fig, panel_lines)

        # ── Main area ──
        ax = fig.add_axes([0.36, 0.14, 0.60, 0.72])
        ax.set_xlim(0, 12)
        ax.set_ylim(0, 10)
        ax.axis("off")

        # ── F1 formula ──
        if "f1_score" in phases_done:
            ax.add_patch(FancyBboxPatch((1.5, 7.2), 9.0, 2.5,
                         boxstyle="round,pad=0.3",
                         facecolor="white", edgecolor=PURPLE, lw=2.5))
            ax.text(6.0, 9.2, "F1 Score", fontsize=20, ha="center",
                    color=PURPLE, fontweight="bold")

            ax.text(6.0, 8.4, "2 × Precision × Recall", fontsize=17,
                    ha="center", color=PURPLE, fontweight="bold")
            ax.plot([3.5, 8.5], [8.1, 8.1], color=TEXT, lw=2)
            ax.text(6.0, 7.6, "Precision + Recall", fontsize=17,
                    ha="center", color=TEXT, fontweight="bold")

            # Example
            p, r = 0.75, 0.60
            f1 = 2 * p * r / (p + r)
            ax.text(6.0, 6.6,
                    f"Example:  P = {p}  R = {r}  →  F1 = {f1:.3f}",
                    fontsize=14, ha="center", color=SUB,
                    bbox=dict(boxstyle="round,pad=0.3",
                              facecolor="lightyellow", edgecolor=ORANGE))

        # ── Confusion-style visual ──
        if "confusion" in phases_done:
            cx, cy = 3.0, 2.0
            bw, bh = 3.5, 2.0
            # 2x2 grid
            labels = [
                (0, 0, "TP", GREEN, "Correct\ndetection"),
                (1, 0, "FP", ACCENT2, "False\nalarm"),
                (0, 1, "FN", ORANGE, "Missed\nobject"),
                (1, 1, "TN", GRID_COLOR, "Correct\nrejection"),
            ]
            for col_i, row_i, lab, color, desc in labels:
                x = cx + col_i * bw / 2
                y = cy + (1 - row_i) * bh / 2
                alpha = 0.15 if lab != "TN" else 0.05
                ax.add_patch(Rectangle((x, y), bw / 2 - 0.1, bh / 2 - 0.1,
                             facecolor=color, edgecolor=color, alpha=alpha,
                             lw=1.5))
                ax.text(x + bw / 4 - 0.05, y + bh / 4 + 0.1, lab,
                        fontsize=16, ha="center", va="center",
                        color=color, fontweight="bold")
                ax.text(x + bw / 4 - 0.05, y + bh / 4 - 0.35, desc,
                        fontsize=8, ha="center", va="center", color=color)

            # Axis labels
            ax.text(cx + bw / 4, cy + bh + 0.2, "Predicted +",
                    fontsize=11, ha="center", color=TEXT, fontweight="bold")
            ax.text(cx + 3 * bw / 4, cy + bh + 0.2, "Predicted −",
                    fontsize=11, ha="center", color=TEXT, fontweight="bold")
            ax.text(cx - 0.3, cy + 3 * bh / 4, "Actual\n  +",
                    fontsize=10, ha="center", color=TEXT, fontweight="bold")
            ax.text(cx - 0.3, cy + bh / 4, "Actual\n  −",
                    fontsize=10, ha="center", color=TEXT, fontweight="bold")

            ax.text(3.0 + bw / 2, 1.5, "Confusion Matrix",
                    fontsize=12, ha="center", color=SUB, fontweight="bold")

        # ── All metrics summary ──
        if "all_metrics" in phases_done:
            metrics = [
                ("IoU", "Box overlap quality", ACCENT),
                ("Precision", "Detection accuracy", GREEN),
                ("Recall", "Detection completeness", ACCENT),
                ("AP", "Area under PR curve", ORANGE),
                ("mAP", "Mean AP across classes", ACCENT2),
                ("F1", "Balance of P and R", PURPLE),
            ]
            ax.text(9.5, 6.4, "Metrics Cheatsheet",
                    fontsize=14, ha="center", color=TEXT, fontweight="bold")

            for j, (name, desc, color) in enumerate(metrics):
                y = 5.7 - j * 0.7
                ax.add_patch(FancyBboxPatch((7.2, y - 0.25), 4.5, 0.5,
                             boxstyle="round,pad=0.1",
                             facecolor="white", edgecolor=color, lw=1.5))
                ax.text(7.5, y, name, fontsize=12, ha="left", va="center",
                        color=color, fontweight="bold")
                ax.text(9.0, y, desc, fontsize=10, ha="left", va="center",
                        color=SUB)

        # ── Formula bar ──
        fig.text(0.65, 0.05,
                 "F1 = 2PR/(P+R)          "
                 "Higher is better for all metrics          "
                 "mAP is the gold standard",
                 fontsize=13, color=TEXT, ha="center",
                 bbox=dict(boxstyle="round,pad=0.3", facecolor=PANEL_BG,
                           edgecolor=ACCENT))

        frames.append(fig_to_pil(fig))
        durs.append(4000)

    save_gif(frames, durs, "detection_metrics_05_f1_summary.gif")


# =====================================================================
# Main
# =====================================================================
if __name__ == "__main__":
    print("Generating detection metrics slides...")
    make_iou_slide()
    make_tp_fp_fn_slide()
    make_precision_recall_slide()
    make_pr_curve_slide()
    make_summary_slide()
    print("Done! All 5 slides generated.")
