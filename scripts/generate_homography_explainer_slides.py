"""Generate GIF slides explaining Homography & Image Stitching for a CV course lecture."""

import os
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, ConnectionPatch
from PIL import Image

# --- Paths ---
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(SCRIPT_DIR, "demo_photos")
SLIDE_PATH = os.path.join(SCRIPT_DIR, "demo_photos",
                          "Lecture 6_ Low Level Computer Vision.jpg")
BUOY_PATH = os.path.join(SCRIPT_DIR, "demo_photos",
                         "Buoy #2 Patrick SOFAR Deployment.JPG")

# --- Colors ---
GREEN = "#27ae60"
RED = "#e74c3c"
BLUE = "#3498db"
ORANGE = "#f39c12"
TEXT_COLOR = "#222222"
BG = "white"


def generate_slide_gif(render_func, out_name, fade_frames=15, hold_frames=20):
    """Generate a single slide GIF that plays once."""
    frames = []
    durations = []

    for i in range(fade_frames):
        progress = i / (fade_frames - 1)
        frame = render_func(progress)
        frames.append(frame)
        durations.append(80)

    for _ in range(hold_frames):
        frame = render_func(1.0)
        frames.append(frame)
        durations.append(150)

    target_size = frames[0].size
    frames = [f.resize(target_size, Image.LANCZOS) if f.size != target_size else f
              for f in frames]

    frames_q = [f.quantize(colors=64, method=Image.Quantize.MEDIANCUT,
                           dither=Image.Dither.FLOYDSTEINBERG).convert("RGB")
                for f in frames]

    out_path = os.path.join(OUT_DIR, out_name)
    frames_q[0].save(
        out_path,
        save_all=True,
        append_images=frames_q[1:],
        duration=durations,
        loop=1,
        optimize=True,
    )
    print(f"  Saved: {out_name}")
    return out_path


def fig_to_frame(fig):
    """Convert a matplotlib figure to a PIL Image and close it."""
    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    frame = Image.frombytes("RGB", (w, h), fig.canvas.tostring_rgb())
    plt.close(fig)
    return frame


def load_buoy(size=150):
    """Load the buoy photo, crop to the buoy region, resize."""
    img = Image.open(BUOY_PATH).convert("RGB")
    img = img.crop((2800, 900, 4400, 2500))
    img = img.resize((size, size), Image.LANCZOS)
    return np.array(img)


def apply_transform_pil(img_arr, matrix_3x3, out_size=None):
    """Apply a 3x3 projective transform via PIL (inverse mapping)."""
    img = Image.fromarray(img_arr)
    if out_size is None:
        out_size = img.size
    inv = np.linalg.inv(matrix_3x3)
    coeffs = inv.flatten()[:8]
    transformed = img.transform(out_size, Image.PERSPECTIVE,
                                coeffs, Image.BICUBIC)
    return np.array(transformed)


def load_and_split():
    """Load the lecture slide and extract the two aerial images."""
    slide = Image.open(SLIDE_PATH).convert("RGB")
    arr = np.array(slide)
    h, w = arr.shape[:2]
    top = int(h * 0.36)
    bot = int(h * 0.98)
    mid = w // 2
    margin = int(w * 0.02)

    img_left = arr[top:bot, margin:mid - margin]
    img_right = arr[top:bot, mid + margin:w - margin]

    target_h, target_w = 250, 300
    img_left = np.array(Image.fromarray(img_left).resize(
        (target_w, target_h), Image.LANCZOS))
    img_right = np.array(Image.fromarray(img_right).resize(
        (target_w, target_h), Image.LANCZOS))
    return img_left, img_right


# ============ SLIDE 1: What Is a Homography? ============
def render_slide1(progress):
    """What Is a Homography?"""
    fig = plt.figure(figsize=(12, 6.75), facecolor=BG, dpi=80)

    fig.text(0.5, 0.94, "What Is a Homography?",
             fontsize=28, fontweight='bold', color=TEXT_COLOR, ha='center')
    fig.text(0.5, 0.88, "The same flat surface, two camera angles, one mapping",
             fontsize=14, color='#666666', ha='center', style='italic')

    # Draw two "images" as rectangles with perspective-distorted inner quads
    ax = fig.add_axes([0.05, 0.15, 0.90, 0.68])
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    ax.axis('off')

    # Phase 1 (0-0.2): Show Image A with 4 labeled corners
    if progress >= 0:
        alpha_a = min(1.0, progress / 0.2) if progress < 0.2 else 1.0

        # Image A frame
        rect_a = plt.Polygon([[0.5, 1.0], [4.0, 1.0], [4.0, 5.0], [0.5, 5.0]],
                              fill=True, facecolor='#eaf2f8', edgecolor=BLUE,
                              linewidth=2, alpha=alpha_a)
        ax.add_patch(rect_a)
        ax.text(2.25, 5.3, "Image A", fontsize=14, fontweight='bold',
                color=BLUE, ha='center', alpha=alpha_a)

        # Perspective quad inside A (like a poster viewed straight-on)
        quad_a = np.array([[1.0, 1.5], [3.5, 1.5], [3.5, 4.5], [1.0, 4.5]])
        poly_a = plt.Polygon(quad_a, fill=True, facecolor='#d5f5e3',
                              edgecolor=GREEN, linewidth=2, alpha=0.6 * alpha_a)
        ax.add_patch(poly_a)

        # Corner points
        labels_a = ["1", "2", "3", "4"]
        for i, (x, y) in enumerate(quad_a):
            ax.plot(x, y, 'o', color=GREEN, markersize=10, alpha=alpha_a, zorder=5)
            ax.text(x - 0.25, y + 0.2, labels_a[i], fontsize=11,
                    fontweight='bold', color=GREEN, alpha=alpha_a)

    # Phase 2 (0.2-0.5): Show Image B with distorted quad
    if progress > 0.2:
        alpha_b = min(1.0, (progress - 0.2) / 0.3)

        # Image B frame
        rect_b = plt.Polygon([[6.0, 1.0], [9.5, 1.0], [9.5, 5.0], [6.0, 5.0]],
                              fill=True, facecolor='#fdedec', edgecolor=RED,
                              linewidth=2, alpha=alpha_b)
        ax.add_patch(rect_b)
        ax.text(7.75, 5.3, "Image B", fontsize=14, fontweight='bold',
                color=RED, ha='center', alpha=alpha_b)

        # Perspective-distorted quad in B (trapezoid — viewed at angle)
        quad_b = np.array([[6.8, 1.8], [9.0, 2.0], [8.7, 4.6], [6.5, 4.2]])
        poly_b = plt.Polygon(quad_b, fill=True, facecolor='#fadbd8',
                              edgecolor=RED, linewidth=2, alpha=0.6 * alpha_b)
        ax.add_patch(poly_b)

        labels_b = ["1'", "2'", "3'", "4'"]
        for i, (x, y) in enumerate(quad_b):
            ax.plot(x, y, 'o', color=RED, markersize=10, alpha=alpha_b, zorder=5)
            ax.text(x + 0.15, y + 0.2, labels_b[i], fontsize=11,
                    fontweight='bold', color=RED, alpha=alpha_b)

    # Phase 3 (0.5-0.8): Curved arrows connecting corresponding points
    if progress > 0.5:
        alpha_arr = min(1.0, (progress - 0.5) / 0.3)
        quad_a_pts = np.array([[1.0, 1.5], [3.5, 1.5], [3.5, 4.5], [1.0, 4.5]])
        quad_b_pts = np.array([[6.8, 1.8], [9.0, 2.0], [8.7, 4.6], [6.5, 4.2]])

        for i in range(4):
            arrow = FancyArrowPatch(
                (quad_a_pts[i, 0], quad_a_pts[i, 1]),
                (quad_b_pts[i, 0], quad_b_pts[i, 1]),
                arrowstyle='-|>', mutation_scale=15,
                connectionstyle='arc3,rad=0.3',
                color=ORANGE, linewidth=2, alpha=alpha_arr, zorder=6)
            ax.add_patch(arrow)

        # H label
        ax.text(5.0, 3.8, "H", fontsize=30, fontweight='bold', color=ORANGE,
                ha='center', va='center', alpha=alpha_arr,
                bbox=dict(boxstyle='round,pad=0.3', facecolor='white',
                          edgecolor=ORANGE, alpha=0.9 * alpha_arr))
        ax.text(5.0, 2.8, "maps A \u2192 B", fontsize=12, color=ORANGE,
                ha='center', alpha=alpha_arr, fontweight='bold')

    # Phase 4 (0.8-1.0): Bottom text
    if progress > 0.8:
        alpha_t = min(1.0, (progress - 0.8) / 0.2)
        fig.text(0.5, 0.08,
                 "A homography maps points from one image of a flat surface to another",
                 fontsize=14, fontweight='bold', color=TEXT_COLOR, ha='center',
                 alpha=alpha_t,
                 bbox=dict(boxstyle='round,pad=0.4', facecolor='#eaf2f8',
                           edgecolor=BLUE, alpha=0.8 * alpha_t))
        fig.text(0.5, 0.02,
                 "Works for any flat surface: walls, ground, documents, building facades",
                 fontsize=11, color='#666666', ha='center', style='italic',
                 alpha=alpha_t)

    return fig_to_frame(fig)


# ============ SLIDE 2: Why Homogeneous Coordinates? ============
def render_slide2(progress):
    """Why Homogeneous Coordinates?"""
    fig = plt.figure(figsize=(12, 6.75), facecolor=BG, dpi=80)

    fig.text(0.5, 0.94, "Why Homogeneous Coordinates?",
             fontsize=28, fontweight='bold', color=TEXT_COLOR, ha='center')
    fig.text(0.5, 0.88, "Regular coordinates can't do perspective in one step",
             fontsize=14, color='#666666', ha='center', style='italic')

    ax = fig.add_axes([0.05, 0.08, 0.90, 0.75])
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 8)
    ax.axis('off')

    # Phase 1 (0-0.3): Show the problem — translation can't be 2x2 multiply
    if progress >= 0:
        alpha1 = min(1.0, progress / 0.3) if progress < 0.3 else 1.0

        # Problem box
        box1 = FancyBboxPatch((0.3, 5.5), 4.2, 1.8, boxstyle="round,pad=0.1",
                               facecolor=RED, alpha=0.1 * alpha1,
                               edgecolor=RED, linewidth=2,
                               transform=ax.transData)
        ax.add_patch(box1)
        ax.text(2.4, 7.0, "The Problem", fontsize=14, fontweight='bold',
                color=RED, ha='center', alpha=alpha1)
        ax.text(2.4, 6.3, "Translation: (x,y) \u2192 (x+tx, y+ty)",
                fontsize=12, color=TEXT_COLOR, ha='center', alpha=alpha1,
                fontfamily='monospace')
        ax.text(2.4, 5.8, "Needs addition \u2014 can't be a 2\u00d72 multiply!",
                fontsize=11, color=RED, ha='center', alpha=alpha1)

        # Perspective problem
        box1b = FancyBboxPatch((5.3, 5.5), 4.4, 1.8, boxstyle="round,pad=0.1",
                                facecolor=RED, alpha=0.1 * alpha1,
                                edgecolor=RED, linewidth=2,
                                transform=ax.transData)
        ax.add_patch(box1b)
        ax.text(7.5, 7.0, "Even Worse", fontsize=14, fontweight='bold',
                color=RED, ha='center', alpha=alpha1)
        ax.text(7.5, 6.3, "Perspective: x' = (ax+by+c)/(gx+hy+1)",
                fontsize=11, color=TEXT_COLOR, ha='center', alpha=alpha1,
                fontfamily='monospace')
        ax.text(7.5, 5.8, "Division?! Can't be a simple multiply!",
                fontsize=11, color=RED, ha='center', alpha=alpha1)

    # Phase 2 (0.3-0.6): The trick — add a 1
    if progress > 0.3:
        alpha2 = min(1.0, (progress - 0.3) / 0.3)

        box2 = FancyBboxPatch((0.5, 2.8), 9.0, 2.2, boxstyle="round,pad=0.1",
                               facecolor=GREEN, alpha=0.12 * alpha2,
                               edgecolor=GREEN, linewidth=2,
                               transform=ax.transData)
        ax.add_patch(box2)
        ax.text(5.0, 4.7, "The Trick: Add a 1 \u2192 Homogeneous Coordinates",
                fontsize=15, fontweight='bold', color=GREEN,
                ha='center', alpha=alpha2)
        ax.text(5.0, 4.0, "(x, y)  \u2192  (x, y, 1)",
                fontsize=16, color=TEXT_COLOR, ha='center', alpha=alpha2,
                fontfamily='monospace', fontweight='bold')
        ax.text(5.0, 3.3, "Now a 3\u00d73 matrix can handle translation, rotation,",
                fontsize=12, color=TEXT_COLOR, ha='center', alpha=alpha2)
        ax.text(5.0, 2.9, "scaling, AND perspective \u2014 all in one multiply!",
                fontsize=12, color=TEXT_COLOR, ha='center', alpha=alpha2)

    # Phase 3 (0.6-0.8): The pipeline
    if progress > 0.6:
        alpha3 = min(1.0, (progress - 0.6) / 0.2)

        ax.text(1.0, 1.8, "(x, y, 1)", fontsize=14, fontweight='bold',
                color=BLUE, ha='center', alpha=alpha3, fontfamily='monospace')
        ax.text(2.5, 1.8, "\u00d7 H \u2192", fontsize=14, color=TEXT_COLOR,
                ha='center', alpha=alpha3)
        ax.text(4.2, 1.8, "(x', y', w')", fontsize=14, fontweight='bold',
                color=ORANGE, ha='center', alpha=alpha3, fontfamily='monospace')
        ax.text(5.8, 1.8, "\u2192", fontsize=14, color=TEXT_COLOR,
                ha='center', alpha=alpha3)
        ax.text(7.8, 1.8, "(x'/w', y'/w')", fontsize=14, fontweight='bold',
                color=GREEN, ha='center', alpha=alpha3, fontfamily='monospace')
        ax.text(7.8, 1.3, "final result!", fontsize=11, color=GREEN,
                ha='center', alpha=alpha3, fontweight='bold')

    # Phase 4 (0.8-1.0): Key insight
    if progress > 0.8:
        alpha4 = min(1.0, (progress - 0.8) / 0.2)
        ax.text(5.0, 0.5,
                "The w' term is what creates the perspective effect!",
                fontsize=14, fontweight='bold', color=ORANGE, ha='center',
                alpha=alpha4,
                bbox=dict(boxstyle='round,pad=0.4', facecolor=ORANGE,
                          alpha=0.15 * alpha4))

    return fig_to_frame(fig)


# ============ SLIDE 3: The 3x3 Homography Matrix ============
# Pre-load buoy for slide 3
print("Loading buoy image for slide 3...")
BUOY_ARR = load_buoy(150)

# Pre-compute perspective warp for slide 3
M_PROJ = np.array([[1.2, 0.15, 5],
                    [0.1, 1.1, 5],
                    [0.0008, 0.0005, 1]], dtype=float)
BUOY_WARPED = apply_transform_pil(BUOY_ARR, M_PROJ, out_size=(180, 180))


def render_slide3(progress):
    """The 3x3 Homography Matrix."""
    fig = plt.figure(figsize=(12, 6.75), facecolor=BG, dpi=80)

    fig.text(0.5, 0.94, "The 3\u00d73 Homography Matrix",
             fontsize=28, fontweight='bold', color=TEXT_COLOR, ha='center')
    fig.text(0.5, 0.88, "Color-coded structure: what each part does",
             fontsize=14, color='#666666', ha='center', style='italic')

    # Left half: Matrix with color-coded blocks
    ax_m = fig.add_axes([0.03, 0.12, 0.45, 0.70])
    ax_m.set_xlim(0, 10)
    ax_m.set_ylim(0, 10)
    ax_m.axis('off')

    # Phase 1 (0-0.3): Show the matrix with labeled regions
    if progress >= 0:
        alpha1 = min(1.0, progress / 0.3) if progress < 0.3 else 1.0

        ax_m.text(1.0, 7.0, "H =", fontsize=22, fontweight='bold',
                  color=TEXT_COLOR, ha='center', va='center', alpha=alpha1)

        # Brackets
        ax_m.text(2.0, 5.5, "[", fontsize=60, color=TEXT_COLOR,
                  ha='center', va='center', alpha=alpha1)
        ax_m.text(8.5, 5.5, "]", fontsize=60, color=TEXT_COLOR,
                  ha='center', va='center', alpha=alpha1)

        # Top-left 2x2 (rotation & scale) - BLUE
        for (x, y, txt) in [(3.5, 7.0, "h\u2081\u2081"), (5.5, 7.0, "h\u2081\u2082"),
                             (3.5, 5.5, "h\u2082\u2081"), (5.5, 5.5, "h\u2082\u2082")]:
            ax_m.text(x, y, txt, fontsize=18, fontweight='bold', color=BLUE,
                      ha='center', va='center', alpha=alpha1)
        box_rs = FancyBboxPatch((2.5, 4.8), 4.0, 3.0, boxstyle="round,pad=0.15",
                                 facecolor=BLUE, alpha=0.08 * alpha1,
                                 edgecolor=BLUE, linewidth=1.5,
                                 transform=ax_m.transData)
        ax_m.add_patch(box_rs)
        ax_m.text(4.5, 8.3, "Rotation & Scale", fontsize=10, color=BLUE,
                  ha='center', fontweight='bold', alpha=alpha1)

        # Top-right 2x1 (translation) - GREEN
        for (x, y, txt) in [(7.5, 7.0, "h\u2081\u2083"), (7.5, 5.5, "h\u2082\u2083")]:
            ax_m.text(x, y, txt, fontsize=18, fontweight='bold', color=GREEN,
                      ha='center', va='center', alpha=alpha1)
        box_t = FancyBboxPatch((6.8, 4.8), 1.4, 3.0, boxstyle="round,pad=0.15",
                                facecolor=GREEN, alpha=0.08 * alpha1,
                                edgecolor=GREEN, linewidth=1.5,
                                transform=ax_m.transData)
        ax_m.add_patch(box_t)
        ax_m.text(7.5, 8.3, "Translation", fontsize=10, color=GREEN,
                  ha='center', fontweight='bold', alpha=alpha1)

        # Bottom-left 1x2 (perspective) - ORANGE
        for (x, y, txt) in [(3.5, 4.0, "h\u2083\u2081"), (5.5, 4.0, "h\u2083\u2082")]:
            ax_m.text(x, y, txt, fontsize=18, fontweight='bold', color=ORANGE,
                      ha='center', va='center', alpha=alpha1)
        box_p = FancyBboxPatch((2.5, 3.3), 4.0, 1.4, boxstyle="round,pad=0.15",
                                facecolor=ORANGE, alpha=0.08 * alpha1,
                                edgecolor=ORANGE, linewidth=1.5,
                                transform=ax_m.transData)
        ax_m.add_patch(box_p)
        ax_m.text(4.5, 3.0, "Perspective", fontsize=10, color=ORANGE,
                  ha='center', fontweight='bold', alpha=alpha1)

        # Bottom-right 1x1 (scale) - GRAY
        ax_m.text(7.5, 4.0, "1", fontsize=18, fontweight='bold', color='#888888',
                  ha='center', va='center', alpha=alpha1)
        ax_m.text(7.5, 3.0, "(scale=1)", fontsize=9, color='#888888',
                  ha='center', alpha=alpha1)

    # Phase 2 (0.3-0.5): Show the formula
    if progress > 0.3:
        alpha2 = min(1.0, (progress - 0.3) / 0.2)
        ax_m.text(5.0, 1.5, "H \u00b7 [x, y, 1]\u1d40 = [x', y', w']\u1d40",
                  fontsize=14, fontweight='bold', color=TEXT_COLOR,
                  ha='center', alpha=alpha2, fontfamily='monospace')

    # Right half: before/after warp
    if progress > 0.5:
        alpha3 = min(1.0, (progress - 0.5) / 0.3)

        # Before
        ax_b = fig.add_axes([0.52, 0.35, 0.20, 0.45])
        ax_b.imshow(BUOY_ARR, alpha=alpha3)
        ax_b.axis('off')
        ax_b.set_title("Before", fontsize=12, fontweight='bold', color=BLUE,
                        pad=4, alpha=alpha3)

        # Arrow
        fig.text(0.73, 0.58, "\u2192 H", fontsize=16, fontweight='bold',
                 color=ORANGE, ha='center', va='center', alpha=alpha3)

        # After
        ax_a = fig.add_axes([0.76, 0.35, 0.22, 0.45])
        ax_a.imshow(BUOY_WARPED, alpha=alpha3)
        ax_a.axis('off')
        ax_a.set_title("After", fontsize=12, fontweight='bold', color=RED,
                        pad=4, alpha=alpha3)

    # Phase 4 (0.8-1.0): DOF note
    if progress > 0.8:
        alpha4 = min(1.0, (progress - 0.8) / 0.2)
        fig.text(0.5, 0.08,
                 "8 degrees of freedom (9 entries - 1 for scale) \u2192 need 8 equations",
                 fontsize=13, fontweight='bold', color=TEXT_COLOR, ha='center',
                 alpha=alpha4,
                 bbox=dict(boxstyle='round,pad=0.4', facecolor='#eaf2f8',
                           edgecolor=BLUE, alpha=0.8 * alpha4))

    return fig_to_frame(fig)


# ============ SLIDE 4: 4 Points Are All You Need ============
def render_slide4(progress):
    """4 Points Are All You Need."""
    fig = plt.figure(figsize=(12, 6.75), facecolor=BG, dpi=80)

    fig.text(0.5, 0.94, "4 Points Are All You Need",
             fontsize=28, fontweight='bold', color=TEXT_COLOR, ha='center')
    fig.text(0.5, 0.88, "DLT: Direct Linear Transform",
             fontsize=14, color='#666666', ha='center', style='italic')

    # Left side: two synthetic images with 4 matched points
    ax_l = fig.add_axes([0.04, 0.18, 0.28, 0.62])
    ax_l.set_xlim(0, 10)
    ax_l.set_ylim(0, 10)
    ax_l.axis('off')

    ax_r = fig.add_axes([0.34, 0.18, 0.28, 0.62])
    ax_r.set_xlim(0, 10)
    ax_r.set_ylim(0, 10)
    ax_r.axis('off')

    # Image A rectangle
    pts_a = np.array([[2, 2], [8, 2], [8, 8], [2, 8]])
    # Image B trapezoid (perspective distorted)
    pts_b = np.array([[3, 2.5], [8.5, 3], [8, 8.5], [2.5, 7.5]])

    colors_pt = [GREEN, RED, BLUE, ORANGE]
    labels = ["1", "2", "3", "4"]

    # Phase 1 (0-0.25): Show points on left image
    if progress >= 0:
        alpha1 = min(1.0, progress / 0.25) if progress < 0.25 else 1.0

        # Image A background
        rect_a = plt.Polygon(pts_a, fill=True, facecolor='#eaf2f8',
                              edgecolor=BLUE, linewidth=2, alpha=0.5 * alpha1)
        ax_l.add_patch(rect_a)
        ax_l.set_title("Image A", fontsize=13, fontweight='bold', color=BLUE,
                        pad=4, alpha=alpha1)

        for i in range(4):
            ax_l.plot(pts_a[i, 0], pts_a[i, 1], 'o', color=colors_pt[i],
                      markersize=14, alpha=alpha1, zorder=5)
            ax_l.text(pts_a[i, 0] + 0.4, pts_a[i, 1] + 0.4, labels[i],
                      fontsize=12, fontweight='bold', color=colors_pt[i],
                      alpha=alpha1)

    # Phase 2 (0.25-0.5): Show corresponding points on right image + arrows
    if progress > 0.25:
        alpha2 = min(1.0, (progress - 0.25) / 0.25)

        # Image B background
        rect_b = plt.Polygon(pts_b, fill=True, facecolor='#fdedec',
                              edgecolor=RED, linewidth=2, alpha=0.5 * alpha2)
        ax_r.add_patch(rect_b)
        ax_r.set_title("Image B", fontsize=13, fontweight='bold', color=RED,
                        pad=4, alpha=alpha2)

        for i in range(4):
            ax_r.plot(pts_b[i, 0], pts_b[i, 1], 'o', color=colors_pt[i],
                      markersize=14, alpha=alpha2, zorder=5)
            ax_r.text(pts_b[i, 0] + 0.4, pts_b[i, 1] + 0.4, labels[i] + "'",
                      fontsize=12, fontweight='bold', color=colors_pt[i],
                      alpha=alpha2)

            # Connecting arrows
            con = ConnectionPatch(
                xyA=(pts_a[i, 0], pts_a[i, 1]), coordsA=ax_l.transData,
                xyB=(pts_b[i, 0], pts_b[i, 1]), coordsB=ax_r.transData,
                arrowstyle='-|>', mutation_scale=12,
                color=colors_pt[i], linewidth=2, alpha=0.7 * alpha2)
            fig.add_artist(con)

    # Right side: equation counting
    ax_eq = fig.add_axes([0.65, 0.18, 0.33, 0.62])
    ax_eq.set_xlim(0, 10)
    ax_eq.set_ylim(0, 10)
    ax_eq.axis('off')

    # Phase 3 (0.5-0.75): Equation count
    if progress > 0.5:
        alpha3 = min(1.0, (progress - 0.5) / 0.25)

        ax_eq.text(5, 9.0, "The Math", fontsize=16, fontweight='bold',
                   color=TEXT_COLOR, ha='center', alpha=alpha3)

        steps = [
            (8.0, "Each match (x,y) \u2194 (x',y')", TEXT_COLOR),
            (7.2, "gives 2 equations", TEXT_COLOR),
            (6.0, "H has 9 entries - 1 for scale", BLUE),
            (5.2, "= 8 unknowns", BLUE),
            (3.8, "4 matches \u00d7 2 equations", GREEN),
            (3.0, "= 8 equations \u2192 Solve!", GREEN),
        ]
        for y_pos, text, color in steps:
            step_alpha = min(1.0, (progress - 0.5) / 0.15) if y_pos > 5 else \
                         min(1.0, (progress - 0.55) / 0.15) if y_pos > 4 else \
                         min(1.0, (progress - 0.6) / 0.15)
            step_alpha = max(0, min(1.0, step_alpha))
            ax_eq.text(5, y_pos, text, fontsize=12, color=color,
                       ha='center', alpha=step_alpha * alpha3, fontweight='bold')

    # Phase 4 (0.75-1.0): RANSAC note
    if progress > 0.75:
        alpha4 = min(1.0, (progress - 0.75) / 0.25)
        fig.text(0.5, 0.08,
                 "In practice: use RANSAC with many more matches for robustness",
                 fontsize=13, fontweight='bold', color=ORANGE, ha='center',
                 alpha=alpha4,
                 bbox=dict(boxstyle='round,pad=0.4', facecolor=ORANGE,
                           alpha=0.12 * alpha4))

    return fig_to_frame(fig)


# ============ SLIDE 5: From Matches to Panorama ============
def render_slide5(progress):
    """From Matches to Panorama — the stitching pipeline."""
    fig = plt.figure(figsize=(12, 6.75), facecolor=BG, dpi=80)

    fig.text(0.5, 0.94, "From Matches to Panorama",
             fontsize=28, fontweight='bold', color=TEXT_COLOR, ha='center')
    fig.text(0.5, 0.88, "The complete image stitching pipeline",
             fontsize=14, color='#666666', ha='center', style='italic')

    ax = fig.add_axes([0.02, 0.15, 0.96, 0.68])
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 6)
    ax.axis('off')

    pipeline = [
        ("Detect\nKeypoints", "SIFT / ORB", BLUE, "\u2022\u2022\u2022"),
        ("Match\nFeatures", "BFMatcher", GREEN, "\u2550\u2550"),
        ("Estimate H\nwith RANSAC", "Robust fitting", ORANGE, "[H]"),
        ("Warp\nImage", "cv2.warpPerspective", RED, "\u25c7"),
        ("Blend\n& Crop", "Seamless result", "#8e44ad", "\u25a0\u25a0"),
    ]

    box_w = 1.8
    spacing = 2.2
    start_x = 0.5

    for i, (title, detail, color, icon) in enumerate(pipeline):
        threshold = i * 0.18
        if progress > threshold:
            alpha = min(1.0, (progress - threshold) / 0.12)
            x = start_x + i * spacing

            # Box
            box = FancyBboxPatch((x, 2.2), box_w, 2.5, boxstyle="round,pad=0.15",
                                  facecolor=color, alpha=0.15 * alpha,
                                  edgecolor=color, linewidth=2.5,
                                  transform=ax.transData)
            ax.add_patch(box)

            # Step number
            ax.text(x + box_w / 2, 4.5, f"Step {i + 1}", fontsize=10,
                    color=color, ha='center', fontweight='bold', alpha=alpha)

            # Icon
            ax.text(x + box_w / 2, 3.8, icon, fontsize=16, color=color,
                    ha='center', alpha=alpha)

            # Title
            ax.text(x + box_w / 2, 3.0, title, fontsize=11, fontweight='bold',
                    color=TEXT_COLOR, ha='center', va='center',
                    linespacing=1.2, alpha=alpha)

            # Detail below
            ax.text(x + box_w / 2, 1.8, detail, fontsize=9, color='#666666',
                    ha='center', alpha=alpha, style='italic')

            # Arrow to next
            if i < len(pipeline) - 1 and progress > (i + 1) * 0.18:
                arrow_alpha = min(1.0, (progress - (i + 1) * 0.18) / 0.08)
                ax.annotate('', xy=(x + spacing + 0.1, 3.4),
                            xytext=(x + box_w + 0.1, 3.4),
                            arrowprops=dict(arrowstyle='-|>', color='#333333',
                                            lw=2.5, alpha=arrow_alpha))

    # Bottom insight
    if progress > 0.9:
        alpha_b = min(1.0, (progress - 0.9) / 0.1)
        fig.text(0.5, 0.08,
                 "This is exactly what your phone does when you take a panorama!",
                 fontsize=14, fontweight='bold', color=BLUE, ha='center',
                 alpha=alpha_b,
                 bbox=dict(boxstyle='round,pad=0.4', facecolor='#eaf2f8',
                           edgecolor=BLUE, alpha=0.8 * alpha_b))

    return fig_to_frame(fig)


# ============ SLIDE 6: Homography in Action ============
# Pre-compute all CV results
print("Pre-computing slide 6 (SIFT + Homography + Warp)...")

try:
    IMG_L, IMG_R = load_and_split()

    gray_l = cv2.cvtColor(IMG_L, cv2.COLOR_RGB2GRAY)
    gray_r = cv2.cvtColor(IMG_R, cv2.COLOR_RGB2GRAY)

    sift = cv2.SIFT_create(nfeatures=500)
    kp_l, desc_l = sift.detectAndCompute(gray_l, None)
    kp_r, desc_r = sift.detectAndCompute(gray_r, None)

    bf = cv2.BFMatcher(cv2.NORM_L2)
    raw_matches = bf.knnMatch(desc_l, desc_r, k=2)

    # Lowe's ratio test
    good_matches = []
    for pair in raw_matches:
        if len(pair) == 2:
            m, n = pair
            if m.distance < 0.75 * n.distance:
                good_matches.append(m)
    good_matches.sort(key=lambda m: m.distance)
    good_matches = good_matches[:80]

    src_pts = np.float32([kp_l[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp_r[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)

    H_MATRIX, H_MASK = cv2.findHomography(dst_pts, src_pts, cv2.RANSAC, 5.0)
    INLIER_MASK_6 = H_MASK.ravel().astype(bool) if H_MASK is not None else np.ones(len(good_matches), dtype=bool)

    MATCH_DATA_6 = [(kp_l[m.queryIdx].pt, kp_r[m.trainIdx].pt) for m in good_matches]

    # Warp right image into left image's frame
    h_img, w_img = IMG_L.shape[:2]
    pano_w = w_img + IMG_R.shape[1]
    WARPED_R = cv2.warpPerspective(IMG_R, H_MATRIX, (pano_w, h_img))

    # Create stitched panorama
    PANORAMA = WARPED_R.copy()
    PANORAMA[0:h_img, 0:w_img] = IMG_L

    # Simple blend in overlap region
    mask_l = np.any(IMG_L > 0, axis=2)
    mask_r = np.any(WARPED_R[0:h_img, 0:w_img] > 0, axis=2)
    overlap = mask_l & mask_r
    if np.any(overlap):
        PANORAMA[0:h_img, 0:w_img][overlap] = (
            0.5 * IMG_L[overlap].astype(float) +
            0.5 * WARPED_R[0:h_img, 0:w_img][overlap].astype(float)
        ).astype(np.uint8)

    # Crop to content
    gray_pano = cv2.cvtColor(PANORAMA, cv2.COLOR_RGB2GRAY)
    cols_with_content = np.any(gray_pano > 10, axis=0)
    if np.any(cols_with_content):
        crop_right = np.max(np.where(cols_with_content)) + 1
        PANORAMA = PANORAMA[:, :crop_right]

    SLIDE6_OK = True
    print(f"  {len(MATCH_DATA_6)} matches, {np.sum(INLIER_MASK_6)} inliers")
except Exception as e:
    print(f"  Warning: Slide 6 pre-computation failed: {e}")
    SLIDE6_OK = False


def render_slide6(progress):
    """Homography in Action — real demo."""
    fig = plt.figure(figsize=(12, 6.75), facecolor=BG, dpi=80)

    fig.text(0.5, 0.95, "Homography in Action",
             fontsize=26, fontweight='bold', color=TEXT_COLOR, ha='center')

    if not SLIDE6_OK:
        fig.text(0.5, 0.5, "Could not load demo images",
                 fontsize=16, color=RED, ha='center')
        return fig_to_frame(fig)

    # Phase 1 (0-0.25): Show both images side by side
    if progress <= 0.25:
        alpha = min(1.0, progress / 0.10)
        fig.text(0.5, 0.895, "Two overlapping aerial photos",
                 fontsize=13, color='#666666', ha='center', style='italic',
                 alpha=alpha)

        ax_l = fig.add_axes([0.05, 0.15, 0.42, 0.68])
        ax_r = fig.add_axes([0.53, 0.15, 0.42, 0.68])
        ax_l.imshow(IMG_L, alpha=alpha)
        ax_r.imshow(IMG_R, alpha=alpha)
        ax_l.axis('off')
        ax_r.axis('off')
        ax_l.set_title("Image Left", fontsize=12, fontweight='bold',
                        color=BLUE, pad=4, alpha=alpha)
        ax_r.set_title("Image Right", fontsize=12, fontweight='bold',
                        color=RED, pad=4, alpha=alpha)

    # Phase 2 (0.25-0.45): SIFT matches
    elif progress <= 0.45:
        alpha = min(1.0, (progress - 0.25) / 0.10)
        fig.text(0.5, 0.895, "SIFT feature matches (green = inliers after RANSAC)",
                 fontsize=13, color='#666666', ha='center', style='italic',
                 alpha=alpha)

        ax_l = fig.add_axes([0.05, 0.15, 0.42, 0.68])
        ax_r = fig.add_axes([0.53, 0.15, 0.42, 0.68])
        ax_l.imshow(IMG_L)
        ax_r.imshow(IMG_R)
        ax_l.axis('off')
        ax_r.axis('off')
        ax_l.set_title("Image Left", fontsize=12, fontweight='bold',
                        color=BLUE, pad=4)
        ax_r.set_title("Image Right", fontsize=12, fontweight='bold',
                        color=RED, pad=4)

        n_show = max(1, int(alpha * len(MATCH_DATA_6)))
        for i in range(n_show):
            (lx, ly), (rx, ry) = MATCH_DATA_6[i]
            is_inlier = INLIER_MASK_6[i]
            color = GREEN if is_inlier else RED
            lw = 1.5 if is_inlier else 0.8
            a = 0.8 if is_inlier else 0.3
            con = ConnectionPatch(
                xyA=(lx, ly), coordsA=ax_l.transData,
                xyB=(rx, ry), coordsB=ax_r.transData,
                color=color, linewidth=lw, alpha=a * alpha)
            fig.add_artist(con)

    # Phase 3 (0.45-0.70): Warped result
    elif progress <= 0.70:
        alpha = min(1.0, (progress - 0.45) / 0.10)
        fig.text(0.5, 0.895, "Right image warped into left image's coordinate frame",
                 fontsize=13, color='#666666', ha='center', style='italic',
                 alpha=alpha)

        ax_w = fig.add_axes([0.10, 0.12, 0.80, 0.72])
        ax_w.imshow(WARPED_R, alpha=alpha)
        ax_w.axis('off')
        ax_w.set_title("Warped Right Image (cv2.warpPerspective)",
                        fontsize=12, fontweight='bold', color=ORANGE, pad=4,
                        alpha=alpha)

    # Phase 4 (0.70-1.0): Stitched panorama
    else:
        alpha = min(1.0, (progress - 0.70) / 0.10)
        fig.text(0.5, 0.895, "Final stitched panorama",
                 fontsize=13, color='#666666', ha='center', style='italic',
                 alpha=alpha)

        ax_p = fig.add_axes([0.05, 0.12, 0.90, 0.72])
        ax_p.imshow(PANORAMA, alpha=alpha)
        ax_p.axis('off')
        ax_p.set_title("Stitched Panorama", fontsize=14, fontweight='bold',
                        color=GREEN, pad=4, alpha=alpha)

        if progress > 0.85:
            alpha_t = min(1.0, (progress - 0.85) / 0.10)
            fig.text(0.5, 0.05,
                     "H computed from just 4+ point correspondences!",
                     fontsize=14, fontweight='bold', color=ORANGE,
                     ha='center', alpha=alpha_t,
                     bbox=dict(boxstyle='round,pad=0.4', facecolor=ORANGE,
                               alpha=0.12 * alpha_t))

    return fig_to_frame(fig)


# ============ GENERATE ALL SLIDES ============
if __name__ == "__main__":
    print("Generating Homography explainer slides...")

    print("Slide 1: What Is a Homography?...")
    generate_slide_gif(render_slide1, "homography_slide1_what_is_it.gif",
                       fade_frames=25, hold_frames=15)

    print("Slide 2: Why Homogeneous Coordinates?...")
    generate_slide_gif(render_slide2, "homography_slide2_homogeneous_coords.gif",
                       fade_frames=25, hold_frames=15)

    print("Slide 3: The 3x3 Matrix...")
    generate_slide_gif(render_slide3, "homography_slide3_the_matrix.gif",
                       fade_frames=20, hold_frames=20)

    print("Slide 4: 4 Points Are All You Need...")
    generate_slide_gif(render_slide4, "homography_slide4_four_points.gif",
                       fade_frames=25, hold_frames=15)

    print("Slide 5: From Matches to Panorama...")
    generate_slide_gif(render_slide5, "homography_slide5_stitching_pipeline.gif",
                       fade_frames=25, hold_frames=20)

    print("Slide 6: Homography in Action...")
    generate_slide_gif(render_slide6, "homography_slide6_live_demo.gif",
                       fade_frames=30, hold_frames=15)

    print("\nAll 6 Homography slides generated!")
