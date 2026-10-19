"""Generate GIF slides explaining Feature Descriptors (HOG, SIFT, SURF, ORB) for a CV course."""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from PIL import Image
from skimage.color import rgb2gray
from skimage.feature import hog
import cv2

# --- Paths ---
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(SCRIPT_DIR, "demo_photos")
BUOY_PATH = os.path.join(SCRIPT_DIR, "demo_photos",
                         "Buoy #2 Patrick SOFAR Deployment.JPG")

# --- Colors ---
GREEN = "#27ae60"
RED = "#e74c3c"
BLUE = "#3498db"
ORANGE = "#f39c12"
PURPLE = "#8e44ad"
TEXT_COLOR = "#222222"
BG = "white"


def generate_slide_png(render_func, out_name):
    """Generate a single static slide as a PNG."""
    frame = render_func(1.0)
    out_path = os.path.join(OUT_DIR, out_name)
    frame.save(out_path, optimize=True)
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


def generate_slide_gif(render_func, out_name, fade_frames=15, hold_frames=20):
    """Generate a single slide GIF that plays once."""
    frames = []
    durations = []

    for i in range(fade_frames):
        progress = i / (fade_frames - 1)
        frame = render_func(progress)
        frames.append(frame)
        durations.append(250)

    for _ in range(hold_frames):
        frame = render_func(1.0)
        frames.append(frame)
        durations.append(400)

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


# --- HOG Demo Pre-computation ---
_buoy_rgb = load_buoy(256)
_buoy_gray = rgb2gray(_buoy_rgb)
_gy, _gx = np.gradient(_buoy_gray)
_grad_mag = np.sqrt(_gx**2 + _gy**2)
_hog_descriptor, _hog_image = hog(
    _buoy_gray, orientations=9, pixels_per_cell=(16, 16),
    cells_per_block=(2, 2), visualize=True,
)


# --- SIFT / AKAZE / ORB Demo Pre-computation ---
_buoy_gray_cv = cv2.cvtColor(_buoy_rgb, cv2.COLOR_RGB2GRAY)  # uint8

# Create transformed image: rotate 25deg, scale 0.85x
_h_buoy, _w_buoy = _buoy_gray_cv.shape[:2]
_center = (_w_buoy / 2, _h_buoy / 2)
_rot_mat = cv2.getRotationMatrix2D(_center, 25, 0.85)
_buoy_gray_tf = cv2.warpAffine(_buoy_gray_cv, _rot_mat, (_w_buoy, _h_buoy))
_buoy_rgb_tf = cv2.warpAffine(_buoy_rgb, _rot_mat, (_w_buoy, _h_buoy))

# --- Run detectors and matchers ---
def _detect_and_match(detector, norm_type, ratio=0.75):
    """Detect keypoints, compute descriptors, and match with ratio test."""
    kp1, des1 = detector.detectAndCompute(_buoy_gray_cv, None)
    kp2, des2 = detector.detectAndCompute(_buoy_gray_tf, None)
    bf = cv2.BFMatcher(norm_type)
    matches_raw = bf.knnMatch(des1, des2, k=2)
    good = [m for m, n in matches_raw if m.distance < ratio * n.distance]
    return kp1, des1, kp2, des2, good

_sift = cv2.SIFT_create()
_sift_kp1, _sift_des1, _sift_kp2, _sift_des2, _sift_good = _detect_and_match(
    _sift, cv2.NORM_L2, 0.75)

_akaze = cv2.AKAZE_create()
_akaze_kp1, _akaze_des1, _akaze_kp2, _akaze_des2, _akaze_good = _detect_and_match(
    _akaze, cv2.NORM_HAMMING, 0.75)

_orb = cv2.ORB_create(nfeatures=500)
_orb_kp1, _orb_des1, _orb_kp2, _orb_des2, _orb_good = _detect_and_match(
    _orb, cv2.NORM_HAMMING, 0.75)

# --- Pre-draw images (BGR->RGB) ---
def _draw_kp_img(img_rgb, kps):
    bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    out = cv2.drawKeypoints(bgr, kps, None,
                            flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB)

def _draw_match_img(img1_rgb, kp1, img2_rgb, kp2, good):
    bgr1 = cv2.cvtColor(img1_rgb, cv2.COLOR_RGB2BGR)
    bgr2 = cv2.cvtColor(img2_rgb, cv2.COLOR_RGB2BGR)
    out = cv2.drawMatches(bgr1, kp1, bgr2, kp2, good, None,
                          flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB)

_sift_kp1_img = _draw_kp_img(_buoy_rgb, _sift_kp1)
_sift_kp2_img = _draw_kp_img(_buoy_rgb_tf, _sift_kp2)
_sift_match_img = _draw_match_img(_buoy_rgb, _sift_kp1, _buoy_rgb_tf, _sift_kp2, _sift_good)

_akaze_kp1_img = _draw_kp_img(_buoy_rgb, _akaze_kp1)
_akaze_kp2_img = _draw_kp_img(_buoy_rgb_tf, _akaze_kp2)
_akaze_match_img = _draw_match_img(_buoy_rgb, _akaze_kp1, _buoy_rgb_tf, _akaze_kp2, _akaze_good)

_orb_kp1_img = _draw_kp_img(_buoy_rgb, _orb_kp1)
_orb_kp2_img = _draw_kp_img(_buoy_rgb_tf, _orb_kp2)
_orb_match_img = _draw_match_img(_buoy_rgb, _orb_kp1, _buoy_rgb_tf, _orb_kp2, _orb_good)


def _render_detector_demo(progress, title, subtitle,
                          kp1, kp2, good,
                          kp1_img, kp2_img, match_img,
                          step2_detail, step3_detail, step4_detail,
                          n_kp1, n_kp2):
    """Shared render function for SIFT/AKAZE/ORB demo GIFs."""
    fig = plt.figure(figsize=(12, 6.75), facecolor=BG, dpi=80)

    fig.text(0.5, 0.94, title,
             fontsize=24, fontweight='bold', color=TEXT_COLOR, ha='center')
    fig.text(0.5, 0.88, subtitle,
             fontsize=13, color='#666666', ha='center', style='italic')

    # Determine phase
    if progress < 0.2:
        phase = 1
    elif progress < 0.4:
        phase = 2
    elif progress < 0.6:
        phase = 3
    elif progress < 0.8:
        phase = 4
    else:
        phase = 5

    # --- Left panel ---
    if phase <= 3:
        # Two subplots side by side
        ax_l = fig.add_axes([0.02, 0.13, 0.22, 0.68])
        ax_r = fig.add_axes([0.26, 0.13, 0.22, 0.68])
        ax_l.axis('off')
        ax_r.axis('off')

        if phase == 1:
            ax_l.imshow(_buoy_rgb)
            ax_l.set_title("Original", fontsize=10, fontweight='bold', color=BLUE, pad=4)
            ax_r.imshow(_buoy_rgb_tf)
            ax_r.set_title("Transformed", fontsize=10, fontweight='bold', color=BLUE, pad=4)
        else:
            ax_l.imshow(kp1_img)
            ax_l.set_title(f"Keypoints ({n_kp1})", fontsize=10, fontweight='bold',
                           color=BLUE, pad=4)
            ax_r.imshow(kp2_img)
            ax_r.set_title(f"Keypoints ({n_kp2})", fontsize=10, fontweight='bold',
                           color=BLUE, pad=4)
    else:
        # Full-width left panel for match image
        ax_match = fig.add_axes([0.02, 0.13, 0.46, 0.68])
        ax_match.axis('off')
        ax_match.imshow(match_img)
        ax_match.set_title(f"Matches ({len(good)})", fontsize=10,
                           fontweight='bold', color=GREEN, pad=4)

    # --- Right panel: step text ---
    ax_txt = fig.add_axes([0.52, 0.13, 0.46, 0.68])
    ax_txt.set_xlim(0, 10)
    ax_txt.set_ylim(0, 10)
    ax_txt.axis('off')

    steps = [
        (1, BLUE,
         "Step 1: Original and transformed",
         "25\u00b0 rotation, 0.85\u00d7 scale"),
        (2, GREEN,
         "Step 2: Detect keypoints",
         step2_detail),
        (3, ORANGE,
         "Step 3: Compute descriptors",
         step3_detail),
        (4, PURPLE,
         "Step 4: Match descriptors",
         step4_detail),
    ]

    for step_num, color, step_title, detail in steps:
        y_pos = 9.5 - (step_num - 1) * 2.2
        if phase >= step_num:
            alpha = 1.0 if phase > step_num else min(
                1.0, (progress - (step_num - 1) * 0.2) / 0.1)
            ax_txt.text(0.3, y_pos, step_title, fontsize=12, color=color,
                        fontweight='bold', alpha=alpha)
            ax_txt.text(0.5, y_pos - 0.8, detail, fontsize=10, color='#555555',
                        alpha=alpha, style='italic')
        else:
            ax_txt.text(0.3, y_pos, step_title, fontsize=12, color='#cccccc')
            ax_txt.text(0.5, y_pos - 0.8, detail, fontsize=10, color='#dddddd',
                        style='italic')

    # Phase 5: Bottom insight
    if phase == 5:
        alpha_b = min(1.0, (progress - 0.8) / 0.1)
        fig.text(0.5, 0.04,
                 f"Result: {n_kp1} keypoints, {len(good)} matches "
                 f"\u2014 robust to rotation + scale",
                 fontsize=13, fontweight='bold', color=GREEN, ha='center',
                 alpha=alpha_b,
                 bbox=dict(boxstyle='round,pad=0.4', facecolor='#d5f5e3',
                           edgecolor=GREEN, alpha=0.8 * alpha_b))

    return fig_to_frame(fig)


def render_sift_demo(progress):
    """SIFT step-by-step demo."""
    return _render_detector_demo(
        progress,
        title="SIFT Descriptor \u2014 Step by Step",
        subtitle="Scale-space pyramid with 128-dim float descriptors",
        kp1=_sift_kp1, kp2=_sift_kp2, good=_sift_good,
        kp1_img=_sift_kp1_img, kp2_img=_sift_kp2_img,
        match_img=_sift_match_img,
        step2_detail="Scale-space extrema in Gaussian pyramid",
        step3_detail="128-dimensional float vector per keypoint",
        step4_detail="L2 distance + Lowe\u2019s ratio test (0.75)",
        n_kp1=len(_sift_kp1), n_kp2=len(_sift_kp2),
    )


def render_surf_demo(progress):
    """SURF/AKAZE step-by-step demo."""
    return _render_detector_demo(
        progress,
        title="SURF / AKAZE \u2014 Step by Step",
        subtitle="AKAZE: SURF\u2019s modern open-source successor (nonlinear scale space)",
        kp1=_akaze_kp1, kp2=_akaze_kp2, good=_akaze_good,
        kp1_img=_akaze_kp1_img, kp2_img=_akaze_kp2_img,
        match_img=_akaze_match_img,
        step2_detail="Nonlinear scale space (vs SURF\u2019s linear)",
        step3_detail="Binary descriptor (Hamming-friendly)",
        step4_detail="Hamming distance + Lowe\u2019s ratio test (0.75)",
        n_kp1=len(_akaze_kp1), n_kp2=len(_akaze_kp2),
    )


def render_orb_demo(progress):
    """ORB step-by-step demo."""
    return _render_detector_demo(
        progress,
        title="ORB Descriptor \u2014 Step by Step",
        subtitle="FAST corners + oriented 256-bit BRIEF binary descriptor",
        kp1=_orb_kp1, kp2=_orb_kp2, good=_orb_good,
        kp1_img=_orb_kp1_img, kp2_img=_orb_kp2_img,
        match_img=_orb_match_img,
        step2_detail="FAST corner detector + orientation via intensity centroid",
        step3_detail="256-bit rotated BRIEF binary descriptor",
        step4_detail="Hamming distance + Lowe\u2019s ratio test (0.75)",
        n_kp1=len(_orb_kp1), n_kp2=len(_orb_kp2),
    )


def render_hog_demo(progress):
    """HOG step-by-step demo on the buoy photo."""
    fig = plt.figure(figsize=(12, 6.75), facecolor=BG, dpi=80)

    fig.text(0.5, 0.94, "HOG Descriptor \u2014 Step by Step",
             fontsize=26, fontweight='bold', color=TEXT_COLOR, ha='center')
    fig.text(0.5, 0.88, "Computing HOG on a real image",
             fontsize=14, color='#666666', ha='center', style='italic')

    # Left panel: image display
    ax_img = fig.add_axes([0.04, 0.13, 0.42, 0.70])
    ax_img.axis('off')

    # Right panel: step explanations
    ax_txt = fig.add_axes([0.50, 0.13, 0.48, 0.70])
    ax_txt.set_xlim(0, 10)
    ax_txt.set_ylim(0, 10)
    ax_txt.axis('off')

    # Determine phase
    if progress < 0.2:
        phase = 1
    elif progress < 0.4:
        phase = 2
    elif progress < 0.6:
        phase = 3
    elif progress < 0.8:
        phase = 4
    else:
        phase = 5

    # Phase 1: Original image
    if phase == 1:
        ax_img.imshow(_buoy_rgb)
        ax_img.set_title("Original Image", fontsize=12, fontweight='bold',
                          color=BLUE, pad=6)

    # Phase 2: Gradient magnitude
    elif phase == 2:
        ax_img.imshow(_grad_mag, cmap='gray')
        ax_img.set_title("Gradient Magnitude", fontsize=12, fontweight='bold',
                          color=BLUE, pad=6)

    # Phase 3: Original with cell grid overlay
    elif phase == 3:
        ax_img.imshow(_buoy_rgb)
        ax_img.set_title("16\u00d716 Cell Grid", fontsize=12, fontweight='bold',
                          color=BLUE, pad=6)
        cell_size = 16
        h, w = _buoy_gray.shape
        for x in range(0, w + 1, cell_size):
            ax_img.axvline(x, color=ORANGE, linewidth=0.8, alpha=0.7)
        for y in range(0, h + 1, cell_size):
            ax_img.axhline(y, color=ORANGE, linewidth=0.8, alpha=0.7)

    # Phase 4 & 5: HOG visualization
    else:
        ax_img.imshow(_hog_image, cmap='gray')
        ax_img.set_title("HOG Visualization", fontsize=12, fontweight='bold',
                          color=BLUE, pad=6)

    # Step text on the right
    steps = [
        (1, BLUE, "\u2776 Start with the input image",
         "Load the image (256\u00d7256 pixels)"),
        (2, GREEN, "\u2777 Compute gradient magnitude & direction",
         "At every pixel, find edge strength and angle"),
        (3, ORANGE, "\u2778 Divide into 16\u00d716 pixel cells",
         "Each cell will get its own histogram"),
        (4, PURPLE, "\u2779 Build orientation histogram per cell",
         "9 bins (0\u00b0\u2013180\u00b0), normalize across 2\u00d72 blocks"),
    ]

    for step_num, color, title, detail in steps:
        y_pos = 9.5 - (step_num - 1) * 2.2
        if phase >= step_num:
            alpha = 1.0 if phase > step_num else min(1.0, (progress - (step_num - 1) * 0.2) / 0.1)
            ax_txt.text(0.3, y_pos, title, fontsize=12, color=color,
                        fontweight='bold', alpha=alpha)
            ax_txt.text(0.5, y_pos - 0.8, detail, fontsize=10, color='#555555',
                        alpha=alpha, style='italic')
        else:
            ax_txt.text(0.3, y_pos, title, fontsize=12, color='#cccccc')
            ax_txt.text(0.5, y_pos - 0.8, detail, fontsize=10, color='#dddddd',
                        style='italic')

    # Phase 5: Bottom insight with descriptor length
    if phase == 5:
        alpha_b = min(1.0, (progress - 0.8) / 0.1)
        desc_len = len(_hog_descriptor)
        fig.text(0.5, 0.04,
                 f"Result: {desc_len}-dimensional descriptor capturing shape via gradient distributions",
                 fontsize=13, fontweight='bold', color=GREEN, ha='center',
                 alpha=alpha_b,
                 bbox=dict(boxstyle='round,pad=0.4', facecolor='#d5f5e3',
                           edgecolor=GREEN, alpha=0.8 * alpha_b))

    return fig_to_frame(fig)


def _add_property_box(ax, x, y, w, h, text, color, alpha=1.0):
    """Add a colored property box with text."""
    box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.1",
                          facecolor=color, alpha=0.12 * alpha,
                          edgecolor=color, linewidth=2,
                          transform=ax.transData)
    ax.add_patch(box)
    ax.text(x + w / 2, y + h / 2, text, fontsize=10, color=color,
            ha='center', va='center', alpha=alpha, fontweight='bold')


# ============ SLIDE 1: What Are Feature Descriptors? ============
def render_slide1(progress):
    """What Are Feature Descriptors?"""
    fig = plt.figure(figsize=(12, 6.75), facecolor=BG, dpi=80)

    fig.text(0.5, 0.94, "What Are Feature Descriptors?",
             fontsize=28, fontweight='bold', color=TEXT_COLOR, ha='center')
    fig.text(0.5, 0.88, "How computers recognize the same object across different images",
             fontsize=14, color='#666666', ha='center', style='italic')

    ax = fig.add_axes([0.05, 0.12, 0.90, 0.72])
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 7)
    ax.axis('off')

    steps = [
        (0.0, 0.25, BLUE, "1. Detect", "Find interesting points",
         "Corners, edges, blobs"),
        (0.25, 0.50, GREEN, "2. Describe", "Summarize the neighborhood",
         "A numeric fingerprint"),
        (0.50, 0.75, ORANGE, "3. Match", "Find same points in another image",
         "Compare fingerprints"),
    ]

    for start, end, color, title, subtitle, detail in steps:
        if progress < start:
            continue
        alpha = min(1.0, (progress - start) / 0.15)

        idx = steps.index((start, end, color, title, subtitle, detail))
        bx = 0.3 + idx * 3.8
        by = 3.5

        # Step box
        box = FancyBboxPatch((bx, by), 3.2, 2.8, boxstyle="round,pad=0.15",
                              facecolor=color, alpha=0.12 * alpha,
                              edgecolor=color, linewidth=2.5,
                              transform=ax.transData)
        ax.add_patch(box)

        ax.text(bx + 1.6, by + 2.3, title, fontsize=15, fontweight='bold',
                color=color, ha='center', alpha=alpha)
        ax.text(bx + 1.6, by + 1.5, subtitle, fontsize=11, color=TEXT_COLOR,
                ha='center', alpha=alpha)
        ax.text(bx + 1.6, by + 0.8, detail, fontsize=10, color='#666666',
                ha='center', alpha=alpha, style='italic')

        # Arrow to next step
        if idx < 2 and progress > end:
            arr_alpha = min(1.0, (progress - end) / 0.1)
            ax.annotate('', xy=(bx + 3.6, by + 1.4),
                        xytext=(bx + 3.2, by + 1.4),
                        arrowprops=dict(arrowstyle='-|>', color='#333333',
                                        lw=2.5, alpha=arr_alpha))

    # Visual: simple diagram below the steps
    if progress > 0.3:
        alpha_v = min(1.0, (progress - 0.3) / 0.2)
        # Image box
        ax.text(1.9, 2.5, "[Image]", fontsize=11, color=BLUE,
                ha='center', alpha=alpha_v, fontfamily='monospace',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='#eaf2f8',
                          edgecolor=BLUE, alpha=0.5 * alpha_v))

    if progress > 0.5:
        alpha_v2 = min(1.0, (progress - 0.5) / 0.2)
        ax.text(5.7, 2.5, "[0.23, 0.81, ...]", fontsize=11, color=GREEN,
                ha='center', alpha=alpha_v2, fontfamily='monospace',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='#d5f5e3',
                          edgecolor=GREEN, alpha=0.5 * alpha_v2))
        ax.annotate('', xy=(4.1, 2.5), xytext=(3.1, 2.5),
                    arrowprops=dict(arrowstyle='-|>', color='#333333',
                                    lw=1.5, alpha=alpha_v2))

    if progress > 0.7:
        alpha_v3 = min(1.0, (progress - 0.7) / 0.2)
        ax.text(9.8, 2.5, "Match!", fontsize=12, color=ORANGE,
                ha='center', alpha=alpha_v3, fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='#fdebd0',
                          edgecolor=ORANGE, alpha=0.5 * alpha_v3))
        ax.annotate('', xy=(8.3, 2.5), xytext=(7.3, 2.5),
                    arrowprops=dict(arrowstyle='-|>', color='#333333',
                                    lw=1.5, alpha=alpha_v3))

    # Bottom insight
    if progress > 0.8:
        alpha_b = min(1.0, (progress - 0.8) / 0.2)
        fig.text(0.5, 0.05,
                 "A good descriptor works even when the image is scaled, rotated, or lit differently",
                 fontsize=13, fontweight='bold', color=BLUE, ha='center',
                 alpha=alpha_b,
                 bbox=dict(boxstyle='round,pad=0.4', facecolor='#eaf2f8',
                           edgecolor=BLUE, alpha=0.8 * alpha_b))

    return fig_to_frame(fig)


# ============ SLIDE 2: HOG ============
def render_slide2(progress):
    """HOG - Histogram of Oriented Gradients."""
    fig = plt.figure(figsize=(12, 6.75), facecolor=BG, dpi=80)

    fig.text(0.5, 0.94, "HOG \u2014 Histogram of Oriented Gradients",
             fontsize=26, fontweight='bold', color=TEXT_COLOR, ha='center')
    fig.text(0.5, 0.88, "Capture shape through gradient directions",
             fontsize=14, color='#666666', ha='center', style='italic')

    # Left: grid of cells with gradient arrows
    ax_left = fig.add_axes([0.03, 0.18, 0.40, 0.65])
    ax_left.set_xlim(0, 8)
    ax_left.set_ylim(0, 8)
    ax_left.axis('off')

    if progress >= 0:
        alpha1 = min(1.0, progress / 0.2)
        ax_left.set_title("Gradient Cell Grid", fontsize=13, fontweight='bold',
                           color=BLUE, pad=6, alpha=alpha1)

        # Draw grid cells with gradient arrows
        np.random.seed(42)
        angles = np.random.uniform(0, 2 * np.pi, (4, 4))
        arrow_colors = [BLUE, GREEN, ORANGE, RED, PURPLE, '#2c3e50']

        for r in range(4):
            for c in range(4):
                x0 = c * 2
                y0 = r * 2
                # Cell outline
                rect = plt.Rectangle((x0, y0), 2, 2, fill=False,
                                      edgecolor='#cccccc', linewidth=1,
                                      alpha=alpha1)
                ax_left.add_patch(rect)

                # Gradient arrow
                angle = angles[r, c]
                dx = 0.7 * np.cos(angle)
                dy = 0.7 * np.sin(angle)
                cx, cy = x0 + 1, y0 + 1
                col = arrow_colors[(r + c) % len(arrow_colors)]
                ax_left.annotate('', xy=(cx + dx, cy + dy),
                                 xytext=(cx - dx, cy - dy),
                                 arrowprops=dict(arrowstyle='-|>',
                                                 color=col, lw=2.5,
                                                 alpha=alpha1))

    # Right: 4-step explanation
    ax_right = fig.add_axes([0.48, 0.18, 0.50, 0.65])
    ax_right.set_xlim(0, 10)
    ax_right.set_ylim(0, 10)
    ax_right.axis('off')

    step_data = [
        (0.0, 8.8, "\u2776 Divide image into small cells"),
        (0.15, 7.6, "\u2777 Compute gradient direction at each pixel"),
        (0.30, 6.4, "\u2778 Build histogram of directions per cell"),
        (0.45, 5.2, "\u2779 Normalize across blocks for lighting robustness"),
    ]

    for start, y_pos, text in step_data:
        if progress > start:
            alpha = min(1.0, (progress - start) / 0.12)
            ax_right.text(0.3, y_pos, text, fontsize=11, color=TEXT_COLOR,
                          alpha=alpha, fontweight='bold')

    # Property boxes
    if progress > 0.55:
        alpha_g = min(1.0, (progress - 0.55) / 0.15)
        _add_property_box(ax_right, 0.2, 3.0, 9.5, 1.0,
                          "\u2713 Illumination invariant \u2014 gradients + block normalization",
                          GREEN, alpha_g)

    if progress > 0.65:
        alpha_r = min(1.0, (progress - 0.65) / 0.15)
        _add_property_box(ax_right, 0.2, 1.6, 9.5, 1.0,
                          "\u2717 NOT scale invariant \u2014 fixed window, needs multi-scale scanning",
                          RED, alpha_r)

    # Bottom
    if progress > 0.8:
        alpha_b = min(1.0, (progress - 0.8) / 0.2)
        fig.text(0.5, 0.06,
                 "Best for: pedestrian detection, object classification (sliding window approach)",
                 fontsize=12, fontweight='bold', color=BLUE, ha='center',
                 alpha=alpha_b,
                 bbox=dict(boxstyle='round,pad=0.4', facecolor='#eaf2f8',
                           edgecolor=BLUE, alpha=0.8 * alpha_b))

    return fig_to_frame(fig)


# ============ SLIDE 3: SIFT ============
def render_slide3(progress):
    """SIFT - Scale-Invariant Feature Transform."""
    fig = plt.figure(figsize=(12, 6.75), facecolor=BG, dpi=80)

    fig.text(0.5, 0.94, "SIFT \u2014 Scale-Invariant Feature Transform",
             fontsize=26, fontweight='bold', color=TEXT_COLOR, ha='center')
    fig.text(0.5, 0.88, "The gold standard of feature descriptors",
             fontsize=14, color='#666666', ha='center', style='italic')

    # Left: scale-space pyramid
    ax_left = fig.add_axes([0.03, 0.15, 0.38, 0.68])
    ax_left.set_xlim(0, 10)
    ax_left.set_ylim(0, 10)
    ax_left.axis('off')

    if progress >= 0:
        alpha1 = min(1.0, progress / 0.2)
        ax_left.set_title("Scale-Space Pyramid", fontsize=13, fontweight='bold',
                           color=BLUE, pad=6, alpha=alpha1)

        # Stack of rectangles getting smaller and blurrier
        levels = [
            (1.0, 0.5, 8.0, 2.0, "\u03c3\u2081 (fine)", '#d5f5e3'),
            (1.8, 2.8, 6.4, 1.8, "\u03c3\u2082", '#d6eaf8'),
            (2.5, 5.0, 5.0, 1.5, "\u03c3\u2083", '#fdebd0'),
            (3.2, 6.8, 3.6, 1.3, "\u03c3\u2084 (coarse)", '#fadbd8'),
        ]
        for x, y, w, h, label, fc in levels:
            rect = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05",
                                   facecolor=fc, edgecolor='#555555',
                                   linewidth=1.5, alpha=alpha1,
                                   transform=ax_left.transData)
            ax_left.add_patch(rect)
            ax_left.text(x + w / 2, y + h / 2, label, fontsize=10,
                         color=TEXT_COLOR, ha='center', va='center',
                         alpha=alpha1, fontweight='bold')

        # Arrow showing "increasing blur"
        ax_left.annotate('', xy=(9.0, 8.0), xytext=(9.0, 1.5),
                         arrowprops=dict(arrowstyle='-|>', color='#555555',
                                         lw=2, alpha=alpha1))
        ax_left.text(9.3, 5.0, "more\nblur", fontsize=9, color='#555555',
                     ha='left', va='center', alpha=alpha1, rotation=0)

    # Right: 4-step process
    ax_right = fig.add_axes([0.44, 0.15, 0.54, 0.68])
    ax_right.set_xlim(0, 10)
    ax_right.set_ylim(0, 10)
    ax_right.axis('off')

    step_data = [
        (0.0, 9.2, "\u2776 Build Gaussian pyramid \u2192 find blobs at all scales"),
        (0.15, 8.2, "\u2777 Locate keypoints as local extrema in scale-space"),
        (0.30, 7.2, "\u2778 Assign orientation from local gradients"),
        (0.45, 6.2, "\u2779 Build 128-dimensional descriptor"),
    ]

    for start, y_pos, text in step_data:
        if progress > start:
            alpha = min(1.0, (progress - start) / 0.12)
            ax_right.text(0.2, y_pos, text, fontsize=11, color=TEXT_COLOR,
                          alpha=alpha, fontweight='bold')

    # Why invariances work
    if progress > 0.5:
        alpha_inv = min(1.0, (progress - 0.5) / 0.15)
        ax_right.text(0.2, 5.0, "Why the invariances work:", fontsize=12,
                      color=PURPLE, fontweight='bold', alpha=alpha_inv)

        invariances = [
            (4.3, "\u2022 Scale: pyramid searches all sizes", GREEN),
            (3.5, "\u2022 Rotation: orientation normalization", GREEN),
            (2.7, "\u2022 Illumination: gradient-based + descriptor normalization", GREEN),
        ]
        for y_pos, text, color in invariances:
            ax_right.text(0.5, y_pos, text, fontsize=10, color=color,
                          alpha=alpha_inv, fontweight='bold')

    # Bottom
    if progress > 0.8:
        alpha_b = min(1.0, (progress - 0.8) / 0.2)
        fig.text(0.5, 0.05,
                 "The gold standard \u2014 most accurate, but slow (~1000ms/image)",
                 fontsize=13, fontweight='bold', color=ORANGE, ha='center',
                 alpha=alpha_b,
                 bbox=dict(boxstyle='round,pad=0.4', facecolor='#fdebd0',
                           edgecolor=ORANGE, alpha=0.8 * alpha_b))

    return fig_to_frame(fig)


# ============ SLIDE 4: SURF ============
def render_slide4(progress):
    """SURF - Speeded Up Robust Features."""
    fig = plt.figure(figsize=(12, 6.75), facecolor=BG, dpi=80)

    fig.text(0.5, 0.94, "SURF \u2014 Speeded Up Robust Features",
             fontsize=26, fontweight='bold', color=TEXT_COLOR, ha='center')
    fig.text(0.5, 0.88, "SIFT's faster cousin \u2014 same ideas, smarter shortcuts",
             fontsize=14, color='#666666', ha='center', style='italic')

    ax = fig.add_axes([0.05, 0.15, 0.90, 0.68])
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 8)
    ax.axis('off')

    # Header row
    if progress >= 0:
        alpha1 = min(1.0, progress / 0.15)
        ax.text(3.0, 7.3, "SIFT does...", fontsize=14, fontweight='bold',
                color=BLUE, ha='center', alpha=alpha1)
        ax.text(9.0, 7.3, "SURF does instead...", fontsize=14, fontweight='bold',
                color=GREEN, ha='center', alpha=alpha1)
        ax.text(6.0, 7.3, "\u2192", fontsize=18, color='#555555',
                ha='center', alpha=alpha1)

    # Comparison rows
    comparisons = [
        (0.1, 6.0, "Gaussian filters", "Box filters (integral images)", "\u22483x faster"),
        (0.25, 4.8, "Gradient histograms", "Haar wavelet responses", "Simpler math"),
        (0.40, 3.6, "128-dim descriptor", "64-dim descriptor", "Half the size"),
    ]

    for start, y_pos, sift_text, surf_text, note in comparisons:
        if progress > start:
            alpha = min(1.0, (progress - start) / 0.12)

            # SIFT box
            box_s = FancyBboxPatch((0.5, y_pos - 0.4), 5.0, 0.9,
                                    boxstyle="round,pad=0.1",
                                    facecolor=BLUE, alpha=0.1 * alpha,
                                    edgecolor=BLUE, linewidth=1.5,
                                    transform=ax.transData)
            ax.add_patch(box_s)
            ax.text(3.0, y_pos, sift_text, fontsize=12, color=BLUE,
                    ha='center', va='center', alpha=alpha, fontweight='bold')

            # Arrow
            ax.text(6.0, y_pos, "\u2192", fontsize=16, color='#555555',
                    ha='center', va='center', alpha=alpha)

            # SURF box
            box_u = FancyBboxPatch((6.5, y_pos - 0.4), 5.0, 0.9,
                                    boxstyle="round,pad=0.1",
                                    facecolor=GREEN, alpha=0.1 * alpha,
                                    edgecolor=GREEN, linewidth=1.5,
                                    transform=ax.transData)
            ax.add_patch(box_u)
            ax.text(9.0, y_pos, surf_text, fontsize=12, color=GREEN,
                    ha='center', va='center', alpha=alpha, fontweight='bold')

            # Note
            ax.text(9.0, y_pos - 0.6, note, fontsize=9, color='#666666',
                    ha='center', alpha=alpha, style='italic')

    # Properties
    if progress > 0.55:
        alpha_p = min(1.0, (progress - 0.55) / 0.15)
        ax.text(6.0, 2.4, "Same invariance properties as SIFT \u2014 ~3x faster",
                fontsize=13, color=ORANGE, ha='center', fontweight='bold',
                alpha=alpha_p,
                bbox=dict(boxstyle='round,pad=0.3', facecolor='#fdebd0',
                          edgecolor=ORANGE, alpha=0.5 * alpha_p))

    # Bottom
    if progress > 0.8:
        alpha_b = min(1.0, (progress - 0.8) / 0.2)
        fig.text(0.5, 0.06,
                 "Was patented (now expired) \u2014 bridged the gap between accuracy and speed",
                 fontsize=12, fontweight='bold', color=PURPLE, ha='center',
                 alpha=alpha_b,
                 bbox=dict(boxstyle='round,pad=0.4', facecolor='#f4ecf7',
                           edgecolor=PURPLE, alpha=0.8 * alpha_b))

    return fig_to_frame(fig)


# ============ SLIDE 5: ORB ============
def render_slide5(progress):
    """ORB - Oriented FAST and Rotated BRIEF."""
    fig = plt.figure(figsize=(12, 6.75), facecolor=BG, dpi=80)

    fig.text(0.5, 0.94, "ORB \u2014 Oriented FAST + Rotated BRIEF",
             fontsize=26, fontweight='bold', color=TEXT_COLOR, ha='center')
    fig.text(0.5, 0.88, "Free, fast, and good enough for real-time",
             fontsize=14, color='#666666', ha='center', style='italic')

    ax = fig.add_axes([0.05, 0.12, 0.90, 0.72])
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 8)
    ax.axis('off')

    # Two components
    if progress >= 0:
        alpha1 = min(1.0, progress / 0.2)

        # FAST box
        box_f = FancyBboxPatch((0.3, 5.5), 5.2, 2.0, boxstyle="round,pad=0.15",
                                facecolor=BLUE, alpha=0.12 * alpha1,
                                edgecolor=BLUE, linewidth=2.5,
                                transform=ax.transData)
        ax.add_patch(box_f)
        ax.text(2.9, 7.1, "FAST \u2014 Keypoint Detector", fontsize=13,
                fontweight='bold', color=BLUE, ha='center', alpha=alpha1)
        ax.text(2.9, 6.2, "Compare pixels on a circle\naround each candidate point",
                fontsize=10, color=TEXT_COLOR, ha='center', alpha=alpha1,
                linespacing=1.3)

    if progress > 0.15:
        alpha2 = min(1.0, (progress - 0.15) / 0.15)

        # BRIEF box
        box_b = FancyBboxPatch((6.2, 5.5), 5.5, 2.0, boxstyle="round,pad=0.15",
                                facecolor=GREEN, alpha=0.12 * alpha2,
                                edgecolor=GREEN, linewidth=2.5,
                                transform=ax.transData)
        ax.add_patch(box_b)
        ax.text(8.95, 7.1, "BRIEF \u2014 Binary Descriptor", fontsize=13,
                fontweight='bold', color=GREEN, ha='center', alpha=alpha2)
        ax.text(8.95, 6.2, "Compare pixel pairs \u2192 0 or 1\n256-bit binary string",
                fontsize=10, color=TEXT_COLOR, ha='center', alpha=alpha2,
                linespacing=1.3)

    # Binary string visual
    if progress > 0.3:
        alpha3 = min(1.0, (progress - 0.3) / 0.15)
        binary_str = "10110100 11001010 01101110 ..."
        ax.text(6.0, 4.7, binary_str, fontsize=14, fontfamily='monospace',
                color=ORANGE, ha='center', alpha=alpha3, fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='#fdebd0',
                          edgecolor=ORANGE, alpha=0.5 * alpha3))

    # ORB innovations
    if progress > 0.4:
        alpha4 = min(1.0, (progress - 0.4) / 0.15)
        ax.text(6.0, 3.8, "ORB innovations:", fontsize=13,
                fontweight='bold', color=PURPLE, ha='center', alpha=alpha4)

    innovations = [
        (0.45, 3.1, "\u2022 Orientation via intensity centroid"),
        (0.50, 2.5, "\u2022 Steered BRIEF patterns for rotation invariance"),
        (0.55, 1.9, "\u2022 Scale pyramid for scale invariance"),
    ]
    for start, y_pos, text in innovations:
        if progress > start:
            alpha = min(1.0, (progress - start) / 0.1)
            ax.text(3.5, y_pos, text, fontsize=11, color=TEXT_COLOR,
                    alpha=alpha, fontweight='bold')

    # Properties summary
    if progress > 0.65:
        alpha_p = min(1.0, (progress - 0.65) / 0.15)
        props = "Scale \u2713  |  Rotation \u2713  |  Illumination \u2713  |  FREE  |  10x faster than SURF"
        ax.text(6.0, 1.1, props, fontsize=11, color=GREEN,
                ha='center', alpha=alpha_p, fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='#d5f5e3',
                          edgecolor=GREEN, alpha=0.5 * alpha_p))

    # Bottom
    if progress > 0.8:
        alpha_b = min(1.0, (progress - 0.8) / 0.2)
        fig.text(0.5, 0.04,
                 "The default for real-time applications \u2014 free, fast, good enough",
                 fontsize=13, fontweight='bold', color=BLUE, ha='center',
                 alpha=alpha_b,
                 bbox=dict(boxstyle='round,pad=0.4', facecolor='#eaf2f8',
                           edgecolor=BLUE, alpha=0.8 * alpha_b))

    return fig_to_frame(fig)


# ============ SLIDE 6: Comparison ============
def render_slide6(progress):
    """Feature Descriptor Comparison."""
    fig = plt.figure(figsize=(12, 6.75), facecolor=BG, dpi=80)

    fig.text(0.5, 0.94, "Feature Descriptor Comparison",
             fontsize=28, fontweight='bold', color=TEXT_COLOR, ha='center')
    fig.text(0.5, 0.88, "Choosing the right descriptor for your task",
             fontsize=14, color='#666666', ha='center', style='italic')

    ax = fig.add_axes([0.05, 0.12, 0.90, 0.72])
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 8)
    ax.axis('off')

    # Column headers
    headers = [
        (0.8, "Descriptor"),
        (2.8, "Scale\nInvariant"),
        (4.6, "Illumination\nInvariant"),
        (6.4, "Rotation\nInvariant"),
        (8.2, "Speed"),
        (10.2, "Best For"),
    ]

    if progress >= 0:
        alpha_h = min(1.0, progress / 0.1)
        for x, text in headers:
            ax.text(x, 7.3, text, fontsize=10, fontweight='bold',
                    color='#555555', ha='center', va='center', alpha=alpha_h,
                    linespacing=1.2)
        # Header line
        ax.plot([0.1, 11.8], [6.9, 6.9], color='#cccccc', linewidth=1.5,
                alpha=alpha_h)

    # Row data: (name, color, scale, illum, rot, speed, best_for, reveal_start)
    rows = [
        ("HOG", BLUE, ("\u2717", RED), ("\u2713", GREEN), ("\u2717", RED),
         "Medium", "Detection", 0.1),
        ("SIFT", GREEN, ("\u2713", GREEN), ("\u2713", GREEN), ("\u2713", GREEN),
         "Slow", "Accuracy", 0.3),
        ("SURF", ORANGE, ("\u2713", GREEN), ("\u2713", GREEN), ("\u2713", GREEN),
         "Medium", "Balance", 0.5),
        ("ORB", PURPLE, ("\u2713", GREEN), ("\u2713", GREEN), ("\u2713", GREEN),
         "Fast", "Real-time", 0.7),
    ]

    for i, (name, name_color, scale, illum, rot, speed, best_for, start) in enumerate(rows):
        if progress <= start:
            continue
        alpha = min(1.0, (progress - start) / 0.15)
        y = 6.2 - i * 1.5

        # Row background
        box = FancyBboxPatch((0.2, y - 0.5), 11.4, 1.1, boxstyle="round,pad=0.05",
                              facecolor=name_color, alpha=0.06 * alpha,
                              edgecolor=name_color, linewidth=1,
                              transform=ax.transData)
        ax.add_patch(box)

        # Name
        ax.text(0.8, y, name, fontsize=13, fontweight='bold',
                color=name_color, ha='center', va='center', alpha=alpha)

        # Scale
        ax.text(2.8, y, scale[0], fontsize=16, fontweight='bold',
                color=scale[1], ha='center', va='center', alpha=alpha)

        # Illumination
        ax.text(4.6, y, illum[0], fontsize=16, fontweight='bold',
                color=illum[1], ha='center', va='center', alpha=alpha)

        # Rotation
        ax.text(6.4, y, rot[0], fontsize=16, fontweight='bold',
                color=rot[1], ha='center', va='center', alpha=alpha)

        # Speed
        speed_color = GREEN if speed == "Fast" else ORANGE if speed == "Medium" else RED
        ax.text(8.2, y, speed, fontsize=11, fontweight='bold',
                color=speed_color, ha='center', va='center', alpha=alpha)

        # Best For
        ax.text(10.2, y, best_for, fontsize=11, fontweight='bold',
                color=TEXT_COLOR, ha='center', va='center', alpha=alpha)

    # Bottom
    if progress > 0.85:
        alpha_b = min(1.0, (progress - 0.85) / 0.15)
        fig.text(0.5, 0.05,
                 "Choose based on your needs: accuracy (SIFT) vs speed (ORB) vs detection (HOG)",
                 fontsize=13, fontweight='bold', color=TEXT_COLOR, ha='center',
                 alpha=alpha_b,
                 bbox=dict(boxstyle='round,pad=0.4', facecolor='#eaf2f8',
                           edgecolor=BLUE, alpha=0.8 * alpha_b))

    return fig_to_frame(fig)


# ============ GENERATE ALL SLIDES ============
if __name__ == "__main__":
    print("Generating Feature Descriptor explainer slides...")

    print("Slide 1: What Are Feature Descriptors?...")
    generate_slide_png(render_slide1, "descriptor_slide1_what_are_they.png")

    print("Slide 2: HOG...")
    generate_slide_png(render_slide2, "descriptor_slide2_hog.png")

    print("Slide 3: SIFT...")
    generate_slide_png(render_slide3, "descriptor_slide3_sift.png")

    print("Slide 4: SURF...")
    generate_slide_png(render_slide4, "descriptor_slide4_surf.png")

    print("Slide 5: ORB...")
    generate_slide_png(render_slide5, "descriptor_slide5_orb.png")

    print("Slide 6: Comparison...")
    generate_slide_png(render_slide6, "descriptor_slide6_comparison.png")

    print("HOG Demo GIF...")
    generate_slide_gif(render_hog_demo, "descriptor_hog_demo.gif",
                       fade_frames=30, hold_frames=20)

    print("SIFT Demo GIF...")
    generate_slide_gif(render_sift_demo, "descriptor_sift_demo.gif",
                       fade_frames=30, hold_frames=20)

    print("SURF/AKAZE Demo GIF...")
    generate_slide_gif(render_surf_demo, "descriptor_surf_demo.gif",
                       fade_frames=30, hold_frames=20)

    print("ORB Demo GIF...")
    generate_slide_gif(render_orb_demo, "descriptor_orb_demo.gif",
                       fade_frames=30, hold_frames=20)

    print("\nAll 6 Feature Descriptor slides + 4 demo GIFs generated!")
