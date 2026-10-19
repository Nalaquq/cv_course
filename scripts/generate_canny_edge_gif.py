"""Generate a GIF walking through all steps of Canny edge detection."""

from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy.ndimage import gaussian_filter
import os

# --- Load image ---
img_path = os.path.join(os.path.dirname(__file__), "demo_photos", "quinhagak_uas_ortho_2.png")
img = Image.open(img_path).convert("L")  # Grayscale
img = img.resize((250, 250), Image.LANCZOS)
arr = np.array(img, dtype=np.float64)

# ============ CANNY EDGE DETECTION STEPS ============

# Step 1: Gaussian Blur
sigma = 1.4
blurred = gaussian_filter(arr, sigma=sigma)

# Step 2: Sobel Gradients
def apply_kernel(image, kernel):
    h, w = image.shape
    kh, kw = kernel.shape
    pad_h, pad_w = kh // 2, kw // 2
    padded = np.pad(image, ((pad_h, pad_h), (pad_w, pad_w)), mode='reflect')
    output = np.zeros_like(image)
    for i in range(h):
        for j in range(w):
            region = padded[i:i+kh, j:j+kw]
            output[i, j] = np.sum(region * kernel)
    return output

sobel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float64)
sobel_y = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float64)

gx = apply_kernel(blurred, sobel_x)
gy = apply_kernel(blurred, sobel_y)

# Step 3: Gradient Magnitude and Direction
magnitude = np.sqrt(gx**2 + gy**2)
direction = np.arctan2(gy, gx) * 180 / np.pi  # Convert to degrees

# Step 4: Non-Maximum Suppression
def non_max_suppression(mag, angle):
    h, w = mag.shape
    output = np.zeros_like(mag)
    angle = angle % 180  # Map to 0-180

    for i in range(1, h-1):
        for j in range(1, w-1):
            q, r = 255, 255

            # Angle 0 (horizontal edge, check left-right)
            if (0 <= angle[i,j] < 22.5) or (157.5 <= angle[i,j] <= 180):
                q = mag[i, j+1]
                r = mag[i, j-1]
            # Angle 45 (diagonal edge)
            elif 22.5 <= angle[i,j] < 67.5:
                q = mag[i+1, j-1]
                r = mag[i-1, j+1]
            # Angle 90 (vertical edge, check up-down)
            elif 67.5 <= angle[i,j] < 112.5:
                q = mag[i+1, j]
                r = mag[i-1, j]
            # Angle 135 (diagonal edge)
            elif 112.5 <= angle[i,j] < 157.5:
                q = mag[i-1, j-1]
                r = mag[i+1, j+1]

            if mag[i,j] >= q and mag[i,j] >= r:
                output[i,j] = mag[i,j]
            else:
                output[i,j] = 0

    return output

nms = non_max_suppression(magnitude, direction)

# Step 5: Double Thresholding
high_thresh = magnitude.max() * 0.15
low_thresh = high_thresh * 0.4

strong_edges = (nms >= high_thresh)
weak_edges = (nms >= low_thresh) & (nms < high_thresh)

# Create visualization of thresholding
threshold_vis = np.zeros_like(nms)
threshold_vis[weak_edges] = 128  # Gray for weak
threshold_vis[strong_edges] = 255  # White for strong

# Step 6: Hysteresis (Edge Tracking)
def hysteresis(strong, weak):
    h, w = strong.shape
    output = strong.copy().astype(np.uint8) * 255

    # Iteratively connect weak edges to strong edges
    changed = True
    while changed:
        changed = False
        for i in range(1, h-1):
            for j in range(1, w-1):
                if weak[i, j] and output[i, j] == 0:
                    # Check if any neighbor is a strong edge
                    if np.any(output[i-1:i+2, j-1:j+2] == 255):
                        output[i, j] = 255
                        changed = True

    return output

final_edges = hysteresis(strong_edges, weak_edges)

# Normalize images for display
blurred_display = blurred.astype(np.uint8)
mag_display = (magnitude / magnitude.max() * 255).astype(np.uint8)
nms_display = (nms / nms.max() * 255).astype(np.uint8) if nms.max() > 0 else nms.astype(np.uint8)
direction_display = ((direction + 180) / 360 * 255).astype(np.uint8)

bg_color = "white"
text_color = "#222222"

step_colors = {
    1: "#3498db",  # Blue - Gaussian
    2: "#e74c3c",  # Red - Sobel
    3: "#9b59b6",  # Purple - Magnitude
    4: "#f39c12",  # Orange - NMS
    5: "#1abc9c",  # Teal - Threshold
    6: "#27ae60",  # Green - Final
}


def render_title_frame():
    """Render title frame."""
    fig = plt.figure(figsize=(16, 9), facecolor=bg_color)

    fig.text(0.5, 0.55, "Canny Edge Detection",
             fontsize=48, fontweight='bold', color=text_color, ha='center', va='center')

    fig.text(0.5, 0.42, "A Multi-Step Algorithm for Optimal Edge Detection",
             fontsize=20, color='#666666', ha='center', va='center', style='italic')

    steps_text = """
    Step 1: Gaussian Blur (Noise Reduction)
    Step 2: Gradient Calculation (Sobel Filters)
    Step 3: Gradient Magnitude & Direction
    Step 4: Non-Maximum Suppression (Edge Thinning)
    Step 5: Double Thresholding (Strong vs Weak Edges)
    Step 6: Edge Tracking by Hysteresis (Final Edges)
    """
    fig.text(0.5, 0.22, steps_text, fontsize=14, color=text_color,
             ha='center', va='center', fontfamily='monospace', linespacing=1.8)

    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    frame = Image.frombytes("RGB", (w, h), fig.canvas.tostring_rgb())
    plt.close(fig)
    return frame


def render_step1_frame(progress):
    """Step 1: Gaussian Blur."""
    fig = plt.figure(figsize=(16, 9), facecolor=bg_color)

    fig.text(0.5, 0.95, "Canny Edge Detection — Step 1: Gaussian Blur",
             fontsize=26, fontweight='bold', color=step_colors[1], ha='center', va='center')

    fig.text(0.5, 0.89, "Smooth the image to reduce noise before edge detection",
             fontsize=14, color='#666666', ha='center', va='center', style='italic')

    gs = GridSpec(1, 3, figure=fig, width_ratios=[1, 0.15, 1],
                  left=0.10, right=0.90, top=0.82, bottom=0.18,
                  wspace=0.05)

    # Original
    ax_orig = fig.add_subplot(gs[0, 0])
    ax_orig.imshow(arr, cmap='gray', vmin=0, vmax=255)
    ax_orig.set_title("Original Image", fontsize=14, fontweight='bold', color=text_color, pad=10)
    ax_orig.set_xticks([])
    ax_orig.set_yticks([])

    # Arrow
    ax_arrow = fig.add_subplot(gs[0, 1])
    ax_arrow.axis('off')
    ax_arrow.text(0.5, 0.5, "→", fontsize=50, fontweight='bold', color=step_colors[1],
                  ha='center', va='center', transform=ax_arrow.transAxes)
    ax_arrow.text(0.5, 0.3, f"σ={sigma}", fontsize=14, color=step_colors[1],
                  ha='center', va='center', transform=ax_arrow.transAxes, fontweight='bold')

    # Blurred (fade in)
    ax_blur = fig.add_subplot(gs[0, 2])
    ax_blur.imshow(blurred_display, cmap='gray', vmin=0, vmax=255, alpha=progress)
    ax_blur.set_title("Gaussian Blurred", fontsize=14, fontweight='bold', color=step_colors[1], pad=10)
    ax_blur.set_xticks([])
    ax_blur.set_yticks([])
    for spine in ax_blur.spines.values():
        spine.set_edgecolor(step_colors[1])
        spine.set_linewidth(2)

    # Explanation
    fig.text(0.5, 0.10, "WHY: Noise causes false edges. Blurring smooths out noise while preserving real edges.",
             fontsize=14, color=text_color, ha='center', va='center', fontweight='bold',
             bbox=dict(boxstyle='round,pad=0.5', facecolor='#ebf5fb', edgecolor=step_colors[1], linewidth=2))

    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    frame = Image.frombytes("RGB", (w, h), fig.canvas.tostring_rgb())
    plt.close(fig)
    return frame


def render_step2_frame(progress):
    """Step 2: Sobel Gradients."""
    fig = plt.figure(figsize=(16, 9), facecolor=bg_color)

    fig.text(0.5, 0.95, "Canny Edge Detection — Step 2: Gradient Calculation",
             fontsize=26, fontweight='bold', color=step_colors[2], ha='center', va='center')

    fig.text(0.5, 0.89, "Apply Sobel filters to find intensity changes in X and Y directions",
             fontsize=14, color='#666666', ha='center', va='center', style='italic')

    gs = GridSpec(1, 3, figure=fig, width_ratios=[1, 1, 1],
                  left=0.05, right=0.95, top=0.82, bottom=0.18,
                  wspace=0.10)

    # Blurred input
    ax_input = fig.add_subplot(gs[0, 0])
    ax_input.imshow(blurred_display, cmap='gray', vmin=0, vmax=255)
    ax_input.set_title("Blurred Image", fontsize=13, fontweight='bold', color=text_color, pad=10)
    ax_input.set_xticks([])
    ax_input.set_yticks([])

    # Gx
    ax_gx = fig.add_subplot(gs[0, 1])
    gx_display = np.clip(np.abs(gx), 0, 255).astype(np.uint8)
    ax_gx.imshow(gx_display, cmap='gray', vmin=0, vmax=255, alpha=min(1, progress * 2))
    ax_gx.set_title("Gradient X (Gx)", fontsize=13, fontweight='bold', color=step_colors[2], pad=10)
    ax_gx.set_xticks([])
    ax_gx.set_yticks([])
    for spine in ax_gx.spines.values():
        spine.set_edgecolor(step_colors[2])
        spine.set_linewidth(2)

    # Gy
    ax_gy = fig.add_subplot(gs[0, 2])
    gy_display = np.clip(np.abs(gy), 0, 255).astype(np.uint8)
    ax_gy.imshow(gy_display, cmap='gray', vmin=0, vmax=255, alpha=min(1, max(0, (progress-0.3)*2)))
    ax_gy.set_title("Gradient Y (Gy)", fontsize=13, fontweight='bold', color=step_colors[2], pad=10)
    ax_gy.set_xticks([])
    ax_gy.set_yticks([])
    for spine in ax_gy.spines.values():
        spine.set_edgecolor(step_colors[2])
        spine.set_linewidth(2)

    fig.text(0.5, 0.10, "Sobel filters detect horizontal and vertical intensity changes separately",
             fontsize=14, color=text_color, ha='center', va='center', fontweight='bold',
             bbox=dict(boxstyle='round,pad=0.5', facecolor='#fdedec', edgecolor=step_colors[2], linewidth=2))

    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    frame = Image.frombytes("RGB", (w, h), fig.canvas.tostring_rgb())
    plt.close(fig)
    return frame


def render_step3_frame(progress):
    """Step 3: Magnitude and Direction."""
    fig = plt.figure(figsize=(16, 9), facecolor=bg_color)

    fig.text(0.5, 0.95, "Canny Edge Detection — Step 3: Magnitude & Direction",
             fontsize=26, fontweight='bold', color=step_colors[3], ha='center', va='center')

    fig.text(0.5, 0.89, "Compute gradient magnitude (edge strength) and direction (edge angle)",
             fontsize=14, color='#666666', ha='center', va='center', style='italic')

    gs = GridSpec(2, 2, figure=fig, height_ratios=[1, 0.3],
                  width_ratios=[1, 1],
                  left=0.10, right=0.90, top=0.82, bottom=0.08,
                  hspace=0.25, wspace=0.15)

    # Magnitude
    ax_mag = fig.add_subplot(gs[0, 0])
    ax_mag.imshow(mag_display, cmap='gray', vmin=0, vmax=255, alpha=progress)
    ax_mag.set_title("Gradient Magnitude", fontsize=14, fontweight='bold', color=step_colors[3], pad=10)
    ax_mag.set_xticks([])
    ax_mag.set_yticks([])
    for spine in ax_mag.spines.values():
        spine.set_edgecolor(step_colors[3])
        spine.set_linewidth(2)

    # Direction
    ax_dir = fig.add_subplot(gs[0, 1])
    ax_dir.imshow(direction_display, cmap='hsv', alpha=progress)
    ax_dir.set_title("Gradient Direction", fontsize=14, fontweight='bold', color=step_colors[3], pad=10)
    ax_dir.set_xticks([])
    ax_dir.set_yticks([])
    for spine in ax_dir.spines.values():
        spine.set_edgecolor(step_colors[3])
        spine.set_linewidth(2)

    # Formulas
    ax_formula = fig.add_subplot(gs[1, :])
    ax_formula.axis('off')
    ax_formula.text(0.5, 0.5,
                   r"Magnitude $= \sqrt{G_x^2 + G_y^2}$          Direction $= \arctan(G_y / G_x)$",
                   fontsize=18, color=text_color, ha='center', va='center',
                   transform=ax_formula.transAxes, fontweight='bold')

    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    frame = Image.frombytes("RGB", (w, h), fig.canvas.tostring_rgb())
    plt.close(fig)
    return frame


def render_step4_frame(progress):
    """Step 4: Non-Maximum Suppression."""
    fig = plt.figure(figsize=(16, 9), facecolor=bg_color)

    fig.text(0.5, 0.95, "Canny Edge Detection — Step 4: Non-Maximum Suppression",
             fontsize=26, fontweight='bold', color=step_colors[4], ha='center', va='center')

    fig.text(0.5, 0.89, "Thin edges by keeping only pixels that are local maxima along gradient direction",
             fontsize=14, color='#666666', ha='center', va='center', style='italic')

    gs = GridSpec(1, 3, figure=fig, width_ratios=[1, 0.15, 1],
                  left=0.10, right=0.90, top=0.82, bottom=0.20,
                  wspace=0.05)

    # Before NMS
    ax_before = fig.add_subplot(gs[0, 0])
    ax_before.imshow(mag_display, cmap='gray', vmin=0, vmax=255)
    ax_before.set_title("Before: Thick Edges", fontsize=14, fontweight='bold', color=text_color, pad=10)
    ax_before.set_xticks([])
    ax_before.set_yticks([])

    # Arrow
    ax_arrow = fig.add_subplot(gs[0, 1])
    ax_arrow.axis('off')
    ax_arrow.text(0.5, 0.5, "→", fontsize=50, fontweight='bold', color=step_colors[4],
                  ha='center', va='center', transform=ax_arrow.transAxes)

    # After NMS
    ax_after = fig.add_subplot(gs[0, 2])
    ax_after.imshow(nms_display, cmap='gray', vmin=0, vmax=255, alpha=progress)
    ax_after.set_title("After: Thin Edges", fontsize=14, fontweight='bold', color=step_colors[4], pad=10)
    ax_after.set_xticks([])
    ax_after.set_yticks([])
    for spine in ax_after.spines.values():
        spine.set_edgecolor(step_colors[4])
        spine.set_linewidth(2)

    # Explanation
    explain_text = """HOW: For each pixel, check neighbors along the gradient direction.
Keep pixel only if it's the local maximum (strongest) in that direction. Otherwise, suppress to zero."""
    fig.text(0.5, 0.10, explain_text, fontsize=13, color=text_color, ha='center', va='center',
             fontweight='bold', linespacing=1.5,
             bbox=dict(boxstyle='round,pad=0.5', facecolor='#fef9e7', edgecolor=step_colors[4], linewidth=2))

    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    frame = Image.frombytes("RGB", (w, h), fig.canvas.tostring_rgb())
    plt.close(fig)
    return frame


def render_step5_frame(progress):
    """Step 5: Double Thresholding."""
    fig = plt.figure(figsize=(16, 9), facecolor=bg_color)

    fig.text(0.5, 0.95, "Canny Edge Detection — Step 5: Double Thresholding",
             fontsize=26, fontweight='bold', color=step_colors[5], ha='center', va='center')

    fig.text(0.5, 0.89, "Classify edges as STRONG (definite), WEAK (maybe), or NON-EDGE (discard)",
             fontsize=14, color='#666666', ha='center', va='center', style='italic')

    gs = GridSpec(1, 3, figure=fig, width_ratios=[1, 0.15, 1],
                  left=0.10, right=0.90, top=0.82, bottom=0.22,
                  wspace=0.05)

    # NMS input
    ax_nms = fig.add_subplot(gs[0, 0])
    ax_nms.imshow(nms_display, cmap='gray', vmin=0, vmax=255)
    ax_nms.set_title("After NMS", fontsize=14, fontweight='bold', color=text_color, pad=10)
    ax_nms.set_xticks([])
    ax_nms.set_yticks([])

    # Arrow
    ax_arrow = fig.add_subplot(gs[0, 1])
    ax_arrow.axis('off')
    ax_arrow.text(0.5, 0.5, "→", fontsize=50, fontweight='bold', color=step_colors[5],
                  ha='center', va='center', transform=ax_arrow.transAxes)

    # Thresholded
    ax_thresh = fig.add_subplot(gs[0, 2])
    # Create RGB image: white=strong, gray=weak, black=non-edge
    thresh_rgb = np.zeros((*threshold_vis.shape, 3), dtype=np.uint8)
    thresh_rgb[strong_edges] = [255, 255, 255]  # White - strong
    thresh_rgb[weak_edges] = [128, 128, 128]    # Gray - weak
    ax_thresh.imshow(thresh_rgb, alpha=progress)
    ax_thresh.set_title("Thresholded Edges", fontsize=14, fontweight='bold', color=step_colors[5], pad=10)
    ax_thresh.set_xticks([])
    ax_thresh.set_yticks([])
    for spine in ax_thresh.spines.values():
        spine.set_edgecolor(step_colors[5])
        spine.set_linewidth(2)

    # Legend and explanation
    fig.text(0.30, 0.12, "■ Strong edges (keep)", fontsize=13, color='white', fontweight='bold',
             bbox=dict(facecolor='#333333', edgecolor='white', linewidth=2, pad=5))
    fig.text(0.50, 0.12, "■ Weak edges (maybe)", fontsize=13, color='#333333', fontweight='bold',
             bbox=dict(facecolor='#888888', edgecolor='#333333', linewidth=2, pad=5))
    fig.text(0.70, 0.12, "■ Non-edges (discard)", fontsize=13, color='white', fontweight='bold',
             bbox=dict(facecolor='black', edgecolor='#333333', linewidth=2, pad=5))

    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    frame = Image.frombytes("RGB", (w, h), fig.canvas.tostring_rgb())
    plt.close(fig)
    return frame


def render_step6_frame(progress):
    """Step 6: Hysteresis."""
    fig = plt.figure(figsize=(16, 9), facecolor=bg_color)

    fig.text(0.5, 0.95, "Canny Edge Detection — Step 6: Edge Tracking (Hysteresis)",
             fontsize=26, fontweight='bold', color=step_colors[6], ha='center', va='center')

    fig.text(0.5, 0.89, "Keep weak edges only if they connect to strong edges",
             fontsize=14, color='#666666', ha='center', va='center', style='italic')

    gs = GridSpec(1, 3, figure=fig, width_ratios=[1, 0.15, 1],
                  left=0.10, right=0.90, top=0.82, bottom=0.20,
                  wspace=0.05)

    # Thresholded input
    ax_thresh = fig.add_subplot(gs[0, 0])
    thresh_rgb = np.zeros((*threshold_vis.shape, 3), dtype=np.uint8)
    thresh_rgb[strong_edges] = [255, 255, 255]
    thresh_rgb[weak_edges] = [128, 128, 128]
    ax_thresh.imshow(thresh_rgb)
    ax_thresh.set_title("Strong + Weak Edges", fontsize=14, fontweight='bold', color=text_color, pad=10)
    ax_thresh.set_xticks([])
    ax_thresh.set_yticks([])

    # Arrow
    ax_arrow = fig.add_subplot(gs[0, 1])
    ax_arrow.axis('off')
    ax_arrow.text(0.5, 0.5, "→", fontsize=50, fontweight='bold', color=step_colors[6],
                  ha='center', va='center', transform=ax_arrow.transAxes)

    # Final edges
    ax_final = fig.add_subplot(gs[0, 2])
    ax_final.imshow(final_edges, cmap='gray', vmin=0, vmax=255, alpha=progress)
    ax_final.set_title("Final Canny Edges", fontsize=14, fontweight='bold', color=step_colors[6], pad=10)
    ax_final.set_xticks([])
    ax_final.set_yticks([])
    for spine in ax_final.spines.values():
        spine.set_edgecolor(step_colors[6])
        spine.set_linewidth(3)

    # Explanation
    explain_text = """Weak edges connected to strong edges are kept (they're probably real edges).
Isolated weak edges are discarded (they're probably noise)."""
    fig.text(0.5, 0.10, explain_text, fontsize=13, color=text_color, ha='center', va='center',
             fontweight='bold', linespacing=1.5,
             bbox=dict(boxstyle='round,pad=0.5', facecolor='#eafaf1', edgecolor=step_colors[6], linewidth=2))

    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    frame = Image.frombytes("RGB", (w, h), fig.canvas.tostring_rgb())
    plt.close(fig)
    return frame


def render_summary_frame():
    """Summary frame showing all steps."""
    fig = plt.figure(figsize=(16, 9), facecolor=bg_color)

    fig.text(0.5, 0.95, "Canny Edge Detection — Complete Pipeline",
             fontsize=26, fontweight='bold', color=text_color, ha='center', va='center')

    gs = GridSpec(2, 4, figure=fig, height_ratios=[1, 1],
                  width_ratios=[1, 1, 1, 1],
                  left=0.03, right=0.97, top=0.88, bottom=0.08,
                  hspace=0.20, wspace=0.08)

    images = [
        (arr, "1. Original", text_color),
        (blurred_display, "2. Gaussian Blur", step_colors[1]),
        (mag_display, "3. Gradient Magnitude", step_colors[3]),
        (nms_display, "4. Non-Max Suppression", step_colors[4]),
        (threshold_vis, "5. Double Threshold", step_colors[5]),
        (final_edges, "6. Final Edges", step_colors[6]),
    ]

    positions = [(0,0), (0,1), (0,2), (0,3), (1,1), (1,2)]

    for idx, ((img_data, title, color), (row, col)) in enumerate(zip(images, positions)):
        ax = fig.add_subplot(gs[row, col])
        ax.imshow(img_data, cmap='gray', vmin=0, vmax=255)
        ax.set_title(title, fontsize=11, fontweight='bold', color=color, pad=5)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_edgecolor(color)
            spine.set_linewidth(2)

    # Arrow flow
    fig.text(0.5, 0.50, "→  →  →", fontsize=30, color='#666666', ha='center', va='center')

    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    frame = Image.frombytes("RGB", (w, h), fig.canvas.tostring_rgb())
    plt.close(fig)
    return frame


# --- Build frames ---
frames = []
durations = []

print("Title frame...")
for i in range(20):
    frame = render_title_frame()
    frames.append(frame)
    durations.append(150)

print("Step 1: Gaussian Blur...")
for i in range(20):
    progress = i / 19
    frame = render_step1_frame(progress)
    frames.append(frame)
    durations.append(100)
for i in range(15):
    frames.append(render_step1_frame(1.0))
    durations.append(150)

print("Step 2: Sobel Gradients...")
for i in range(20):
    progress = i / 19
    frame = render_step2_frame(progress)
    frames.append(frame)
    durations.append(100)
for i in range(15):
    frames.append(render_step2_frame(1.0))
    durations.append(150)

print("Step 3: Magnitude & Direction...")
for i in range(20):
    progress = i / 19
    frame = render_step3_frame(progress)
    frames.append(frame)
    durations.append(100)
for i in range(15):
    frames.append(render_step3_frame(1.0))
    durations.append(150)

print("Step 4: Non-Maximum Suppression...")
for i in range(20):
    progress = i / 19
    frame = render_step4_frame(progress)
    frames.append(frame)
    durations.append(100)
for i in range(15):
    frames.append(render_step4_frame(1.0))
    durations.append(150)

print("Step 5: Double Thresholding...")
for i in range(20):
    progress = i / 19
    frame = render_step5_frame(progress)
    frames.append(frame)
    durations.append(100)
for i in range(15):
    frames.append(render_step5_frame(1.0))
    durations.append(150)

print("Step 6: Hysteresis...")
for i in range(20):
    progress = i / 19
    frame = render_step6_frame(progress)
    frames.append(frame)
    durations.append(100)
for i in range(15):
    frames.append(render_step6_frame(1.0))
    durations.append(150)

print("Summary frame...")
for i in range(30):
    frame = render_summary_frame()
    frames.append(frame)
    durations.append(150)

# Ensure all frames same size
target_size = frames[0].size
frames = [f.resize(target_size, Image.LANCZOS) if f.size != target_size else f for f in frames]

# --- Save GIF ---
out_path = os.path.join(os.path.dirname(__file__), "demo_photos", "canny_edge_detection.gif")
frames[0].save(
    out_path,
    save_all=True,
    append_images=frames[1:],
    duration=durations,
    loop=0,
)
print(f"\nGIF saved to: {out_path}")
print(f"Frames: {len(frames)}, size: {target_size}")
