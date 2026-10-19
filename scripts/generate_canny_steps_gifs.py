"""Generate 6 separate GIFs for each step of Canny edge detection."""

from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy.ndimage import gaussian_filter
import os

# --- Load image ---
img_path = os.path.join(os.path.dirname(__file__), "demo_photos", "quinhagak_uas_ortho_2.png")
img = Image.open(img_path).convert("L")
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
direction = np.arctan2(gy, gx) * 180 / np.pi

# Step 4: Non-Maximum Suppression
def non_max_suppression(mag, angle):
    h, w = mag.shape
    output = np.zeros_like(mag)
    angle = angle % 180

    for i in range(1, h-1):
        for j in range(1, w-1):
            q, r = 255, 255
            if (0 <= angle[i,j] < 22.5) or (157.5 <= angle[i,j] <= 180):
                q = mag[i, j+1]
                r = mag[i, j-1]
            elif 22.5 <= angle[i,j] < 67.5:
                q = mag[i+1, j-1]
                r = mag[i-1, j+1]
            elif 67.5 <= angle[i,j] < 112.5:
                q = mag[i+1, j]
                r = mag[i-1, j]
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
threshold_vis = np.zeros_like(nms)
threshold_vis[weak_edges] = 128
threshold_vis[strong_edges] = 255

# Step 6: Hysteresis
def hysteresis(strong, weak):
    h, w = strong.shape
    output = strong.copy().astype(np.uint8) * 255
    changed = True
    while changed:
        changed = False
        for i in range(1, h-1):
            for j in range(1, w-1):
                if weak[i, j] and output[i, j] == 0:
                    if np.any(output[i-1:i+2, j-1:j+2] == 255):
                        output[i, j] = 255
                        changed = True
    return output

final_edges = hysteresis(strong_edges, weak_edges)

# Display versions
blurred_display = blurred.astype(np.uint8)
gx_display = np.clip(np.abs(gx), 0, 255).astype(np.uint8)
gy_display = np.clip(np.abs(gy), 0, 255).astype(np.uint8)
mag_display = (magnitude / magnitude.max() * 255).astype(np.uint8)
nms_display = (nms / nms.max() * 255).astype(np.uint8) if nms.max() > 0 else nms.astype(np.uint8)
direction_display = ((direction + 180) / 360 * 255).astype(np.uint8)

bg_color = "white"
text_color = "#222222"

step_colors = {
    1: "#3498db",
    2: "#e74c3c",
    3: "#9b59b6",
    4: "#f39c12",
    5: "#1abc9c",
    6: "#27ae60",
}

out_dir = os.path.join(os.path.dirname(__file__), "demo_photos")


# ============ STEP 1: GAUSSIAN BLUR ============
def render_step1_frame(progress):
    fig = plt.figure(figsize=(16, 9), facecolor=bg_color)

    fig.text(0.5, 0.95, "Canny Step 1: Gaussian Blur",
             fontsize=28, fontweight='bold', color=step_colors[1], ha='center', va='center')
    fig.text(0.5, 0.88, "Smooth the image to reduce noise before edge detection",
             fontsize=15, color='#666666', ha='center', va='center', style='italic')

    gs = GridSpec(1, 3, figure=fig, width_ratios=[1, 0.2, 1],
                  left=0.08, right=0.92, top=0.80, bottom=0.18, wspace=0.05)

    ax_orig = fig.add_subplot(gs[0, 0])
    ax_orig.imshow(arr, cmap='gray', vmin=0, vmax=255)
    ax_orig.set_title("Original Image", fontsize=16, fontweight='bold', color=text_color, pad=12)
    ax_orig.set_xticks([])
    ax_orig.set_yticks([])

    ax_arrow = fig.add_subplot(gs[0, 1])
    ax_arrow.axis('off')
    ax_arrow.text(0.5, 0.55, "→", fontsize=60, fontweight='bold', color=step_colors[1],
                  ha='center', va='center', transform=ax_arrow.transAxes)
    ax_arrow.text(0.5, 0.35, f"σ = {sigma}", fontsize=16, color=step_colors[1],
                  ha='center', va='center', transform=ax_arrow.transAxes, fontweight='bold')

    ax_blur = fig.add_subplot(gs[0, 2])
    ax_blur.imshow(blurred_display, cmap='gray', vmin=0, vmax=255, alpha=progress)
    ax_blur.set_title("Gaussian Blurred", fontsize=16, fontweight='bold', color=step_colors[1], pad=12)
    ax_blur.set_xticks([])
    ax_blur.set_yticks([])
    for spine in ax_blur.spines.values():
        spine.set_edgecolor(step_colors[1])
        spine.set_linewidth(3)

    fig.text(0.5, 0.08, "WHY: Noise causes false edges. Blurring smooths noise while preserving real edges.",
             fontsize=15, color=text_color, ha='center', va='center', fontweight='bold',
             bbox=dict(boxstyle='round,pad=0.5', facecolor='#ebf5fb', edgecolor=step_colors[1], linewidth=2))

    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    frame = Image.frombytes("RGB", (w, h), fig.canvas.tostring_rgb())
    plt.close(fig)
    return frame

print("Generating Step 1: Gaussian Blur...")
frames, durations = [], []
for i in range(25):
    frames.append(render_step1_frame(i / 24))
    durations.append(80)
for i in range(20):
    frames.append(render_step1_frame(1.0))
    durations.append(150)
frames[0].save(os.path.join(out_dir, "canny_step1_blur.gif"), save_all=True,
               append_images=frames[1:], duration=durations, loop=0)
print(f"  Saved: canny_step1_blur.gif ({len(frames)} frames)")


# ============ STEP 2: GRADIENT CALCULATION ============
def render_step2_frame(progress):
    fig = plt.figure(figsize=(16, 9), facecolor=bg_color)

    fig.text(0.5, 0.95, "Canny Step 2: Gradient Calculation (Sobel)",
             fontsize=28, fontweight='bold', color=step_colors[2], ha='center', va='center')
    fig.text(0.5, 0.88, "Apply Sobel filters to find intensity changes in X and Y directions",
             fontsize=15, color='#666666', ha='center', va='center', style='italic')

    gs = GridSpec(1, 3, figure=fig, width_ratios=[1, 1, 1],
                  left=0.05, right=0.95, top=0.80, bottom=0.18, wspace=0.10)

    ax_input = fig.add_subplot(gs[0, 0])
    ax_input.imshow(blurred_display, cmap='gray', vmin=0, vmax=255)
    ax_input.set_title("Blurred Image", fontsize=15, fontweight='bold', color=text_color, pad=12)
    ax_input.set_xticks([])
    ax_input.set_yticks([])

    ax_gx = fig.add_subplot(gs[0, 1])
    ax_gx.imshow(gx_display, cmap='gray', vmin=0, vmax=255, alpha=min(1, progress * 2))
    ax_gx.set_title("Gradient X (Gx)\nVertical Edges", fontsize=15, fontweight='bold', color=step_colors[2], pad=12)
    ax_gx.set_xticks([])
    ax_gx.set_yticks([])
    for spine in ax_gx.spines.values():
        spine.set_edgecolor(step_colors[2])
        spine.set_linewidth(2)

    ax_gy = fig.add_subplot(gs[0, 2])
    ax_gy.imshow(gy_display, cmap='gray', vmin=0, vmax=255, alpha=min(1, max(0, (progress-0.3)*2)))
    ax_gy.set_title("Gradient Y (Gy)\nHorizontal Edges", fontsize=15, fontweight='bold', color=step_colors[2], pad=12)
    ax_gy.set_xticks([])
    ax_gy.set_yticks([])
    for spine in ax_gy.spines.values():
        spine.set_edgecolor(step_colors[2])
        spine.set_linewidth(2)

    fig.text(0.5, 0.08, "Sobel filters detect intensity changes: Gx finds vertical edges, Gy finds horizontal edges",
             fontsize=15, color=text_color, ha='center', va='center', fontweight='bold',
             bbox=dict(boxstyle='round,pad=0.5', facecolor='#fdedec', edgecolor=step_colors[2], linewidth=2))

    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    frame = Image.frombytes("RGB", (w, h), fig.canvas.tostring_rgb())
    plt.close(fig)
    return frame

print("Generating Step 2: Gradient Calculation...")
frames, durations = [], []
for i in range(25):
    frames.append(render_step2_frame(i / 24))
    durations.append(80)
for i in range(20):
    frames.append(render_step2_frame(1.0))
    durations.append(150)
frames[0].save(os.path.join(out_dir, "canny_step2_gradient.gif"), save_all=True,
               append_images=frames[1:], duration=durations, loop=0)
print(f"  Saved: canny_step2_gradient.gif ({len(frames)} frames)")


# ============ STEP 3: MAGNITUDE & DIRECTION ============
def render_step3_frame(progress):
    fig = plt.figure(figsize=(16, 9), facecolor=bg_color)

    fig.text(0.5, 0.95, "Canny Step 3: Magnitude & Direction",
             fontsize=28, fontweight='bold', color=step_colors[3], ha='center', va='center')
    fig.text(0.5, 0.88, "Compute gradient magnitude (edge strength) and direction (edge angle)",
             fontsize=15, color='#666666', ha='center', va='center', style='italic')

    gs = GridSpec(2, 2, figure=fig, height_ratios=[1, 0.25], width_ratios=[1, 1],
                  left=0.10, right=0.90, top=0.80, bottom=0.10, hspace=0.20, wspace=0.15)

    ax_mag = fig.add_subplot(gs[0, 0])
    ax_mag.imshow(mag_display, cmap='gray', vmin=0, vmax=255, alpha=progress)
    ax_mag.set_title("Gradient Magnitude\n(Edge Strength)", fontsize=15, fontweight='bold', color=step_colors[3], pad=10)
    ax_mag.set_xticks([])
    ax_mag.set_yticks([])
    for spine in ax_mag.spines.values():
        spine.set_edgecolor(step_colors[3])
        spine.set_linewidth(2)

    ax_dir = fig.add_subplot(gs[0, 1])
    ax_dir.imshow(direction_display, cmap='hsv', alpha=progress)
    ax_dir.set_title("Gradient Direction\n(Edge Angle)", fontsize=15, fontweight='bold', color=step_colors[3], pad=10)
    ax_dir.set_xticks([])
    ax_dir.set_yticks([])
    for spine in ax_dir.spines.values():
        spine.set_edgecolor(step_colors[3])
        spine.set_linewidth(2)

    ax_formula = fig.add_subplot(gs[1, :])
    ax_formula.axis('off')
    ax_formula.text(0.5, 0.5,
                   r"Magnitude $= \sqrt{G_x^2 + G_y^2}$          Direction $= \arctan(G_y / G_x)$",
                   fontsize=20, color=text_color, ha='center', va='center',
                   transform=ax_formula.transAxes, fontweight='bold',
                   bbox=dict(boxstyle='round,pad=0.5', facecolor='#f5eef8', edgecolor=step_colors[3], linewidth=2))

    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    frame = Image.frombytes("RGB", (w, h), fig.canvas.tostring_rgb())
    plt.close(fig)
    return frame

print("Generating Step 3: Magnitude & Direction...")
frames, durations = [], []
for i in range(25):
    frames.append(render_step3_frame(i / 24))
    durations.append(80)
for i in range(20):
    frames.append(render_step3_frame(1.0))
    durations.append(150)
frames[0].save(os.path.join(out_dir, "canny_step3_magnitude.gif"), save_all=True,
               append_images=frames[1:], duration=durations, loop=0)
print(f"  Saved: canny_step3_magnitude.gif ({len(frames)} frames)")


# ============ STEP 4: NON-MAXIMUM SUPPRESSION ============
def render_step4_frame(progress):
    fig = plt.figure(figsize=(16, 9), facecolor=bg_color)

    fig.text(0.5, 0.95, "Canny Step 4: Non-Maximum Suppression",
             fontsize=28, fontweight='bold', color=step_colors[4], ha='center', va='center')
    fig.text(0.5, 0.88, "Thin edges by keeping only local maxima along gradient direction",
             fontsize=15, color='#666666', ha='center', va='center', style='italic')

    gs = GridSpec(1, 3, figure=fig, width_ratios=[1, 0.2, 1],
                  left=0.08, right=0.92, top=0.80, bottom=0.22, wspace=0.05)

    ax_before = fig.add_subplot(gs[0, 0])
    ax_before.imshow(mag_display, cmap='gray', vmin=0, vmax=255)
    ax_before.set_title("Before: Thick Edges", fontsize=16, fontweight='bold', color=text_color, pad=12)
    ax_before.set_xticks([])
    ax_before.set_yticks([])

    ax_arrow = fig.add_subplot(gs[0, 1])
    ax_arrow.axis('off')
    ax_arrow.text(0.5, 0.5, "→", fontsize=60, fontweight='bold', color=step_colors[4],
                  ha='center', va='center', transform=ax_arrow.transAxes)

    ax_after = fig.add_subplot(gs[0, 2])
    ax_after.imshow(nms_display, cmap='gray', vmin=0, vmax=255, alpha=progress)
    ax_after.set_title("After: Thin Edges (1 pixel wide)", fontsize=16, fontweight='bold', color=step_colors[4], pad=12)
    ax_after.set_xticks([])
    ax_after.set_yticks([])
    for spine in ax_after.spines.values():
        spine.set_edgecolor(step_colors[4])
        spine.set_linewidth(3)

    explain_text = "For each pixel: Check neighbors along gradient direction.\nKeep only if it's the LOCAL MAXIMUM. Otherwise suppress to zero."
    fig.text(0.5, 0.10, explain_text, fontsize=14, color=text_color, ha='center', va='center',
             fontweight='bold', linespacing=1.6,
             bbox=dict(boxstyle='round,pad=0.5', facecolor='#fef9e7', edgecolor=step_colors[4], linewidth=2))

    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    frame = Image.frombytes("RGB", (w, h), fig.canvas.tostring_rgb())
    plt.close(fig)
    return frame

print("Generating Step 4: Non-Maximum Suppression...")
frames, durations = [], []
for i in range(25):
    frames.append(render_step4_frame(i / 24))
    durations.append(80)
for i in range(20):
    frames.append(render_step4_frame(1.0))
    durations.append(150)
frames[0].save(os.path.join(out_dir, "canny_step4_nms.gif"), save_all=True,
               append_images=frames[1:], duration=durations, loop=0)
print(f"  Saved: canny_step4_nms.gif ({len(frames)} frames)")


# ============ STEP 5: DOUBLE THRESHOLDING ============
def render_step5_frame(progress):
    fig = plt.figure(figsize=(16, 9), facecolor=bg_color)

    fig.text(0.5, 0.95, "Canny Step 5: Double Thresholding",
             fontsize=28, fontweight='bold', color=step_colors[5], ha='center', va='center')
    fig.text(0.5, 0.88, "Classify edges as STRONG, WEAK, or NON-EDGE using two thresholds",
             fontsize=15, color='#666666', ha='center', va='center', style='italic')

    gs = GridSpec(1, 3, figure=fig, width_ratios=[1, 0.2, 1],
                  left=0.08, right=0.92, top=0.80, bottom=0.25, wspace=0.05)

    ax_nms = fig.add_subplot(gs[0, 0])
    ax_nms.imshow(nms_display, cmap='gray', vmin=0, vmax=255)
    ax_nms.set_title("After NMS", fontsize=16, fontweight='bold', color=text_color, pad=12)
    ax_nms.set_xticks([])
    ax_nms.set_yticks([])

    ax_arrow = fig.add_subplot(gs[0, 1])
    ax_arrow.axis('off')
    ax_arrow.text(0.5, 0.5, "→", fontsize=60, fontweight='bold', color=step_colors[5],
                  ha='center', va='center', transform=ax_arrow.transAxes)

    ax_thresh = fig.add_subplot(gs[0, 2])
    thresh_rgb = np.zeros((*threshold_vis.shape, 3), dtype=np.uint8)
    thresh_rgb[strong_edges] = [255, 255, 255]
    thresh_rgb[weak_edges] = [128, 128, 128]
    ax_thresh.imshow(thresh_rgb, alpha=progress)
    ax_thresh.set_title("Thresholded Edges", fontsize=16, fontweight='bold', color=step_colors[5], pad=12)
    ax_thresh.set_xticks([])
    ax_thresh.set_yticks([])
    for spine in ax_thresh.spines.values():
        spine.set_edgecolor(step_colors[5])
        spine.set_linewidth(3)

    fig.text(0.25, 0.12, "■ STRONG (above high threshold)", fontsize=14, color='white', fontweight='bold',
             bbox=dict(facecolor='#333333', edgecolor='white', linewidth=2, pad=8))
    fig.text(0.52, 0.12, "■ WEAK (between thresholds)", fontsize=14, color='#333333', fontweight='bold',
             bbox=dict(facecolor='#888888', edgecolor='#333333', linewidth=2, pad=8))
    fig.text(0.78, 0.12, "■ NON-EDGE (below low)", fontsize=14, color='white', fontweight='bold',
             bbox=dict(facecolor='black', edgecolor='#666666', linewidth=2, pad=8))

    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    frame = Image.frombytes("RGB", (w, h), fig.canvas.tostring_rgb())
    plt.close(fig)
    return frame

print("Generating Step 5: Double Thresholding...")
frames, durations = [], []
for i in range(25):
    frames.append(render_step5_frame(i / 24))
    durations.append(80)
for i in range(20):
    frames.append(render_step5_frame(1.0))
    durations.append(150)
frames[0].save(os.path.join(out_dir, "canny_step5_threshold.gif"), save_all=True,
               append_images=frames[1:], duration=durations, loop=0)
print(f"  Saved: canny_step5_threshold.gif ({len(frames)} frames)")


# ============ STEP 6: HYSTERESIS ============
def render_step6_frame(progress):
    fig = plt.figure(figsize=(16, 9), facecolor=bg_color)

    fig.text(0.5, 0.95, "Canny Step 6: Edge Tracking (Hysteresis)",
             fontsize=28, fontweight='bold', color=step_colors[6], ha='center', va='center')
    fig.text(0.5, 0.88, "Keep weak edges ONLY if they connect to strong edges",
             fontsize=15, color='#666666', ha='center', va='center', style='italic')

    gs = GridSpec(1, 3, figure=fig, width_ratios=[1, 0.2, 1],
                  left=0.08, right=0.92, top=0.80, bottom=0.22, wspace=0.05)

    ax_thresh = fig.add_subplot(gs[0, 0])
    thresh_rgb = np.zeros((*threshold_vis.shape, 3), dtype=np.uint8)
    thresh_rgb[strong_edges] = [255, 255, 255]
    thresh_rgb[weak_edges] = [128, 128, 128]
    ax_thresh.imshow(thresh_rgb)
    ax_thresh.set_title("Strong + Weak Edges", fontsize=16, fontweight='bold', color=text_color, pad=12)
    ax_thresh.set_xticks([])
    ax_thresh.set_yticks([])

    ax_arrow = fig.add_subplot(gs[0, 1])
    ax_arrow.axis('off')
    ax_arrow.text(0.5, 0.5, "→", fontsize=60, fontweight='bold', color=step_colors[6],
                  ha='center', va='center', transform=ax_arrow.transAxes)

    ax_final = fig.add_subplot(gs[0, 2])
    ax_final.imshow(final_edges, cmap='gray', vmin=0, vmax=255, alpha=progress)
    ax_final.set_title("Final Canny Edges", fontsize=16, fontweight='bold', color=step_colors[6], pad=12)
    ax_final.set_xticks([])
    ax_final.set_yticks([])
    for spine in ax_final.spines.values():
        spine.set_edgecolor(step_colors[6])
        spine.set_linewidth(3)

    explain_text = "Weak edges CONNECTED to strong edges → KEEP (probably real)\nIsolated weak edges → DISCARD (probably noise)"
    fig.text(0.5, 0.10, explain_text, fontsize=14, color=text_color, ha='center', va='center',
             fontweight='bold', linespacing=1.6,
             bbox=dict(boxstyle='round,pad=0.5', facecolor='#eafaf1', edgecolor=step_colors[6], linewidth=2))

    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    frame = Image.frombytes("RGB", (w, h), fig.canvas.tostring_rgb())
    plt.close(fig)
    return frame

print("Generating Step 6: Hysteresis...")
frames, durations = [], []
for i in range(25):
    frames.append(render_step6_frame(i / 24))
    durations.append(80)
for i in range(20):
    frames.append(render_step6_frame(1.0))
    durations.append(150)
frames[0].save(os.path.join(out_dir, "canny_step6_hysteresis.gif"), save_all=True,
               append_images=frames[1:], duration=durations, loop=0)
print(f"  Saved: canny_step6_hysteresis.gif ({len(frames)} frames)")

print("\n✓ All 6 Canny step GIFs generated successfully!")
