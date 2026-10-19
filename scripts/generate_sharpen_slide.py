"""Generate a GIF demonstrating image sharpening with a convolution kernel."""

from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.gridspec import GridSpec
from scipy.ndimage import gaussian_filter
import os

# --- Load image ---
img_path = os.path.join(os.path.dirname(__file__), "demo_photos", "Buoy #2 Patrick SOFAR Deployment.JPG")
img = Image.open(img_path).convert("RGB")

# Crop to show the buoy area
img = img.crop((2800, 800, 4800, 2800))
display_size = (300, 300)
img = img.resize(display_size, Image.LANCZOS)
arr = np.array(img, dtype=np.float64)
gray = np.mean(arr, axis=2)  # Convert to grayscale for processing

# Sharpening kernel (equivalent to: Original + (Original - Blurred))
sharpen_kernel = np.array([
    [0, -1,  0],
    [-1, 5, -1],
    [0, -1,  0]
], dtype=np.float64)

# Detail extraction kernel (Laplacian-like, extracts edges/details)
detail_kernel = np.array([
    [0, -1,  0],
    [-1, 4, -1],
    [0, -1,  0]
], dtype=np.float64)

# For visualization
kernel_size = 3
matrix_patch_size = 8

# Apply full convolution for the result image
def apply_kernel(image, kernel):
    """Apply kernel to entire image."""
    h, w = image.shape
    kh, kw = kernel.shape
    pad_h, pad_w = kh // 2, kw // 2

    # Pad image
    padded = np.pad(image, ((pad_h, pad_h), (pad_w, pad_w)), mode='reflect')
    output = np.zeros_like(image)

    for i in range(h):
        for j in range(w):
            region = padded[i:i+kh, j:j+kw]
            output[i, j] = np.sum(region * kernel)

    return output

# Pre-compute the full filtered result
filtered_full = apply_kernel(gray, sharpen_kernel)
# Clip for display
filtered_display = np.clip(filtered_full, 0, 255).astype(np.uint8)

# Compute the detail/edge component (what gets added to original)
# This is: Original - Blurred, or equivalently the high-pass filtered version
detail_full = apply_kernel(gray, detail_kernel)
# Normalize detail for display (center around 128 so we can see positive and negative)
detail_display = np.clip(detail_full + 128, 0, 255).astype(np.uint8)

# Also keep original grayscale for comparison
gray_display = gray.astype(np.uint8)

bg_color = "white"
text_color = "#222222"
accent_color = "#e67e22"  # Orange for sharpening
highlight_color = "#2980b9"

def render_frame(kernel_pos_x, kernel_pos_y, show_result=False):
    """Render a frame showing the filter operation at a specific position."""
    fig = plt.figure(figsize=(16, 9), facecolor=bg_color)

    # New layout: Title, then visual equation row, then kernel/patch row
    gs = GridSpec(4, 5, figure=fig, height_ratios=[0.10, 0.38, 0.32, 0.20],
                  width_ratios=[0.18, 0.22, 0.05, 0.22, 0.05],
                  hspace=0.25, wspace=0.08,
                  left=0.03, right=0.78, top=0.95, bottom=0.05)

    # Right side for sharpened output
    gs_right = GridSpec(4, 1, figure=fig, height_ratios=[0.10, 0.38, 0.32, 0.20],
                        hspace=0.25, left=0.80, right=0.98, top=0.95, bottom=0.05)

    # Title area
    ax_title = fig.add_subplot(gs[0, :])
    ax_title.set_facecolor(bg_color)
    ax_title.axis('off')
    ax_title.text(0.35, 0.5, "Image Sharpening: Convolution with Sharpen Kernel",
                  fontsize=22, fontweight='bold', color=text_color,
                  ha='center', va='center', transform=ax_title.transAxes)

    # === ROW 1: Visual equation - Original + Details = Sharpened ===

    # Original image (small)
    ax_orig = fig.add_subplot(gs[1, 0])
    ax_orig.imshow(gray_display, cmap='gray', vmin=0, vmax=255)
    ax_orig.set_title("Original", fontsize=11, fontweight='bold', color=text_color, pad=5)
    ax_orig.set_xticks([])
    ax_orig.set_yticks([])
    for spine in ax_orig.spines.values():
        spine.set_edgecolor('#3498db')
        spine.set_linewidth(2)

    # Plus sign
    ax_plus = fig.add_subplot(gs[1, 1])
    ax_plus.set_facecolor(bg_color)
    ax_plus.axis('off')
    ax_plus.text(-0.15, 0.5, "+", fontsize=36, fontweight='bold', color='#27ae60',
                ha='center', va='center', transform=ax_plus.transAxes)

    # Details/edges image
    ax_detail = fig.add_subplot(gs[1, 1])
    # Show detail with progress
    if show_result:
        ax_detail.imshow(detail_display, cmap='gray')
    else:
        total_pixels = (gray.shape[0] - 2) * (gray.shape[1] - 2)
        processed_pixels = kernel_pos_y * (gray.shape[1] - 2) + kernel_pos_x
        progress = min(processed_pixels / total_pixels, 1.0)
        partial_detail = np.full_like(detail_display, 128)
        partial_detail[:kernel_pos_y + 1, :] = detail_display[:kernel_pos_y + 1, :]
        ax_detail.imshow(partial_detail, cmap='gray')

    ax_detail.set_title("Details (Edges)", fontsize=11, fontweight='bold', color=text_color, pad=5)
    ax_detail.set_xticks([])
    ax_detail.set_yticks([])
    for spine in ax_detail.spines.values():
        spine.set_edgecolor='#e74c3c'
        spine.set_linewidth(2)

    # Equals sign
    ax_eq = fig.add_subplot(gs[1, 2])
    ax_eq.set_facecolor(bg_color)
    ax_eq.axis('off')
    ax_eq.text(0.5, 0.5, "=", fontsize=36, fontweight='bold', color='#27ae60',
              ha='center', va='center', transform=ax_eq.transAxes)

    # Sharpened result image
    ax_sharp = fig.add_subplot(gs[1, 3])
    if show_result:
        ax_sharp.imshow(filtered_display, cmap='gray')
        ax_sharp.set_title("Sharpened", fontsize=11, fontweight='bold', color=text_color, pad=5)
    else:
        total_pixels = (gray.shape[0] - 2) * (gray.shape[1] - 2)
        processed_pixels = kernel_pos_y * (gray.shape[1] - 2) + kernel_pos_x
        progress = min(processed_pixels / total_pixels, 1.0)
        partial_sharp = np.zeros_like(filtered_display)
        partial_sharp[:kernel_pos_y + 1, :] = filtered_display[:kernel_pos_y + 1, :]
        ax_sharp.imshow(partial_sharp, cmap='gray')
        ax_sharp.set_title(f"Sharpened ({int(progress*100)}%)", fontsize=11, fontweight='bold',
                          color=text_color, pad=5)

    ax_sharp.set_xticks([])
    ax_sharp.set_yticks([])
    for spine in ax_sharp.spines.values():
        spine.set_edgecolor(accent_color)
        spine.set_linewidth(2)

    # === ROW 2: Kernel and pixel patch ===

    # Kernel visualization
    ax_kernel = fig.add_subplot(gs[2, 0])
    ax_kernel.set_facecolor(bg_color)

    kernel_colors = np.zeros((3, 3, 3))
    for i in range(3):
        for j in range(3):
            if sharpen_kernel[i, j] > 0:
                kernel_colors[i, j] = [0.90, 0.49, 0.13]  # Orange for positive
            elif sharpen_kernel[i, j] < 0:
                kernel_colors[i, j] = [0.20, 0.60, 0.86]  # Blue for negative
            else:
                kernel_colors[i, j] = [0.75, 0.75, 0.75]  # Gray for zero

    ax_kernel.imshow(kernel_colors)
    ax_kernel.set_title("Sharpen Kernel", fontsize=11, fontweight='bold', color=text_color, pad=5)

    for i in range(3):
        for j in range(3):
            val = int(sharpen_kernel[i, j])
            kern_text_color = '#333333' if val == 0 else 'white'
            ax_kernel.text(j, i, f'{val:+d}' if val != 0 else '0',
                          ha='center', va='center',
                          fontsize=12, color=kern_text_color, fontweight='bold')

    ax_kernel.set_xticks([])
    ax_kernel.set_yticks([])

    # Image patch with pixel values
    half_patch = matrix_patch_size // 2
    patch_start_x = max(0, kernel_pos_x - half_patch + 1)
    patch_start_y = max(0, kernel_pos_y - half_patch + 1)
    patch_start_x = min(patch_start_x, gray.shape[1] - matrix_patch_size)
    patch_start_y = min(patch_start_y, gray.shape[0] - matrix_patch_size)

    region = gray[patch_start_y:patch_start_y + matrix_patch_size,
                  patch_start_x:patch_start_x + matrix_patch_size]

    ax_matrix = fig.add_subplot(gs[2, 1:4])
    ax_matrix.set_facecolor(bg_color)
    ax_matrix.imshow(region, cmap='gray', vmin=0, vmax=255)
    ax_matrix.set_title("Image Patch (Pixel Values)", fontsize=11, fontweight='bold',
                        color=text_color, pad=5)

    for i in range(matrix_patch_size):
        for j in range(matrix_patch_size):
            val = int(region[i, j])
            local_kx = kernel_pos_x - patch_start_x
            local_ky = kernel_pos_y - patch_start_y

            if (local_kx <= j < local_kx + kernel_size and
                local_ky <= i < local_ky + kernel_size):
                text_c = accent_color
                fontw = 'bold'
            else:
                text_c = 'white' if val < 128 else '#222222'
                fontw = 'normal'

            ax_matrix.text(j, i, f'{val}', ha='center', va='center',
                          fontsize=8, color=text_c, fontweight=fontw)

    local_kx = kernel_pos_x - patch_start_x
    local_ky = kernel_pos_y - patch_start_y
    kernel_rect = patches.Rectangle((local_kx - 0.5, local_ky - 0.5),
                                     kernel_size, kernel_size,
                                     linewidth=2, edgecolor=accent_color,
                                     facecolor='none')
    ax_matrix.add_patch(kernel_rect)
    ax_matrix.set_xticks([])
    ax_matrix.set_yticks([])

    # === ROW 3: Math and explanation ===
    ax_math = fig.add_subplot(gs[3, :])
    ax_math.set_facecolor(bg_color)
    ax_math.axis('off')

    math_text = r"$\mathbf{Sharpened} = \mathbf{Original} + \mathbf{Details}$    where    $\mathbf{Details} = \mathbf{Original} - \mathbf{Blurred}$"
    ax_math.text(0.0, 0.8, math_text, fontsize=14, color=text_color,
                 ha='left', va='top', transform=ax_math.transAxes)

    # Current computation
    if 0 <= kernel_pos_x < gray.shape[1] - 2 and 0 <= kernel_pos_y < gray.shape[0] - 2:
        patch = gray[kernel_pos_y:kernel_pos_y+3, kernel_pos_x:kernel_pos_x+3]
        result = np.sum(patch * sharpen_kernel)
        center_val = int(patch[1, 1])
        detail_val = int(result - center_val)

        comp_text = f"Pixel ({kernel_pos_x+1},{kernel_pos_y+1}):  Original={center_val}  +  Detail={detail_val:+d}  =  Sharpened={int(result)}"
        ax_math.text(0.0, 0.25, comp_text, fontsize=12, color=accent_color,
                    ha='left', va='bottom', transform=ax_math.transAxes,
                    fontfamily='monospace')

    # === RIGHT SIDE: Input image with sliding kernel ===
    ax_input = fig.add_subplot(gs_right[1:3, 0])
    ax_input.imshow(gray_display, cmap='gray', vmin=0, vmax=255)
    ax_input.set_title("Input (kernel position)", fontsize=10, fontweight='bold',
                       color=text_color, pad=5)

    vis_size = 20
    rect_fill = patches.Rectangle((kernel_pos_x - vis_size//2, kernel_pos_y - vis_size//2),
                                   vis_size, vis_size,
                                   linewidth=0, facecolor=accent_color, alpha=0.35)
    ax_input.add_patch(rect_fill)
    rect_border = patches.Rectangle((kernel_pos_x - vis_size//2, kernel_pos_y - vis_size//2),
                                     vis_size, vis_size,
                                     linewidth=3, edgecolor=accent_color, facecolor='none')
    ax_input.add_patch(rect_border)
    ax_input.set_xticks([])
    ax_input.set_yticks([])

    # Explanation
    ax_explain = fig.add_subplot(gs_right[3, 0])
    ax_explain.set_facecolor(bg_color)
    ax_explain.axis('off')
    explain_text = "Kernel extracts details\nand adds them back\nto enhance edges."
    ax_explain.text(0.5, 0.9, explain_text, fontsize=10, color='#666666',
                   ha='center', va='top', transform=ax_explain.transAxes,
                   linespacing=1.4, style='italic')

    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    frame = Image.frombytes("RGB", (w, h), fig.canvas.tostring_rgb())
    plt.close(fig)
    return frame


# --- Build frames ---
frames = []
durations = []

print("Generating frames...")

# Slide the kernel across the entire image
img_height, img_width = gray.shape
step_y = max(1, img_height // 8)
step_x = max(1, img_width // 5)

positions = []
for ky in range(1, img_height - 2, step_y):
    for kx in range(1, img_width - 2, step_x):
        positions.append((kx, ky))

# Generate frames for each position
for kx, ky in positions:
    f = render_frame(kx, ky, show_result=False)
    frames.append(f)
    durations.append(350)
    print(f"  Frame {len(frames)}: kernel at ({kx}, {ky})")

# Final frame - show complete result
print("Generating final frame with complete result...")
f = render_frame(img_width - 3, img_height - 3, show_result=True)
frames.append(f)
durations.append(3000)

# Ensure all frames are the same size
target_size = frames[0].size
frames = [f.resize(target_size, Image.LANCZOS) if f.size != target_size else f for f in frames]

# --- Save GIF ---
out_path = os.path.join(os.path.dirname(__file__), "demo_photos", "sharpen_filter_demo.gif")
frames[0].save(
    out_path,
    save_all=True,
    append_images=frames[1:],
    duration=durations,
    loop=0,
)
print(f"\nGIF saved to: {out_path}")
print(f"Frames: {len(frames)}, size: {target_size}")
