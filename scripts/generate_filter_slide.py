"""Generate a GIF demonstrating a Laplacian filter sliding over an image."""

from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.gridspec import GridSpec
import os

# --- Load image ---
img_path = os.path.join(os.path.dirname(__file__), "demo_photos", "Buoy #2 Patrick SOFAR Deployment.JPG")
img = Image.open(img_path).convert("L")  # Convert to grayscale for filter demo

# Crop to show the buoy area (center-right of image where the yellow buoy is)
img = img.crop((2800, 800, 4800, 2800))  # Crop to buoy region
display_size = (300, 300)
img = img.resize(display_size, Image.LANCZOS)
arr = np.array(img, dtype=np.float64)

# Laplacian filter kernel (edge detection)
laplacian_kernel = np.array([
    [0,  1,  0],
    [1, -4,  1],
    [0,  1,  0]
], dtype=np.float64)

# For visualization
kernel_size = 3
# We'll slide the kernel across the whole image in steps
# and show a zoomed matrix patch around the current kernel position
matrix_patch_size = 8  # Size of the zoomed patch to show pixel values

# Apply full convolution for the result image
def apply_laplacian(image, kernel):
    """Apply Laplacian filter to entire image."""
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
filtered_full = apply_laplacian(arr, laplacian_kernel)
# Normalize for display
filtered_display = np.clip(np.abs(filtered_full), 0, 255).astype(np.uint8)

bg_color = "white"
text_color = "#222222"
accent_color = "#c0392b"
highlight_color = "#2980b9"

def render_frame(kernel_pos_x, kernel_pos_y, show_result=False):
    """Render a frame showing the filter operation at a specific position."""
    fig = plt.figure(figsize=(16, 9), facecolor=bg_color)
    # Reordered: Kernel, Input Image, Image Patch, Output
    gs = GridSpec(3, 4, figure=fig, height_ratios=[0.15, 0.5, 0.35],
                  width_ratios=[0.15, 0.28, 0.28, 0.29],
                  hspace=0.3, wspace=0.12)

    # Title area
    ax_title = fig.add_subplot(gs[0, :])
    ax_title.set_facecolor(bg_color)
    ax_title.axis('off')
    ax_title.text(0.5, 0.5, "Image Filtering: Convolution with Laplacian Kernel",
                  fontsize=22, fontweight='bold', color=text_color,
                  ha='center', va='center', transform=ax_title.transAxes)

    # --- Column 0: Kernel visualization (moved to first position) ---
    ax_kernel = fig.add_subplot(gs[1, 0])
    ax_kernel.set_facecolor(bg_color)

    # Create a colored kernel visualization
    kernel_colors = np.zeros((3, 3, 3))
    for i in range(3):
        for j in range(3):
            if laplacian_kernel[i, j] > 0:
                kernel_colors[i, j] = [0.18, 0.8, 0.44]  # Green for positive
            elif laplacian_kernel[i, j] < 0:
                kernel_colors[i, j] = [0.91, 0.30, 0.24]  # Red for negative
            else:
                kernel_colors[i, j] = [0.75, 0.75, 0.75]  # Light gray for zero

    ax_kernel.imshow(kernel_colors)
    ax_kernel.set_title("Laplacian Kernel", fontsize=12, fontweight='bold',
                        color=text_color, pad=10)

    for i in range(3):
        for j in range(3):
            val = int(laplacian_kernel[i, j])
            # Use dark text on light gray cells, white on colored cells
            kern_text_color = '#333333' if val == 0 else 'white'
            ax_kernel.text(j, i, f'{val:+d}' if val != 0 else '0',
                          ha='center', va='center',
                          fontsize=14, color=kern_text_color, fontweight='bold')

    ax_kernel.set_xticks([])
    ax_kernel.set_yticks([])

    # --- Column 1: Input image with kernel position highlighted ---
    ax_img = fig.add_subplot(gs[1, 1])
    ax_img.imshow(arr, cmap='gray', vmin=0, vmax=255)
    ax_img.set_title("Input Image", fontsize=12, fontweight='bold', color=text_color, pad=10)

    # Draw a clearly visible rectangle showing current kernel position
    vis_size = 20  # Visual size of the kernel indicator for visibility
    # Semi-transparent filled rectangle
    rect_fill = patches.Rectangle((kernel_pos_x - vis_size//2, kernel_pos_y - vis_size//2),
                                   vis_size, vis_size,
                                   linewidth=0, facecolor=accent_color, alpha=0.35)
    ax_img.add_patch(rect_fill)
    # Bold border rectangle
    rect_border = patches.Rectangle((kernel_pos_x - vis_size//2, kernel_pos_y - vis_size//2),
                                     vis_size, vis_size,
                                     linewidth=3, edgecolor=accent_color, facecolor='none')
    ax_img.add_patch(rect_border)

    ax_img.set_xticks([])
    ax_img.set_yticks([])
    ax_img.set_facecolor(bg_color)

    # --- Column 2: Image patch (pixel values) ---
    # Extract a patch around the kernel position for matrix display
    half_patch = matrix_patch_size // 2
    patch_start_x = max(0, kernel_pos_x - half_patch + 1)
    patch_start_y = max(0, kernel_pos_y - half_patch + 1)
    # Ensure we don't go out of bounds
    patch_start_x = min(patch_start_x, arr.shape[1] - matrix_patch_size)
    patch_start_y = min(patch_start_y, arr.shape[0] - matrix_patch_size)

    region = arr[patch_start_y:patch_start_y + matrix_patch_size,
                 patch_start_x:patch_start_x + matrix_patch_size]

    ax_matrix = fig.add_subplot(gs[1, 2])
    ax_matrix.set_facecolor(bg_color)
    ax_matrix.imshow(region, cmap='gray', vmin=0, vmax=255)
    ax_matrix.set_title("Image Patch (Pixel Values)", fontsize=12, fontweight='bold',
                        color=text_color, pad=10)

    # Add grid and values
    for i in range(matrix_patch_size):
        for j in range(matrix_patch_size):
            val = int(region[i, j])
            # Highlight the kernel position within the patch
            local_kx = kernel_pos_x - patch_start_x
            local_ky = kernel_pos_y - patch_start_y

            if (local_kx <= j < local_kx + kernel_size and
                local_ky <= i < local_ky + kernel_size):
                text_c = accent_color
                fontw = 'bold'
            else:
                # Choose text color based on pixel brightness for visibility
                text_c = 'white' if val < 128 else '#222222'
                fontw = 'normal'

            ax_matrix.text(j, i, f'{val}', ha='center', va='center',
                          fontsize=8, color=text_c, fontweight=fontw)

    # Draw kernel position on matrix
    local_kx = kernel_pos_x - patch_start_x
    local_ky = kernel_pos_y - patch_start_y
    kernel_rect = patches.Rectangle((local_kx - 0.5, local_ky - 0.5),
                                     kernel_size, kernel_size,
                                     linewidth=2, edgecolor=accent_color,
                                     facecolor='none')
    ax_matrix.add_patch(kernel_rect)

    ax_matrix.set_xticks([])
    ax_matrix.set_yticks([])

    # Output/filtered image
    ax_output = fig.add_subplot(gs[1, 3])
    ax_output.set_facecolor(bg_color)

    if show_result:
        ax_output.imshow(filtered_display, cmap='gray')
        ax_output.set_title("Filtered Output (Edges)", fontsize=12, fontweight='bold',
                           color=text_color, pad=10)
    else:
        # Show the filtered result with a progressive reveal synced to kernel position
        # Calculate progress based on kernel position across entire image
        total_pixels = (arr.shape[0] - 2) * (arr.shape[1] - 2)
        processed_pixels = kernel_pos_y * (arr.shape[1] - 2) + kernel_pos_x
        progress = min(processed_pixels / total_pixels, 1.0)

        # Create a reveal mask - show filtered result up to current row
        partial_display = np.zeros_like(filtered_display)
        # Reveal rows that have been fully processed
        partial_display[:kernel_pos_y + 1, :] = filtered_display[:kernel_pos_y + 1, :]

        ax_output.imshow(partial_display, cmap='gray')
        ax_output.set_title(f"Output ({int(progress*100)}% complete)", fontsize=12, fontweight='bold',
                           color=text_color, pad=10)

    ax_output.set_xticks([])
    ax_output.set_yticks([])

    # Math notation area
    ax_math = fig.add_subplot(gs[2, :2])
    ax_math.set_facecolor(bg_color)
    ax_math.axis('off')

    # Laplacian formula
    math_text = (
        r"$\mathbf{Laplacian\ Filter:}\ \nabla^2 I = \frac{\partial^2 I}{\partial x^2} + \frac{\partial^2 I}{\partial y^2}$"
        "\n\n"
        r"$\mathbf{Discrete\ Approximation:}\ G(x,y) = \sum_{i=-1}^{1} \sum_{j=-1}^{1} K(i,j) \cdot I(x+i, y+j)$"
    )
    ax_math.text(0.05, 0.7, math_text, fontsize=14, color=text_color,
                 ha='left', va='top', transform=ax_math.transAxes,
                 linespacing=1.8)

    # Current computation
    if 0 <= kernel_pos_x < arr.shape[1] - 2 and 0 <= kernel_pos_y < arr.shape[0] - 2:
        patch = arr[kernel_pos_y:kernel_pos_y+3, kernel_pos_x:kernel_pos_x+3]
        result = np.sum(patch * laplacian_kernel)

        # Show element-wise computation
        comp_text = f"Position ({kernel_pos_x+1}, {kernel_pos_y+1}): "
        terms = []
        for i in range(3):
            for j in range(3):
                if laplacian_kernel[i, j] != 0:
                    terms.append(f"{int(laplacian_kernel[i,j]):+d}×{int(patch[i,j])}")
        comp_text += " ".join(terms[:4]) + "..."
        comp_text += f" = {int(result)}"

        ax_math.text(0.05, 0.15, comp_text, fontsize=11, color=accent_color,
                    ha='left', va='bottom', transform=ax_math.transAxes,
                    fontfamily='monospace')

    # Kernel explanation
    ax_explain = fig.add_subplot(gs[2, 2:])
    ax_explain.set_facecolor(bg_color)
    ax_explain.axis('off')

    explain_text = (
        "The Laplacian detects edges by\n"
        "finding rapid intensity changes.\n\n"
        "• Center pixel weighted by -4\n"
        "• Adjacent pixels weighted by +1\n"
        "• Zero response in flat regions\n"
        "• Strong response at edges"
    )
    ax_explain.text(0.1, 0.9, explain_text, fontsize=11, color=text_color,
                   ha='left', va='top', transform=ax_explain.transAxes,
                   linespacing=1.5)

    plt.tight_layout()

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
# Use larger steps to keep frame count reasonable (about 30-40 frames)
img_height, img_width = arr.shape
step_y = max(1, img_height // 8)  # ~8 rows of positions
step_x = max(1, img_width // 5)   # ~5 columns per row

positions = []
for ky in range(1, img_height - 2, step_y):
    for kx in range(1, img_width - 2, step_x):
        positions.append((kx, ky))

# Generate frames for each position
for kx, ky in positions:
    f = render_frame(kx, ky, show_result=False)
    frames.append(f)
    durations.append(350)  # 350ms per frame
    print(f"  Frame {len(frames)}: kernel at ({kx}, {ky})")

# Final frame - show complete result
print("Generating final frame with complete result...")
f = render_frame(img_width - 3, img_height - 3, show_result=True)
frames.append(f)
durations.append(3000)  # Hold on final result

# Ensure all frames are the same size
target_size = frames[0].size
frames = [f.resize(target_size, Image.LANCZOS) if f.size != target_size else f for f in frames]

# --- Save GIF ---
out_path = os.path.join(os.path.dirname(__file__), "demo_photos", "laplacian_filter_demo.gif")
frames[0].save(
    out_path,
    save_all=True,
    append_images=frames[1:],
    duration=durations,
    loop=0,
)
print(f"\nGIF saved to: {out_path}")
print(f"Frames: {len(frames)}, size: {target_size}")
