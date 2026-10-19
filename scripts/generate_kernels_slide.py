"""Generate a slide showing common computer vision kernels with descriptions."""

from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy import ndimage
from scipy.ndimage import convolve
import os

# --- Load image ---
img_path = os.path.join(os.path.dirname(__file__), "demo_photos", "Buoy #2 Patrick SOFAR Deployment.JPG")
img = Image.open(img_path)

# Resize for display - smaller for the kernel examples
max_size = 180
scale = max_size / max(img.size)
display_size = (int(img.size[0] * scale), int(img.size[1] * scale))
img = img.resize(display_size, Image.LANCZOS)
arr = np.array(img)
gray = np.array(img.convert("L")).astype(float)

# --- Define common kernels ---
kernels = {
    "Identity": {
        "matrix": np.array([
            [0, 0, 0],
            [0, 1, 0],
            [0, 0, 0]
        ]),
        "description": "No change to the image.\nReturns original pixel values.",
        "color": "#3498db"
    },
    "Box Blur": {
        "matrix": np.array([
            [1, 1, 1],
            [1, 1, 1],
            [1, 1, 1]
        ]) / 9.0,
        "description": "Simple averaging filter.\nReduces noise, blurs edges.",
        "color": "#9b59b6"
    },
    "Gaussian Blur": {
        "matrix": np.array([
            [1, 2, 1],
            [2, 4, 2],
            [1, 2, 1]
        ]) / 16.0,
        "description": "Weighted average blur.\nSmoother than box blur.",
        "color": "#9b59b6"
    },
    "Sharpen": {
        "matrix": np.array([
            [0, -1, 0],
            [-1, 5, -1],
            [0, -1, 0]
        ]),
        "description": "Enhances edges and details.\nIncreases local contrast.",
        "color": "#e67e22"
    },
    "Laplacian": {
        "matrix": np.array([
            [0, 1, 0],
            [1, -4, 1],
            [0, 1, 0]
        ]),
        "description": "Detects edges in all directions.\nHighlights rapid intensity changes.",
        "color": "#e74c3c"
    },
    "Sobel X": {
        "matrix": np.array([
            [-1, 0, 1],
            [-2, 0, 2],
            [-1, 0, 1]
        ]),
        "description": "Detects vertical edges.\nHorizontal gradient.",
        "color": "#e74c3c"
    },
    "Sobel Y": {
        "matrix": np.array([
            [-1, -2, -1],
            [0, 0, 0],
            [1, 2, 1]
        ]),
        "description": "Detects horizontal edges.\nVertical gradient.",
        "color": "#e74c3c"
    },
    "Emboss": {
        "matrix": np.array([
            [-2, -1, 0],
            [-1, 1, 1],
            [0, 1, 2]
        ]),
        "description": "Creates 3D shadow effect.\nHighlights directional edges.",
        "color": "#1abc9c"
    },
}

def apply_kernel(image, kernel):
    """Apply a kernel to a grayscale image."""
    result = convolve(image, kernel, mode='reflect')
    return result

def normalize_for_display(image):
    """Normalize image for display."""
    # For edge detection, use absolute value
    img = np.abs(image)
    if img.max() > 0:
        img = (img / img.max() * 255)
    return np.clip(img, 0, 255).astype(np.uint8)

# --- Create the slide ---
bg_color = "white"
text_color = "#222222"

fig = plt.figure(figsize=(18, 11), facecolor=bg_color)

# Main title
fig.text(0.5, 0.96, "Common Convolution Kernels in Computer Vision",
         fontsize=26, fontweight='bold', color=text_color,
         ha='center', va='center')

fig.text(0.5, 0.92, "Kernels (filters) are small matrices that slide over an image to perform various operations",
         fontsize=12, color='#666666', ha='center', va='center', style='italic')

# Create a grid: 2 rows x 4 columns
gs = GridSpec(2, 4, figure=fig,
              left=0.03, right=0.97, top=0.88, bottom=0.03,
              hspace=0.25, wspace=0.12)

kernel_names = list(kernels.keys())

for idx, name in enumerate(kernel_names):
    row = idx // 4
    col = idx % 4

    kernel_data = kernels[name]
    kernel_matrix = kernel_data["matrix"]
    description = kernel_data["description"]
    color = kernel_data["color"]

    # Create a subplot with its own gridspec for kernel + result
    inner_gs = gs[row, col].subgridspec(3, 2, height_ratios=[0.12, 0.5, 0.38], hspace=0.08, wspace=0.1)

    # Title for this kernel
    ax_title = fig.add_subplot(inner_gs[0, :])
    ax_title.set_facecolor(bg_color)
    ax_title.axis('off')
    ax_title.text(0.5, 0.5, name, fontsize=14, fontweight='bold', color=color,
                  ha='center', va='center', transform=ax_title.transAxes)

    # Kernel matrix visualization
    ax_kernel = fig.add_subplot(inner_gs[1, 0])
    ax_kernel.set_facecolor(bg_color)

    # Create color-coded kernel visualization
    k_size = kernel_matrix.shape[0]
    kernel_colors = np.zeros((k_size, k_size, 3))

    for i in range(k_size):
        for j in range(k_size):
            val = kernel_matrix[i, j]
            if val > 0:
                # Green for positive (intensity based on value)
                intensity = min(abs(val) / max(abs(kernel_matrix).max(), 1), 1)
                kernel_colors[i, j] = [0.2, 0.5 + 0.5 * intensity, 0.3]
            elif val < 0:
                # Red for negative
                intensity = min(abs(val) / max(abs(kernel_matrix).max(), 1), 1)
                kernel_colors[i, j] = [0.6 + 0.4 * intensity, 0.2, 0.2]
            else:
                # Gray for zero
                kernel_colors[i, j] = [0.85, 0.85, 0.85]

    ax_kernel.imshow(kernel_colors, aspect='equal')

    # Add text values to kernel cells
    for i in range(k_size):
        for j in range(k_size):
            val = kernel_matrix[i, j]
            # Format value nicely
            if val == int(val):
                val_str = f"{int(val)}"
            elif abs(val) < 0.01:
                val_str = "0"
            else:
                # Show as fraction for common values
                if abs(val - 1/9) < 0.001:
                    val_str = "1/9"
                elif abs(val - 1/16) < 0.001:
                    val_str = "1/16"
                elif abs(val - 2/16) < 0.001:
                    val_str = "1/8"
                elif abs(val - 4/16) < 0.001:
                    val_str = "1/4"
                else:
                    val_str = f"{val:.2f}"

            text_color_cell = 'white' if kernel_matrix[i, j] != 0 else '#333333'
            ax_kernel.text(j, i, val_str, ha='center', va='center',
                          fontsize=10, fontweight='bold', color=text_color_cell)

    ax_kernel.set_xticks([])
    ax_kernel.set_yticks([])
    for spine in ax_kernel.spines.values():
        spine.set_edgecolor(color)
        spine.set_linewidth(2)

    # Result image
    ax_result = fig.add_subplot(inner_gs[1, 1])
    result = apply_kernel(gray, kernel_matrix)
    result_display = normalize_for_display(result)

    # Special handling for emboss - shift to center around 128
    if name == "Emboss":
        result_display = np.clip(result + 128, 0, 255).astype(np.uint8)

    ax_result.imshow(result_display, cmap='gray')
    ax_result.set_xticks([])
    ax_result.set_yticks([])
    for spine in ax_result.spines.values():
        spine.set_edgecolor(color)
        spine.set_linewidth(2)

    # Description
    ax_desc = fig.add_subplot(inner_gs[2, :])
    ax_desc.set_facecolor('#f8f9fa')
    ax_desc.axis('off')

    # Add colored left border
    ax_desc.add_patch(plt.Rectangle((0, 0), 0.02, 1, transform=ax_desc.transAxes,
                                     facecolor=color, edgecolor='none'))

    ax_desc.text(0.06, 0.85, description, fontsize=9, color=text_color,
                ha='left', va='top', transform=ax_desc.transAxes,
                linespacing=1.4)

# Add legend at bottom
legend_y = 0.01
fig.text(0.25, legend_y, "Positive values", fontsize=10, color='#2d6a4f',
         ha='center', va='center', fontweight='bold',
         bbox=dict(boxstyle='round,pad=0.3', facecolor='#d8f3dc', edgecolor='#2d6a4f'))
fig.text(0.5, legend_y, "Negative values", fontsize=10, color='#9d0208',
         ha='center', va='center', fontweight='bold',
         bbox=dict(boxstyle='round,pad=0.3', facecolor='#ffccd5', edgecolor='#9d0208'))
fig.text(0.75, legend_y, "Zero values", fontsize=10, color='#495057',
         ha='center', va='center', fontweight='bold',
         bbox=dict(boxstyle='round,pad=0.3', facecolor='#e9ecef', edgecolor='#495057'))

# Save the slide
out_path = os.path.join(os.path.dirname(__file__), "demo_photos", "common_kernels_slide.png")
fig.savefig(out_path, dpi=150, facecolor=bg_color, bbox_inches='tight', pad_inches=0.1)
plt.close(fig)

print(f"Slide saved to: {out_path}")
