"""Generate a slide showing box blur kernel effect on 2D image and 3D intensity surface."""

from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from mpl_toolkits.mplot3d import Axes3D
import os

# --- Load image ---
img_path = os.path.join(os.path.dirname(__file__), "demo_photos", "Buoy #2 Patrick SOFAR Deployment.JPG")
img = Image.open(img_path).convert("L")  # Grayscale

# Crop to an interesting region
img = img.crop((2800, 900, 4400, 2500))

# Create versions for display and 3D plotting
display_size = (280, 280)
img_display = img.resize(display_size, Image.LANCZOS)
arr_display = np.array(img_display, dtype=np.float64)

# Smaller version for 3D surface (for performance)
surface_size = (60, 60)
img_surface = img.resize(surface_size, Image.LANCZOS)
arr_surface = np.array(img_surface, dtype=np.float64)

# --- Box Blur Kernel ---
box_kernel = np.ones((3, 3), dtype=np.float64) / 9.0

def apply_kernel(image, kernel):
    """Apply convolution kernel to image."""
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

# Apply box blur to both versions
arr_display_blurred = apply_kernel(arr_display, box_kernel)
arr_surface_blurred = apply_kernel(arr_surface, box_kernel)

# Create coordinate grids for 3D plot
x = np.arange(arr_surface.shape[1])
y = np.arange(arr_surface.shape[0])
X, Y = np.meshgrid(x, y)

bg_color = "white"
text_color = "#222222"
accent_color = "#3498db"  # Blue for box blur
kernel_color = "#2980b9"

# --- Create the slide ---
fig = plt.figure(figsize=(16, 9), facecolor=bg_color)

# Main title
fig.text(0.5, 0.96, "Box Blur: Smoothing Images with Convolution",
         fontsize=26, fontweight='bold', color=text_color,
         ha='center', va='center')

fig.text(0.5, 0.915, "Averaging neighboring pixels flattens intensity peaks and valleys",
         fontsize=13, color='#666666', ha='center', va='center', style='italic')

# Create layout
gs = GridSpec(3, 5, figure=fig, height_ratios=[0.40, 0.48, 0.12],
              width_ratios=[0.22, 0.22, 0.12, 0.22, 0.22],
              left=0.04, right=0.96, top=0.86, bottom=0.06,
              hspace=0.35, wspace=0.12)

# === Row 1: 2D Images (Original and Blurred) ===

# Original 2D image
ax_orig_2d = fig.add_subplot(gs[0, 0])
ax_orig_2d.imshow(arr_display, cmap='gray', vmin=0, vmax=255)
ax_orig_2d.set_title("Original Image", fontsize=13, fontweight='bold', color=text_color, pad=8)
ax_orig_2d.set_xlabel("X (pixels)", fontsize=9)
ax_orig_2d.set_ylabel("Y (pixels)", fontsize=9)
ax_orig_2d.tick_params(labelsize=8)

# Arrow between original and blurred
ax_arrow1 = fig.add_subplot(gs[0, 1])
ax_arrow1.axis('off')
ax_arrow1.text(0.1, 0.5, "→", fontsize=48, fontweight='bold', color=accent_color,
               ha='center', va='center', transform=ax_arrow1.transAxes)
ax_arrow1.text(0.1, 0.25, "Convolve", fontsize=11, color=accent_color, fontweight='bold',
               ha='center', va='center', transform=ax_arrow1.transAxes)

# Kernel visualization in the middle
ax_kernel = fig.add_subplot(gs[0, 2])
kernel_colors = np.full((3, 3, 3), [0.16, 0.50, 0.73])  # Blue color for all cells
ax_kernel.imshow(kernel_colors)
ax_kernel.set_title("Box Kernel\n(3×3)", fontsize=11, fontweight='bold', color=text_color, pad=5)

for i in range(3):
    for j in range(3):
        ax_kernel.text(j, i, "1/9", ha='center', va='center',
                      fontsize=10, color='white', fontweight='bold')

ax_kernel.set_xticks([])
ax_kernel.set_yticks([])
for spine in ax_kernel.spines.values():
    spine.set_edgecolor(kernel_color)
    spine.set_linewidth(2)

# Arrow after kernel
ax_arrow2 = fig.add_subplot(gs[0, 3])
ax_arrow2.axis('off')
ax_arrow2.text(0.9, 0.5, "→", fontsize=48, fontweight='bold', color=accent_color,
               ha='center', va='center', transform=ax_arrow2.transAxes)

# Blurred 2D image
ax_blur_2d = fig.add_subplot(gs[0, 4])
ax_blur_2d.imshow(arr_display_blurred, cmap='gray', vmin=0, vmax=255)
ax_blur_2d.set_title("Blurred Image", fontsize=13, fontweight='bold', color=text_color, pad=8)
ax_blur_2d.set_xlabel("X (pixels)", fontsize=9)
ax_blur_2d.set_ylabel("Y (pixels)", fontsize=9)
ax_blur_2d.tick_params(labelsize=8)
for spine in ax_blur_2d.spines.values():
    spine.set_edgecolor(accent_color)
    spine.set_linewidth(2)

# === Row 2: 3D Surfaces (Original and Blurred) ===

# Original 3D surface
ax_orig_3d = fig.add_subplot(gs[1, 0:2], projection='3d')
surf1 = ax_orig_3d.plot_surface(X, Y, arr_surface,
                                 cmap='viridis', edgecolor='none',
                                 alpha=0.9, antialiased=True,
                                 vmin=0, vmax=255)
ax_orig_3d.set_xlabel('X', fontsize=9, labelpad=3)
ax_orig_3d.set_ylabel('Y', fontsize=9, labelpad=3)
ax_orig_3d.set_zlabel('Intensity', fontsize=9, labelpad=3)
ax_orig_3d.set_title("Original 3D Surface\n(Sharp peaks & valleys)", fontsize=12, fontweight='bold',
                      color=text_color, pad=15)
ax_orig_3d.set_zlim(0, 255)
ax_orig_3d.view_init(elev=30, azim=-45)
ax_orig_3d.set_box_aspect(None, zoom=0.75)
# Shift the 3D plot down
pos = ax_orig_3d.get_position()
ax_orig_3d.set_position([pos.x0, pos.y0 - 0.06, pos.width, pos.height])

# Algorithm explanation in the middle
ax_algo = fig.add_subplot(gs[1, 2])
ax_algo.axis('off')

algo_text = """Convolution
Algorithm:

For each pixel:
1. Center kernel
   on pixel
2. Multiply kernel
   with neighbors
3. Sum products
4. Write to output

Box blur:
Average of
9 neighbors
"""
ax_algo.text(0.5, 0.95, algo_text, fontsize=10, color=text_color,
             ha='center', va='top', transform=ax_algo.transAxes,
             linespacing=1.3, fontfamily='monospace',
             bbox=dict(boxstyle='round,pad=0.4', facecolor='#ecf0f1', edgecolor=accent_color, linewidth=2))

# Blurred 3D surface
ax_blur_3d = fig.add_subplot(gs[1, 3:5], projection='3d')
surf2 = ax_blur_3d.plot_surface(X, Y, arr_surface_blurred,
                                 cmap='viridis', edgecolor='none',
                                 alpha=0.9, antialiased=True,
                                 vmin=0, vmax=255)
ax_blur_3d.set_xlabel('X', fontsize=9, labelpad=3)
ax_blur_3d.set_ylabel('Y', fontsize=9, labelpad=3)
ax_blur_3d.set_zlabel('Intensity', fontsize=9, labelpad=3)
ax_blur_3d.set_title("Blurred 3D Surface\n(Flattened peaks & valleys)", fontsize=12, fontweight='bold',
                      color=text_color, pad=15)
ax_blur_3d.set_zlim(0, 255)
ax_blur_3d.view_init(elev=30, azim=-45)
ax_blur_3d.set_box_aspect(None, zoom=0.75)
# Shift the 3D plot down
pos = ax_blur_3d.get_position()
ax_blur_3d.set_position([pos.x0, pos.y0 - 0.06, pos.width, pos.height])

# === Row 3: Math formula ===
ax_math = fig.add_subplot(gs[2, :])
ax_math.axis('off')

# Convolution formula
math_text = (r"$\mathbf{Convolution:}$    "
             r"$I'(x,y) = \sum_{i=-1}^{1} \sum_{j=-1}^{1} K(i,j) \cdot I(x+i, y+j)$"
             r"        $\mathbf{Box\ Blur:}$    "
             r"$I'(x,y) = \frac{1}{9}\sum_{i=-1}^{1} \sum_{j=-1}^{1} I(x+i, y+j)$  =  Average of 9 neighbors")

ax_math.text(0.5, 0.5, math_text, fontsize=14, color=text_color,
             ha='center', va='center', transform=ax_math.transAxes)

# Save the slide
out_path = os.path.join(os.path.dirname(__file__), "demo_photos", "box_blur_slide.png")
fig.savefig(out_path, dpi=150, facecolor=bg_color, bbox_inches='tight', pad_inches=0.1)
plt.close(fig)

print(f"Slide saved to: {out_path}")
