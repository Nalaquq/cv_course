"""Generate a slide about common image resizing/interpolation algorithms."""

from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import os

# --- Load image ---
img_path = os.path.join(os.path.dirname(__file__), "demo_photos", "Buoy #2 Patrick SOFAR Deployment.JPG")
img = Image.open(img_path)

# Create a small version to upscale (to show interpolation differences clearly)
small_size = (40, 27)  # Very small
img_small = img.resize(small_size, Image.NEAREST)

# Target size for upscaling demonstration
target_size = (320, 216)

# Apply different resizing algorithms
resized_nearest = img_small.resize(target_size, Image.NEAREST)
resized_bilinear = img_small.resize(target_size, Image.BILINEAR)
resized_bicubic = img_small.resize(target_size, Image.BICUBIC)
resized_lanczos = img_small.resize(target_size, Image.LANCZOS)

# --- Define kernel functions for visualization ---
def nearest_kernel(x):
    """Nearest neighbor: box function"""
    return np.where(np.abs(x) < 0.5, 1.0, 0.0)

def bilinear_kernel(x):
    """Bilinear/Triangle: tent function"""
    return np.maximum(0, 1 - np.abs(x))

def bicubic_kernel(x, a=-0.5):
    """Bicubic: Mitchell-Netravali or Catmull-Rom style cubic"""
    absx = np.abs(x)
    result = np.zeros_like(x)

    # |x| < 1
    mask1 = absx < 1
    result[mask1] = (a + 2) * absx[mask1]**3 - (a + 3) * absx[mask1]**2 + 1

    # 1 <= |x| < 2
    mask2 = (absx >= 1) & (absx < 2)
    result[mask2] = a * absx[mask2]**3 - 5*a * absx[mask2]**2 + 8*a * absx[mask2] - 4*a

    return result

def lanczos_kernel(x, a=3):
    """Lanczos: sinc windowed by sinc"""
    result = np.zeros_like(x)
    # Avoid division by zero
    mask = (x != 0) & (np.abs(x) < a)
    result[mask] = np.sinc(x[mask]) * np.sinc(x[mask] / a)
    result[x == 0] = 1.0
    return result

# --- Create the slide ---
bg_color = "white"
text_color = "#222222"

# Colors for each algorithm
colors = {
    'nearest': '#e74c3c',
    'bilinear': '#3498db',
    'bicubic': '#9b59b6',
    'lanczos': '#27ae60'
}

fig = plt.figure(figsize=(18, 11), facecolor=bg_color)

# Main title
fig.text(0.5, 0.96, "Image Resizing: Interpolation Algorithms",
         fontsize=26, fontweight='bold', color=text_color,
         ha='center', va='center')

fig.text(0.5, 0.92, "Different algorithms use different kernels to interpolate pixel values when scaling images",
         fontsize=12, color='#666666', ha='center', va='center', style='italic')

# Create main grid
gs = GridSpec(2, 4, figure=fig,
              left=0.04, right=0.96, top=0.88, bottom=0.02,
              hspace=0.08, wspace=0.12)

# Algorithm data
algorithms = [
    {
        'name': 'Nearest Neighbor',
        'color': colors['nearest'],
        'kernel_func': nearest_kernel,
        'kernel_range': (-1.5, 1.5),
        'image': resized_nearest,
        'description': (
            "Simplest method - picks closest pixel.\n"
            "No actual interpolation performed.\n\n"
            "Kernel: Box function (width=1)\n"
            "Pros: Fast, preserves hard edges\n"
            "Cons: Blocky, aliasing artifacts"
        ),
        'formula': r"$f(x) = 1\ \mathrm{if}\ |x| < 0.5,\ \mathrm{else}\ 0$"
    },
    {
        'name': 'Bilinear',
        'color': colors['bilinear'],
        'kernel_func': bilinear_kernel,
        'kernel_range': (-2, 2),
        'image': resized_bilinear,
        'description': (
            "Linear interpolation in both X and Y.\n"
            "Uses 4 nearest pixels (2x2 grid).\n\n"
            "Kernel: Triangle/Tent function (1D)\n"
            "Pros: Smooth, fast computation\n"
            "Cons: Can blur sharp edges"
        ),
        'formula': r"$f(x) = \max(0,\ 1 - |x|)$"
    },
    {
        'name': 'Bicubic',
        'color': colors['bicubic'],
        'kernel_func': bicubic_kernel,
        'kernel_range': (-3, 3),
        'image': resized_bicubic,
        'description': (
            "Cubic interpolation using 16 pixels.\n"
            "Considers rate of change (derivatives).\n\n"
            "Kernel: Cubic spline (a=-0.5)\n"
            "Pros: Sharper than bilinear\n"
            "Cons: Can create ringing artifacts"
        ),
        'formula': r"$f(x) = (a+2)|x|^3 - (a+3)|x|^2 + 1$"
    },
    {
        'name': 'Lanczos',
        'color': colors['lanczos'],
        'kernel_func': lanczos_kernel,
        'kernel_range': (-4, 4),
        'image': resized_lanczos,
        'description': (
            "Sinc function windowed by sinc.\n"
            "Best quality, uses more pixels.\n\n"
            "Kernel: Windowed sinc (a=3)\n"
            "Pros: Sharpest, minimal aliasing\n"
            "Cons: Slowest, slight ringing"
        ),
        'formula': r"$f(x) = \mathrm{sinc}(x) \cdot \mathrm{sinc}(x/a)$"
    }
]

for idx, algo in enumerate(algorithms):
    # Create inner grid for each algorithm: kernel plot on top, formula below
    inner_gs = gs[0, idx].subgridspec(2, 1, height_ratios=[0.65, 0.35], hspace=0.08)

    # --- Kernel visualization ---
    ax_kernel = fig.add_subplot(inner_gs[0])
    ax_kernel.set_facecolor('#fafafa')

    # Plot kernel
    x = np.linspace(algo['kernel_range'][0], algo['kernel_range'][1], 500)
    y = algo['kernel_func'](x)

    ax_kernel.fill_between(x, y, alpha=0.3, color=algo['color'])
    ax_kernel.plot(x, y, color=algo['color'], linewidth=2.5)
    ax_kernel.axhline(y=0, color='#cccccc', linewidth=1, linestyle='-')
    ax_kernel.axvline(x=0, color='#cccccc', linewidth=1, linestyle='-')

    # Add grid points to show sampling
    sample_points = np.arange(int(algo['kernel_range'][0]), int(algo['kernel_range'][1]) + 1)
    sample_values = algo['kernel_func'](sample_points.astype(float))
    ax_kernel.scatter(sample_points, sample_values, color=algo['color'], s=50, zorder=5)

    ax_kernel.set_xlim(algo['kernel_range'])
    ax_kernel.set_ylim(-0.3, 1.2)
    ax_kernel.set_xlabel('Distance from pixel center', fontsize=9, color='#666666')
    ax_kernel.set_ylabel('Weight', fontsize=9, color='#666666')
    ax_kernel.set_title(algo['name'], fontsize=13, fontweight='bold',
                        color=algo['color'], pad=8)

    # Style the axes
    ax_kernel.tick_params(labelsize=8, colors='#666666')
    for spine in ax_kernel.spines.values():
        spine.set_edgecolor('#dddddd')

    # --- Formula ---
    ax_formula = fig.add_subplot(inner_gs[1])
    ax_formula.set_facecolor(bg_color)
    ax_formula.axis('off')
    ax_formula.text(0.5, 0.5, algo['formula'], fontsize=18, color=text_color,
                   ha='center', va='center', transform=ax_formula.transAxes)

    # --- Result image (bottom row) ---
    inner_gs2 = gs[1, idx].subgridspec(2, 1, height_ratios=[0.48, 0.52], hspace=0.05)

    ax_img = fig.add_subplot(inner_gs2[0])
    ax_img.imshow(algo['image'])
    ax_img.set_xticks([])
    ax_img.set_yticks([])
    for spine in ax_img.spines.values():
        spine.set_edgecolor(algo['color'])
        spine.set_linewidth(2)

    # --- Description ---
    ax_desc = fig.add_subplot(inner_gs2[1])
    ax_desc.set_facecolor('#f8f9fa')
    ax_desc.axis('off')

    # Add colored left border
    ax_desc.add_patch(plt.Rectangle((0, 0), 0.015, 1, transform=ax_desc.transAxes,
                                     facecolor=algo['color'], edgecolor='none'))

    ax_desc.text(0.04, 0.97, algo['description'], fontsize=14, color=text_color,
                ha='left', va='top', transform=ax_desc.transAxes,
                linespacing=1.15, fontfamily='sans-serif')

# Add note about the demo
fig.text(0.5, 0.005,
         "Demo: 40x27 image upscaled to 320x216 (8x) to show interpolation differences",
         fontsize=9, color='#999999', ha='center', va='bottom', style='italic')

# Save the slide
out_path = os.path.join(os.path.dirname(__file__), "demo_photos", "resizing_algorithms_slide.png")
fig.savefig(out_path, dpi=150, facecolor=bg_color, bbox_inches='tight', pad_inches=0.1)
plt.close(fig)

print(f"Slide saved to: {out_path}")
