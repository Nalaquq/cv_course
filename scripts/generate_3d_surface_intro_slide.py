"""Generate a simple introductory slide showing an image as a 3D intensity surface."""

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

# Create two versions - one for display, one smaller for 3D plotting
display_size = (400, 400)
img_display = img.resize(display_size, Image.LANCZOS)
arr_display = np.array(img_display, dtype=np.float64)

# Smaller version for 3D surface (for performance)
surface_size = (80, 80)
img_surface = img.resize(surface_size, Image.LANCZOS)
arr_surface = np.array(img_surface, dtype=np.float64)

# Create coordinate grids for 3D plot
x = np.arange(arr_surface.shape[1])
y = np.arange(arr_surface.shape[0])
X, Y = np.meshgrid(x, y)

bg_color = "white"
text_color = "#222222"

# --- Create the slide ---
fig = plt.figure(figsize=(16, 9), facecolor=bg_color)

# Main title
fig.text(0.5, 0.94, "Viewing an Image as a 3D Surface",
         fontsize=28, fontweight='bold', color=text_color,
         ha='center', va='center')

# Create layout - two main panels side by side
gs = GridSpec(2, 2, figure=fig, height_ratios=[0.85, 0.15],
              width_ratios=[1, 1],
              left=0.06, right=0.94, top=0.86, bottom=0.12,
              hspace=0.05, wspace=0.1)

# === Left: Original 2D Image ===
ax_2d = fig.add_subplot(gs[0, 0])
ax_2d.imshow(arr_display, cmap='gray', vmin=0, vmax=255)
ax_2d.set_title("2D Grayscale Image", fontsize=18, fontweight='bold', color=text_color, pad=15)
ax_2d.set_xlabel("X (pixels)", fontsize=12)
ax_2d.set_ylabel("Y (pixels)", fontsize=12)
ax_2d.tick_params(labelsize=10)

# === Right: 3D Intensity Surface ===
ax_3d = fig.add_subplot(gs[0, 1], projection='3d')

# Plot surface with colormap matching grayscale
surf = ax_3d.plot_surface(X, Y, arr_surface,
                          cmap='gray', edgecolor='none',
                          alpha=0.95, antialiased=True,
                          vmin=0, vmax=255)

ax_3d.set_xlabel('X (pixels)', fontsize=11, labelpad=8)
ax_3d.set_ylabel('Y (pixels)', fontsize=11, labelpad=8)
ax_3d.set_zlabel('Intensity (0-255)', fontsize=11, labelpad=8)
ax_3d.set_title("3D Intensity Surface", fontsize=18, fontweight='bold', color=text_color, pad=15)

# Set z-axis limits
ax_3d.set_zlim(0, 255)

# Adjust view angle for better visualization
ax_3d.view_init(elev=30, azim=-45)

# Add colorbar
cbar = fig.colorbar(surf, ax=ax_3d, shrink=0.5, aspect=15, pad=0.1)
cbar.set_label('Pixel Intensity', fontsize=10)

# === Bottom: Explanation ===
ax_explain = fig.add_subplot(gs[1, :])
ax_explain.axis('off')

explanation = (
    "Each pixel has an intensity value from 0 (black) to 255 (white).  "
    "When we plot intensity as height (Z-axis), the image becomes a 3D surface.  "
    "Bright regions become peaks, dark regions become valleys."
)

ax_explain.text(0.5, 0.6, explanation,
               fontsize=14, color=text_color,
               ha='center', va='center',
               transform=ax_explain.transAxes,
               style='italic')

# Add the key equation
ax_explain.text(0.5, 0.1, r"Surface height  $Z = I(x, y)$  =  Pixel intensity at position $(x, y)$",
               fontsize=16, color='#2980b9', fontweight='bold',
               ha='center', va='center',
               transform=ax_explain.transAxes)

# Save the slide
out_path = os.path.join(os.path.dirname(__file__), "demo_photos", "3d_surface_intro_slide.png")
fig.savefig(out_path, dpi=150, facecolor=bg_color, bbox_inches='tight', pad_inches=0.1)
plt.close(fig)

print(f"Slide saved to: {out_path}")
