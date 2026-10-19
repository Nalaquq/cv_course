"""Generate a slide showing an image as a 3D intensity surface with edge visualization."""

from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.patches as patches
from scipy import ndimage
import os

# --- Load image ---
img_path = os.path.join(os.path.dirname(__file__), "demo_photos", "Buoy #2 Patrick SOFAR Deployment.JPG")
img = Image.open(img_path).convert("L")  # Grayscale

# Crop to an interesting region with clear edges (the buoy)
img = img.crop((3000, 1000, 4200, 2200))
# Resize for 3D plotting (smaller for performance)
small_size = (120, 100)
img_small = img.resize(small_size, Image.LANCZOS)
arr_small = np.array(img_small, dtype=np.float64)

# Also keep a larger version for the 2D display
display_size = (360, 300)
img_display = img.resize(display_size, Image.LANCZOS)
arr_display = np.array(img_display, dtype=np.float64)

# Find a good edge location (where gradient is high)
# Compute gradient magnitude
sobel_x = ndimage.sobel(arr_small, axis=1)
sobel_y = ndimage.sobel(arr_small, axis=0)
gradient_mag = np.sqrt(sobel_x**2 + sobel_y**2)

# Find location of strong edge (but not at the boundary)
margin = 15
gradient_inner = gradient_mag[margin:-margin, margin:-margin]
edge_y, edge_x = np.unravel_index(np.argmax(gradient_inner), gradient_inner.shape)
edge_y += margin
edge_x += margin

# Scale edge position for display image
scale_x = display_size[0] / small_size[0]
scale_y = display_size[1] / small_size[1]
edge_x_display = int(edge_x * scale_x)
edge_y_display = int(edge_y * scale_y)

# Create coordinate grids
x_small = np.arange(arr_small.shape[1])
y_small = np.arange(arr_small.shape[0])
X_small, Y_small = np.meshgrid(x_small, y_small)

bg_color = "white"
text_color = "#222222"
edge_color = "#e74c3c"
surface_color = "#3498db"

# --- Create the slide ---
fig = plt.figure(figsize=(16, 9), facecolor=bg_color)

# Main title
fig.text(0.5, 0.96, "Images as 3D Intensity Surfaces",
         fontsize=26, fontweight='bold', color=text_color,
         ha='center', va='center')

fig.text(0.5, 0.91, "Pixel intensity I(x,y) forms a surface — edges are steep slopes where derivatives are large",
         fontsize=13, color='#666666', ha='center', va='center', style='italic')

# Create layout
gs = GridSpec(2, 3, figure=fig, height_ratios=[1.1, 0.9],
              width_ratios=[0.45, 0.30, 0.25],
              left=0.05, right=0.95, top=0.86, bottom=0.08,
              hspace=0.25, wspace=0.15)

# === 3D Surface Plot (main) ===
ax_3d = fig.add_subplot(gs[0, 0], projection='3d')

# Subsample for cleaner visualization
step = 2
X_plot = X_small[::step, ::step]
Y_plot = Y_small[::step, ::step]
Z_plot = arr_small[::step, ::step]

# Plot surface
surf = ax_3d.plot_surface(X_plot, Y_plot, Z_plot,
                          cmap='viridis', edgecolor='none',
                          alpha=0.9, antialiased=True)

ax_3d.set_xlabel('X (pixels)', fontsize=10, labelpad=5)
ax_3d.set_ylabel('Y (pixels)', fontsize=10, labelpad=5)
ax_3d.set_zlabel('Intensity I(x,y)', fontsize=10, labelpad=5)
ax_3d.set_title("3D Intensity Surface", fontsize=14, fontweight='bold', color=text_color, pad=10)

# Mark the edge location on the 3D plot
edge_z = arr_small[edge_y, edge_x]
ax_3d.scatter([edge_x], [edge_y], [edge_z], color=edge_color, s=100, zorder=10, marker='o')

# Draw a vertical line at the edge to highlight it
ax_3d.plot([edge_x, edge_x], [edge_y, edge_y], [0, edge_z],
           color=edge_color, linewidth=2, linestyle='--', alpha=0.7)

ax_3d.view_init(elev=35, azim=-60)
ax_3d.set_box_aspect(None, zoom=0.85)

# === Original 2D Image with edge highlighted ===
ax_2d = fig.add_subplot(gs[0, 1])
ax_2d.imshow(arr_display, cmap='gray', vmin=0, vmax=255)
ax_2d.set_title("Original Image I(x,y)", fontsize=12, fontweight='bold', color=text_color, pad=8)

# Highlight the edge region
rect_size = 40
rect = patches.Rectangle((edge_x_display - rect_size//2, edge_y_display - rect_size//2),
                          rect_size, rect_size,
                          linewidth=3, edgecolor=edge_color, facecolor='none')
ax_2d.add_patch(rect)

# Draw a line showing the cross-section direction
line_length = 50
ax_2d.plot([edge_x_display - line_length//2, edge_x_display + line_length//2],
           [edge_y_display, edge_y_display],
           color=edge_color, linewidth=2, linestyle='-')

ax_2d.set_xticks([])
ax_2d.set_yticks([])

# Add label pointing to the edge
ax_2d.annotate('Edge\n(steep slope)', xy=(edge_x_display, edge_y_display - rect_size//2 - 5),
               fontsize=10, color=edge_color, ha='center', va='bottom', fontweight='bold')

# === Cross-section showing the edge profile ===
ax_profile = fig.add_subplot(gs[0, 2])

# Extract a horizontal cross-section through the edge
profile_half_width = 25
profile_start = max(0, edge_x - profile_half_width)
profile_end = min(arr_small.shape[1], edge_x + profile_half_width)
profile = arr_small[edge_y, profile_start:profile_end]
profile_x = np.arange(len(profile)) - (edge_x - profile_start)

ax_profile.fill_between(profile_x, 0, profile, alpha=0.3, color=surface_color)
ax_profile.plot(profile_x, profile, color=surface_color, linewidth=2.5)

# Mark the steep part (edge)
ax_profile.axvline(x=0, color=edge_color, linestyle='--', linewidth=2, label='Edge location')

# Add gradient arrow showing steepness
# Find the steepest point
gradient_profile = np.gradient(profile)
steep_idx = np.argmax(np.abs(gradient_profile))
steep_x = profile_x[steep_idx]

ax_profile.annotate('', xy=(steep_x + 3, profile[steep_idx] - 30),
                   xytext=(steep_x - 3, profile[steep_idx] + 30),
                   arrowprops=dict(arrowstyle='->', color=edge_color, lw=2))
ax_profile.text(steep_x + 8, profile[steep_idx], 'Steep\nslope!', fontsize=9,
               color=edge_color, fontweight='bold', va='center')

ax_profile.set_xlabel('Position along cross-section', fontsize=10)
ax_profile.set_ylabel('Intensity', fontsize=10)
ax_profile.set_title("Edge Cross-Section", fontsize=12, fontweight='bold', color=text_color, pad=8)
ax_profile.set_ylim(0, 270)
ax_profile.grid(True, alpha=0.3)

# === Derivative explanation ===
ax_deriv = fig.add_subplot(gs[1, 0])
ax_deriv.axis('off')

# Compute and show the derivative of the profile
deriv_profile = np.gradient(profile)

ax_deriv_plot = fig.add_axes([0.08, 0.12, 0.32, 0.28])
ax_deriv_plot.fill_between(profile_x, 0, deriv_profile,
                            where=(deriv_profile > 0), alpha=0.3, color='#27ae60', label='Positive (brightening)')
ax_deriv_plot.fill_between(profile_x, 0, deriv_profile,
                            where=(deriv_profile < 0), alpha=0.3, color='#e74c3c', label='Negative (darkening)')
ax_deriv_plot.plot(profile_x, deriv_profile, color='#333333', linewidth=2)
ax_deriv_plot.axhline(y=0, color='#999999', linewidth=1)
ax_deriv_plot.axvline(x=0, color=edge_color, linestyle='--', linewidth=1.5)

ax_deriv_plot.set_xlabel('Position', fontsize=9)
ax_deriv_plot.set_ylabel('dI/dx (Derivative)', fontsize=9)
ax_deriv_plot.set_title("Derivative of Cross-Section", fontsize=11, fontweight='bold', color=text_color)
ax_deriv_plot.legend(fontsize=8, loc='upper right')
ax_deriv_plot.grid(True, alpha=0.3)

# === Math explanation ===
ax_math = fig.add_subplot(gs[1, 1:])
ax_math.axis('off')

math_text = """
An image is a function $I(x, y)$ that returns intensity (0-255).

When we view this as a 3D surface:
• Flat regions → Low derivatives (smooth areas)
• Steep slopes → High derivatives (EDGES!)

Edge Detection uses derivatives:

$\\frac{\\partial I}{\\partial x}$ = Rate of change in X direction

$\\frac{\\partial I}{\\partial y}$ = Rate of change in Y direction

Gradient magnitude: $|\\nabla I| = \\sqrt{(\\frac{\\partial I}{\\partial x})^2 + (\\frac{\\partial I}{\\partial y})^2}$

Large gradient = Strong edge

"""

ax_math.text(0.02, 0.98, math_text, fontsize=12, color=text_color,
            ha='left', va='top', transform=ax_math.transAxes,
            linespacing=1.4, fontfamily='sans-serif')


# Save the slide
out_path = os.path.join(os.path.dirname(__file__), "demo_photos", "3d_intensity_surface_slide.png")
fig.savefig(out_path, dpi=150, facecolor=bg_color, bbox_inches='tight', pad_inches=0.1)
plt.close(fig)

print(f"Slide saved to: {out_path}")
