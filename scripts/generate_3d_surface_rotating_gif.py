"""Generate a rotating 3D intensity surface GIF."""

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
display_size = (350, 350)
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

def render_frame(azim_angle):
    """Render a frame with the 3D surface at a specific azimuth angle."""
    fig = plt.figure(figsize=(16, 9), facecolor=bg_color)

    # Main title
    fig.text(0.5, 0.94, "Viewing an Image as a 3D Surface",
             fontsize=28, fontweight='bold', color=text_color,
             ha='center', va='center')

    # Create layout - two main panels side by side
    gs = GridSpec(2, 2, figure=fig, height_ratios=[0.85, 0.15],
                  width_ratios=[1, 1.2],
                  left=0.05, right=0.95, top=0.86, bottom=0.12,
                  hspace=0.05, wspace=0.08)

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

    # Set view angle - elevation fixed, azimuth rotates
    ax_3d.view_init(elev=30, azim=azim_angle)

    # Add colorbar
    cbar = fig.colorbar(surf, ax=ax_3d, shrink=0.5, aspect=15, pad=0.08)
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

    # Convert to image
    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    frame = Image.frombytes("RGB", (w, h), fig.canvas.tostring_rgb())
    plt.close(fig)
    return frame


# --- Build frames ---
frames = []
durations = []

print("Generating rotating frames...")

# Full 360 degree rotation
num_frames = 60  # 60 frames for smooth rotation
angles = np.linspace(0, 360, num_frames, endpoint=False)

for i, angle in enumerate(angles):
    print(f"  Frame {i+1}/{num_frames}: azimuth = {angle:.1f}°")
    frame = render_frame(angle)
    frames.append(frame)
    durations.append(200)  # 200ms per frame = 5 fps (slower rotation)

# Ensure all frames are the same size
target_size = frames[0].size
frames = [f.resize(target_size, Image.LANCZOS) if f.size != target_size else f for f in frames]

# --- Save GIF ---
out_path = os.path.join(os.path.dirname(__file__), "demo_photos", "3d_surface_rotating.gif")
frames[0].save(
    out_path,
    save_all=True,
    append_images=frames[1:],
    duration=durations,
    loop=0,
)
print(f"\nGIF saved to: {out_path}")
print(f"Frames: {len(frames)}, size: {target_size}")
