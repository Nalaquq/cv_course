"""Generate a GIF comparing box blur vs Gaussian blur with 3D surface visualization."""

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

# Sizes for display
display_size = (180, 180)
img_display = img.resize(display_size, Image.LANCZOS)
arr_display = np.array(img_display, dtype=np.float64)

# Smaller for 3D surface
surface_size = (50, 50)
img_surface = img.resize(surface_size, Image.LANCZOS)
arr_surface = np.array(img_surface, dtype=np.float64)

# --- Kernels ---
box_kernel = np.ones((3, 3), dtype=np.float64) / 9.0

gaussian_kernel = np.array([
    [1, 2, 1],
    [2, 4, 2],
    [1, 2, 1]
], dtype=np.float64) / 16.0

def apply_kernel(image, kernel):
    """Apply convolution kernel to image."""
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

# Apply both blurs
arr_box_blurred = apply_kernel(arr_display, box_kernel)
arr_gaussian_blurred = apply_kernel(arr_display, gaussian_kernel)

arr_surface_box = apply_kernel(arr_surface, box_kernel)
arr_surface_gaussian = apply_kernel(arr_surface, gaussian_kernel)

# Create coordinate grids for 3D plot
x = np.arange(arr_surface.shape[1])
y = np.arange(arr_surface.shape[0])
X, Y = np.meshgrid(x, y)

bg_color = "white"
text_color = "#222222"
box_color = "#2980b9"  # Blue for box
gaussian_color = "#27ae60"  # Green for Gaussian

def render_frame(azim_angle):
    """Render a frame with 3D surfaces at a specific azimuth angle."""
    fig = plt.figure(figsize=(16, 9), facecolor=bg_color)

    # Main title
    fig.text(0.5, 0.97, "Box Blur vs Gaussian Blur: A Comparison",
             fontsize=26, fontweight='bold', color=text_color,
             ha='center', va='center')

    # Layout
    gs = GridSpec(3, 4, figure=fig, height_ratios=[0.32, 0.48, 0.20],
                  width_ratios=[0.12, 0.38, 0.38, 0.12],
                  left=0.02, right=0.98, top=0.92, bottom=0.02,
                  hspace=0.12, wspace=0.08)

    # === Row 1: Kernels and 2D Results ===

    # Box kernel
    ax_box_kernel = fig.add_subplot(gs[0, 0])
    kernel_colors_box = np.full((3, 3, 3), [0.16, 0.50, 0.73])
    ax_box_kernel.imshow(kernel_colors_box)
    ax_box_kernel.set_title("Box Kernel", fontsize=11, fontweight='bold', color=box_color, pad=5)
    for i in range(3):
        for j in range(3):
            ax_box_kernel.text(j, i, "1/9", ha='center', va='center',
                              fontsize=9, color='white', fontweight='bold')
    ax_box_kernel.set_xticks([])
    ax_box_kernel.set_yticks([])
    for spine in ax_box_kernel.spines.values():
        spine.set_edgecolor(box_color)
        spine.set_linewidth(2)

    # Box blur result
    ax_box_2d = fig.add_subplot(gs[0, 1])
    ax_box_2d.imshow(arr_box_blurred, cmap='gray', vmin=0, vmax=255)
    ax_box_2d.set_title("Box Blur Result", fontsize=13, fontweight='bold', color=box_color, pad=8)
    ax_box_2d.set_xticks([])
    ax_box_2d.set_yticks([])
    for spine in ax_box_2d.spines.values():
        spine.set_edgecolor(box_color)
        spine.set_linewidth(2)

    # Gaussian blur result
    ax_gauss_2d = fig.add_subplot(gs[0, 2])
    ax_gauss_2d.imshow(arr_gaussian_blurred, cmap='gray', vmin=0, vmax=255)
    ax_gauss_2d.set_title("Gaussian Blur Result", fontsize=13, fontweight='bold', color=gaussian_color, pad=8)
    ax_gauss_2d.set_xticks([])
    ax_gauss_2d.set_yticks([])
    for spine in ax_gauss_2d.spines.values():
        spine.set_edgecolor(gaussian_color)
        spine.set_linewidth(2)

    # Gaussian kernel
    ax_gauss_kernel = fig.add_subplot(gs[0, 3])
    kernel_display = np.array([
        [0.3, 0.5, 0.3],
        [0.5, 0.8, 0.5],
        [0.3, 0.5, 0.3]
    ])
    kernel_colors_gauss = np.zeros((3, 3, 3))
    for i in range(3):
        for j in range(3):
            intensity = kernel_display[i, j]
            kernel_colors_gauss[i, j] = [0.15 * intensity + 0.1, 0.68 * intensity + 0.1, 0.38 * intensity + 0.1]
    ax_gauss_kernel.imshow(kernel_colors_gauss)
    ax_gauss_kernel.set_title("Gaussian Kernel", fontsize=11, fontweight='bold', color=gaussian_color, pad=5)
    kernel_labels = [
        ["1/16", "2/16", "1/16"],
        ["2/16", "4/16", "2/16"],
        ["1/16", "2/16", "1/16"]
    ]
    for i in range(3):
        for j in range(3):
            ax_gauss_kernel.text(j, i, kernel_labels[i][j], ha='center', va='center',
                                fontsize=8, color='white', fontweight='bold')
    ax_gauss_kernel.set_xticks([])
    ax_gauss_kernel.set_yticks([])
    for spine in ax_gauss_kernel.spines.values():
        spine.set_edgecolor(gaussian_color)
        spine.set_linewidth(2)

    # === Row 2: 3D Surfaces ===

    # Box blur 3D surface
    ax_box_3d = fig.add_subplot(gs[1, 0:2], projection='3d')
    surf_box = ax_box_3d.plot_surface(X, Y, arr_surface_box,
                                       cmap='Blues', edgecolor='none',
                                       alpha=0.95, antialiased=True,
                                       vmin=0, vmax=255)
    ax_box_3d.set_xlabel('X', fontsize=9, labelpad=2)
    ax_box_3d.set_ylabel('Y', fontsize=9, labelpad=2)
    ax_box_3d.set_zlabel('Intensity', fontsize=9, labelpad=2)
    ax_box_3d.set_zlim(0, 255)
    ax_box_3d.view_init(elev=25, azim=azim_angle)
    ax_box_3d.set_box_aspect(None, zoom=1.0)

    # Adjust position
    pos = ax_box_3d.get_position()
    ax_box_3d.set_position([pos.x0, pos.y0 - 0.02, pos.width * 1.1, pos.height * 1.1])

    # Gaussian blur 3D surface
    ax_gauss_3d = fig.add_subplot(gs[1, 2:4], projection='3d')
    surf_gauss = ax_gauss_3d.plot_surface(X, Y, arr_surface_gaussian,
                                           cmap='Greens', edgecolor='none',
                                           alpha=0.95, antialiased=True,
                                           vmin=0, vmax=255)
    ax_gauss_3d.set_xlabel('X', fontsize=9, labelpad=2)
    ax_gauss_3d.set_ylabel('Y', fontsize=9, labelpad=2)
    ax_gauss_3d.set_zlabel('Intensity', fontsize=9, labelpad=2)
    ax_gauss_3d.set_zlim(0, 255)
    ax_gauss_3d.view_init(elev=25, azim=azim_angle)
    ax_gauss_3d.set_box_aspect(None, zoom=1.0)

    # Adjust position
    pos = ax_gauss_3d.get_position()
    ax_gauss_3d.set_position([pos.x0, pos.y0 - 0.02, pos.width * 1.1, pos.height * 1.1])

    # === Row 3: Comparison Text ===
    ax_text = fig.add_subplot(gs[2, :])
    ax_text.axis('off')

    # Box blur description (left)
    box_text = "BOX BLUR: Equal weights (1/9 each)\n• Simple average of neighbors\n• Can produce blocky artifacts\n• Faster to compute"
    ax_text.text(0.22, 0.85, box_text, fontsize=13, color=box_color,
                 ha='center', va='top', transform=ax_text.transAxes,
                 linespacing=1.6, fontweight='bold',
                 bbox=dict(boxstyle='round,pad=0.5', facecolor='#ebf5fb', edgecolor=box_color, linewidth=2))

    # Gaussian blur description (right)
    gauss_text = "GAUSSIAN BLUR: Weighted by distance\n• Center pixel weighted most (4/16)\n• Produces smoother, natural blur\n• Better preserves gradients"
    ax_text.text(0.78, 0.85, gauss_text, fontsize=13, color=gaussian_color,
                 ha='center', va='top', transform=ax_text.transAxes,
                 linespacing=1.6, fontweight='bold',
                 bbox=dict(boxstyle='round,pad=0.5', facecolor='#eafaf1', edgecolor=gaussian_color, linewidth=2))

    # Convert to image
    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    frame = Image.frombytes("RGB", (w, h), fig.canvas.tostring_rgb())
    plt.close(fig)
    return frame


# --- Build frames ---
frames = []
durations = []

print("Generating rotating comparison frames...")

# Full 360 degree rotation
num_frames = 72  # 72 frames for smooth rotation
angles = np.linspace(-60, 300, num_frames, endpoint=False)

for i, angle in enumerate(angles):
    print(f"  Frame {i+1}/{num_frames}: azimuth = {angle:.1f}°")
    frame = render_frame(angle)
    frames.append(frame)
    durations.append(180)  # 180ms per frame

# Ensure all frames are the same size
target_size = frames[0].size
frames = [f.resize(target_size, Image.LANCZOS) if f.size != target_size else f for f in frames]

# --- Save GIF ---
out_path = os.path.join(os.path.dirname(__file__), "demo_photos", "blur_comparison.gif")
frames[0].save(
    out_path,
    save_all=True,
    append_images=frames[1:],
    duration=durations,
    loop=0,
)
print(f"\nGIF saved to: {out_path}")
print(f"Frames: {len(frames)}, size: {target_size}")
