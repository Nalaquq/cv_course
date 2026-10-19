"""Generate a GIF showing Gaussian blur kernel sliding over image with 3D surface visualization."""

from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.patches as patches
from matplotlib.colors import Normalize
import os

# --- Load image ---
img_path = os.path.join(os.path.dirname(__file__), "demo_photos", "Buoy #2 Patrick SOFAR Deployment.JPG")
img = Image.open(img_path).convert("L")  # Grayscale

# Crop to an interesting region
img = img.crop((2800, 900, 4400, 2500))

# Smaller sizes for GIF performance
display_size = (200, 200)
img_display = img.resize(display_size, Image.LANCZOS)
arr_display = np.array(img_display, dtype=np.float64)

# Even smaller for 3D surface
surface_size = (40, 40)
img_surface = img.resize(surface_size, Image.LANCZOS)
arr_surface = np.array(img_surface, dtype=np.float64)

# --- Gaussian Blur Kernel (3x3 approximation) ---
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

# Pre-compute fully blurred versions
arr_display_blurred = apply_kernel(arr_display, gaussian_kernel)
arr_surface_blurred = apply_kernel(arr_surface, gaussian_kernel)

# Create coordinate grids for 3D plot
x = np.arange(arr_surface.shape[1])
y = np.arange(arr_surface.shape[0])
X, Y = np.meshgrid(x, y)

bg_color = "white"
text_color = "#222222"
accent_color = "#e74c3c"  # Red for kernel highlight
kernel_color = "#27ae60"  # Green for Gaussian

def render_frame(kernel_pos_x, kernel_pos_y, azim_angle, progress):
    """Render a frame with kernel at specific position and 3D rotation angle."""
    fig = plt.figure(figsize=(16, 9), facecolor=bg_color)

    # Title
    fig.text(0.5, 0.96, "Gaussian Blur: Weighted Smoothing with Convolution",
             fontsize=24, fontweight='bold', color=text_color,
             ha='center', va='center')

    fig.text(0.5, 0.915, f"Kernel sliding over image — {int(progress*100)}% complete",
             fontsize=12, color='#666666', ha='center', va='center', style='italic')

    # Layout: 2x2 grid with kernel in center - more space for 3D
    gs = GridSpec(2, 3, figure=fig, height_ratios=[0.38, 0.62],
                  width_ratios=[0.38, 0.24, 0.38],
                  left=0.02, right=0.98, top=0.86, bottom=0.02,
                  hspace=0.15, wspace=0.08)

    # === Top Left: Original 2D Image with kernel position ===
    ax_orig_2d = fig.add_subplot(gs[0, 0])
    ax_orig_2d.imshow(arr_display, cmap='gray', vmin=0, vmax=255)
    ax_orig_2d.set_title("Original Image", fontsize=13, fontweight='bold', color=text_color, pad=8)
    ax_orig_2d.set_xticks([])
    ax_orig_2d.set_yticks([])

    # Draw kernel position rectangle
    kernel_vis_size = 15
    rect = patches.Rectangle((kernel_pos_x - kernel_vis_size//2, kernel_pos_y - kernel_vis_size//2),
                              kernel_vis_size, kernel_vis_size,
                              linewidth=2, edgecolor=accent_color, facecolor=accent_color, alpha=0.4)
    ax_orig_2d.add_patch(rect)
    rect_border = patches.Rectangle((kernel_pos_x - kernel_vis_size//2, kernel_pos_y - kernel_vis_size//2),
                                     kernel_vis_size, kernel_vis_size,
                                     linewidth=2, edgecolor=accent_color, facecolor='none')
    ax_orig_2d.add_patch(rect_border)

    # === Top Right: Blurred 2D Image (progressive) ===
    ax_blur_2d = fig.add_subplot(gs[0, 2])

    # Create progressive blur - show blurred pixels up to current position
    partial_blur = np.zeros_like(arr_display)
    # Fill in row by row based on kernel position
    scale_y = display_size[1] / surface_size[1]
    scale_x = display_size[0] / surface_size[0]

    # Calculate which rows have been processed in display coordinates
    processed_y = int((kernel_pos_y / surface_size[1]) * display_size[1])
    processed_x = int((kernel_pos_x / surface_size[0]) * display_size[0])

    # Copy blurred pixels for completed rows
    if processed_y > 0:
        partial_blur[:processed_y, :] = arr_display_blurred[:processed_y, :]
    # Current row up to current x position
    if processed_y < display_size[1]:
        partial_blur[processed_y, :processed_x] = arr_display_blurred[processed_y, :processed_x]

    ax_blur_2d.imshow(partial_blur, cmap='gray', vmin=0, vmax=255)
    ax_blur_2d.set_title("Blurred Result", fontsize=13, fontweight='bold', color=text_color, pad=8)
    ax_blur_2d.set_xticks([])
    ax_blur_2d.set_yticks([])
    for spine in ax_blur_2d.spines.values():
        spine.set_edgecolor(kernel_color)
        spine.set_linewidth(2)

    # === Center: Kernel visualization ===
    ax_kernel = fig.add_subplot(gs[0, 1])

    # Color gradient for Gaussian weights (darker = higher weight)
    kernel_display = np.array([
        [0.3, 0.5, 0.3],
        [0.5, 0.8, 0.5],
        [0.3, 0.5, 0.3]
    ])
    kernel_colors = np.zeros((3, 3, 3))
    for i in range(3):
        for j in range(3):
            intensity = kernel_display[i, j]
            kernel_colors[i, j] = [0.15 * intensity + 0.1, 0.68 * intensity + 0.1, 0.38 * intensity + 0.1]

    ax_kernel.imshow(kernel_colors)
    ax_kernel.set_title("Gaussian Kernel", fontsize=11, fontweight='bold', color=text_color, pad=5)

    # Display kernel values as fractions
    kernel_labels = [
        ["1/16", "2/16", "1/16"],
        ["2/16", "4/16", "2/16"],
        ["1/16", "2/16", "1/16"]
    ]
    for i in range(3):
        for j in range(3):
            ax_kernel.text(j, i, kernel_labels[i][j], ha='center', va='center',
                          fontsize=9, color='white', fontweight='bold')

    ax_kernel.set_xticks([])
    ax_kernel.set_yticks([])
    for spine in ax_kernel.spines.values():
        spine.set_edgecolor(kernel_color)
        spine.set_linewidth(2)

    # Add arrows and text
    ax_kernel.annotate('', xy=(1.3, 0.5), xytext=(1.1, 0.5),
                       xycoords='axes fraction', textcoords='axes fraction',
                       arrowprops=dict(arrowstyle='->', color=accent_color, lw=2))
    ax_kernel.annotate('', xy=(-0.1, 0.5), xytext=(-0.3, 0.5),
                       xycoords='axes fraction', textcoords='axes fraction',
                       arrowprops=dict(arrowstyle='->', color=accent_color, lw=2))

    # === Bottom Left: Original 3D Surface with kernel highlight ===
    ax_orig_3d = fig.add_subplot(gs[1, 0], projection='3d')

    # Create color array to highlight kernel position
    colors_orig = plt.cm.viridis(arr_surface / 255.0)

    # Highlight the kernel region in red
    kernel_rad = 2
    for dy in range(-kernel_rad, kernel_rad + 1):
        for dx in range(-kernel_rad, kernel_rad + 1):
            ky = int(kernel_pos_y * surface_size[1] / display_size[1])
            kx = int(kernel_pos_x * surface_size[0] / display_size[0])
            py, px = ky + dy, kx + dx
            if 0 <= py < surface_size[1] and 0 <= px < surface_size[0]:
                colors_orig[py, px] = [0.91, 0.30, 0.24, 1.0]  # Red

    ax_orig_3d.plot_surface(X, Y, arr_surface, facecolors=colors_orig,
                            edgecolor='none', alpha=0.95, antialiased=True)

    ax_orig_3d.set_xlabel('X', fontsize=9, labelpad=2)
    ax_orig_3d.set_ylabel('Y', fontsize=9, labelpad=2)
    ax_orig_3d.set_zlabel('Intensity', fontsize=9, labelpad=2)
    ax_orig_3d.set_zlim(0, 255)
    ax_orig_3d.view_init(elev=25, azim=azim_angle)
    ax_orig_3d.set_box_aspect(None, zoom=1.1)

    # Shift position to maximize size
    pos = ax_orig_3d.get_position()
    ax_orig_3d.set_position([pos.x0 - 0.02, pos.y0 - 0.02, pos.width * 1.15, pos.height * 1.15])

    # === Bottom Center: Algorithm explanation ===
    ax_algo = fig.add_subplot(gs[1, 1])
    ax_algo.axis('off')

    algo_text = """For each pixel:

1. Center kernel
2. Weighted sum
3. Center weighted
   more than edges

Result: Smooth
natural blur"""

    ax_algo.text(0.5, 0.92, algo_text, fontsize=14, color=text_color,
                 ha='center', va='top', transform=ax_algo.transAxes,
                 linespacing=1.5, fontfamily='monospace', fontweight='bold',
                 bbox=dict(boxstyle='round,pad=0.6', facecolor='#ecf0f1',
                          edgecolor=kernel_color, linewidth=3))

    # === Bottom Right: Blurred 3D Surface (progressive) ===
    ax_blur_3d = fig.add_subplot(gs[1, 2], projection='3d')

    # Create progressive 3D blur
    ky = int(kernel_pos_y * surface_size[1] / display_size[1])
    kx = int(kernel_pos_x * surface_size[0] / display_size[0])

    partial_surface = np.copy(arr_surface)
    # Apply blur to processed region
    for py in range(surface_size[1]):
        for px in range(surface_size[0]):
            if py < ky or (py == ky and px < kx):
                partial_surface[py, px] = arr_surface_blurred[py, px]

    # Create colors - processed region in viridis, unprocessed slightly dimmed
    colors_blur = plt.cm.viridis(partial_surface / 255.0)

    # Highlight current kernel position
    for dy in range(-kernel_rad, kernel_rad + 1):
        for dx in range(-kernel_rad, kernel_rad + 1):
            py, px = ky + dy, kx + dx
            if 0 <= py < surface_size[1] and 0 <= px < surface_size[0]:
                colors_blur[py, px] = [0.91, 0.30, 0.24, 1.0]  # Red

    ax_blur_3d.plot_surface(X, Y, partial_surface, facecolors=colors_blur,
                            edgecolor='none', alpha=0.95, antialiased=True)

    ax_blur_3d.set_xlabel('X', fontsize=9, labelpad=2)
    ax_blur_3d.set_ylabel('Y', fontsize=9, labelpad=2)
    ax_blur_3d.set_zlabel('Intensity', fontsize=9, labelpad=2)
    ax_blur_3d.set_zlim(0, 255)
    ax_blur_3d.view_init(elev=25, azim=azim_angle)
    ax_blur_3d.set_box_aspect(None, zoom=1.1)

    # Shift position to maximize size
    pos = ax_blur_3d.get_position()
    ax_blur_3d.set_position([pos.x0 - 0.02, pos.y0 - 0.02, pos.width * 1.15, pos.height * 1.15])

    # Convert to image
    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    frame = Image.frombytes("RGB", (w, h), fig.canvas.tostring_rgb())
    plt.close(fig)
    return frame


# --- Build frames ---
frames = []
durations = []

print("Generating frames...")

# Kernel slides across the image while 3D rotates
# Use display coordinates for kernel position
img_height, img_width = display_size

# Create positions - fewer for performance
step_y = max(1, img_height // 12)
step_x = max(1, img_width // 8)

positions = []
for ky in range(5, img_height - 5, step_y):
    for kx in range(5, img_width - 5, step_x):
        positions.append((kx, ky))

total_frames = len(positions)

# Calculate rotation: one full rotation during the sweep
azim_start = -60
azim_end = azim_start + 360

for idx, (kx, ky) in enumerate(positions):
    progress = idx / total_frames
    azim = azim_start + (azim_end - azim_start) * progress

    frame = render_frame(kx, ky, azim, progress)
    frames.append(frame)
    durations.append(150)  # 150ms per frame
    print(f"  Frame {idx+1}/{total_frames}: pos=({kx},{ky}), azim={azim:.1f}°")

# Final frame - show complete result with slight pause
print("Generating final frame...")
frame = render_frame(img_width - 10, img_height - 10, azim_end, 1.0)
frames.append(frame)
durations.append(2000)  # Hold final frame for 2 seconds

# Ensure all frames are the same size
target_size = frames[0].size
frames = [f.resize(target_size, Image.LANCZOS) if f.size != target_size else f for f in frames]

# --- Save GIF ---
out_path = os.path.join(os.path.dirname(__file__), "demo_photos", "gaussian_blur_demo.gif")
frames[0].save(
    out_path,
    save_all=True,
    append_images=frames[1:],
    duration=durations,
    loop=0,
)
print(f"\nGIF saved to: {out_path}")
print(f"Frames: {len(frames)}, size: {target_size}")
