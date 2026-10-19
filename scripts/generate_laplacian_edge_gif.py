"""Generate a GIF showing Laplacian edge detection with 3D intensity surface visualization."""

from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.patches as patches
import os

# --- Load image ---
img_path = os.path.join(os.path.dirname(__file__), "demo_photos", "quinhagak_uas_ortho_2.png")
img = Image.open(img_path).convert("L")  # Grayscale

# Resize for display
display_size = (200, 200)
img_display = img.resize(display_size, Image.LANCZOS)
arr_display = np.array(img_display, dtype=np.float64)

# Smaller for 3D surface
surface_size = (50, 50)
img_surface = img.resize(surface_size, Image.LANCZOS)
arr_surface = np.array(img_surface, dtype=np.float64)

# --- Laplacian Kernel ---
laplacian_kernel = np.array([
    [0,  1, 0],
    [1, -4, 1],
    [0,  1, 0]
], dtype=np.float64)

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

# Pre-compute edge detection results
arr_display_edges = apply_kernel(arr_display, laplacian_kernel)
arr_surface_edges = apply_kernel(arr_surface, laplacian_kernel)

# Normalize for display (edges can be negative)
arr_display_edges_show = np.abs(arr_display_edges)
arr_display_edges_show = (arr_display_edges_show / arr_display_edges_show.max() * 255).astype(np.uint8)

arr_surface_edges_norm = np.abs(arr_surface_edges)

# Create coordinate grids for 3D plot
x = np.arange(arr_surface.shape[1])
y = np.arange(arr_surface.shape[0])
X, Y = np.meshgrid(x, y)

# Create sombrero (Mexican hat / LoG approximation) for 3D visualization
def create_sombrero(size=15, sigma=2.0):
    """Create a Mexican hat / Laplacian of Gaussian shape for visualization."""
    x = np.linspace(-size//2, size//2, size)
    y = np.linspace(-size//2, size//2, size)
    X, Y = np.meshgrid(x, y)
    r2 = X**2 + Y**2
    # Laplacian of Gaussian (Mexican hat)
    sombrero = (1 - r2/(2*sigma**2)) * np.exp(-r2/(2*sigma**2))
    return sombrero

sombrero = create_sombrero(size=11, sigma=1.5)

bg_color = "white"
text_color = "#222222"
accent_color = "#9b59b6"  # Purple for Laplacian
kernel_color = "#9b59b6"

def render_frame(kernel_pos_x, kernel_pos_y, azim_angle, progress):
    """Render a frame with kernel at specific position and 3D rotation angle."""
    fig = plt.figure(figsize=(16, 9), facecolor=bg_color)

    # Title
    fig.text(0.5, 0.96, "Laplacian Edge Detection: Finding Intensity Changes",
             fontsize=24, fontweight='bold', color=text_color,
             ha='center', va='center')

    fig.text(0.5, 0.915, f"Kernel sliding over image — {int(progress*100)}% complete",
             fontsize=12, color='#666666', ha='center', va='center', style='italic')

    # Layout
    gs = GridSpec(2, 3, figure=fig, height_ratios=[0.45, 0.55],
                  width_ratios=[0.35, 0.30, 0.35],
                  left=0.03, right=0.97, top=0.86, bottom=0.03,
                  hspace=0.20, wspace=0.10)

    # === Top Left: Original image with kernel position ===
    ax_orig = fig.add_subplot(gs[0, 0])
    ax_orig.imshow(arr_display, cmap='gray', vmin=0, vmax=255)
    ax_orig.set_title("Original Image", fontsize=13, fontweight='bold', color=text_color, pad=8)
    ax_orig.set_xticks([])
    ax_orig.set_yticks([])

    # Draw kernel position
    kernel_vis_size = 15
    rect = patches.Rectangle((kernel_pos_x - kernel_vis_size//2, kernel_pos_y - kernel_vis_size//2),
                              kernel_vis_size, kernel_vis_size,
                              linewidth=2, edgecolor=accent_color, facecolor=accent_color, alpha=0.4)
    ax_orig.add_patch(rect)
    rect_border = patches.Rectangle((kernel_pos_x - kernel_vis_size//2, kernel_pos_y - kernel_vis_size//2),
                                     kernel_vis_size, kernel_vis_size,
                                     linewidth=2, edgecolor=accent_color, facecolor='none')
    ax_orig.add_patch(rect_border)

    # === Top Middle: Laplacian kernel and sombrero ===
    ax_kernel = fig.add_subplot(gs[0, 1])

    # Show sombrero (Mexican hat) shape
    sombrero_display = create_sombrero(size=50, sigma=8)
    im = ax_kernel.imshow(sombrero_display, cmap='RdBu_r', aspect='equal')
    ax_kernel.set_title("Laplacian 'Sombrero'\n(Mexican Hat Shape)", fontsize=12, fontweight='bold',
                        color=accent_color, pad=8)
    ax_kernel.set_xticks([])
    ax_kernel.set_yticks([])

    # Add small kernel inset
    kernel_inset = fig.add_axes([0.42, 0.62, 0.08, 0.12])
    kernel_colors = np.zeros((3, 3, 3))
    for i in range(3):
        for j in range(3):
            if laplacian_kernel[i, j] > 0:
                kernel_colors[i, j] = [0.20, 0.60, 0.86]  # Blue
            elif laplacian_kernel[i, j] < 0:
                kernel_colors[i, j] = [0.91, 0.30, 0.24]  # Red
            else:
                kernel_colors[i, j] = [0.85, 0.85, 0.85]  # Gray
    kernel_inset.imshow(kernel_colors)
    for i in range(3):
        for j in range(3):
            val = int(laplacian_kernel[i, j])
            color = 'white' if val != 0 else '#333333'
            kernel_inset.text(j, i, f'{val:+d}' if val != 0 else '0',
                             ha='center', va='center', fontsize=9, color=color, fontweight='bold')
    kernel_inset.set_xticks([])
    kernel_inset.set_yticks([])
    kernel_inset.set_title("3×3 Kernel", fontsize=9, color=text_color, pad=2)

    # === Top Right: Edge detection result (progressive) ===
    ax_edges = fig.add_subplot(gs[0, 2])

    # Create progressive edge detection
    partial_edges = np.zeros_like(arr_display_edges_show)
    processed_y = int((kernel_pos_y / display_size[1]) * display_size[1])
    processed_x = int((kernel_pos_x / display_size[0]) * display_size[0])

    if processed_y > 0:
        partial_edges[:processed_y, :] = arr_display_edges_show[:processed_y, :]
    if processed_y < display_size[1]:
        partial_edges[processed_y, :processed_x] = arr_display_edges_show[processed_y, :processed_x]

    ax_edges.imshow(partial_edges, cmap='gray', vmin=0, vmax=255)
    ax_edges.set_title("Detected Edges", fontsize=13, fontweight='bold', color=text_color, pad=8)
    ax_edges.set_xticks([])
    ax_edges.set_yticks([])
    for spine in ax_edges.spines.values():
        spine.set_edgecolor(accent_color)
        spine.set_linewidth(2)

    # === Bottom Left: Original 3D surface with kernel highlight ===
    ax_orig_3d = fig.add_subplot(gs[1, 0], projection='3d')

    # Create color array
    colors_orig = plt.cm.viridis(arr_surface / 255.0)

    # Highlight kernel region
    kernel_rad = 3
    ky = int(kernel_pos_y * surface_size[1] / display_size[1])
    kx = int(kernel_pos_x * surface_size[0] / display_size[0])

    for dy in range(-kernel_rad, kernel_rad + 1):
        for dx in range(-kernel_rad, kernel_rad + 1):
            py, px = ky + dy, kx + dx
            if 0 <= py < surface_size[1] and 0 <= px < surface_size[0]:
                colors_orig[py, px] = [0.61, 0.35, 0.71, 1.0]  # Purple

    ax_orig_3d.plot_surface(X, Y, arr_surface, facecolors=colors_orig,
                            edgecolor='none', alpha=0.95, antialiased=True)

    # Draw sombrero at kernel position if in bounds
    if 3 <= kx < surface_size[0] - 3 and 3 <= ky < surface_size[1] - 3:
        sombrero_small = create_sombrero(size=7, sigma=1.2)
        sombrero_x = np.arange(kx - 3, kx + 4)
        sombrero_y = np.arange(ky - 3, ky + 4)
        SX, SY = np.meshgrid(sombrero_x, sombrero_y)
        base_height = arr_surface[ky, kx]
        sombrero_z = base_height + sombrero_small * 40  # Scale for visibility
        ax_orig_3d.plot_surface(SX, SY, sombrero_z, color=accent_color, alpha=0.7, edgecolor='none')

    ax_orig_3d.set_xlabel('X', fontsize=9, labelpad=2)
    ax_orig_3d.set_ylabel('Y', fontsize=9, labelpad=2)
    ax_orig_3d.set_zlabel('Intensity', fontsize=9, labelpad=2)
    ax_orig_3d.set_zlim(0, 280)
    ax_orig_3d.view_init(elev=25, azim=azim_angle)
    ax_orig_3d.set_box_aspect(None, zoom=1.0)

    pos = ax_orig_3d.get_position()
    ax_orig_3d.set_position([pos.x0 - 0.02, pos.y0 - 0.02, pos.width * 1.15, pos.height * 1.1])

    # === Bottom Middle: Explanation ===
    ax_explain = fig.add_subplot(gs[1, 1])
    ax_explain.axis('off')

    explain_text = """HOW IT WORKS:

The sombrero shape
detects changes:

• Center is negative
• Edges are positive
• Finds where intensity
  changes rapidly

High response = EDGE
Low response = flat area"""

    ax_explain.text(0.5, 0.95, explain_text, fontsize=13, color=text_color,
                    ha='center', va='top', transform=ax_explain.transAxes,
                    linespacing=1.4, fontweight='bold',
                    bbox=dict(boxstyle='round,pad=0.5', facecolor='#f5eef8',
                             edgecolor=accent_color, linewidth=2))

    # === Bottom Right: Edge 3D surface (progressive) ===
    ax_edge_3d = fig.add_subplot(gs[1, 2], projection='3d')

    # Create progressive edge surface
    partial_surface_edges = np.zeros_like(arr_surface_edges_norm)
    for py in range(surface_size[1]):
        for px in range(surface_size[0]):
            if py < ky or (py == ky and px < kx):
                partial_surface_edges[py, px] = arr_surface_edges_norm[py, px]

    # Color by edge strength
    colors_edges = plt.cm.magma(partial_surface_edges / (arr_surface_edges_norm.max() + 0.01))

    # Highlight current position
    for dy in range(-kernel_rad, kernel_rad + 1):
        for dx in range(-kernel_rad, kernel_rad + 1):
            py, px = ky + dy, kx + dx
            if 0 <= py < surface_size[1] and 0 <= px < surface_size[0]:
                colors_edges[py, px] = [0.61, 0.35, 0.71, 1.0]

    ax_edge_3d.plot_surface(X, Y, partial_surface_edges, facecolors=colors_edges,
                            edgecolor='none', alpha=0.95, antialiased=True)

    ax_edge_3d.set_xlabel('X', fontsize=9, labelpad=2)
    ax_edge_3d.set_ylabel('Y', fontsize=9, labelpad=2)
    ax_edge_3d.set_zlabel('Edge Strength', fontsize=9, labelpad=2)
    ax_edge_3d.set_zlim(0, arr_surface_edges_norm.max() * 1.1)
    ax_edge_3d.view_init(elev=25, azim=azim_angle)
    ax_edge_3d.set_box_aspect(None, zoom=1.0)

    pos = ax_edge_3d.get_position()
    ax_edge_3d.set_position([pos.x0, pos.y0 - 0.02, pos.width * 1.15, pos.height * 1.1])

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

img_height, img_width = display_size

# Create positions
step_y = max(1, img_height // 10)
step_x = max(1, img_width // 8)

positions = []
for ky in range(5, img_height - 5, step_y):
    for kx in range(5, img_width - 5, step_x):
        positions.append((kx, ky))

total_frames = len(positions)

# Rotation during sweep
azim_start = -60
azim_end = azim_start + 360

for idx, (kx, ky) in enumerate(positions):
    progress = idx / total_frames
    azim = azim_start + (azim_end - azim_start) * progress

    frame = render_frame(kx, ky, azim, progress)
    frames.append(frame)
    durations.append(150)
    print(f"  Frame {idx+1}/{total_frames}: pos=({kx},{ky}), azim={azim:.1f}°")

# Final frame
print("Generating final frame...")
frame = render_frame(img_width - 10, img_height - 10, azim_end, 1.0)
frames.append(frame)
durations.append(2000)

# Ensure all frames same size
target_size = frames[0].size
frames = [f.resize(target_size, Image.LANCZOS) if f.size != target_size else f for f in frames]

# --- Save GIF ---
out_path = os.path.join(os.path.dirname(__file__), "demo_photos", "laplacian_edge_demo.gif")
frames[0].save(
    out_path,
    save_all=True,
    append_images=frames[1:],
    duration=durations,
    loop=0,
)
print(f"\nGIF saved to: {out_path}")
print(f"Frames: {len(frames)}, size: {target_size}")
