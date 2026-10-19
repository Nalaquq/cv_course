"""Generate a GIF explaining Sobel edge detection filters."""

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
img = img.resize((220, 220), Image.LANCZOS)
arr = np.array(img, dtype=np.float64)

# Sobel kernels
sobel_x = np.array([
    [-1, 0, 1],
    [-2, 0, 2],
    [-1, 0, 1]
], dtype=np.float64)

sobel_y = np.array([
    [-1, -2, -1],
    [ 0,  0,  0],
    [ 1,  2,  1]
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

# Apply Sobel filters
gx = apply_kernel(arr, sobel_x)
gy = apply_kernel(arr, sobel_y)

# Gradient magnitude
magnitude = np.sqrt(gx**2 + gy**2)

# Normalize for display
gx_display = np.clip(np.abs(gx), 0, 255).astype(np.uint8)
gy_display = np.clip(np.abs(gy), 0, 255).astype(np.uint8)
mag_display = (magnitude / magnitude.max() * 255).astype(np.uint8)

# For 3D visualization
surface_size = (50, 50)
img_surface = img.resize(surface_size, Image.LANCZOS)
arr_surface = np.array(img_surface, dtype=np.float64)

gx_surface = apply_kernel(arr_surface, sobel_x)
gy_surface = apply_kernel(arr_surface, sobel_y)
mag_surface = np.sqrt(gx_surface**2 + gy_surface**2)

x = np.arange(arr_surface.shape[1])
y = np.arange(arr_surface.shape[0])
X, Y = np.meshgrid(x, y)

bg_color = "white"
text_color = "#222222"
sobel_x_color = "#e74c3c"  # Red for X
sobel_y_color = "#3498db"  # Blue for Y
mag_color = "#27ae60"  # Green for magnitude

def render_kernel(ax, kernel, title, color):
    """Render a kernel visualization."""
    kernel_colors = np.zeros((3, 3, 3))
    for i in range(3):
        for j in range(3):
            if kernel[i, j] > 0:
                kernel_colors[i, j] = [0.20, 0.60, 0.86]  # Blue for positive
            elif kernel[i, j] < 0:
                kernel_colors[i, j] = [0.91, 0.30, 0.24]  # Red for negative
            else:
                kernel_colors[i, j] = [0.85, 0.85, 0.85]  # Gray for zero

    ax.imshow(kernel_colors)
    for i in range(3):
        for j in range(3):
            val = int(kernel[i, j])
            txt_color = 'white' if val != 0 else '#333333'
            ax.text(j, i, f'{val:+d}' if val != 0 else '0',
                   ha='center', va='center', fontsize=11, color=txt_color, fontweight='bold')
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=11, fontweight='bold', color=color, pad=5)
    for spine in ax.spines.values():
        spine.set_edgecolor(color)
        spine.set_linewidth(2)


def render_phase1_frame(progress):
    """Phase 1: Introduce the two Sobel kernels."""
    fig = plt.figure(figsize=(16, 9), facecolor=bg_color)

    fig.text(0.5, 0.95, "Sobel Edge Detection",
             fontsize=28, fontweight='bold', color=text_color, ha='center', va='center')

    fig.text(0.5, 0.89, "Two kernels detect edges in X (horizontal) and Y (vertical) directions",
             fontsize=16, color='#666666', ha='center', va='center', style='italic')

    gs = GridSpec(2, 2, figure=fig, height_ratios=[1, 0.6],
                  width_ratios=[1, 1],
                  left=0.15, right=0.85, top=0.82, bottom=0.10,
                  hspace=0.35, wspace=0.30)

    # Sobel X kernel
    ax_sx = fig.add_subplot(gs[0, 0])
    alpha_x = min(1.0, progress * 2)

    kernel_colors = np.zeros((3, 3, 3))
    for i in range(3):
        for j in range(3):
            if sobel_x[i, j] > 0:
                kernel_colors[i, j] = [0.20, 0.60, 0.86]
            elif sobel_x[i, j] < 0:
                kernel_colors[i, j] = [0.91, 0.30, 0.24]
            else:
                kernel_colors[i, j] = [0.85, 0.85, 0.85]

    ax_sx.imshow(kernel_colors, alpha=alpha_x)
    for i in range(3):
        for j in range(3):
            val = int(sobel_x[i, j])
            txt_color = 'white' if val != 0 else '#333333'
            ax_sx.text(j, i, f'{val:+d}' if val != 0 else '0',
                      ha='center', va='center', fontsize=24, color=txt_color,
                      fontweight='bold', alpha=alpha_x)
    ax_sx.set_xticks([])
    ax_sx.set_yticks([])
    ax_sx.set_title("Sobel X (Horizontal Edges)", fontsize=16, fontweight='bold',
                    color=sobel_x_color, pad=15)
    for spine in ax_sx.spines.values():
        spine.set_edgecolor(sobel_x_color)
        spine.set_linewidth(3)

    # Sobel Y kernel
    ax_sy = fig.add_subplot(gs[0, 1])
    alpha_y = min(1.0, max(0, (progress - 0.3) * 2))

    kernel_colors_y = np.zeros((3, 3, 3))
    for i in range(3):
        for j in range(3):
            if sobel_y[i, j] > 0:
                kernel_colors_y[i, j] = [0.20, 0.60, 0.86]
            elif sobel_y[i, j] < 0:
                kernel_colors_y[i, j] = [0.91, 0.30, 0.24]
            else:
                kernel_colors_y[i, j] = [0.85, 0.85, 0.85]

    ax_sy.imshow(kernel_colors_y, alpha=alpha_y)
    for i in range(3):
        for j in range(3):
            val = int(sobel_y[i, j])
            txt_color = 'white' if val != 0 else '#333333'
            ax_sy.text(j, i, f'{val:+d}' if val != 0 else '0',
                      ha='center', va='center', fontsize=24, color=txt_color,
                      fontweight='bold', alpha=alpha_y)
    ax_sy.set_xticks([])
    ax_sy.set_yticks([])
    ax_sy.set_title("Sobel Y (Vertical Edges)", fontsize=16, fontweight='bold',
                    color=sobel_y_color, pad=15)
    for spine in ax_sy.spines.values():
        spine.set_edgecolor(sobel_y_color)
        spine.set_linewidth(3)

    # Explanation
    ax_explain = fig.add_subplot(gs[1, :])
    ax_explain.axis('off')

    explain_text = """Sobel kernels compute the GRADIENT (rate of change) in each direction:

• Sobel X: Detects vertical edges (where intensity changes left-to-right)
• Sobel Y: Detects horizontal edges (where intensity changes top-to-bottom)
• Weighted center row/column (±2) for better noise resistance"""

    ax_explain.text(0.5, 0.7, explain_text, fontsize=15, color=text_color,
                   ha='center', va='top', transform=ax_explain.transAxes,
                   linespacing=1.6, fontweight='bold')

    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    frame = Image.frombytes("RGB", (w, h), fig.canvas.tostring_rgb())
    plt.close(fig)
    return frame


def render_phase2_frame(progress):
    """Phase 2: Apply kernels to image."""
    fig = plt.figure(figsize=(16, 9), facecolor=bg_color)

    fig.text(0.5, 0.95, "Sobel Edge Detection",
             fontsize=28, fontweight='bold', color=text_color, ha='center', va='center')

    fig.text(0.5, 0.89, "Applying Sobel kernels to detect edges in X and Y directions",
             fontsize=16, color='#666666', ha='center', va='center', style='italic')

    gs = GridSpec(2, 4, figure=fig, height_ratios=[1, 0.25],
                  width_ratios=[0.12, 0.29, 0.29, 0.29],
                  left=0.03, right=0.97, top=0.82, bottom=0.08,
                  hspace=0.25, wspace=0.10)

    # Kernels on left
    ax_kx = fig.add_axes([0.02, 0.55, 0.08, 0.15])
    render_kernel(ax_kx, sobel_x, "Sobel X", sobel_x_color)

    ax_ky = fig.add_axes([0.02, 0.35, 0.08, 0.15])
    render_kernel(ax_ky, sobel_y, "Sobel Y", sobel_y_color)

    # Original image
    ax_orig = fig.add_subplot(gs[0, 1])
    ax_orig.imshow(arr, cmap='gray', vmin=0, vmax=255)
    ax_orig.set_title("Original Image", fontsize=13, fontweight='bold', color=text_color, pad=10)
    ax_orig.set_xticks([])
    ax_orig.set_yticks([])

    # Gx result
    ax_gx = fig.add_subplot(gs[0, 2])
    alpha_x = min(1.0, progress * 2)
    ax_gx.imshow(gx_display, cmap='gray', vmin=0, vmax=255, alpha=alpha_x)
    ax_gx.set_title("Gx (Vertical Edges)", fontsize=13, fontweight='bold', color=sobel_x_color, pad=10)
    ax_gx.set_xticks([])
    ax_gx.set_yticks([])
    for spine in ax_gx.spines.values():
        spine.set_edgecolor(sobel_x_color)
        spine.set_linewidth(2)

    # Gy result
    ax_gy = fig.add_subplot(gs[0, 3])
    alpha_y = min(1.0, max(0, (progress - 0.3) * 2))
    ax_gy.imshow(gy_display, cmap='gray', vmin=0, vmax=255, alpha=alpha_y)
    ax_gy.set_title("Gy (Horizontal Edges)", fontsize=13, fontweight='bold', color=sobel_y_color, pad=10)
    ax_gy.set_xticks([])
    ax_gy.set_yticks([])
    for spine in ax_gy.spines.values():
        spine.set_edgecolor(sobel_y_color)
        spine.set_linewidth(2)

    # Formula
    ax_formula = fig.add_subplot(gs[1, :])
    ax_formula.axis('off')
    ax_formula.text(0.5, 0.5,
                   r"$G_x = $ Sobel_X $*$ Image          $G_y = $ Sobel_Y $*$ Image",
                   fontsize=18, color=text_color, ha='center', va='center',
                   transform=ax_formula.transAxes, fontweight='bold')

    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    frame = Image.frombytes("RGB", (w, h), fig.canvas.tostring_rgb())
    plt.close(fig)
    return frame


def render_phase3_frame(progress):
    """Phase 3: Combine to get magnitude."""
    fig = plt.figure(figsize=(16, 9), facecolor=bg_color)

    fig.text(0.5, 0.95, "Sobel Edge Detection",
             fontsize=28, fontweight='bold', color=text_color, ha='center', va='center')

    fig.text(0.5, 0.89, "Combining Gx and Gy to get edge magnitude",
             fontsize=16, color='#666666', ha='center', va='center', style='italic')

    gs = GridSpec(2, 5, figure=fig, height_ratios=[1, 0.25],
                  width_ratios=[1, 0.1, 1, 0.1, 1],
                  left=0.05, right=0.95, top=0.82, bottom=0.08,
                  hspace=0.25, wspace=0.05)

    # Gx
    ax_gx = fig.add_subplot(gs[0, 0])
    ax_gx.imshow(gx_display, cmap='gray', vmin=0, vmax=255)
    ax_gx.set_title("Gx²", fontsize=14, fontweight='bold', color=sobel_x_color, pad=10)
    ax_gx.set_xticks([])
    ax_gx.set_yticks([])
    for spine in ax_gx.spines.values():
        spine.set_edgecolor(sobel_x_color)
        spine.set_linewidth(2)

    # Plus
    ax_plus = fig.add_subplot(gs[0, 1])
    ax_plus.axis('off')
    ax_plus.text(0.5, 0.5, "+", fontsize=40, fontweight='bold', color=text_color,
                ha='center', va='center', transform=ax_plus.transAxes)

    # Gy
    ax_gy = fig.add_subplot(gs[0, 2])
    ax_gy.imshow(gy_display, cmap='gray', vmin=0, vmax=255)
    ax_gy.set_title("Gy²", fontsize=14, fontweight='bold', color=sobel_y_color, pad=10)
    ax_gy.set_xticks([])
    ax_gy.set_yticks([])
    for spine in ax_gy.spines.values():
        spine.set_edgecolor(sobel_y_color)
        spine.set_linewidth(2)

    # Equals
    ax_eq = fig.add_subplot(gs[0, 3])
    ax_eq.axis('off')
    ax_eq.text(0.5, 0.5, "→", fontsize=40, fontweight='bold', color=text_color,
              ha='center', va='center', transform=ax_eq.transAxes)

    # Magnitude
    ax_mag = fig.add_subplot(gs[0, 4])
    ax_mag.imshow(mag_display, cmap='gray', vmin=0, vmax=255, alpha=progress)
    ax_mag.set_title("Edge Magnitude", fontsize=14, fontweight='bold', color=mag_color, pad=10)
    ax_mag.set_xticks([])
    ax_mag.set_yticks([])
    for spine in ax_mag.spines.values():
        spine.set_edgecolor(mag_color)
        spine.set_linewidth(3)

    # Formula
    ax_formula = fig.add_subplot(gs[1, :])
    ax_formula.axis('off')
    ax_formula.text(0.5, 0.5,
                   r"Edge Magnitude $= \sqrt{G_x^2 + G_y^2}$     (Gradient magnitude at each pixel)",
                   fontsize=18, color=text_color, ha='center', va='center',
                   transform=ax_formula.transAxes, fontweight='bold')

    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    frame = Image.frombytes("RGB", (w, h), fig.canvas.tostring_rgb())
    plt.close(fig)
    return frame


def render_phase4_frame(azim):
    """Phase 4: 3D visualization with rotation."""
    fig = plt.figure(figsize=(16, 9), facecolor=bg_color)

    fig.text(0.5, 0.95, "Sobel Edge Detection",
             fontsize=28, fontweight='bold', color=text_color, ha='center', va='center')

    fig.text(0.5, 0.89, "3D view: Edge magnitude as surface height",
             fontsize=16, color='#666666', ha='center', va='center', style='italic')

    gs = GridSpec(1, 2, figure=fig, width_ratios=[1, 1],
                  left=0.05, right=0.95, top=0.82, bottom=0.15,
                  wspace=0.15)

    # Original surface
    ax_orig_3d = fig.add_subplot(gs[0, 0], projection='3d')
    surf1 = ax_orig_3d.plot_surface(X, Y, arr_surface, cmap='gray',
                                     edgecolor='none', alpha=0.95, antialiased=True)
    ax_orig_3d.set_xlabel('X', fontsize=10, labelpad=5)
    ax_orig_3d.set_ylabel('Y', fontsize=10, labelpad=5)
    ax_orig_3d.set_zlabel('Intensity', fontsize=10, labelpad=5)
    ax_orig_3d.set_title("Original Intensity Surface", fontsize=13, fontweight='bold',
                         color=text_color, pad=10)
    ax_orig_3d.view_init(elev=25, azim=azim)
    ax_orig_3d.set_box_aspect(None, zoom=1.0)

    # Edge magnitude surface
    ax_edge_3d = fig.add_subplot(gs[0, 1], projection='3d')
    surf2 = ax_edge_3d.plot_surface(X, Y, mag_surface, cmap='hot',
                                     edgecolor='none', alpha=0.95, antialiased=True)
    ax_edge_3d.set_xlabel('X', fontsize=10, labelpad=5)
    ax_edge_3d.set_ylabel('Y', fontsize=10, labelpad=5)
    ax_edge_3d.set_zlabel('Edge Strength', fontsize=10, labelpad=5)
    ax_edge_3d.set_title("Edge Magnitude Surface", fontsize=13, fontweight='bold',
                         color=mag_color, pad=10)
    ax_edge_3d.view_init(elev=25, azim=azim)
    ax_edge_3d.set_box_aspect(None, zoom=1.0)

    # Explanation
    fig.text(0.5, 0.08,
            "Peaks in the edge surface show strong edges — where intensity changes rapidly in the original image",
            fontsize=14, color=text_color, ha='center', va='center', fontweight='bold',
            bbox=dict(boxstyle='round,pad=0.5', facecolor='#eafaf1', edgecolor=mag_color, linewidth=2))

    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    frame = Image.frombytes("RGB", (w, h), fig.canvas.tostring_rgb())
    plt.close(fig)
    return frame


# --- Build frames ---
frames = []
durations = []

print("Phase 1: Introducing Sobel kernels...")
num_phase1 = 25
for i in range(num_phase1):
    progress = i / (num_phase1 - 1)
    frame = render_phase1_frame(progress)
    frames.append(frame)
    durations.append(120)
    print(f"  Frame {len(frames)}: Phase 1 progress={progress:.2f}")

# Hold
for i in range(12):
    frame = render_phase1_frame(1.0)
    frames.append(frame)
    durations.append(150)

print("Phase 2: Applying kernels...")
num_phase2 = 25
for i in range(num_phase2):
    progress = i / (num_phase2 - 1)
    frame = render_phase2_frame(progress)
    frames.append(frame)
    durations.append(120)
    print(f"  Frame {len(frames)}: Phase 2 progress={progress:.2f}")

# Hold
for i in range(12):
    frame = render_phase2_frame(1.0)
    frames.append(frame)
    durations.append(150)

print("Phase 3: Computing magnitude...")
num_phase3 = 25
for i in range(num_phase3):
    progress = i / (num_phase3 - 1)
    frame = render_phase3_frame(progress)
    frames.append(frame)
    durations.append(120)
    print(f"  Frame {len(frames)}: Phase 3 progress={progress:.2f}")

# Hold
for i in range(12):
    frame = render_phase3_frame(1.0)
    frames.append(frame)
    durations.append(150)

print("Phase 4: 3D visualization with rotation...")
num_phase4 = 50
for i in range(num_phase4):
    progress = i / (num_phase4 - 1)
    azim = -60 + progress * 360
    frame = render_phase4_frame(azim)
    frames.append(frame)
    durations.append(120)
    print(f"  Frame {len(frames)}: Phase 4 azim={azim:.1f}")

# Ensure all frames same size
target_size = frames[0].size
frames = [f.resize(target_size, Image.LANCZOS) if f.size != target_size else f for f in frames]

# --- Save GIF ---
out_path = os.path.join(os.path.dirname(__file__), "demo_photos", "sobel_edge_detection.gif")
frames[0].save(
    out_path,
    save_all=True,
    append_images=frames[1:],
    duration=durations,
    loop=0,
)
print(f"\nGIF saved to: {out_path}")
print(f"Frames: {len(frames)}, size: {target_size}")
