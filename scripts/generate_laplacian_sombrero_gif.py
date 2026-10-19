"""Generate a GIF showing Laplacian kernel morphing to 2D then 3D sombrero."""

from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from mpl_toolkits.mplot3d import Axes3D
import os

bg_color = "white"
text_color = "#222222"
accent_color = "#9b59b6"  # Purple

# Laplacian kernel
laplacian_kernel = np.array([
    [0,  1, 0],
    [1, -4, 1],
    [0,  1, 0]
], dtype=np.float64)

def create_sombrero(size=50, sigma=6.0):
    """Create a Mexican hat / Laplacian of Gaussian shape."""
    x = np.linspace(-size//2, size//2, size)
    y = np.linspace(-size//2, size//2, size)
    X, Y = np.meshgrid(x, y)
    r2 = X**2 + Y**2
    # Laplacian of Gaussian (Mexican hat)
    sombrero = (1 - r2/(2*sigma**2)) * np.exp(-r2/(2*sigma**2))
    return X, Y, sombrero

# Pre-compute sombrero
sombrero_size = 60
X_somb, Y_somb, Z_somb = create_sombrero(size=sombrero_size, sigma=8.0)

def render_kernel_frame(alpha=1.0):
    """Render frame showing just the kernel."""
    fig = plt.figure(figsize=(16, 9), facecolor=bg_color)

    # Title
    fig.text(0.5, 0.92, "The Laplacian Kernel",
             fontsize=32, fontweight='bold', color=text_color,
             ha='center', va='center')

    fig.text(0.5, 0.85, "A discrete approximation for detecting edges",
             fontsize=16, color='#666666', ha='center', va='center', style='italic')

    # Large kernel display in center
    ax = fig.add_axes([0.3, 0.20, 0.4, 0.55])

    kernel_colors = np.zeros((3, 3, 3))
    for i in range(3):
        for j in range(3):
            if laplacian_kernel[i, j] > 0:
                kernel_colors[i, j] = [0.20, 0.60, 0.86]  # Blue for positive
            elif laplacian_kernel[i, j] < 0:
                kernel_colors[i, j] = [0.91, 0.30, 0.24]  # Red for negative
            else:
                kernel_colors[i, j] = [0.85, 0.85, 0.85]  # Gray for zero

    ax.imshow(kernel_colors, alpha=alpha)

    for i in range(3):
        for j in range(3):
            val = int(laplacian_kernel[i, j])
            color = 'white' if val != 0 else '#333333'
            ax.text(j, i, f'{val:+d}' if val != 0 else '0',
                   ha='center', va='center', fontsize=48, color=color, fontweight='bold',
                   alpha=alpha)

    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_edgecolor(accent_color)
        spine.set_linewidth(3)

    # Explanation
    fig.text(0.5, 0.12, "Center pixel: -4    |    Neighbors: +1 each    |    Sum: 0",
             fontsize=18, color=text_color, ha='center', va='center', fontweight='bold')

    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    frame = Image.frombytes("RGB", (w, h), fig.canvas.tostring_rgb())
    plt.close(fig)
    return frame


def render_transition_frame(kernel_alpha, sombrero_alpha):
    """Render frame transitioning from kernel to 2D sombrero."""
    fig = plt.figure(figsize=(16, 9), facecolor=bg_color)

    # Title
    fig.text(0.5, 0.92, "From Discrete Kernel to Continuous Shape",
             fontsize=32, fontweight='bold', color=text_color,
             ha='center', va='center')

    fig.text(0.5, 0.85, "The kernel approximates the Laplacian of Gaussian (LoG)",
             fontsize=16, color='#666666', ha='center', va='center', style='italic')

    # Left: Kernel (fading out)
    ax_kernel = fig.add_axes([0.08, 0.25, 0.25, 0.45])

    kernel_colors = np.zeros((3, 3, 3))
    for i in range(3):
        for j in range(3):
            if laplacian_kernel[i, j] > 0:
                kernel_colors[i, j] = [0.20, 0.60, 0.86]
            elif laplacian_kernel[i, j] < 0:
                kernel_colors[i, j] = [0.91, 0.30, 0.24]
            else:
                kernel_colors[i, j] = [0.85, 0.85, 0.85]

    ax_kernel.imshow(kernel_colors, alpha=kernel_alpha)

    for i in range(3):
        for j in range(3):
            val = int(laplacian_kernel[i, j])
            color = 'white' if val != 0 else '#333333'
            ax_kernel.text(j, i, f'{val:+d}' if val != 0 else '0',
                          ha='center', va='center', fontsize=28, color=color,
                          fontweight='bold', alpha=kernel_alpha)

    ax_kernel.set_xticks([])
    ax_kernel.set_yticks([])
    ax_kernel.set_title("3×3 Kernel", fontsize=14, fontweight='bold', color=text_color, pad=10)
    for spine in ax_kernel.spines.values():
        spine.set_edgecolor(accent_color)
        spine.set_linewidth(2)
        spine.set_alpha(kernel_alpha)

    # Arrow
    fig.text(0.38, 0.48, "→", fontsize=60, color=accent_color, ha='center', va='center',
             fontweight='bold')

    # Right: 2D Sombrero (fading in)
    ax_sombrero = fig.add_axes([0.45, 0.20, 0.45, 0.55])

    im = ax_sombrero.imshow(Z_somb, cmap='RdBu_r', alpha=sombrero_alpha,
                            extent=[-sombrero_size//2, sombrero_size//2,
                                   -sombrero_size//2, sombrero_size//2])
    ax_sombrero.set_xlabel("X", fontsize=12)
    ax_sombrero.set_ylabel("Y", fontsize=12)
    ax_sombrero.set_title("Laplacian of Gaussian (2D View)", fontsize=14,
                          fontweight='bold', color=text_color, pad=10)

    # Colorbar
    if sombrero_alpha > 0.5:
        cbar = fig.colorbar(im, ax=ax_sombrero, shrink=0.7, aspect=20, pad=0.02)
        cbar.set_label('Value', fontsize=10)
        cbar.ax.set_alpha(sombrero_alpha)

    # Labels
    fig.text(0.5, 0.10, "Red = Negative (center)    |    Blue = Positive (edges)    |    'Mexican Hat' shape",
             fontsize=16, color=text_color, ha='center', va='center', fontweight='bold',
             alpha=sombrero_alpha)

    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    frame = Image.frombytes("RGB", (w, h), fig.canvas.tostring_rgb())
    plt.close(fig)
    return frame


def render_3d_morph_frame(elev, azim, view_progress):
    """Render frame morphing from 2D to 3D view."""
    fig = plt.figure(figsize=(16, 9), facecolor=bg_color)

    # Title changes based on progress
    if view_progress < 0.3:
        title = "The 'Sombrero' Shape (Top View)"
    elif view_progress < 0.7:
        title = "Rotating to See the 3D Structure..."
    else:
        title = "The 'Mexican Hat' in 3D!"

    fig.text(0.5, 0.94, title,
             fontsize=32, fontweight='bold', color=text_color,
             ha='center', va='center')

    if view_progress >= 0.7:
        fig.text(0.5, 0.88, "This is why it's called the 'Sombrero' or 'Mexican Hat' filter!",
                 fontsize=16, color='#666666', ha='center', va='center', style='italic')

    # 3D plot
    ax = fig.add_subplot(111, projection='3d')

    # Plot the surface
    surf = ax.plot_surface(X_somb, Y_somb, Z_somb, cmap='RdBu_r',
                           edgecolor='none', alpha=0.95, antialiased=True)

    ax.set_xlabel('X', fontsize=12, labelpad=10)
    ax.set_ylabel('Y', fontsize=12, labelpad=10)
    ax.set_zlabel('Value', fontsize=12, labelpad=10)

    ax.set_zlim(-0.5, 1.2)
    ax.view_init(elev=elev, azim=azim)

    # Adjust plot position for larger display
    ax.set_box_aspect(None, zoom=1.3)
    pos = ax.get_position()
    ax.set_position([pos.x0 - 0.05, pos.y0 - 0.1, pos.width * 1.2, pos.height * 1.1])

    # Add explanation at bottom for final frames
    if view_progress >= 0.8:
        fig.text(0.5, 0.06,
                "Negative center (dip) detects when pixel differs from neighbors = EDGE",
                fontsize=16, color=text_color, ha='center', va='center', fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.5', facecolor='#f5eef8',
                         edgecolor=accent_color, linewidth=2))

    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    frame = Image.frombytes("RGB", (w, h), fig.canvas.tostring_rgb())
    plt.close(fig)
    return frame


# --- Build frames ---
frames = []
durations = []

print("Phase 1: Showing kernel...")
# Phase 1: Show kernel (hold for a bit)
for i in range(15):
    frame = render_kernel_frame(alpha=1.0)
    frames.append(frame)
    durations.append(150)
    print(f"  Frame {len(frames)}: Kernel display")

print("Phase 2: Transition to 2D sombrero...")
# Phase 2: Transition from kernel to 2D sombrero
num_transition = 20
for i in range(num_transition):
    t = i / (num_transition - 1)
    kernel_alpha = 1.0 - t * 0.3  # Fade kernel slightly
    sombrero_alpha = t
    frame = render_transition_frame(kernel_alpha, sombrero_alpha)
    frames.append(frame)
    durations.append(100)
    print(f"  Frame {len(frames)}: Transition t={t:.2f}")

# Hold on 2D view
for i in range(10):
    frame = render_transition_frame(0.7, 1.0)
    frames.append(frame)
    durations.append(150)
    print(f"  Frame {len(frames)}: Hold 2D view")

print("Phase 3: Morph to 3D...")
# Phase 3: Morph from 2D (top-down) to 3D view
num_morph = 40
for i in range(num_morph):
    t = i / (num_morph - 1)
    # Start from top-down (elev=90) and rotate to 3D view (elev=25)
    elev = 90 - t * 65  # 90 -> 25
    azim = -60 + t * 30  # Slight rotation
    frame = render_3d_morph_frame(elev, azim, t)
    frames.append(frame)
    durations.append(100)
    print(f"  Frame {len(frames)}: 3D morph elev={elev:.1f}")

print("Phase 4: Rotate 3D view...")
# Phase 4: Rotate the 3D view
num_rotate = 50
for i in range(num_rotate):
    t = i / num_rotate
    elev = 25 + 5 * np.sin(t * 2 * np.pi)  # Slight wobble
    azim = -30 + t * 360  # Full rotation
    frame = render_3d_morph_frame(elev, azim, 1.0)
    frames.append(frame)
    durations.append(120)
    print(f"  Frame {len(frames)}: Rotate azim={azim:.1f}")

# Ensure all frames same size
target_size = frames[0].size
frames = [f.resize(target_size, Image.LANCZOS) if f.size != target_size else f for f in frames]

# --- Save GIF ---
out_path = os.path.join(os.path.dirname(__file__), "demo_photos", "laplacian_sombrero.gif")
frames[0].save(
    out_path,
    save_all=True,
    append_images=frames[1:],
    duration=durations,
    loop=0,
)
print(f"\nGIF saved to: {out_path}")
print(f"Frames: {len(frames)}, size: {target_size}")
