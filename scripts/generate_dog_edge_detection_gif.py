"""Generate a GIF explaining Difference of Gaussian (DoG) edge detection."""

from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from mpl_toolkits.mplot3d import Axes3D
from scipy.ndimage import gaussian_filter
import os

# --- Load image ---
img_path = os.path.join(os.path.dirname(__file__), "demo_photos", "quinhagak_uas_ortho_2.png")
img = Image.open(img_path).convert("L")  # Grayscale
img = img.resize((250, 250), Image.LANCZOS)
arr = np.array(img, dtype=np.float64)

# Gaussian parameters
sigma1 = 1.0  # Narrow Gaussian
sigma2 = 2.0  # Wider Gaussian

# Apply Gaussian blurs
blur1 = gaussian_filter(arr, sigma=sigma1)
blur2 = gaussian_filter(arr, sigma=sigma2)

# Difference of Gaussians
dog = blur1 - blur2

# Normalize for display
dog_display = np.abs(dog)
dog_display = (dog_display / dog_display.max() * 255).astype(np.uint8)

# Create 1D Gaussian functions for visualization
x = np.linspace(-15, 15, 100)

def gaussian_1d(x, sigma):
    return np.exp(-x**2 / (2 * sigma**2)) / (sigma * np.sqrt(2 * np.pi))

g1 = gaussian_1d(x, sigma1)
g2 = gaussian_1d(x, sigma2)
dog_curve = g1 - g2

# Create 2D Gaussians for 3D visualization
def create_gaussian_2d(size=50, sigma=5.0):
    x = np.linspace(-size//2, size//2, size)
    y = np.linspace(-size//2, size//2, size)
    X, Y = np.meshgrid(x, y)
    r2 = X**2 + Y**2
    g = np.exp(-r2 / (2 * sigma**2))
    return X, Y, g

size_3d = 50
X_3d, Y_3d, G1_3d = create_gaussian_2d(size=size_3d, sigma=4.0)
_, _, G2_3d = create_gaussian_2d(size=size_3d, sigma=8.0)
DoG_3d = G1_3d - G2_3d

bg_color = "white"
text_color = "#222222"
color1 = "#3498db"  # Blue for narrow Gaussian
color2 = "#e74c3c"  # Red for wide Gaussian
dog_color = "#27ae60"  # Green for DoG

def render_phase1_frame(progress):
    """Phase 1: Show the two Gaussians."""
    fig = plt.figure(figsize=(16, 9), facecolor=bg_color)

    fig.text(0.5, 0.95, "Difference of Gaussians (DoG) Edge Detection",
             fontsize=28, fontweight='bold', color=text_color, ha='center', va='center')

    fig.text(0.5, 0.89, "Step 1: Apply two Gaussian blurs with different σ values",
             fontsize=16, color='#666666', ha='center', va='center', style='italic')

    gs = GridSpec(2, 3, figure=fig, height_ratios=[1, 0.8],
                  width_ratios=[1, 1, 1],
                  left=0.06, right=0.94, top=0.82, bottom=0.08,
                  hspace=0.30, wspace=0.15)

    # Top row: Images
    # Original
    ax_orig = fig.add_subplot(gs[0, 0])
    ax_orig.imshow(arr, cmap='gray', vmin=0, vmax=255)
    ax_orig.set_title("Original Image", fontsize=14, fontweight='bold', color=text_color, pad=10)
    ax_orig.set_xticks([])
    ax_orig.set_yticks([])

    # Blur 1 (narrow)
    ax_blur1 = fig.add_subplot(gs[0, 1])
    alpha1 = min(1.0, progress * 2)
    ax_blur1.imshow(blur1, cmap='gray', vmin=0, vmax=255, alpha=alpha1)
    ax_blur1.set_title(f"Gaussian Blur σ = {sigma1}", fontsize=14, fontweight='bold', color=color1, pad=10)
    ax_blur1.set_xticks([])
    ax_blur1.set_yticks([])
    for spine in ax_blur1.spines.values():
        spine.set_edgecolor(color1)
        spine.set_linewidth(2)

    # Blur 2 (wide)
    ax_blur2 = fig.add_subplot(gs[0, 2])
    alpha2 = min(1.0, max(0, (progress - 0.3) * 2))
    ax_blur2.imshow(blur2, cmap='gray', vmin=0, vmax=255, alpha=alpha2)
    ax_blur2.set_title(f"Gaussian Blur σ = {sigma2}", fontsize=14, fontweight='bold', color=color2, pad=10)
    ax_blur2.set_xticks([])
    ax_blur2.set_yticks([])
    for spine in ax_blur2.spines.values():
        spine.set_edgecolor(color2)
        spine.set_linewidth(2)

    # Bottom: 1D Gaussian curves
    ax_curves = fig.add_subplot(gs[1, :])

    ax_curves.fill_between(x, 0, g1, alpha=0.3 * alpha1, color=color1)
    ax_curves.plot(x, g1, color=color1, linewidth=3, label=f'Gaussian σ={sigma1} (narrow)', alpha=alpha1)

    ax_curves.fill_between(x, 0, g2, alpha=0.3 * alpha2, color=color2)
    ax_curves.plot(x, g2, color=color2, linewidth=3, label=f'Gaussian σ={sigma2} (wide)', alpha=alpha2)

    ax_curves.set_xlabel("Position", fontsize=12)
    ax_curves.set_ylabel("Weight", fontsize=12)
    ax_curves.set_title("Gaussian Kernels (1D Cross-Section)", fontsize=14, fontweight='bold', color=text_color, pad=10)
    ax_curves.legend(loc='upper right', fontsize=11)
    ax_curves.grid(True, alpha=0.3)
    ax_curves.set_xlim(-15, 15)
    ax_curves.set_ylim(0, max(g1) * 1.2)

    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    frame = Image.frombytes("RGB", (w, h), fig.canvas.tostring_rgb())
    plt.close(fig)
    return frame


def render_phase2_frame(progress):
    """Phase 2: Show the subtraction."""
    fig = plt.figure(figsize=(16, 9), facecolor=bg_color)

    fig.text(0.5, 0.95, "Difference of Gaussians (DoG) Edge Detection",
             fontsize=28, fontweight='bold', color=text_color, ha='center', va='center')

    fig.text(0.5, 0.89, "Step 2: Subtract the blurred images → DoG = G(σ₁) - G(σ₂)",
             fontsize=16, color='#666666', ha='center', va='center', style='italic')

    gs = GridSpec(2, 5, figure=fig, height_ratios=[1, 0.8],
                  width_ratios=[1, 0.15, 1, 0.15, 1],
                  left=0.04, right=0.96, top=0.82, bottom=0.08,
                  hspace=0.30, wspace=0.05)

    # Top row: Image equation
    # Blur 1
    ax_blur1 = fig.add_subplot(gs[0, 0])
    ax_blur1.imshow(blur1, cmap='gray', vmin=0, vmax=255)
    ax_blur1.set_title(f"G(σ={sigma1})", fontsize=14, fontweight='bold', color=color1, pad=10)
    ax_blur1.set_xticks([])
    ax_blur1.set_yticks([])
    for spine in ax_blur1.spines.values():
        spine.set_edgecolor(color1)
        spine.set_linewidth(2)

    # Minus sign
    ax_minus = fig.add_subplot(gs[0, 1])
    ax_minus.axis('off')
    ax_minus.text(0.5, 0.5, "−", fontsize=50, fontweight='bold', color=text_color,
                  ha='center', va='center', transform=ax_minus.transAxes)

    # Blur 2
    ax_blur2 = fig.add_subplot(gs[0, 2])
    ax_blur2.imshow(blur2, cmap='gray', vmin=0, vmax=255)
    ax_blur2.set_title(f"G(σ={sigma2})", fontsize=14, fontweight='bold', color=color2, pad=10)
    ax_blur2.set_xticks([])
    ax_blur2.set_yticks([])
    for spine in ax_blur2.spines.values():
        spine.set_edgecolor(color2)
        spine.set_linewidth(2)

    # Equals sign
    ax_eq = fig.add_subplot(gs[0, 3])
    ax_eq.axis('off')
    ax_eq.text(0.5, 0.5, "=", fontsize=50, fontweight='bold', color=text_color,
               ha='center', va='center', transform=ax_eq.transAxes)

    # DoG result (fade in)
    ax_dog = fig.add_subplot(gs[0, 4])
    ax_dog.imshow(dog_display, cmap='gray', vmin=0, vmax=255, alpha=progress)
    ax_dog.set_title("DoG (Edges!)", fontsize=14, fontweight='bold', color=dog_color, pad=10)
    ax_dog.set_xticks([])
    ax_dog.set_yticks([])
    for spine in ax_dog.spines.values():
        spine.set_edgecolor(dog_color)
        spine.set_linewidth(3)

    # Bottom: Show the DoG curve forming
    ax_curves = fig.add_subplot(gs[1, :])

    # Show both Gaussians faded
    ax_curves.fill_between(x, 0, g1, alpha=0.2, color=color1)
    ax_curves.plot(x, g1, color=color1, linewidth=2, alpha=0.5, linestyle='--', label=f'G(σ={sigma1})')

    ax_curves.fill_between(x, 0, g2, alpha=0.2, color=color2)
    ax_curves.plot(x, g2, color=color2, linewidth=2, alpha=0.5, linestyle='--', label=f'G(σ={sigma2})')

    # DoG curve (fade in)
    ax_curves.fill_between(x, 0, dog_curve, where=(dog_curve >= 0), alpha=0.4 * progress, color=dog_color)
    ax_curves.fill_between(x, 0, dog_curve, where=(dog_curve < 0), alpha=0.4 * progress, color='#e74c3c')
    ax_curves.plot(x, dog_curve, color=dog_color, linewidth=4, alpha=progress, label='DoG = G(σ₁) - G(σ₂)')
    ax_curves.axhline(y=0, color='#999999', linewidth=1)

    ax_curves.set_xlabel("Position", fontsize=12)
    ax_curves.set_ylabel("Weight", fontsize=12)
    ax_curves.set_title("Difference of Gaussians Creates a 'Sombrero' Shape!", fontsize=14,
                        fontweight='bold', color=text_color, pad=10)
    ax_curves.legend(loc='upper right', fontsize=11)
    ax_curves.grid(True, alpha=0.3)
    ax_curves.set_xlim(-15, 15)

    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    frame = Image.frombytes("RGB", (w, h), fig.canvas.tostring_rgb())
    plt.close(fig)
    return frame


def render_phase3_frame(azim, progress):
    """Phase 3: Show 3D DoG surface."""
    fig = plt.figure(figsize=(16, 9), facecolor=bg_color)

    fig.text(0.5, 0.95, "Difference of Gaussians (DoG) Edge Detection",
             fontsize=28, fontweight='bold', color=text_color, ha='center', va='center')

    fig.text(0.5, 0.89, "The DoG approximates the Laplacian of Gaussian (LoG) 'Sombrero'!",
             fontsize=16, color='#666666', ha='center', va='center', style='italic')

    gs = GridSpec(1, 2, figure=fig, width_ratios=[1, 1],
                  left=0.05, right=0.95, top=0.82, bottom=0.12,
                  wspace=0.15)

    # Left: 3D DoG surface
    ax_3d = fig.add_subplot(gs[0, 0], projection='3d')

    surf = ax_3d.plot_surface(X_3d, Y_3d, DoG_3d, cmap='RdBu_r',
                               edgecolor='none', alpha=0.95, antialiased=True)

    ax_3d.set_xlabel('X', fontsize=11, labelpad=8)
    ax_3d.set_ylabel('Y', fontsize=11, labelpad=8)
    ax_3d.set_zlabel('Value', fontsize=11, labelpad=8)
    ax_3d.set_title("DoG in 3D\n(Sombrero Shape)", fontsize=14, fontweight='bold',
                    color=dog_color, pad=10)

    ax_3d.view_init(elev=25, azim=azim)
    ax_3d.set_box_aspect(None, zoom=1.1)

    # Right: Result comparison
    ax_result = fig.add_subplot(gs[0, 1])

    # Show the edge detection result
    ax_result.imshow(dog_display, cmap='gray', vmin=0, vmax=255)
    ax_result.set_title("Detected Edges", fontsize=14, fontweight='bold', color=dog_color, pad=10)
    ax_result.set_xticks([])
    ax_result.set_yticks([])
    for spine in ax_result.spines.values():
        spine.set_edgecolor(dog_color)
        spine.set_linewidth(3)

    # Add explanation box
    explain_text = """WHY DoG WORKS:

• Narrow Gaussian: preserves edges
• Wide Gaussian: blurs edges away
• Subtraction: reveals the edges!

DoG ≈ Laplacian of Gaussian
but faster to compute!"""

    fig.text(0.5, 0.12, explain_text, fontsize=13, color=text_color,
             ha='center', va='center', fontweight='bold',
             bbox=dict(boxstyle='round,pad=0.5', facecolor='#eafaf1',
                      edgecolor=dog_color, linewidth=2))

    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    frame = Image.frombytes("RGB", (w, h), fig.canvas.tostring_rgb())
    plt.close(fig)
    return frame


# --- Build frames ---
frames = []
durations = []

print("Phase 1: Showing two Gaussians...")
num_phase1 = 25
for i in range(num_phase1):
    progress = i / (num_phase1 - 1)
    frame = render_phase1_frame(progress)
    frames.append(frame)
    durations.append(120)
    print(f"  Frame {len(frames)}: Phase 1 progress={progress:.2f}")

# Hold
for i in range(10):
    frame = render_phase1_frame(1.0)
    frames.append(frame)
    durations.append(150)
    print(f"  Frame {len(frames)}: Hold phase 1")

print("Phase 2: Subtraction...")
num_phase2 = 25
for i in range(num_phase2):
    progress = i / (num_phase2 - 1)
    frame = render_phase2_frame(progress)
    frames.append(frame)
    durations.append(120)
    print(f"  Frame {len(frames)}: Phase 2 progress={progress:.2f}")

# Hold
for i in range(15):
    frame = render_phase2_frame(1.0)
    frames.append(frame)
    durations.append(150)
    print(f"  Frame {len(frames)}: Hold phase 2")

print("Phase 3: 3D visualization with rotation...")
num_phase3 = 60
for i in range(num_phase3):
    progress = i / (num_phase3 - 1)
    azim = -60 + progress * 360
    frame = render_phase3_frame(azim, progress)
    frames.append(frame)
    durations.append(120)
    print(f"  Frame {len(frames)}: Phase 3 azim={azim:.1f}")

# Ensure all frames same size
target_size = frames[0].size
frames = [f.resize(target_size, Image.LANCZOS) if f.size != target_size else f for f in frames]

# --- Save GIF ---
out_path = os.path.join(os.path.dirname(__file__), "demo_photos", "dog_edge_detection.gif")
frames[0].save(
    out_path,
    save_all=True,
    append_images=frames[1:],
    duration=durations,
    loop=0,
)
print(f"\nGIF saved to: {out_path}")
print(f"Frames: {len(frames)}, size: {target_size}")
