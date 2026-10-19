"""Generate a slide explaining gradient operators used in Harris corner detection."""

from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import os

# --- Colors ---
bg_color = "white"
text_color = "#222222"
sobel_color = "#e74c3c"
prewitt_color = "#3498db"
scharr_color = "#27ae60"

def generate_slide_gif(render_func, out_name, fade_frames=15, hold_frames=20):
    """Generate a single slide GIF."""
    frames = []
    durations = []

    for i in range(fade_frames):
        progress = i / (fade_frames - 1)
        frame = render_func(progress)
        frames.append(frame)
        durations.append(80)

    for _ in range(hold_frames):
        frame = render_func(1.0)
        frames.append(frame)
        durations.append(150)

    target_size = frames[0].size
    frames = [f.resize(target_size, Image.LANCZOS) if f.size != target_size else f for f in frames]

    out_path = os.path.join(os.path.dirname(__file__), "demo_photos", out_name)
    frames[0].save(
        out_path,
        save_all=True,
        append_images=frames[1:],
        duration=durations,
        loop=0,
    )
    print(f"  Saved: {out_name}")
    return out_path

def draw_kernel(ax, kernel, title, color, x_offset=0, y_offset=0):
    """Draw a 3x3 kernel matrix."""
    ax.set_xlim(-0.5 + x_offset, 2.5 + x_offset)
    ax.set_ylim(-0.5 + y_offset, 2.5 + y_offset)
    ax.set_aspect('equal')
    ax.axis('off')

    # Draw grid
    for i in range(4):
        ax.axhline(y=i - 0.5 + y_offset, color='gray', linewidth=1, alpha=0.5)
        ax.axvline(x=i - 0.5 + x_offset, color='gray', linewidth=1, alpha=0.5)

    # Draw values
    for i in range(3):
        for j in range(3):
            val = kernel[i, j]
            if val != 0:
                fontweight = 'bold'
                text_color_cell = color
            else:
                fontweight = 'normal'
                text_color_cell = 'gray'

            # Format the value
            if isinstance(val, float):
                if val == int(val):
                    text = str(int(val))
                else:
                    text = f"{val:.0f}" if abs(val) >= 1 else f"{val:.1f}"
            else:
                text = str(val)

            ax.text(j + x_offset, 2 - i + y_offset, text,
                   fontsize=14, fontweight=fontweight, color=text_color_cell,
                   ha='center', va='center')

    ax.set_title(title, fontsize=12, fontweight='bold', color=color, pad=8)

def render_gradient_operators_slide(progress):
    """Show different gradient operators."""
    fig = plt.figure(figsize=(16, 9), facecolor=bg_color)

    fig.text(0.5, 0.94, "Computing Gradients: Sobel and Alternatives",
             fontsize=32, fontweight='bold', color=text_color, ha='center')

    fig.text(0.5, 0.87, "Different kernels can be used to compute Ix and Iy",
             fontsize=16, color='#666666', ha='center', style='italic')

    # Define kernels
    sobel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
    sobel_y = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]])

    prewitt_x = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]])
    prewitt_y = np.array([[-1, -1, -1], [0, 0, 0], [1, 1, 1]])

    scharr_x = np.array([[-3, 0, 3], [-10, 0, 10], [-3, 0, 3]])
    scharr_y = np.array([[-3, -10, -3], [0, 0, 0], [3, 10, 3]])

    # SOBEL Section
    if progress > 0.1:
        alpha = min(1.0, (progress - 0.1) * 3)

        # Sobel header
        fig.text(0.18, 0.78, "SOBEL", fontsize=20, fontweight='bold',
                color=sobel_color, ha='center', alpha=alpha)
        fig.text(0.18, 0.73, "(Most Common)", fontsize=12, color=sobel_color,
                ha='center', style='italic', alpha=alpha)

        ax1 = fig.add_axes([0.05, 0.45, 0.12, 0.22])
        draw_kernel(ax1, sobel_x, "Sobel X (Ix)", sobel_color)

        ax2 = fig.add_axes([0.19, 0.45, 0.12, 0.22])
        draw_kernel(ax2, sobel_y, "Sobel Y (Iy)", sobel_color)

        # Description
        fig.text(0.18, 0.38, "Includes smoothing\nGood noise reduction",
                fontsize=11, color=text_color, ha='center',
                linespacing=1.3, alpha=alpha)

    # PREWITT Section
    if progress > 0.35:
        alpha = min(1.0, (progress - 0.35) * 3)

        fig.text(0.50, 0.78, "PREWITT", fontsize=20, fontweight='bold',
                color=prewitt_color, ha='center', alpha=alpha)
        fig.text(0.50, 0.73, "(Simpler)", fontsize=12, color=prewitt_color,
                ha='center', style='italic', alpha=alpha)

        ax3 = fig.add_axes([0.37, 0.45, 0.12, 0.22])
        draw_kernel(ax3, prewitt_x, "Prewitt X", prewitt_color)

        ax4 = fig.add_axes([0.51, 0.45, 0.12, 0.22])
        draw_kernel(ax4, prewitt_y, "Prewitt Y", prewitt_color)

        fig.text(0.50, 0.38, "Equal weights\nFaster computation",
                fontsize=11, color=text_color, ha='center',
                linespacing=1.3, alpha=alpha)

    # SCHARR Section
    if progress > 0.55:
        alpha = min(1.0, (progress - 0.55) * 3)

        fig.text(0.82, 0.78, "SCHARR", fontsize=20, fontweight='bold',
                color=scharr_color, ha='center', alpha=alpha)
        fig.text(0.82, 0.73, "(Most Accurate)", fontsize=12, color=scharr_color,
                ha='center', style='italic', alpha=alpha)

        ax5 = fig.add_axes([0.69, 0.45, 0.12, 0.22])
        draw_kernel(ax5, scharr_x, "Scharr X", scharr_color)

        ax6 = fig.add_axes([0.83, 0.45, 0.12, 0.22])
        draw_kernel(ax6, scharr_y, "Scharr Y", scharr_color)

        fig.text(0.82, 0.38, "Better rotational\nsymmetry",
                fontsize=11, color=text_color, ha='center',
                linespacing=1.3, alpha=alpha)

    # Comparison table
    if progress > 0.7:
        alpha = min(1.0, (progress - 0.7) * 3)

        # Table header
        fig.text(0.50, 0.28, "Comparison", fontsize=16, fontweight='bold',
                color=text_color, ha='center', alpha=alpha)

        # Draw comparison
        comparisons = [
            ("Speed:", "Medium", "Fast", "Medium"),
            ("Noise Handling:", "Good", "Fair", "Good"),
            ("Accuracy:", "Good", "Fair", "Best"),
            ("Use Case:", "General purpose", "Speed critical", "Precision needed"),
        ]

        # Column headers
        fig.text(0.35, 0.22, "Sobel", fontsize=12, fontweight='bold',
                color=sobel_color, ha='center', alpha=alpha)
        fig.text(0.50, 0.22, "Prewitt", fontsize=12, fontweight='bold',
                color=prewitt_color, ha='center', alpha=alpha)
        fig.text(0.65, 0.22, "Scharr", fontsize=12, fontweight='bold',
                color=scharr_color, ha='center', alpha=alpha)

        for i, (label, sobel_val, prewitt_val, scharr_val) in enumerate(comparisons):
            y = 0.18 - i * 0.04
            fig.text(0.18, y, label, fontsize=11, color=text_color,
                    ha='left', alpha=alpha)
            fig.text(0.35, y, sobel_val, fontsize=11, color=sobel_color,
                    ha='center', alpha=alpha)
            fig.text(0.50, y, prewitt_val, fontsize=11, color=prewitt_color,
                    ha='center', alpha=alpha)
            fig.text(0.65, y, scharr_val, fontsize=11, color=scharr_color,
                    ha='center', alpha=alpha)

    # Bottom note
    if progress > 0.85:
        alpha = min(1.0, (progress - 0.85) * 6)
        fig.text(0.50, 0.04, "All three compute the same thing: rate of intensity change in X and Y directions",
                fontsize=14, fontweight='bold', color=text_color, ha='center', alpha=alpha)

    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    frame = Image.frombytes("RGB", (w, h), fig.canvas.tostring_rgb())
    plt.close(fig)
    return frame

# Generate the slide
print("Generating gradient operators slide...")
generate_slide_gif(render_gradient_operators_slide, "harris_slide03b_gradient_operators.gif",
                   fade_frames=25, hold_frames=25)
print("Done!")
