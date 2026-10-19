"""Generate a GIF demonstrating the associative property of kernel convolution."""

from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.gridspec import GridSpec
import os

# --- Load image ---
img_path = os.path.join(os.path.dirname(__file__), "demo_photos", "Buoy #2 Patrick SOFAR Deployment.JPG")
img = Image.open(img_path).convert("RGB")

# Crop to show the buoy area
img = img.crop((2800, 800, 4800, 2800))
display_size = (200, 200)
img = img.resize(display_size, Image.LANCZOS)
arr = np.array(img, dtype=np.float64)
gray = np.mean(arr, axis=2)

# Define the component kernels
identity_kernel = np.array([
    [0, 0, 0],
    [0, 1, 0],
    [0, 0, 0]
], dtype=np.float64)

laplacian_kernel = np.array([
    [0, -1,  0],
    [-1, 4, -1],
    [0, -1,  0]
], dtype=np.float64)

# Combined kernel (Identity + Laplacian = Sharpen)
sharpen_kernel = identity_kernel + laplacian_kernel
# This equals:
# [0, -1,  0]
# [-1, 5, -1]
# [0, -1,  0]

# Apply kernel function
def apply_kernel(image, kernel):
    """Apply kernel to entire image."""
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

# Pre-compute results
identity_result = apply_kernel(gray, identity_kernel)
laplacian_result = apply_kernel(gray, laplacian_kernel)
sharpen_result = apply_kernel(gray, sharpen_kernel)
combined_result = identity_result + laplacian_result  # Should equal sharpen_result

# Normalize for display
gray_display = gray.astype(np.uint8)
identity_display = np.clip(identity_result, 0, 255).astype(np.uint8)
laplacian_display = np.clip(laplacian_result + 128, 0, 255).astype(np.uint8)  # Center around 128
sharpen_display = np.clip(sharpen_result, 0, 255).astype(np.uint8)
combined_display = np.clip(combined_result, 0, 255).astype(np.uint8)

bg_color = "white"
text_color = "#222222"

# Colors for each kernel
identity_color = "#3498db"  # Blue
laplacian_color = "#e74c3c"  # Red
sharpen_color = "#27ae60"   # Green
equals_color = "#9b59b6"    # Purple

def draw_kernel(ax, kernel, title, color, show_values=True):
    """Draw a kernel visualization."""
    kernel_colors = np.zeros((3, 3, 3))
    for i in range(3):
        for j in range(3):
            if kernel[i, j] > 0:
                # Positive - use the kernel's color
                intensity = min(abs(kernel[i, j]) / max(abs(kernel).max(), 1), 1)
                if color == identity_color:
                    kernel_colors[i, j] = [0.20, 0.60, 0.85]
                elif color == laplacian_color:
                    kernel_colors[i, j] = [0.91, 0.30, 0.24]
                else:
                    kernel_colors[i, j] = [0.15, 0.68, 0.38]
            elif kernel[i, j] < 0:
                kernel_colors[i, j] = [0.91, 0.30, 0.24]  # Red for negative
            else:
                kernel_colors[i, j] = [0.85, 0.85, 0.85]  # Gray for zero

    ax.imshow(kernel_colors)
    ax.set_title(title, fontsize=12, fontweight='bold', color=color, pad=8)

    if show_values:
        for i in range(3):
            for j in range(3):
                val = int(kernel[i, j])
                kern_text_color = '#333333' if val == 0 else 'white'
                ax.text(j, i, f'{val:+d}' if val != 0 else '0',
                       ha='center', va='center',
                       fontsize=14, color=kern_text_color, fontweight='bold')

    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_edgecolor(color)
        spine.set_linewidth(2)


def render_frame(phase, progress=0):
    """
    Render a frame for different phases of the animation.

    Phases:
    0: Show the problem - we want to sharpen
    1: Introduce Identity kernel
    2: Introduce Laplacian kernel
    3: Show addition of kernels
    4: Show the combined kernel equals sharpen kernel
    5: Prove equivalence with images
    6: Final summary
    """
    fig = plt.figure(figsize=(16, 9), facecolor=bg_color)

    if phase == 0:
        # Title: The Associative Property of Convolution
        gs = GridSpec(3, 1, figure=fig, height_ratios=[0.2, 0.6, 0.2],
                      left=0.1, right=0.9, top=0.9, bottom=0.1)

        ax_title = fig.add_subplot(gs[0])
        ax_title.axis('off')
        ax_title.text(0.5, 0.5, "The Associative Property of Convolution Kernels",
                     fontsize=28, fontweight='bold', color=text_color,
                     ha='center', va='center')

        ax_main = fig.add_subplot(gs[1])
        ax_main.axis('off')
        ax_main.text(0.5, 0.7, "Complex kernels can be built from simpler ones!",
                    fontsize=20, color='#666666', ha='center', va='center', style='italic')
        ax_main.text(0.5, 0.4, r"If we convolve with kernel $\mathbf{A + B}$, it's the same as:",
                    fontsize=18, color=text_color, ha='center', va='center')
        ax_main.text(0.5, 0.2, r"Convolving with $\mathbf{A}$, convolving with $\mathbf{B}$, then adding results",
                    fontsize=18, color=text_color, ha='center', va='center')

        ax_formula = fig.add_subplot(gs[2])
        ax_formula.axis('off')
        ax_formula.text(0.5, 0.5, r"$I * (A + B) = (I * A) + (I * B)$",
                       fontsize=24, color=sharpen_color, ha='center', va='center',
                       fontweight='bold')

    elif phase == 1:
        # Show Identity Kernel
        gs = GridSpec(2, 3, figure=fig, height_ratios=[0.15, 0.85],
                      width_ratios=[0.3, 0.4, 0.3],
                      left=0.05, right=0.95, top=0.92, bottom=0.08, hspace=0.2)

        ax_title = fig.add_subplot(gs[0, :])
        ax_title.axis('off')
        ax_title.text(0.5, 0.5, "Step 1: The Identity Kernel",
                     fontsize=24, fontweight='bold', color=identity_color, ha='center', va='center')

        # Kernel
        ax_kernel = fig.add_subplot(gs[1, 0])
        draw_kernel(ax_kernel, identity_kernel, "Identity Kernel", identity_color)

        # Arrow
        ax_arrow = fig.add_subplot(gs[1, 1])
        ax_arrow.axis('off')
        ax_arrow.annotate('', xy=(0.8, 0.5), xytext=(0.2, 0.5),
                         arrowprops=dict(arrowstyle='->', color=identity_color, lw=3))
        ax_arrow.text(0.5, 0.7, "Convolve", fontsize=14, ha='center', va='center', color='#666666')
        ax_arrow.text(0.5, 0.3, "Returns original\n(no change)", fontsize=12, ha='center', va='center',
                     color=identity_color, style='italic')

        # Result
        ax_result = fig.add_subplot(gs[1, 2])
        ax_result.imshow(identity_display, cmap='gray')
        ax_result.set_title("Result: Original Image", fontsize=12, fontweight='bold', color=identity_color)
        ax_result.set_xticks([])
        ax_result.set_yticks([])
        for spine in ax_result.spines.values():
            spine.set_edgecolor(identity_color)
            spine.set_linewidth(2)

    elif phase == 2:
        # Show Laplacian Kernel
        gs = GridSpec(2, 3, figure=fig, height_ratios=[0.15, 0.85],
                      width_ratios=[0.3, 0.4, 0.3],
                      left=0.05, right=0.95, top=0.92, bottom=0.08, hspace=0.2)

        ax_title = fig.add_subplot(gs[0, :])
        ax_title.axis('off')
        ax_title.text(0.5, 0.5, "Step 2: The Laplacian (Edge Detection) Kernel",
                     fontsize=24, fontweight='bold', color=laplacian_color, ha='center', va='center')

        # Kernel
        ax_kernel = fig.add_subplot(gs[1, 0])
        draw_kernel(ax_kernel, laplacian_kernel, "Laplacian Kernel", laplacian_color)

        # Arrow
        ax_arrow = fig.add_subplot(gs[1, 1])
        ax_arrow.axis('off')
        ax_arrow.annotate('', xy=(0.8, 0.5), xytext=(0.2, 0.5),
                         arrowprops=dict(arrowstyle='->', color=laplacian_color, lw=3))
        ax_arrow.text(0.5, 0.7, "Convolve", fontsize=14, ha='center', va='center', color='#666666')
        ax_arrow.text(0.5, 0.3, "Extracts edges\n(details)", fontsize=12, ha='center', va='center',
                     color=laplacian_color, style='italic')

        # Result
        ax_result = fig.add_subplot(gs[1, 2])
        ax_result.imshow(laplacian_display, cmap='gray')
        ax_result.set_title("Result: Edge Details", fontsize=12, fontweight='bold', color=laplacian_color)
        ax_result.set_xticks([])
        ax_result.set_yticks([])
        for spine in ax_result.spines.values():
            spine.set_edgecolor(laplacian_color)
            spine.set_linewidth(2)

    elif phase == 3:
        # Show kernel addition
        gs = GridSpec(2, 5, figure=fig, height_ratios=[0.18, 0.82],
                      width_ratios=[0.22, 0.08, 0.22, 0.08, 0.22],
                      left=0.05, right=0.95, top=0.92, bottom=0.15, hspace=0.15)

        ax_title = fig.add_subplot(gs[0, :])
        ax_title.axis('off')
        ax_title.text(0.5, 0.5, "Step 3: Add the Kernels Together",
                     fontsize=24, fontweight='bold', color=text_color, ha='center', va='center')

        # Identity kernel
        ax_id = fig.add_subplot(gs[1, 0])
        draw_kernel(ax_id, identity_kernel, "Identity", identity_color)

        # Plus sign
        ax_plus = fig.add_subplot(gs[1, 1])
        ax_plus.axis('off')
        ax_plus.text(0.5, 0.5, "+", fontsize=48, fontweight='bold', color=sharpen_color,
                    ha='center', va='center')

        # Laplacian kernel
        ax_lap = fig.add_subplot(gs[1, 2])
        draw_kernel(ax_lap, laplacian_kernel, "Laplacian", laplacian_color)

        # Equals sign
        ax_eq = fig.add_subplot(gs[1, 3])
        ax_eq.axis('off')
        ax_eq.text(0.5, 0.5, "=", fontsize=48, fontweight='bold', color=sharpen_color,
                  ha='center', va='center')

        # Sharpen kernel
        ax_sharp = fig.add_subplot(gs[1, 4])
        draw_kernel(ax_sharp, sharpen_kernel, "Sharpen!", sharpen_color)

        # Formula at bottom
        fig.text(0.5, 0.06, "Element-wise addition: each cell is summed",
                fontsize=14, color='#666666', ha='center', style='italic')
        fig.text(0.5, 0.02, r"$[0,0,1,0,0] + [0,-1,4,-1,0] = [0,-1,5,-1,0]$  (center row example)",
                fontsize=12, color=text_color, ha='center', fontfamily='monospace')

    elif phase == 4:
        # Show the equivalence proof with images
        gs = GridSpec(3, 5, figure=fig, height_ratios=[0.12, 0.44, 0.44],
                      width_ratios=[0.22, 0.06, 0.22, 0.06, 0.22],
                      left=0.05, right=0.95, top=0.95, bottom=0.05, hspace=0.15, wspace=0.05)

        ax_title = fig.add_subplot(gs[0, :])
        ax_title.axis('off')
        ax_title.text(0.5, 0.5, "Step 4: Proving the Associative Property",
                     fontsize=22, fontweight='bold', color=text_color, ha='center', va='center')

        # Row 1: Method A - Apply combined kernel directly
        ax_label1 = fig.add_subplot(gs[1, 0])
        ax_label1.axis('off')
        ax_label1.text(0.5, 0.85, "Method A:", fontsize=14, fontweight='bold', color=sharpen_color, ha='center')
        ax_label1.text(0.5, 0.65, "Apply Sharpen\nKernel Directly", fontsize=11, color='#666666', ha='center')
        # Show small kernel
        kernel_inset = fig.add_axes([0.08, 0.48, 0.12, 0.15])
        draw_kernel(kernel_inset, sharpen_kernel, "", sharpen_color, show_values=False)

        ax_arrow1 = fig.add_subplot(gs[1, 1])
        ax_arrow1.axis('off')
        ax_arrow1.annotate('', xy=(0.9, 0.5), xytext=(0.1, 0.5),
                          arrowprops=dict(arrowstyle='->', color=sharpen_color, lw=2))

        ax_result1 = fig.add_subplot(gs[1, 2])
        ax_result1.imshow(sharpen_display, cmap='gray')
        ax_result1.set_title("Sharpened (Direct)", fontsize=11, fontweight='bold', color=sharpen_color)
        ax_result1.set_xticks([])
        ax_result1.set_yticks([])
        for spine in ax_result1.spines.values():
            spine.set_edgecolor(sharpen_color)
            spine.set_linewidth(2)

        # Equals in middle
        ax_eq_mid = fig.add_subplot(gs[1, 3])
        ax_eq_mid.axis('off')
        ax_eq_mid.text(0.5, 0.5, "=", fontsize=36, fontweight='bold', color=equals_color,
                      ha='center', va='center')

        # Same result label
        ax_same = fig.add_subplot(gs[1, 4])
        ax_same.axis('off')
        ax_same.text(0.5, 0.5, "SAME\nRESULT!", fontsize=20, fontweight='bold', color=equals_color,
                    ha='center', va='center')

        # Row 2: Method B - Apply separately and add
        ax_label2 = fig.add_subplot(gs[2, 0])
        ax_label2.imshow(identity_display, cmap='gray')
        ax_label2.set_title("Identity Result", fontsize=10, color=identity_color)
        ax_label2.set_xticks([])
        ax_label2.set_yticks([])
        for spine in ax_label2.spines.values():
            spine.set_edgecolor(identity_color)
            spine.set_linewidth(2)

        ax_plus2 = fig.add_subplot(gs[2, 1])
        ax_plus2.axis('off')
        ax_plus2.text(0.5, 0.5, "+", fontsize=36, fontweight='bold', color=sharpen_color,
                     ha='center', va='center')

        ax_lap2 = fig.add_subplot(gs[2, 2])
        ax_lap2.imshow(laplacian_display, cmap='gray')
        ax_lap2.set_title("Laplacian Result", fontsize=10, color=laplacian_color)
        ax_lap2.set_xticks([])
        ax_lap2.set_yticks([])
        for spine in ax_lap2.spines.values():
            spine.set_edgecolor(laplacian_color)
            spine.set_linewidth(2)

        ax_eq2 = fig.add_subplot(gs[2, 3])
        ax_eq2.axis('off')
        ax_eq2.text(0.5, 0.5, "=", fontsize=36, fontweight='bold', color=sharpen_color,
                   ha='center', va='center')

        ax_result2 = fig.add_subplot(gs[2, 4])
        ax_result2.imshow(combined_display, cmap='gray')
        ax_result2.set_title("Combined Result", fontsize=10, fontweight='bold', color=sharpen_color)
        ax_result2.set_xticks([])
        ax_result2.set_yticks([])
        for spine in ax_result2.spines.values():
            spine.set_edgecolor(sharpen_color)
            spine.set_linewidth(2)

        fig.text(0.08, 0.22, "Method B:", fontsize=14, fontweight='bold', color='#666666')
        fig.text(0.08, 0.18, "Apply separately, then add", fontsize=11, color='#666666')

    elif phase == 5:
        # Summary / Key Takeaway
        gs = GridSpec(3, 1, figure=fig, height_ratios=[0.2, 0.5, 0.3],
                      left=0.1, right=0.9, top=0.9, bottom=0.1)

        ax_title = fig.add_subplot(gs[0])
        ax_title.axis('off')
        ax_title.text(0.5, 0.5, "Key Takeaway: Kernel Composition",
                     fontsize=26, fontweight='bold', color=sharpen_color, ha='center', va='center')

        ax_main = fig.add_subplot(gs[1])
        ax_main.axis('off')
        ax_main.text(0.5, 0.85, "Many complex kernels are built from simpler components:",
                    fontsize=16, color=text_color, ha='center', va='top')

        examples = [
            ("Sharpen", "=", "Identity", "+", "Laplacian"),
            ("Emboss", "=", "Identity", "+", "Directional Edge"),
            ("Unsharp Mask", "=", "Original", "+", "α × (Original - Blur)"),
        ]

        y_pos = 0.65
        for name, eq, comp1, plus, comp2 in examples:
            ax_main.text(0.15, y_pos, f"{name}", fontsize=14, fontweight='bold',
                        color=sharpen_color, ha='left', va='center')
            ax_main.text(0.35, y_pos, f"{eq}", fontsize=14, color=text_color, ha='center', va='center')
            ax_main.text(0.45, y_pos, f"{comp1}", fontsize=14, color=identity_color, ha='left', va='center')
            ax_main.text(0.62, y_pos, f"{plus}", fontsize=14, color=text_color, ha='center', va='center')
            ax_main.text(0.68, y_pos, f"{comp2}", fontsize=14, color=laplacian_color, ha='left', va='center')
            y_pos -= 0.15

        ax_formula = fig.add_subplot(gs[2])
        ax_formula.axis('off')
        ax_formula.text(0.5, 0.7, "This means you can:",
                       fontsize=14, color='#666666', ha='center', va='center')
        ax_formula.text(0.5, 0.4, "• Understand complex filters by breaking them down",
                       fontsize=13, color=text_color, ha='center', va='center')
        ax_formula.text(0.5, 0.15, "• Build new filters by combining simple ones",
                       fontsize=13, color=text_color, ha='center', va='center')

    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    frame = Image.frombytes("RGB", (w, h), fig.canvas.tostring_rgb())
    plt.close(fig)
    return frame


# --- Build frames ---
frames = []
durations = []

print("Generating frames...")

# Phase 0: Introduction
print("  Phase 0: Introduction")
frames.append(render_frame(0))
durations.append(4000)

# Phase 1: Identity kernel
print("  Phase 1: Identity kernel")
frames.append(render_frame(1))
durations.append(4000)

# Phase 2: Laplacian kernel
print("  Phase 2: Laplacian kernel")
frames.append(render_frame(2))
durations.append(4000)

# Phase 3: Kernel addition
print("  Phase 3: Kernel addition")
frames.append(render_frame(3))
durations.append(5000)

# Phase 4: Proof with images
print("  Phase 4: Proof with images")
frames.append(render_frame(4))
durations.append(6000)

# Phase 5: Summary
print("  Phase 5: Summary")
frames.append(render_frame(5))
durations.append(5000)

# Ensure all frames are the same size
target_size = frames[0].size
frames = [f.resize(target_size, Image.LANCZOS) if f.size != target_size else f for f in frames]

# --- Save GIF ---
out_path = os.path.join(os.path.dirname(__file__), "demo_photos", "kernel_associative_demo.gif")
frames[0].save(
    out_path,
    save_all=True,
    append_images=frames[1:],
    duration=durations,
    loop=0,
)
print(f"\nGIF saved to: {out_path}")
print(f"Frames: {len(frames)}, size: {target_size}")
