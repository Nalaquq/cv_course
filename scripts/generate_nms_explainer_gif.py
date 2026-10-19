"""Generate a detailed GIF explaining Non-Maximum Suppression (NMS)."""

from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Rectangle, FancyArrowPatch, Circle
from scipy.ndimage import gaussian_filter
import os

bg_color = "white"
text_color = "#222222"
accent_color = "#f39c12"  # Orange
keep_color = "#27ae60"    # Green
suppress_color = "#e74c3c"  # Red

# --- Load image for edge detection example ---
img_path = os.path.join(os.path.dirname(__file__), "demo_photos", "quinhagak_uas_ortho_2.png")
img = Image.open(img_path).convert("L")
img = img.resize((200, 200), Image.LANCZOS)
arr = np.array(img, dtype=np.float64)

# Compute gradient magnitude (before NMS)
def apply_kernel(image, kernel):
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

sobel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float64)
sobel_y = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float64)

blurred = gaussian_filter(arr, sigma=1.4)
gx = apply_kernel(blurred, sobel_x)
gy = apply_kernel(blurred, sobel_y)
magnitude = np.sqrt(gx**2 + gy**2)
direction = np.arctan2(gy, gx) * 180 / np.pi

# NMS result
def non_max_suppression(mag, angle):
    h, w = mag.shape
    output = np.zeros_like(mag)
    angle = angle % 180
    for i in range(1, h-1):
        for j in range(1, w-1):
            q, r = 255, 255
            if (0 <= angle[i,j] < 22.5) or (157.5 <= angle[i,j] <= 180):
                q, r = mag[i, j+1], mag[i, j-1]
            elif 22.5 <= angle[i,j] < 67.5:
                q, r = mag[i+1, j-1], mag[i-1, j+1]
            elif 67.5 <= angle[i,j] < 112.5:
                q, r = mag[i+1, j], mag[i-1, j]
            elif 112.5 <= angle[i,j] < 157.5:
                q, r = mag[i-1, j-1], mag[i+1, j+1]
            if mag[i,j] >= q and mag[i,j] >= r:
                output[i,j] = mag[i,j]
    return output

nms_result = non_max_suppression(magnitude, direction)
mag_display = (magnitude / magnitude.max() * 255).astype(np.uint8)
nms_display = (nms_result / nms_result.max() * 255).astype(np.uint8) if nms_result.max() > 0 else nms_result.astype(np.uint8)


def render_intro_frame():
    """Introduction: What is NMS?"""
    fig = plt.figure(figsize=(16, 9), facecolor=bg_color)

    fig.text(0.5, 0.88, "Non-Maximum Suppression (NMS)",
             fontsize=36, fontweight='bold', color=accent_color, ha='center', va='center')

    fig.text(0.5, 0.78, "A Critical Step in Edge Detection AND Deep Learning",
             fontsize=18, color='#666666', ha='center', va='center', style='italic')

    # Main concept box
    concept_text = """
    THE CORE IDEA:

    When you have multiple "responses" in a local neighborhood,
    keep only the MAXIMUM and suppress (remove) the rest.

    "If you're not the best in your neighborhood, you're out!"
    """

    fig.text(0.5, 0.52, concept_text, fontsize=18, color=text_color,
             ha='center', va='center', linespacing=1.8, fontweight='bold',
             bbox=dict(boxstyle='round,pad=0.8', facecolor='#fef9e7',
                      edgecolor=accent_color, linewidth=3))

    # Two applications
    fig.text(0.28, 0.22, "In Edge Detection:", fontsize=16, fontweight='bold',
             color=accent_color, ha='center')
    fig.text(0.28, 0.14, "Thin thick edges to\n1-pixel wide lines", fontsize=14,
             color=text_color, ha='center', linespacing=1.4)

    fig.text(0.72, 0.22, "In Deep Learning:", fontsize=16, fontweight='bold',
             color=accent_color, ha='center')
    fig.text(0.72, 0.14, "Remove redundant\nbounding boxes", fontsize=14,
             color=text_color, ha='center', linespacing=1.4)

    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    frame = Image.frombytes("RGB", (w, h), fig.canvas.tostring_rgb())
    plt.close(fig)
    return frame


def render_1d_example_frame(step):
    """Show 1D example of NMS."""
    fig = plt.figure(figsize=(16, 9), facecolor=bg_color)

    fig.text(0.5, 0.94, "NMS: A Simple 1D Example",
             fontsize=28, fontweight='bold', color=accent_color, ha='center', va='center')

    fig.text(0.5, 0.88, "Finding local maxima along a signal",
             fontsize=16, color='#666666', ha='center', va='center', style='italic')

    # Create a sample signal with peaks
    x = np.linspace(0, 10, 100)
    signal = 2 * np.exp(-((x-2)**2)/0.5) + 3 * np.exp(-((x-5)**2)/0.8) + 1.5 * np.exp(-((x-8)**2)/0.4)
    signal += 0.3 * np.sin(x * 3)  # Add some noise

    ax = fig.add_axes([0.1, 0.25, 0.8, 0.55])

    # Plot signal
    ax.fill_between(x, 0, signal, alpha=0.3, color=accent_color)
    ax.plot(x, signal, color=accent_color, linewidth=3, label='Signal (edge strength)')

    # Find and mark local maxima
    peaks = []
    for i in range(1, len(signal)-1):
        if signal[i] > signal[i-1] and signal[i] > signal[i+1]:
            peaks.append(i)

    # Animate based on step
    if step >= 1:
        # Show all points being considered
        for i, idx in enumerate(peaks):
            if step >= i + 1:
                ax.plot(x[idx], signal[idx], 'o', markersize=15, color=keep_color,
                       markeredgecolor='white', markeredgewidth=2, zorder=5)
                ax.annotate(f'MAX', xy=(x[idx], signal[idx]),
                           xytext=(x[idx], signal[idx] + 0.4),
                           fontsize=10, ha='center', color=keep_color, fontweight='bold')

    # Show suppressed points
    if step >= 4:
        for i in range(len(signal)):
            if i not in peaks and signal[i] > 0.5:
                if i % 5 == 0:  # Sample some points
                    ax.plot(x[i], signal[i], 'x', markersize=8, color=suppress_color,
                           markeredgewidth=2, alpha=0.5)

    ax.set_xlabel('Position along edge', fontsize=14)
    ax.set_ylabel('Edge Strength', fontsize=14)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4)
    ax.legend(loc='upper right', fontsize=12)
    ax.grid(True, alpha=0.3)

    # Legend
    if step >= 4:
        fig.text(0.3, 0.12, "● KEEP (local maximum)", fontsize=14, color=keep_color,
                fontweight='bold', ha='center')
        fig.text(0.7, 0.12, "✗ SUPPRESS (not maximum)", fontsize=14, color=suppress_color,
                fontweight='bold', ha='center')

    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    frame = Image.frombytes("RGB", (w, h), fig.canvas.tostring_rgb())
    plt.close(fig)
    return frame


def render_edge_direction_frame():
    """Explain checking along gradient direction."""
    fig = plt.figure(figsize=(16, 9), facecolor=bg_color)

    fig.text(0.5, 0.94, "NMS in Edge Detection: Check Along Gradient Direction",
             fontsize=26, fontweight='bold', color=accent_color, ha='center', va='center')

    fig.text(0.5, 0.88, "The gradient points PERPENDICULAR to the edge",
             fontsize=16, color='#666666', ha='center', va='center', style='italic')

    # Create illustration
    ax = fig.add_axes([0.08, 0.20, 0.40, 0.60])
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.set_aspect('equal')
    ax.axis('off')

    # Draw a thick edge (gradient)
    for i in range(3):
        ax.fill_between([3+i*0.3, 3+i*0.3], [1, 9], alpha=0.3-i*0.08, color='gray')

    # Draw the edge line
    ax.plot([4, 4], [1, 9], color='black', linewidth=8, alpha=0.6)
    ax.text(4, 9.5, "Edge", fontsize=14, ha='center', color=text_color, fontweight='bold')

    # Draw gradient arrow (perpendicular to edge)
    ax.annotate('', xy=(7, 5), xytext=(4.5, 5),
                arrowprops=dict(arrowstyle='->', color=accent_color, lw=4))
    ax.text(5.8, 5.8, "Gradient\nDirection", fontsize=12, ha='center',
            color=accent_color, fontweight='bold')

    # Show the 3 pixels being compared
    for i, (x, label, color) in enumerate([(2.5, "Neighbor", suppress_color),
                                            (4, "Center\n(MAX)", keep_color),
                                            (5.5, "Neighbor", suppress_color)]):
        circle = Circle((x, 5), 0.4, facecolor=color, edgecolor='white', linewidth=2)
        ax.add_patch(circle)
        ax.text(x, 3.8, label, fontsize=10, ha='center', color=color, fontweight='bold')

    # Right side: pixel grid example
    ax2 = fig.add_axes([0.55, 0.25, 0.40, 0.50])

    # Create a small grid showing the concept
    grid = np.array([
        [20, 40, 60, 40, 20],
        [30, 70, 120, 70, 30],
        [40, 100, 180, 100, 40],
        [30, 70, 120, 70, 30],
        [20, 40, 60, 40, 20],
    ])

    ax2.imshow(grid, cmap='hot', vmin=0, vmax=200)
    ax2.set_title("Gradient Magnitude\n(edge response)", fontsize=14, fontweight='bold',
                  color=text_color, pad=10)

    # Annotate center and neighbors
    ax2.plot(2, 2, 's', markersize=30, markerfacecolor='none',
             markeredgecolor=keep_color, markeredgewidth=3)
    ax2.text(2, 2, '180\nMAX', fontsize=9, ha='center', va='center',
             color='white', fontweight='bold')

    # Draw gradient direction arrow
    ax2.annotate('', xy=(3.5, 2), xytext=(2.5, 2),
                arrowprops=dict(arrowstyle='->', color=accent_color, lw=2))

    for x, y in [(0, 2), (4, 2)]:
        ax2.plot(x, y, 'x', markersize=15, markeredgecolor=suppress_color, markeredgewidth=3)

    ax2.set_xticks([])
    ax2.set_yticks([])

    # Explanation
    explain_text = """For each pixel:
1. Look at the gradient direction (which way intensity changes fastest)
2. Check the two neighbors along that direction
3. If center pixel is the MAXIMUM → KEEP IT
4. Otherwise → SUPPRESS to zero"""

    fig.text(0.5, 0.08, explain_text, fontsize=13, color=text_color,
             ha='center', va='center', fontweight='bold', linespacing=1.5,
             bbox=dict(boxstyle='round,pad=0.5', facecolor='#fef9e7',
                      edgecolor=accent_color, linewidth=2))

    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    frame = Image.frombytes("RGB", (w, h), fig.canvas.tostring_rgb())
    plt.close(fig)
    return frame


def render_before_after_frame(progress):
    """Show before/after NMS on real image."""
    fig = plt.figure(figsize=(16, 9), facecolor=bg_color)

    fig.text(0.5, 0.94, "NMS Result: Thick Edges → Thin Edges",
             fontsize=28, fontweight='bold', color=accent_color, ha='center', va='center')

    gs = GridSpec(1, 3, figure=fig, width_ratios=[1, 0.15, 1],
                  left=0.08, right=0.92, top=0.85, bottom=0.20, wspace=0.05)

    ax_before = fig.add_subplot(gs[0, 0])
    ax_before.imshow(mag_display, cmap='gray', vmin=0, vmax=255)
    ax_before.set_title("Before NMS\n(Thick, blurry edges)", fontsize=14, fontweight='bold',
                        color=text_color, pad=10)
    ax_before.set_xticks([])
    ax_before.set_yticks([])

    ax_arrow = fig.add_subplot(gs[0, 1])
    ax_arrow.axis('off')
    ax_arrow.text(0.5, 0.5, "→", fontsize=60, fontweight='bold', color=accent_color,
                  ha='center', va='center', transform=ax_arrow.transAxes)
    ax_arrow.text(0.5, 0.3, "NMS", fontsize=16, fontweight='bold', color=accent_color,
                  ha='center', va='center', transform=ax_arrow.transAxes)

    ax_after = fig.add_subplot(gs[0, 2])
    ax_after.imshow(nms_display, cmap='gray', vmin=0, vmax=255, alpha=progress)
    ax_after.set_title("After NMS\n(Thin, 1-pixel edges)", fontsize=14, fontweight='bold',
                       color=keep_color, pad=10)
    ax_after.set_xticks([])
    ax_after.set_yticks([])
    for spine in ax_after.spines.values():
        spine.set_edgecolor(keep_color)
        spine.set_linewidth(3)

    fig.text(0.5, 0.10, "Only the LOCAL MAXIMA survive — creating precise, thin edge lines!",
             fontsize=16, color=text_color, ha='center', va='center', fontweight='bold',
             bbox=dict(boxstyle='round,pad=0.5', facecolor='#eafaf1',
                      edgecolor=keep_color, linewidth=2))

    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    frame = Image.frombytes("RGB", (w, h), fig.canvas.tostring_rgb())
    plt.close(fig)
    return frame


def render_deep_learning_frame(step):
    """Show NMS in bounding box context."""
    fig = plt.figure(figsize=(16, 9), facecolor=bg_color)

    fig.text(0.5, 0.94, "NMS in Deep Learning: Bounding Box Suppression",
             fontsize=28, fontweight='bold', color=accent_color, ha='center', va='center')

    fig.text(0.5, 0.88, "Same concept: Keep the best, suppress the rest!",
             fontsize=16, color='#666666', ha='center', va='center', style='italic')

    ax = fig.add_axes([0.25, 0.22, 0.50, 0.58])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.set_aspect('equal')

    # Draw a "detected object" (simple rectangle representing an object)
    obj = Rectangle((35, 35), 30, 30, facecolor='#3498db', alpha=0.5, edgecolor='none')
    ax.add_patch(obj)
    ax.text(50, 50, "Object", fontsize=12, ha='center', va='center', color='white', fontweight='bold')

    # Multiple overlapping bounding boxes (before NMS)
    boxes = [
        (32, 32, 34, 34, 0.95, keep_color),    # Best box
        (30, 33, 33, 32, 0.87, suppress_color),
        (35, 30, 32, 35, 0.82, suppress_color),
        (33, 35, 35, 33, 0.78, suppress_color),
        (36, 32, 31, 34, 0.71, suppress_color),
    ]

    if step == 0:
        # Show all boxes
        for x, y, w, h, conf, color in boxes:
            rect = Rectangle((x, y), w, h, facecolor='none',
                            edgecolor=accent_color, linewidth=2, linestyle='--')
            ax.add_patch(rect)
            ax.text(x + w/2, y - 3, f'{conf:.0%}', fontsize=9, ha='center', color=accent_color)
        ax.set_title("Before NMS: Many overlapping boxes", fontsize=14, fontweight='bold',
                    color=text_color, pad=10)
    else:
        # Show suppression
        for i, (x, y, w, h, conf, color) in enumerate(boxes):
            if i == 0:  # Keep the best
                rect = Rectangle((x, y), w, h, facecolor='none',
                                edgecolor=keep_color, linewidth=4)
                ax.add_patch(rect)
                ax.text(x + w/2, y - 3, f'{conf:.0%} ✓', fontsize=10, ha='center',
                       color=keep_color, fontweight='bold')
            else:  # Suppress the rest
                rect = Rectangle((x, y), w, h, facecolor='none',
                                edgecolor=suppress_color, linewidth=2, linestyle='--', alpha=0.4)
                ax.add_patch(rect)
                ax.text(x + w/2, y + h + 3, '✗', fontsize=12, ha='center',
                       color=suppress_color, fontweight='bold', alpha=0.6)
        ax.set_title("After NMS: Only best box remains", fontsize=14, fontweight='bold',
                    color=keep_color, pad=10)

    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_facecolor('#f8f9fa')

    # Explanation
    if step == 0:
        explain = "Object detectors often predict MANY overlapping boxes for the same object"
    else:
        explain = "NMS keeps the highest-confidence box and removes boxes that overlap too much (IoU > threshold)"

    fig.text(0.5, 0.10, explain, fontsize=15, color=text_color, ha='center', va='center',
             fontweight='bold',
             bbox=dict(boxstyle='round,pad=0.5', facecolor='#fef9e7',
                      edgecolor=accent_color, linewidth=2))

    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    frame = Image.frombytes("RGB", (w, h), fig.canvas.tostring_rgb())
    plt.close(fig)
    return frame


def render_summary_frame():
    """Summary slide."""
    fig = plt.figure(figsize=(16, 9), facecolor=bg_color)

    fig.text(0.5, 0.90, "Non-Maximum Suppression: Key Takeaways",
             fontsize=32, fontweight='bold', color=accent_color, ha='center', va='center')

    takeaways = """
    1. NMS finds LOCAL MAXIMA and suppresses everything else

    2. In edge detection: Creates thin, precise 1-pixel edges
       by checking neighbors along the gradient direction

    3. In object detection: Removes redundant bounding boxes
       by keeping highest confidence and suppressing overlaps

    4. Core principle is the same:
       "Keep the best response, remove the duplicates"
    """

    fig.text(0.5, 0.48, takeaways, fontsize=18, color=text_color,
             ha='center', va='center', linespacing=2.0, fontweight='bold',
             bbox=dict(boxstyle='round,pad=0.8', facecolor='#fef9e7',
                      edgecolor=accent_color, linewidth=3))

    fig.text(0.5, 0.08, "You'll see NMS in: Canny edges, YOLO, Faster R-CNN, SSD, and many more!",
             fontsize=14, color='#666666', ha='center', va='center', style='italic')

    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    frame = Image.frombytes("RGB", (w, h), fig.canvas.tostring_rgb())
    plt.close(fig)
    return frame


# --- Build frames ---
frames = []
durations = []

print("Generating NMS explainer frames...")

# Intro
print("  Intro...")
for i in range(25):
    frames.append(render_intro_frame())
    durations.append(150)

# 1D example
print("  1D example...")
for step in range(5):
    for i in range(15):
        frames.append(render_1d_example_frame(step))
        durations.append(120)

# Edge direction explanation
print("  Edge direction...")
for i in range(30):
    frames.append(render_edge_direction_frame())
    durations.append(150)

# Before/after on real image
print("  Before/after...")
for i in range(20):
    progress = i / 19
    frames.append(render_before_after_frame(progress))
    durations.append(80)
for i in range(20):
    frames.append(render_before_after_frame(1.0))
    durations.append(150)

# Deep learning application
print("  Deep learning...")
for i in range(20):
    frames.append(render_deep_learning_frame(0))
    durations.append(150)
for i in range(25):
    frames.append(render_deep_learning_frame(1))
    durations.append(150)

# Summary
print("  Summary...")
for i in range(30):
    frames.append(render_summary_frame())
    durations.append(150)

# Ensure all frames same size
target_size = frames[0].size
frames = [f.resize(target_size, Image.LANCZOS) if f.size != target_size else f for f in frames]

# --- Save GIF ---
out_path = os.path.join(os.path.dirname(__file__), "demo_photos", "nms_explainer.gif")
frames[0].save(
    out_path,
    save_all=True,
    append_images=frames[1:],
    duration=durations,
    loop=0,
)
print(f"\nGIF saved to: {out_path}")
print(f"Frames: {len(frames)}, size: {target_size}")
