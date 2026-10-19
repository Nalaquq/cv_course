"""Generate 6 separate GIF slides explaining Non-Maximum Suppression (NMS)."""

from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Rectangle, Circle
from scipy.ndimage import gaussian_filter
import os

bg_color = "white"
text_color = "#222222"
accent_color = "#f39c12"  # Orange
keep_color = "#27ae60"    # Green
suppress_color = "#e74c3c"  # Red

out_dir = os.path.join(os.path.dirname(__file__), "demo_photos")

# --- Load images ---
# Edge detection image
img_path = os.path.join(os.path.dirname(__file__), "demo_photos", "quinhagak_uas_ortho_2.png")
img = Image.open(img_path).convert("L")
img = img.resize((200, 200), Image.LANCZOS)
arr = np.array(img, dtype=np.float64)

# Bounding box demo image
bbox_img_path = os.path.join(os.path.dirname(__file__), "demo_photos", "deadly.JPG")
bbox_img = Image.open(bbox_img_path).convert("RGB")
bbox_img = bbox_img.resize((500, 350), Image.LANCZOS)
bbox_arr = np.array(bbox_img)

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


# ============ SLIDE 1: INTRODUCTION ============
def render_intro_frame():
    fig = plt.figure(figsize=(16, 9), facecolor=bg_color)

    fig.text(0.5, 0.88, "Non-Maximum Suppression (NMS)",
             fontsize=40, fontweight='bold', color=accent_color, ha='center', va='center')

    fig.text(0.5, 0.78, "A Critical Step in Edge Detection AND Deep Learning",
             fontsize=20, color='#666666', ha='center', va='center', style='italic')

    concept_text = """
    THE CORE IDEA:

    When you have multiple "responses" in a local neighborhood,
    keep only the MAXIMUM and suppress (remove) the rest.

    "If you're not the best in your neighborhood, you're out!"
    """

    fig.text(0.5, 0.48, concept_text, fontsize=20, color=text_color,
             ha='center', va='center', linespacing=1.8, fontweight='bold',
             bbox=dict(boxstyle='round,pad=0.8', facecolor='#fef9e7',
                      edgecolor=accent_color, linewidth=3))

    fig.text(0.28, 0.18, "In Edge Detection:", fontsize=18, fontweight='bold',
             color=accent_color, ha='center')
    fig.text(0.28, 0.10, "Thin thick edges to\n1-pixel wide lines", fontsize=15,
             color=text_color, ha='center', linespacing=1.4)

    fig.text(0.72, 0.18, "In Deep Learning:", fontsize=18, fontweight='bold',
             color=accent_color, ha='center')
    fig.text(0.72, 0.10, "Remove redundant\nbounding boxes", fontsize=15,
             color=text_color, ha='center', linespacing=1.4)

    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    frame = Image.frombytes("RGB", (w, h), fig.canvas.tostring_rgb())
    plt.close(fig)
    return frame

print("Generating Slide 1: Introduction...")
frames, durations = [], []
for i in range(30):
    frames.append(render_intro_frame())
    durations.append(150)
frames[0].save(os.path.join(out_dir, "nms_slide1_intro.gif"), save_all=True,
               append_images=frames[1:], duration=durations, loop=0)
print(f"  Saved: nms_slide1_intro.gif ({len(frames)} frames)")


# ============ SLIDE 2: 1D EXAMPLE ============
def render_1d_example_frame(step):
    fig = plt.figure(figsize=(16, 9), facecolor=bg_color)

    fig.text(0.5, 0.94, "NMS: A Simple 1D Example",
             fontsize=32, fontweight='bold', color=accent_color, ha='center', va='center')

    fig.text(0.5, 0.88, "Finding local maxima along a signal",
             fontsize=18, color='#666666', ha='center', va='center', style='italic')

    x = np.linspace(0, 10, 100)
    signal = 2 * np.exp(-((x-2)**2)/0.5) + 3 * np.exp(-((x-5)**2)/0.8) + 1.5 * np.exp(-((x-8)**2)/0.4)
    signal += 0.3 * np.sin(x * 3)

    ax = fig.add_axes([0.1, 0.22, 0.8, 0.58])

    ax.fill_between(x, 0, signal, alpha=0.3, color=accent_color)
    ax.plot(x, signal, color=accent_color, linewidth=3, label='Signal (edge strength)')

    peaks = []
    for i in range(1, len(signal)-1):
        if signal[i] > signal[i-1] and signal[i] > signal[i+1]:
            peaks.append(i)

    if step >= 1:
        for i, idx in enumerate(peaks):
            if step >= i + 1:
                ax.plot(x[idx], signal[idx], 'o', markersize=18, color=keep_color,
                       markeredgecolor='white', markeredgewidth=3, zorder=5)
                ax.annotate(f'MAX', xy=(x[idx], signal[idx]),
                           xytext=(x[idx], signal[idx] + 0.5),
                           fontsize=12, ha='center', color=keep_color, fontweight='bold')

    if step >= 4:
        for i in range(len(signal)):
            if i not in peaks and signal[i] > 0.5:
                if i % 5 == 0:
                    ax.plot(x[i], signal[i], 'x', markersize=10, color=suppress_color,
                           markeredgewidth=3, alpha=0.6)

    ax.set_xlabel('Position along edge', fontsize=14)
    ax.set_ylabel('Edge Strength', fontsize=14)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4.5)
    ax.legend(loc='upper right', fontsize=13)
    ax.grid(True, alpha=0.3)

    if step >= 4:
        fig.text(0.30, 0.10, "● KEEP (local maximum)", fontsize=16, color=keep_color,
                fontweight='bold', ha='center')
        fig.text(0.70, 0.10, "✗ SUPPRESS (not maximum)", fontsize=16, color=suppress_color,
                fontweight='bold', ha='center')

    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    frame = Image.frombytes("RGB", (w, h), fig.canvas.tostring_rgb())
    plt.close(fig)
    return frame

print("Generating Slide 2: 1D Example...")
frames, durations = [], []
for step in range(5):
    for i in range(12):
        frames.append(render_1d_example_frame(step))
        durations.append(120)
for i in range(15):
    frames.append(render_1d_example_frame(4))
    durations.append(150)
frames[0].save(os.path.join(out_dir, "nms_slide2_1d_example.gif"), save_all=True,
               append_images=frames[1:], duration=durations, loop=0)
print(f"  Saved: nms_slide2_1d_example.gif ({len(frames)} frames)")


# ============ SLIDE 3: EDGE DIRECTION ============
def render_edge_direction_frame():
    fig = plt.figure(figsize=(16, 9), facecolor=bg_color)

    fig.text(0.5, 0.94, "NMS in Edge Detection: Check Along Gradient Direction",
             fontsize=28, fontweight='bold', color=accent_color, ha='center', va='center')

    fig.text(0.5, 0.88, "The gradient points PERPENDICULAR to the edge",
             fontsize=16, color='#666666', ha='center', va='center', style='italic')

    ax = fig.add_axes([0.05, 0.22, 0.42, 0.58])
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.set_aspect('equal')
    ax.axis('off')

    for i in range(3):
        ax.fill_between([3+i*0.3, 3+i*0.3], [1, 9], alpha=0.3-i*0.08, color='gray')

    ax.plot([4, 4], [1, 9], color='black', linewidth=10, alpha=0.6)
    ax.text(4, 9.7, "Edge", fontsize=16, ha='center', color=text_color, fontweight='bold')

    ax.annotate('', xy=(7.5, 5), xytext=(4.5, 5),
                arrowprops=dict(arrowstyle='->', color=accent_color, lw=5))
    ax.text(6, 6.2, "Gradient\nDirection", fontsize=14, ha='center',
            color=accent_color, fontweight='bold')

    for i, (x_pos, label, color) in enumerate([(2.2, "Neighbor", suppress_color),
                                            (4, "Center\n(MAX)", keep_color),
                                            (5.8, "Neighbor", suppress_color)]):
        circle = Circle((x_pos, 5), 0.5, facecolor=color, edgecolor='white', linewidth=3)
        ax.add_patch(circle)
        ax.text(x_pos, 3.5, label, fontsize=11, ha='center', color=color, fontweight='bold')

    ax2 = fig.add_axes([0.52, 0.28, 0.42, 0.48])

    grid = np.array([
        [20, 40, 60, 40, 20],
        [30, 70, 120, 70, 30],
        [40, 100, 180, 100, 40],
        [30, 70, 120, 70, 30],
        [20, 40, 60, 40, 20],
    ])

    ax2.imshow(grid, cmap='hot', vmin=0, vmax=200)
    ax2.set_title("Gradient Magnitude (edge response)", fontsize=14, fontweight='bold',
                  color=text_color, pad=10)

    ax2.plot(2, 2, 's', markersize=35, markerfacecolor='none',
             markeredgecolor=keep_color, markeredgewidth=4)
    ax2.text(2, 2, '180\nMAX', fontsize=10, ha='center', va='center',
             color='white', fontweight='bold')

    ax2.annotate('', xy=(3.7, 2), xytext=(2.6, 2),
                arrowprops=dict(arrowstyle='->', color=accent_color, lw=3))

    for x_pos, y_pos in [(0, 2), (4, 2)]:
        ax2.plot(x_pos, y_pos, 'x', markersize=18, markeredgecolor=suppress_color, markeredgewidth=4)

    ax2.set_xticks([])
    ax2.set_yticks([])

    explain_text = """For each pixel: 1) Find gradient direction  2) Check two neighbors along that direction
3) If center is MAXIMUM → KEEP    4) Otherwise → SUPPRESS to zero"""

    fig.text(0.5, 0.08, explain_text, fontsize=14, color=text_color,
             ha='center', va='center', fontweight='bold', linespacing=1.5,
             bbox=dict(boxstyle='round,pad=0.5', facecolor='#fef9e7',
                      edgecolor=accent_color, linewidth=2))

    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    frame = Image.frombytes("RGB", (w, h), fig.canvas.tostring_rgb())
    plt.close(fig)
    return frame

print("Generating Slide 3: Edge Direction...")
frames, durations = [], []
for i in range(35):
    frames.append(render_edge_direction_frame())
    durations.append(150)
frames[0].save(os.path.join(out_dir, "nms_slide3_edge_direction.gif"), save_all=True,
               append_images=frames[1:], duration=durations, loop=0)
print(f"  Saved: nms_slide3_edge_direction.gif ({len(frames)} frames)")


# ============ SLIDE 4: BEFORE/AFTER ============
def render_before_after_frame(progress):
    fig = plt.figure(figsize=(16, 9), facecolor=bg_color)

    fig.text(0.5, 0.94, "NMS Result: Thick Edges → Thin Edges",
             fontsize=32, fontweight='bold', color=accent_color, ha='center', va='center')

    gs = GridSpec(1, 3, figure=fig, width_ratios=[1, 0.15, 1],
                  left=0.08, right=0.92, top=0.85, bottom=0.20, wspace=0.05)

    ax_before = fig.add_subplot(gs[0, 0])
    ax_before.imshow(mag_display, cmap='gray', vmin=0, vmax=255)
    ax_before.set_title("Before NMS\n(Thick, blurry edges)", fontsize=16, fontweight='bold',
                        color=text_color, pad=12)
    ax_before.set_xticks([])
    ax_before.set_yticks([])

    ax_arrow = fig.add_subplot(gs[0, 1])
    ax_arrow.axis('off')
    ax_arrow.text(0.5, 0.5, "→", fontsize=70, fontweight='bold', color=accent_color,
                  ha='center', va='center', transform=ax_arrow.transAxes)
    ax_arrow.text(0.5, 0.3, "NMS", fontsize=18, fontweight='bold', color=accent_color,
                  ha='center', va='center', transform=ax_arrow.transAxes)

    ax_after = fig.add_subplot(gs[0, 2])
    ax_after.imshow(nms_display, cmap='gray', vmin=0, vmax=255, alpha=progress)
    ax_after.set_title("After NMS\n(Thin, 1-pixel edges)", fontsize=16, fontweight='bold',
                       color=keep_color, pad=12)
    ax_after.set_xticks([])
    ax_after.set_yticks([])
    for spine in ax_after.spines.values():
        spine.set_edgecolor(keep_color)
        spine.set_linewidth(3)

    fig.text(0.5, 0.10, "Only the LOCAL MAXIMA survive — creating precise, thin edge lines!",
             fontsize=18, color=text_color, ha='center', va='center', fontweight='bold',
             bbox=dict(boxstyle='round,pad=0.5', facecolor='#eafaf1',
                      edgecolor=keep_color, linewidth=2))

    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    frame = Image.frombytes("RGB", (w, h), fig.canvas.tostring_rgb())
    plt.close(fig)
    return frame

print("Generating Slide 4: Before/After...")
frames, durations = [], []
for i in range(20):
    progress = i / 19
    frames.append(render_before_after_frame(progress))
    durations.append(80)
for i in range(25):
    frames.append(render_before_after_frame(1.0))
    durations.append(150)
frames[0].save(os.path.join(out_dir, "nms_slide4_before_after.gif"), save_all=True,
               append_images=frames[1:], duration=durations, loop=0)
print(f"  Saved: nms_slide4_before_after.gif ({len(frames)} frames)")


# ============ SLIDE 5: BOUNDING BOX (with real image) ============
def render_bbox_frame(step):
    fig = plt.figure(figsize=(16, 9), facecolor=bg_color)

    fig.text(0.5, 0.95, "NMS in Deep Learning: Bounding Box Suppression",
             fontsize=28, fontweight='bold', color=accent_color, ha='center', va='center')

    fig.text(0.5, 0.89, "Same concept: Keep the best, suppress the rest!",
             fontsize=16, color='#666666', ha='center', va='center', style='italic')

    ax = fig.add_axes([0.15, 0.18, 0.70, 0.65])
    ax.imshow(bbox_arr)

    # Bounding boxes around the rifle area (approximate coordinates)
    # These are multiple overlapping boxes as if a detector predicted them
    boxes = [
        (120, 140, 280, 80, 0.95),   # Best box - tightest fit
        (110, 135, 290, 90, 0.88),   # Slightly larger
        (130, 145, 270, 75, 0.82),   # Slightly smaller
        (105, 130, 300, 95, 0.76),   # Even larger
        (125, 150, 265, 70, 0.69),   # Different offset
    ]

    if step == 0:
        # Show all boxes before NMS
        for x, y, w, h, conf in boxes:
            rect = Rectangle((x, y), w, h, facecolor='none',
                            edgecolor=accent_color, linewidth=2, linestyle='--')
            ax.add_patch(rect)
            ax.text(x + w - 5, y - 5, f'{conf:.0%}', fontsize=10, ha='right',
                   color=accent_color, fontweight='bold',
                   bbox=dict(facecolor='white', edgecolor='none', alpha=0.7, pad=1))

        ax.set_title("Before NMS: Many overlapping detection boxes", fontsize=16,
                    fontweight='bold', color=text_color, pad=10)

        explain = "Object detectors often predict MANY overlapping boxes for the same object"

    else:
        # After NMS - only best box remains
        for i, (x, y, w, h, conf) in enumerate(boxes):
            if i == 0:  # Keep the best
                rect = Rectangle((x, y), w, h, facecolor='none',
                                edgecolor=keep_color, linewidth=4)
                ax.add_patch(rect)
                ax.text(x + w - 5, y - 5, f'{conf:.0%} ✓ KEEP', fontsize=11, ha='right',
                       color=keep_color, fontweight='bold',
                       bbox=dict(facecolor='white', edgecolor=keep_color, alpha=0.9, pad=2))
            else:  # Show suppressed boxes faded
                rect = Rectangle((x, y), w, h, facecolor='none',
                                edgecolor=suppress_color, linewidth=1, linestyle='--', alpha=0.3)
                ax.add_patch(rect)

        ax.set_title("After NMS: Only the highest-confidence box remains", fontsize=16,
                    fontweight='bold', color=keep_color, pad=10)

        explain = "NMS keeps highest-confidence box, removes boxes with high overlap (IoU > threshold)"

    ax.set_xticks([])
    ax.set_yticks([])

    fig.text(0.5, 0.08, explain, fontsize=16, color=text_color, ha='center', va='center',
             fontweight='bold',
             bbox=dict(boxstyle='round,pad=0.5', facecolor='#fef9e7',
                      edgecolor=accent_color, linewidth=2))

    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    frame = Image.frombytes("RGB", (w, h), fig.canvas.tostring_rgb())
    plt.close(fig)
    return frame

print("Generating Slide 5: Bounding Box Demo...")
frames, durations = [], []
for i in range(25):
    frames.append(render_bbox_frame(0))
    durations.append(150)
for i in range(30):
    frames.append(render_bbox_frame(1))
    durations.append(150)
frames[0].save(os.path.join(out_dir, "nms_slide5_bounding_box.gif"), save_all=True,
               append_images=frames[1:], duration=durations, loop=0)
print(f"  Saved: nms_slide5_bounding_box.gif ({len(frames)} frames)")


# ============ SLIDE 6: SUMMARY ============
def render_summary_frame():
    fig = plt.figure(figsize=(16, 9), facecolor=bg_color)

    fig.text(0.5, 0.90, "Non-Maximum Suppression: Key Takeaways",
             fontsize=34, fontweight='bold', color=accent_color, ha='center', va='center')

    takeaways = """
    1. NMS finds LOCAL MAXIMA and suppresses everything else

    2. In edge detection: Creates thin, precise 1-pixel edges
       by checking neighbors along the gradient direction

    3. In object detection: Removes redundant bounding boxes
       by keeping highest confidence and suppressing overlaps

    4. Core principle is the same:
       "Keep the best response, remove the duplicates"
    """

    fig.text(0.5, 0.48, takeaways, fontsize=20, color=text_color,
             ha='center', va='center', linespacing=2.0, fontweight='bold',
             bbox=dict(boxstyle='round,pad=0.8', facecolor='#fef9e7',
                      edgecolor=accent_color, linewidth=3))

    fig.text(0.5, 0.08, "You'll see NMS in: Canny edges, YOLO, Faster R-CNN, SSD, RetinaNet, and more!",
             fontsize=15, color='#666666', ha='center', va='center', style='italic')

    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    frame = Image.frombytes("RGB", (w, h), fig.canvas.tostring_rgb())
    plt.close(fig)
    return frame

print("Generating Slide 6: Summary...")
frames, durations = [], []
for i in range(35):
    frames.append(render_summary_frame())
    durations.append(150)
frames[0].save(os.path.join(out_dir, "nms_slide6_summary.gif"), save_all=True,
               append_images=frames[1:], duration=durations, loop=0)
print(f"  Saved: nms_slide6_summary.gif ({len(frames)} frames)")

print("\n✓ All 6 NMS slides generated successfully!")
