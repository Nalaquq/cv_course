"""Generate a GIF slide showing morphological operations side by side."""

from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import binary_erosion, binary_dilation, binary_opening, binary_closing
import os

# --- Load image ---
img_path = os.path.join(os.path.dirname(__file__), "demo_photos", "Buoy #2 Patrick SOFAR Deployment.JPG")
img = Image.open(img_path).convert("RGB")
img = img.resize((600, 400), Image.LANCZOS)
img_array = np.array(img)

# Convert to grayscale
gray = 0.299 * img_array[:,:,0] + 0.587 * img_array[:,:,1] + 0.114 * img_array[:,:,2]

# Create binary mask - threshold the yellow buoy
# Yellow has high R, high G, low B
r, g, b = img_array[:,:,0], img_array[:,:,1], img_array[:,:,2]
yellow_mask = (r > 150) & (g > 150) & (b < 150)

# Also include some edge detection for more interesting shapes
from scipy.ndimage import gaussian_filter, sobel
blurred = gaussian_filter(gray, sigma=1)
edges = np.abs(sobel(blurred, axis=0)) + np.abs(sobel(blurred, axis=1))
edge_mask = edges > 30

# Combine masks for more interesting binary image
binary_img = yellow_mask | edge_mask

# Structuring element (kernel)
struct_small = np.ones((3, 3), dtype=bool)
struct_med = np.ones((5, 5), dtype=bool)
struct_large = np.ones((7, 7), dtype=bool)

# Apply morphological operations
eroded = binary_erosion(binary_img, structure=struct_med, iterations=2)
dilated = binary_dilation(binary_img, structure=struct_med, iterations=2)
opened = binary_opening(binary_img, structure=struct_med, iterations=2)
closed = binary_closing(binary_img, structure=struct_med, iterations=2)

# --- Colors ---
bg_color = "white"
text_color = "#222222"

# Morphological operations info
operations = [
    {
        "name": "Original Binary",
        "image": binary_img,
        "color": "#333333",
        "description": "Thresholded image",
        "formula": "Input mask"
    },
    {
        "name": "Erosion",
        "image": eroded,
        "color": "#e74c3c",
        "description": "Shrinks white regions\nRemoves small objects",
        "formula": "A \u2296 B"
    },
    {
        "name": "Dilation",
        "image": dilated,
        "color": "#3498db",
        "description": "Expands white regions\nFills small holes",
        "formula": "A \u2295 B"
    },
    {
        "name": "Opening",
        "image": opened,
        "color": "#27ae60",
        "description": "Erosion then Dilation\nRemoves noise",
        "formula": "(A \u2296 B) \u2295 B"
    },
    {
        "name": "Closing",
        "image": closed,
        "color": "#9b59b6",
        "description": "Dilation then Erosion\nFills gaps",
        "formula": "(A \u2295 B) \u2296 B"
    },
]

def render_intro_frame(progress):
    """Intro frame with title and original image."""
    fig = plt.figure(figsize=(16, 9), facecolor=bg_color)

    # Title
    fig.text(0.5, 0.94, "Morphological Operations",
             fontsize=36, fontweight='bold', color=text_color, ha='center', va='center')

    fig.text(0.5, 0.87, "Fundamental operations for processing binary images",
             fontsize=18, color='#666666', ha='center', va='center', style='italic')

    # Show original and binary side by side
    ax1 = fig.add_axes([0.08, 0.25, 0.40, 0.55])
    ax2 = fig.add_axes([0.52, 0.25, 0.40, 0.55])

    ax1.imshow(img_array)
    ax1.set_title("Original Image", fontsize=16, fontweight='bold', color=text_color, pad=10)
    ax1.axis('off')

    alpha = min(1.0, progress * 2)
    ax2.imshow(binary_img, cmap='gray', alpha=alpha)
    ax2.set_title("Binary Mask", fontsize=16, fontweight='bold', color='#666666', pad=10)
    ax2.axis('off')

    if progress > 0.5:
        text_alpha = min(1.0, (progress - 0.5) * 2)
        fig.text(0.5, 0.12, "Morphological operations work on binary (black & white) images",
                fontsize=16, fontweight='bold', color=text_color, ha='center', alpha=text_alpha)
        fig.text(0.5, 0.06, "They use a structuring element (kernel) to modify shapes",
                fontsize=14, color='#666666', ha='center', style='italic', alpha=text_alpha)

    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    frame = Image.frombytes("RGB", (w, h), fig.canvas.tostring_rgb())
    plt.close(fig)
    return frame

def render_comparison_frame(highlight_idx, progress):
    """Show all operations with one highlighted."""
    fig = plt.figure(figsize=(16, 9), facecolor=bg_color)

    # Title
    fig.text(0.5, 0.96, "Morphological Operations Comparison",
             fontsize=32, fontweight='bold', color=text_color, ha='center', va='center')

    # Create 5 subplots in a row
    for i, op in enumerate(operations):
        ax = fig.add_axes([0.02 + i * 0.195, 0.35, 0.18, 0.50])

        # Highlight effect
        if i == highlight_idx:
            alpha = 1.0
            linewidth = 4
        else:
            alpha = 0.5 if highlight_idx >= 0 else 1.0
            linewidth = 1

        ax.imshow(op["image"], cmap='gray', alpha=alpha)
        ax.set_title(op["name"], fontsize=14, fontweight='bold',
                    color=op["color"], pad=8)
        ax.axis('off')

        # Border
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_edgecolor(op["color"] if i == highlight_idx else '#cccccc')
            spine.set_linewidth(linewidth)

        # Formula below image
        fig.text(0.02 + i * 0.195 + 0.09, 0.30, op["formula"],
                fontsize=12, fontweight='bold', color=op["color"], ha='center')

    # Description for highlighted operation
    if highlight_idx >= 0:
        op = operations[highlight_idx]

        # Description box
        desc_x = 0.02 + highlight_idx * 0.195 + 0.09
        fig.text(desc_x, 0.18, op["description"],
                fontsize=14, fontweight='bold', color=op["color"],
                ha='center', va='center', linespacing=1.5,
                bbox=dict(boxstyle='round,pad=0.5', facecolor=op["color"],
                         alpha=0.15, edgecolor=op["color"], linewidth=2))

    # Bottom explanation
    fig.text(0.5, 0.06, "A = Input image    B = Structuring element (kernel)    \u2296 = Erosion    \u2295 = Dilation",
             fontsize=13, color='#666666', ha='center', style='italic')

    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    frame = Image.frombytes("RGB", (w, h), fig.canvas.tostring_rgb())
    plt.close(fig)
    return frame

def render_structuring_element_frame(progress):
    """Show what a structuring element is."""
    fig = plt.figure(figsize=(16, 9), facecolor=bg_color)

    # Title
    fig.text(0.5, 0.94, "Structuring Element (Kernel)",
             fontsize=32, fontweight='bold', color=text_color, ha='center', va='center')

    fig.text(0.5, 0.87, "The shape used to probe and modify the image",
             fontsize=16, color='#666666', ha='center', va='center', style='italic')

    # Show different structuring elements
    ax1 = fig.add_axes([0.08, 0.35, 0.25, 0.40])
    ax2 = fig.add_axes([0.38, 0.35, 0.25, 0.40])
    ax3 = fig.add_axes([0.68, 0.35, 0.25, 0.40])

    # 3x3 square
    se1 = np.ones((3, 3))
    ax1.imshow(se1, cmap='Blues', vmin=0, vmax=1)
    ax1.set_title("3x3 Square", fontsize=14, fontweight='bold', color='#3498db', pad=10)
    ax1.set_xticks([])
    ax1.set_yticks([])
    for i in range(3):
        for j in range(3):
            ax1.text(j, i, "1", ha='center', va='center', fontsize=16, fontweight='bold')
    ax1.grid(True, linewidth=2)

    # 5x5 square
    se2 = np.ones((5, 5))
    ax2.imshow(se2, cmap='Greens', vmin=0, vmax=1)
    ax2.set_title("5x5 Square", fontsize=14, fontweight='bold', color='#27ae60', pad=10)
    ax2.set_xticks([])
    ax2.set_yticks([])
    for i in range(5):
        for j in range(5):
            ax2.text(j, i, "1", ha='center', va='center', fontsize=12, fontweight='bold')
    ax2.grid(True, linewidth=2)

    # Cross/plus shape
    se3 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]])
    ax3.imshow(se3, cmap='Oranges', vmin=0, vmax=1)
    ax3.set_title("Cross Shape", fontsize=14, fontweight='bold', color='#e67e22', pad=10)
    ax3.set_xticks([])
    ax3.set_yticks([])
    for i in range(3):
        for j in range(3):
            ax3.text(j, i, str(se3[i, j]), ha='center', va='center', fontsize=16, fontweight='bold')
    ax3.grid(True, linewidth=2)

    # Explanation
    fig.text(0.5, 0.18, "Larger kernels = Stronger effect",
             fontsize=18, fontweight='bold', color=text_color, ha='center')
    fig.text(0.5, 0.10, "The kernel shape determines how pixels are added/removed",
             fontsize=14, color='#666666', ha='center', style='italic')

    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    frame = Image.frombytes("RGB", (w, h), fig.canvas.tostring_rgb())
    plt.close(fig)
    return frame

def render_summary_frame(progress):
    """Summary of when to use each operation."""
    fig = plt.figure(figsize=(16, 9), facecolor=bg_color)

    # Title
    fig.text(0.5, 0.94, "When to Use Each Operation",
             fontsize=32, fontweight='bold', color=text_color, ha='center', va='center')

    # Create comparison table
    use_cases = [
        ("Erosion", "#e74c3c", "Remove small bright spots", "Separate touching objects", "Shrink objects"),
        ("Dilation", "#3498db", "Fill small dark holes", "Connect nearby objects", "Expand objects"),
        ("Opening", "#27ae60", "Remove noise (small bright)", "Smooth contours", "Break thin connections"),
        ("Closing", "#9b59b6", "Fill small holes/gaps", "Smooth contours", "Connect nearby objects"),
    ]

    y_start = 0.75
    for i, (name, color, use1, use2, use3) in enumerate(use_cases):
        if progress > i * 0.2:
            alpha = min(1.0, (progress - i * 0.2) * 3)
            y = y_start - i * 0.17

            # Operation name
            fig.text(0.08, y, name, fontsize=18, fontweight='bold', color=color,
                    ha='left', va='center', alpha=alpha)

            # Use cases
            fig.text(0.28, y, f"• {use1}", fontsize=14, color=text_color,
                    ha='left', va='center', alpha=alpha)
            fig.text(0.52, y, f"• {use2}", fontsize=14, color=text_color,
                    ha='left', va='center', alpha=alpha)
            fig.text(0.76, y, f"• {use3}", fontsize=14, color=text_color,
                    ha='left', va='center', alpha=alpha)

    # Visual examples at bottom
    ax1 = fig.add_axes([0.10, 0.05, 0.18, 0.25])
    ax2 = fig.add_axes([0.32, 0.05, 0.18, 0.25])
    ax3 = fig.add_axes([0.54, 0.05, 0.18, 0.25])
    ax4 = fig.add_axes([0.76, 0.05, 0.18, 0.25])

    for ax, op in zip([ax1, ax2, ax3, ax4], operations[1:]):
        ax.imshow(op["image"], cmap='gray')
        ax.set_title(op["name"], fontsize=11, fontweight='bold', color=op["color"], pad=5)
        ax.axis('off')

    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    frame = Image.frombytes("RGB", (w, h), fig.canvas.tostring_rgb())
    plt.close(fig)
    return frame

# --- Build frames ---
frames = []
durations = []

print("Generating morphological operations slide frames...")

# Phase 1: Intro
print("  Phase 1: Introduction...")
for i in range(20):
    progress = i / 19
    frame = render_intro_frame(progress)
    frames.append(frame)
    durations.append(80)

# Hold intro
for _ in range(15):
    frames.append(render_intro_frame(1.0))
    durations.append(120)

# Phase 2: Structuring element
print("  Phase 2: Structuring element...")
for i in range(15):
    progress = i / 14
    frame = render_structuring_element_frame(progress)
    frames.append(frame)
    durations.append(80)

# Hold
for _ in range(15):
    frames.append(render_structuring_element_frame(1.0))
    durations.append(120)

# Phase 3: Comparison - highlight each operation
print("  Phase 3: Operation comparison...")

# Show all first
for i in range(10):
    frame = render_comparison_frame(-1, 1.0)
    frames.append(frame)
    durations.append(100)

# Highlight each operation
for op_idx in range(5):
    # Transition
    for i in range(8):
        frame = render_comparison_frame(op_idx, i / 7)
        frames.append(frame)
        durations.append(60)

    # Hold on highlighted
    for _ in range(15):
        frame = render_comparison_frame(op_idx, 1.0)
        frames.append(frame)
        durations.append(120)

# Phase 4: Summary
print("  Phase 4: Summary...")
for i in range(20):
    progress = i / 19
    frame = render_summary_frame(progress)
    frames.append(frame)
    durations.append(80)

# Hold summary
for _ in range(20):
    frames.append(render_summary_frame(1.0))
    durations.append(150)

# Ensure all frames same size
target_size = frames[0].size
frames = [f.resize(target_size, Image.LANCZOS) if f.size != target_size else f for f in frames]

# --- Save GIF ---
out_path = os.path.join(os.path.dirname(__file__), "demo_photos", "morphological_operations.gif")
frames[0].save(
    out_path,
    save_all=True,
    append_images=frames[1:],
    duration=durations,
    loop=0,
)
print(f"\nGIF saved to: {out_path}")
print(f"Frames: {len(frames)}, size: {target_size}")
