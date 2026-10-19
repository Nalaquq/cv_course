"""Generate GIF slides explaining corners vs edges in computer vision."""

from PIL import Image, ImageDraw
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, FancyArrowPatch, Circle
from scipy.ndimage import gaussian_filter, sobel
import os

# --- Load image ---
img_path = os.path.join(os.path.dirname(__file__), "demo_photos", "Buoy #2 Patrick SOFAR Deployment.JPG")
img = Image.open(img_path).convert("RGB")
img = img.resize((500, 335), Image.LANCZOS)
img_array = np.array(img)
gray = 0.299 * img_array[:,:,0] + 0.587 * img_array[:,:,1] + 0.114 * img_array[:,:,2]

# --- Colors ---
bg_color = "white"
text_color = "#222222"
edge_color = "#e74c3c"
corner_color = "#27ae60"
flat_color = "#3498db"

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

# ============ SLIDE 1: Introduction ============
def render_slide1(progress):
    """Introduction - What makes a good feature?"""
    fig = plt.figure(figsize=(16, 9), facecolor=bg_color)

    fig.text(0.5, 0.92, "What is a Corner?",
             fontsize=40, fontweight='bold', color=text_color, ha='center')

    fig.text(0.5, 0.84, "Understanding the difference between edges and corners",
             fontsize=18, color='#666666', ha='center', style='italic')

    # Show the buoy image
    ax = fig.add_axes([0.25, 0.20, 0.50, 0.55])
    ax.imshow(img_array)
    ax.axis('off')
    ax.set_title("Where are the 'interesting' points in this image?",
                 fontsize=16, fontweight='bold', color=text_color, pad=15)

    # Question at bottom
    if progress > 0.5:
        alpha = min(1.0, (progress - 0.5) * 2)
        fig.text(0.5, 0.10, "Corners are key features for tracking, matching, and recognition",
                fontsize=16, fontweight='bold', color=corner_color, ha='center', alpha=alpha)

    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    frame = Image.frombytes("RGB", (w, h), fig.canvas.tostring_rgb())
    plt.close(fig)
    return frame

# ============ SLIDE 2: Three Types of Regions ============
def render_slide2(progress):
    """Show flat, edge, and corner regions."""
    fig = plt.figure(figsize=(16, 9), facecolor=bg_color)

    fig.text(0.5, 0.94, "Three Types of Image Regions",
             fontsize=36, fontweight='bold', color=text_color, ha='center')

    # Create synthetic examples
    # Flat region
    flat_img = np.ones((100, 100)) * 128

    # Edge region (vertical edge)
    edge_img = np.ones((100, 100)) * 80
    edge_img[:, 50:] = 180

    # Corner region
    corner_img = np.ones((100, 100)) * 80
    corner_img[50:, 50:] = 180

    regions = [
        ("Flat Region", flat_img, flat_color, "Uniform intensity\nNo change in any direction"),
        ("Edge", edge_img, edge_color, "Intensity changes\nin ONE direction"),
        ("Corner", corner_img, corner_color, "Intensity changes\nin MULTIPLE directions"),
    ]

    for i, (name, img, color, desc) in enumerate(regions):
        if progress > i * 0.25:
            alpha = min(1.0, (progress - i * 0.25) * 3)

            ax = fig.add_axes([0.08 + i * 0.31, 0.40, 0.25, 0.40])
            ax.imshow(img, cmap='gray', vmin=0, vmax=255)
            ax.set_title(name, fontsize=20, fontweight='bold', color=color, pad=12)
            ax.axis('off')
            for spine in ax.spines.values():
                spine.set_visible(True)
                spine.set_edgecolor(color)
                spine.set_linewidth(4)

            # Description
            fig.text(0.08 + i * 0.31 + 0.125, 0.30, desc,
                    fontsize=14, color=color, ha='center', va='top',
                    fontweight='bold', linespacing=1.4, alpha=alpha)

    # Bottom summary
    if progress > 0.8:
        alpha = min(1.0, (progress - 0.8) * 5)
        fig.text(0.5, 0.12, "Corners are the most distinctive because they're unique in the local neighborhood",
                fontsize=16, fontweight='bold', color=text_color, ha='center', alpha=alpha)

    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    frame = Image.frombytes("RGB", (w, h), fig.canvas.tostring_rgb())
    plt.close(fig)
    return frame

# ============ SLIDE 3: The Sliding Window Test ============
def render_slide3(progress):
    """Explain the sliding window concept."""
    fig = plt.figure(figsize=(16, 9), facecolor=bg_color)

    fig.text(0.5, 0.94, "The Sliding Window Test",
             fontsize=36, fontweight='bold', color=text_color, ha='center')

    fig.text(0.5, 0.87, "How do we tell the difference between flat, edge, and corner?",
             fontsize=16, color='#666666', ha='center', style='italic')

    # Create the three test cases
    flat_img = np.ones((100, 100)) * 128
    edge_img = np.ones((100, 100)) * 80
    edge_img[:, 50:] = 180
    corner_img = np.ones((100, 100)) * 80
    corner_img[50:, 50:] = 180

    cases = [
        ("Flat Region", flat_img, flat_color,
         ["→ No change", "↓ No change", "↘ No change"],
         "Sliding the window in ANY direction\nshows NO significant change"),
        ("Edge", edge_img, edge_color,
         ["→ Change!", "↓ No change", "↘ Some change"],
         "Sliding along the edge shows\nNO change, but perpendicular does"),
        ("Corner", corner_img, corner_color,
         ["→ Change!", "↓ Change!", "↘ Change!"],
         "Sliding in ANY direction\nshows significant change"),
    ]

    for i, (name, img, color, arrows, desc) in enumerate(cases):
        # Image
        ax = fig.add_axes([0.05 + i * 0.32, 0.45, 0.22, 0.33])
        ax.imshow(img, cmap='gray', vmin=0, vmax=255)
        ax.set_title(name, fontsize=16, fontweight='bold', color=color, pad=10)
        ax.axis('off')

        # Draw window box
        window_size = 20
        cx, cy = 50, 50
        rect = Rectangle((cx - window_size//2, cy - window_size//2),
                         window_size, window_size,
                         fill=False, edgecolor='yellow', linewidth=3)
        ax.add_patch(rect)

        # Arrow indicators
        if progress > 0.3 + i * 0.2:
            alpha = min(1.0, (progress - 0.3 - i * 0.2) * 3)
            for j, arrow_text in enumerate(arrows):
                y_pos = 0.38 - j * 0.045
                fig.text(0.05 + i * 0.32 + 0.11, y_pos, arrow_text,
                        fontsize=13, color=color if "Change" in arrow_text else '#999999',
                        ha='center', fontweight='bold', alpha=alpha)

        # Description
        if progress > 0.5 + i * 0.15:
            alpha = min(1.0, (progress - 0.5 - i * 0.15) * 3)
            fig.text(0.05 + i * 0.32 + 0.11, 0.18, desc,
                    fontsize=12, color=color, ha='center', va='top',
                    fontweight='bold', linespacing=1.3, alpha=alpha,
                    bbox=dict(boxstyle='round,pad=0.4', facecolor=color, alpha=0.15 * alpha))

    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    frame = Image.frombytes("RGB", (w, h), fig.canvas.tostring_rgb())
    plt.close(fig)
    return frame

# ============ SLIDE 4: Edge Detection Recap ============
def render_slide4(progress):
    """Show edge detection on buoy image."""
    fig = plt.figure(figsize=(16, 9), facecolor=bg_color)

    fig.text(0.5, 0.94, "Edges vs Corners on Real Images",
             fontsize=36, fontweight='bold', color=text_color, ha='center')

    # Compute edges
    blurred = gaussian_filter(gray, sigma=1.5)
    gx = sobel(blurred, axis=1)
    gy = sobel(blurred, axis=0)
    edge_magnitude = np.sqrt(gx**2 + gy**2)
    edges = (edge_magnitude > 15).astype(np.uint8) * 255

    # Show original and edges
    ax1 = fig.add_axes([0.08, 0.25, 0.38, 0.55])
    ax1.imshow(img_array)
    ax1.set_title("Original Image", fontsize=18, fontweight='bold', color=text_color, pad=12)
    ax1.axis('off')

    ax2 = fig.add_axes([0.54, 0.25, 0.38, 0.55])
    ax2.imshow(edges, cmap='gray')
    ax2.set_title("Detected Edges", fontsize=18, fontweight='bold', color=edge_color, pad=12)
    ax2.axis('off')
    for spine in ax2.spines.values():
        spine.set_visible(True)
        spine.set_edgecolor(edge_color)
        spine.set_linewidth(3)

    # Explanation
    if progress > 0.4:
        alpha = min(1.0, (progress - 0.4) * 2)
        fig.text(0.5, 0.15, "Edges are everywhere! But they're not unique...",
                fontsize=18, fontweight='bold', color=edge_color, ha='center', alpha=alpha)
        fig.text(0.5, 0.08, "Any point along an edge looks similar to its neighbors along the edge",
                fontsize=14, color='#666666', ha='center', style='italic', alpha=alpha)

    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    frame = Image.frombytes("RGB", (w, h), fig.canvas.tostring_rgb())
    plt.close(fig)
    return frame

# ============ SLIDE 5: Why Edges Aren't Enough ============
def render_slide5(progress):
    """Show the aperture problem with edges."""
    fig = plt.figure(figsize=(16, 9), facecolor=bg_color)

    fig.text(0.5, 0.94, "The Problem with Edges",
             fontsize=36, fontweight='bold', color=text_color, ha='center')

    fig.text(0.5, 0.87, "The Aperture Problem",
             fontsize=18, color=edge_color, ha='center', style='italic', fontweight='bold')

    # Create edge illustration
    ax = fig.add_axes([0.25, 0.30, 0.50, 0.50])

    # Draw a long edge line
    edge_img = np.ones((200, 300)) * 200
    edge_img[:, 150:] = 80
    ax.imshow(edge_img, cmap='gray', vmin=0, vmax=255)
    ax.axis('off')

    # Draw multiple windows along the edge
    window_positions = [(150, 40), (150, 100), (150, 160)]
    colors_win = ['#f39c12', '#e74c3c', '#9b59b6']

    for idx, ((wx, wy), wcolor) in enumerate(zip(window_positions, colors_win)):
        if progress > 0.2 + idx * 0.2:
            alpha = min(1.0, (progress - 0.2 - idx * 0.2) * 3)
            rect = Rectangle((wx - 20, wy - 20), 40, 40,
                             fill=False, edgecolor=wcolor, linewidth=3, alpha=alpha)
            ax.add_patch(rect)
            ax.text(wx, wy, "?", fontsize=20, color=wcolor, ha='center', va='center',
                   fontweight='bold', alpha=alpha)

    ax.set_title("Which window are we looking at?", fontsize=16, fontweight='bold',
                color=text_color, pad=10)

    # Explanation
    if progress > 0.7:
        alpha = min(1.0, (progress - 0.7) * 3)
        fig.text(0.5, 0.18, "All three windows look identical!",
                fontsize=20, fontweight='bold', color=edge_color, ha='center', alpha=alpha)
        fig.text(0.5, 0.10, "Edges can be matched along their direction, making them ambiguous",
                fontsize=14, color='#666666', ha='center', style='italic', alpha=alpha)

    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    frame = Image.frombytes("RGB", (w, h), fig.canvas.tostring_rgb())
    plt.close(fig)
    return frame

# ============ SLIDE 6: Corners Are Unique ============
def render_slide6(progress):
    """Show why corners are unique."""
    fig = plt.figure(figsize=(16, 9), facecolor=bg_color)

    fig.text(0.5, 0.94, "Why Corners Are Better",
             fontsize=36, fontweight='bold', color=text_color, ha='center')

    fig.text(0.5, 0.87, "Corners are unique and can be precisely located",
             fontsize=18, color=corner_color, ha='center', style='italic', fontweight='bold')

    # Create corner illustration
    ax = fig.add_axes([0.25, 0.30, 0.50, 0.50])

    # Draw an L-shaped corner
    corner_img = np.ones((200, 300)) * 200
    corner_img[100:, 100:200] = 80
    ax.imshow(corner_img, cmap='gray', vmin=0, vmax=255)
    ax.axis('off')

    # Draw window at corner
    if progress > 0.3:
        alpha = min(1.0, (progress - 0.3) * 2)
        rect = Rectangle((80, 80), 40, 40,
                         fill=False, edgecolor=corner_color, linewidth=4, alpha=alpha)
        ax.add_patch(rect)

        # Draw arrows showing change in all directions
        arrows = [
            (100, 100, 30, 0),   # right
            (100, 100, 0, 30),   # down
            (100, 100, 21, 21),  # diagonal
        ]
        for ax_x, ay, dx, dy in arrows:
            ax.annotate('', xy=(ax_x + dx, ay + dy), xytext=(ax_x, ay),
                       arrowprops=dict(arrowstyle='->', color='yellow', lw=3), alpha=alpha)

    ax.set_title("A corner can only match ONE location!", fontsize=16, fontweight='bold',
                color=corner_color, pad=10)

    # Explanation
    if progress > 0.6:
        alpha = min(1.0, (progress - 0.6) * 2.5)
        fig.text(0.5, 0.18, "The corner point is precisely identifiable",
                fontsize=20, fontweight='bold', color=corner_color, ha='center', alpha=alpha)
        fig.text(0.5, 0.10, "Moving in ANY direction changes what we see inside the window",
                fontsize=14, color='#666666', ha='center', style='italic', alpha=alpha)

    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    frame = Image.frombytes("RGB", (w, h), fig.canvas.tostring_rgb())
    plt.close(fig)
    return frame

# ============ SLIDE 7: Corner Detection on Real Image ============
def render_slide7(progress):
    """Show corner detection on the buoy image."""
    fig = plt.figure(figsize=(16, 9), facecolor=bg_color)

    fig.text(0.5, 0.94, "Corner Detection in Practice",
             fontsize=36, fontweight='bold', color=text_color, ha='center')

    # Harris corner detection
    from scipy.ndimage import maximum_filter

    blurred = gaussian_filter(gray, sigma=1.5)
    Iy, Ix = np.gradient(blurred)
    Ixx = gaussian_filter(Ix * Ix, sigma=2)
    Iyy = gaussian_filter(Iy * Iy, sigma=2)
    Ixy = gaussian_filter(Ix * Iy, sigma=2)

    k = 0.04
    det = Ixx * Iyy - Ixy * Ixy
    trace = Ixx + Iyy
    R = det - k * trace * trace

    R_max = maximum_filter(R, size=15)
    corners = (R == R_max) & (R > 0.01 * R.max())
    y_coords, x_coords = np.where(corners)

    # Sort by response and take top corners
    responses = R[corners]
    sorted_idx = np.argsort(responses)[::-1][:100]
    corner_points = list(zip(x_coords[sorted_idx], y_coords[sorted_idx]))

    # Show image with corners
    ax = fig.add_axes([0.20, 0.18, 0.60, 0.65])
    ax.imshow(img_array)
    ax.set_title("Harris Corner Detection", fontsize=18, fontweight='bold',
                color=corner_color, pad=12)
    ax.axis('off')

    # Draw corners progressively
    num_corners = int(len(corner_points) * progress)
    for x, y in corner_points[:num_corners]:
        circle = Circle((x, y), 6, fill=False, edgecolor=corner_color, linewidth=2)
        ax.add_patch(circle)
        ax.plot(x, y, 'o', color=corner_color, markersize=3)

    # Info text
    fig.text(0.5, 0.08, f"Detected {num_corners} corner points",
             fontsize=16, fontweight='bold', color=corner_color, ha='center')

    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    frame = Image.frombytes("RGB", (w, h), fig.canvas.tostring_rgb())
    plt.close(fig)
    return frame

# ============ SLIDE 8: Summary ============
def render_slide8(progress):
    """Summary comparing edges and corners."""
    fig = plt.figure(figsize=(16, 9), facecolor=bg_color)

    fig.text(0.5, 0.94, "Edges vs Corners: Summary",
             fontsize=36, fontweight='bold', color=text_color, ha='center')

    # Create comparison table
    ax = fig.add_axes([0.1, 0.25, 0.8, 0.60])
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    ax.axis('off')

    # Headers
    fig.text(0.35, 0.82, "Edges", fontsize=24, fontweight='bold', color=edge_color, ha='center')
    fig.text(0.70, 0.82, "Corners", fontsize=24, fontweight='bold', color=corner_color, ha='center')

    # Comparison rows
    comparisons = [
        ("Gradient Direction", "ONE direction", "MULTIPLE directions"),
        ("Uniqueness", "Ambiguous along edge", "Precisely locatable"),
        ("Matching", "Can slide along edge", "Unique match only"),
        ("Detection", "First derivative (Sobel)", "Second derivative (Harris)"),
        ("Use Case", "Object boundaries", "Feature matching, tracking"),
    ]

    for i, (category, edge_val, corner_val) in enumerate(comparisons):
        if progress > i * 0.15:
            alpha = min(1.0, (progress - i * 0.15) * 4)
            y = 0.72 - i * 0.10

            fig.text(0.12, y, category + ":", fontsize=14, fontweight='bold',
                    color=text_color, ha='left', alpha=alpha)
            fig.text(0.35, y, edge_val, fontsize=13, color=edge_color,
                    ha='center', alpha=alpha)
            fig.text(0.70, y, corner_val, fontsize=13, color=corner_color,
                    ha='center', fontweight='bold', alpha=alpha)

    # Bottom conclusion
    if progress > 0.8:
        alpha = min(1.0, (progress - 0.8) * 5)
        fig.text(0.5, 0.12, "Corners are preferred as feature points because they are",
                fontsize=16, color=text_color, ha='center', alpha=alpha)
        fig.text(0.5, 0.06, "REPEATABLE • DISTINCTIVE • PRECISELY LOCALIZABLE",
                fontsize=18, fontweight='bold', color=corner_color, ha='center', alpha=alpha)

    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    frame = Image.frombytes("RGB", (w, h), fig.canvas.tostring_rgb())
    plt.close(fig)
    return frame

# ============ GENERATE ALL SLIDES ============
print("Generating corner detection slides...")

print("Slide 1: Introduction...")
generate_slide_gif(render_slide1, "corner_slide1_intro.gif", fade_frames=15, hold_frames=20)

print("Slide 2: Three types of regions...")
generate_slide_gif(render_slide2, "corner_slide2_regions.gif", fade_frames=25, hold_frames=25)

print("Slide 3: Sliding window test...")
generate_slide_gif(render_slide3, "corner_slide3_sliding_window.gif", fade_frames=30, hold_frames=25)

print("Slide 4: Edges on real image...")
generate_slide_gif(render_slide4, "corner_slide4_edges.gif", fade_frames=20, hold_frames=20)

print("Slide 5: Aperture problem...")
generate_slide_gif(render_slide5, "corner_slide5_aperture.gif", fade_frames=25, hold_frames=25)

print("Slide 6: Why corners are better...")
generate_slide_gif(render_slide6, "corner_slide6_corners_better.gif", fade_frames=20, hold_frames=25)

print("Slide 7: Corner detection on image...")
generate_slide_gif(render_slide7, "corner_slide7_detection.gif", fade_frames=30, hold_frames=25)

print("Slide 8: Summary...")
generate_slide_gif(render_slide8, "corner_slide8_summary.gif", fade_frames=25, hold_frames=30)

print("\nAll 8 corner detection slides generated!")
