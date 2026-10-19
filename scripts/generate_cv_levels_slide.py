"""Generate a slide contrasting Low, Mid, and High Level Computer Vision."""

from PIL import Image, ImageDraw, ImageFont
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import matplotlib.patches as patches
from scipy import ndimage
import os

# --- Load image ---
img_path = os.path.join(os.path.dirname(__file__), "demo_photos", "Buoy #2 Patrick SOFAR Deployment.JPG")
img = Image.open(img_path)

# Resize for display
max_size = 400
scale = max_size / max(img.size)
display_size = (int(img.size[0] * scale), int(img.size[1] * scale))
img = img.resize(display_size, Image.LANCZOS)
arr = np.array(img)
gray = np.array(img.convert("L"))

# --- Generate examples for each level ---

# Low Level: Edge detection (Sobel)
def sobel_edges(image):
    """Apply Sobel edge detection."""
    sobel_x = ndimage.sobel(image.astype(float), axis=1)
    sobel_y = ndimage.sobel(image.astype(float), axis=0)
    magnitude = np.sqrt(sobel_x**2 + sobel_y**2)
    magnitude = (magnitude / magnitude.max() * 255).astype(np.uint8)
    return magnitude

edges = sobel_edges(gray)

# Mid Level: Simple segmentation (threshold-based regions)
def simple_segmentation(image):
    """Create a simple color-based segmentation visualization."""
    # Convert to HSV for better color segmentation
    from colorsys import rgb_to_hsv
    h, w, _ = image.shape
    segmented = np.zeros((h, w, 3), dtype=np.uint8)

    # Define color regions based on intensity and color
    gray_img = np.mean(image, axis=2)

    # Sky region (top, lighter)
    sky_mask = (gray_img > 150) & (np.arange(h)[:, None] < h * 0.4)
    # Water region (blue-green, middle-bottom)
    water_mask = (image[:,:,2] > image[:,:,0] - 20) & (gray_img > 80) & (gray_img < 200)
    # Object regions (yellow buoy - high red and green)
    yellow_mask = (image[:,:,0] > 150) & (image[:,:,1] > 150) & (image[:,:,2] < 150)
    # Dark regions (person, boat)
    dark_mask = gray_img < 80

    # Assign colors to segments
    segmented[sky_mask] = [135, 206, 235]  # Sky blue
    segmented[water_mask & ~sky_mask] = [0, 119, 190]  # Ocean blue
    segmented[yellow_mask] = [255, 215, 0]  # Gold for buoy
    segmented[dark_mask & ~yellow_mask] = [64, 64, 64]  # Dark gray

    # Fill remaining with a neutral color
    remaining = ~(sky_mask | water_mask | yellow_mask | dark_mask)
    segmented[remaining] = [128, 128, 128]

    return segmented

segmented = simple_segmentation(arr)

# High Level: Object detection visualization (simulated bounding boxes + labels)
def create_detection_visualization(image):
    """Create a visualization with bounding boxes and labels."""
    fig_temp, ax_temp = plt.subplots(figsize=(6, 4))
    ax_temp.imshow(image)

    # Add bounding boxes for detected "objects"
    # Person
    person_box = patches.Rectangle((20, 80), 200, 280,
                                    linewidth=3, edgecolor='#2ecc71', facecolor='none')
    ax_temp.add_patch(person_box)
    ax_temp.text(25, 75, 'Person: 94%', fontsize=10, color='white',
                fontweight='bold', bbox=dict(boxstyle='round', facecolor='#2ecc71', alpha=0.8))

    # Buoy
    buoy_box = patches.Rectangle((200, 60), 150, 180),
    buoy_rect = patches.Rectangle((200, 60), 150, 180,
                                   linewidth=3, edgecolor='#f39c12', facecolor='none')
    ax_temp.add_patch(buoy_rect)
    ax_temp.text(205, 55, 'Buoy: 89%', fontsize=10, color='white',
                fontweight='bold', bbox=dict(boxstyle='round', facecolor='#f39c12', alpha=0.8))

    # Boat
    boat_box = patches.Rectangle((0, 280), 280, 100,
                                  linewidth=3, edgecolor='#3498db', facecolor='none')
    ax_temp.add_patch(boat_box)
    ax_temp.text(5, 275, 'Boat: 87%', fontsize=10, color='white',
                fontweight='bold', bbox=dict(boxstyle='round', facecolor='#3498db', alpha=0.8))

    # Water
    water_box = patches.Rectangle((250, 200), 150, 180,
                                   linewidth=3, edgecolor='#9b59b6', facecolor='none')
    ax_temp.add_patch(water_box)
    ax_temp.text(255, 195, 'Water: 99%', fontsize=10, color='white',
                fontweight='bold', bbox=dict(boxstyle='round', facecolor='#9b59b6', alpha=0.8))

    ax_temp.axis('off')

    fig_temp.canvas.draw()
    detection_img = np.frombuffer(fig_temp.canvas.tostring_rgb(), dtype=np.uint8)
    detection_img = detection_img.reshape(fig_temp.canvas.get_width_height()[::-1] + (3,))
    plt.close(fig_temp)

    return detection_img

detection_viz = create_detection_visualization(arr)

# --- Create the main slide ---
bg_color = "white"
text_color = "#222222"
accent_colors = {
    'low': '#e74c3c',      # Red
    'mid': '#f39c12',      # Orange
    'high': '#27ae60'      # Green
}

fig = plt.figure(figsize=(16, 10), facecolor=bg_color)
gs = GridSpec(4, 3, figure=fig, height_ratios=[0.12, 0.08, 0.45, 0.35],
              hspace=0.25, wspace=0.15)

# Main title
ax_title = fig.add_subplot(gs[0, :])
ax_title.set_facecolor(bg_color)
ax_title.axis('off')
ax_title.text(0.5, 0.5, "Levels of Computer Vision",
              fontsize=28, fontweight='bold', color=text_color,
              ha='center', va='center', transform=ax_title.transAxes)

# Column headers
headers = [
    ("Low Level", accent_colors['low'], "Pixel Operations"),
    ("Mid Level", accent_colors['mid'], "Feature & Region Analysis"),
    ("High Level", accent_colors['high'], "Semantic Understanding")
]

for i, (title, color, subtitle) in enumerate(headers):
    ax = fig.add_subplot(gs[1, i])
    ax.set_facecolor(bg_color)
    ax.axis('off')
    ax.text(0.5, 0.7, title, fontsize=18, fontweight='bold', color=color,
            ha='center', va='center', transform=ax.transAxes)
    ax.text(0.5, 0.2, subtitle, fontsize=11, color='#666666',
            ha='center', va='center', transform=ax.transAxes, style='italic')

# Image examples
# Low Level - Edge Detection
ax_low = fig.add_subplot(gs[2, 0])
ax_low.imshow(edges, cmap='gray')
ax_low.set_title("Edge Detection", fontsize=12, fontweight='bold',
                 color=accent_colors['low'], pad=10)
ax_low.set_xticks([])
ax_low.set_yticks([])
for spine in ax_low.spines.values():
    spine.set_edgecolor(accent_colors['low'])
    spine.set_linewidth(2)

# Mid Level - Segmentation
ax_mid = fig.add_subplot(gs[2, 1])
ax_mid.imshow(segmented)
ax_mid.set_title("Segmentation", fontsize=12, fontweight='bold',
                 color=accent_colors['mid'], pad=10)
ax_mid.set_xticks([])
ax_mid.set_yticks([])
for spine in ax_mid.spines.values():
    spine.set_edgecolor(accent_colors['mid'])
    spine.set_linewidth(2)

# High Level - Object Detection
ax_high = fig.add_subplot(gs[2, 2])
ax_high.imshow(detection_viz)
ax_high.set_title("Object Detection", fontsize=12, fontweight='bold',
                  color=accent_colors['high'], pad=10)
ax_high.set_xticks([])
ax_high.set_yticks([])
for spine in ax_high.spines.values():
    spine.set_edgecolor(accent_colors['high'])
    spine.set_linewidth(2)

# Description boxes
descriptions = [
    # Low Level
    (
        "Input: Raw pixels\n"
        "Output: Processed pixels\n\n"
        "Examples:\n"
        "  - Edge detection\n"
        "  - Filtering & denoising\n"
        "  - Color conversion\n"
        "  - Histogram equalization\n"
        "  - Morphological operations"
    ),
    # Mid Level
    (
        "Input: Pixels / Low-level features\n"
        "Output: Regions & features\n\n"
        "Examples:\n"
        "  - Image segmentation\n"
        "  - Feature detection (SIFT, ORB)\n"
        "  - Optical flow\n"
        "  - Stereo matching\n"
        "  - Contour detection"
    ),
    # High Level
    (
        "Input: Image / Features\n"
        "Output: Semantic labels\n\n"
        "Examples:\n"
        "  - Object detection\n"
        "  - Image classification\n"
        "  - Scene recognition\n"
        "  - Action recognition\n"
        "  - Image captioning"
    )
]

for i, (desc, color) in enumerate(zip(descriptions, accent_colors.values())):
    ax = fig.add_subplot(gs[3, i])
    ax.set_facecolor('#f8f9fa')
    ax.axis('off')

    # Add a colored left border effect
    ax.add_patch(patches.Rectangle((0, 0), 0.02, 1, transform=ax.transAxes,
                                    facecolor=color, edgecolor='none'))

    ax.text(0.08, 0.95, desc, fontsize=10, color=text_color,
            ha='left', va='top', transform=ax.transAxes,
            fontfamily='sans-serif', linespacing=1.4)

# Add arrow showing progression
arrow_y = 0.52
for i in range(2):
    arrow_x = 0.33 + i * 0.33
    fig.text(arrow_x, arrow_y, '\u2192', fontsize=30, color='#bdc3c7',
             ha='center', va='center', fontweight='bold')

# Add complexity indicator
fig.text(0.5, 0.02,
         "Complexity & Abstraction Level  \u2192",
         fontsize=11, color='#95a5a6', ha='center', va='bottom',
         style='italic')

plt.tight_layout()

# Save the slide
out_path = os.path.join(os.path.dirname(__file__), "demo_photos", "cv_levels_slide.png")
fig.savefig(out_path, dpi=150, facecolor=bg_color, bbox_inches='tight', pad_inches=0.2)
plt.close(fig)

print(f"Slide saved to: {out_path}")
