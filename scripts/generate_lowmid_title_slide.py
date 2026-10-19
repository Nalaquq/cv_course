"""Generate a title slide for Low & Mid Level Computer Vision lecture."""

from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import matplotlib.patches as patches
from scipy import ndimage
from scipy.ndimage import gaussian_filter
import os

# --- Load image ---
img_path = os.path.join(os.path.dirname(__file__), "demo_photos", "Buoy #2 Patrick SOFAR Deployment.JPG")
img = Image.open(img_path)

# Resize for display
max_size = 280
scale = max_size / max(img.size)
display_size = (int(img.size[0] * scale), int(img.size[1] * scale))
img = img.resize(display_size, Image.LANCZOS)
arr = np.array(img)
gray = np.array(img.convert("L"))

# --- Generate Low Level Examples ---

# 1. Edge Detection (Sobel)
def sobel_edges(image):
    sobel_x = ndimage.sobel(image.astype(float), axis=1)
    sobel_y = ndimage.sobel(image.astype(float), axis=0)
    magnitude = np.sqrt(sobel_x**2 + sobel_y**2)
    magnitude = (magnitude / magnitude.max() * 255).astype(np.uint8)
    return magnitude

edges = sobel_edges(gray)

# 2. Gaussian Blur
blurred = gaussian_filter(arr, sigma=(3, 3, 0))

# 3. Sharpening (using unsharp mask)
def sharpen(image, sigma=1, strength=1.5):
    blurred = gaussian_filter(image.astype(float), sigma=(sigma, sigma, 0))
    sharpened = image + strength * (image - blurred)
    return np.clip(sharpened, 0, 255).astype(np.uint8)

sharpened = sharpen(arr)

# --- Generate Mid Level Examples ---

# 1. Segmentation
def color_segmentation(image):
    h, w, _ = image.shape
    segmented = np.zeros((h, w, 3), dtype=np.uint8)
    gray_img = np.mean(image, axis=2)

    # Sky region
    sky_mask = (gray_img > 150) & (np.arange(h)[:, None] < h * 0.35)
    # Water region
    water_mask = (image[:,:,2] > image[:,:,0] - 30) & (gray_img > 70) & (gray_img < 200) & ~sky_mask
    # Yellow buoy
    yellow_mask = (image[:,:,0] > 140) & (image[:,:,1] > 140) & (image[:,:,2] < 140)
    # Dark regions
    dark_mask = gray_img < 70

    segmented[sky_mask] = [135, 206, 235]
    segmented[water_mask] = [0, 119, 190]
    segmented[yellow_mask] = [255, 215, 0]
    segmented[dark_mask & ~yellow_mask] = [64, 64, 64]
    remaining = ~(sky_mask | water_mask | yellow_mask | dark_mask)
    segmented[remaining] = [120, 120, 120]

    return segmented

segmented = color_segmentation(arr)

# 2. Corner Detection (Harris-like visualization)
def detect_corners(image):
    """Simple corner detection visualization."""
    from scipy.ndimage import maximum_filter, minimum_filter

    # Compute gradients
    Ix = ndimage.sobel(image.astype(float), axis=1)
    Iy = ndimage.sobel(image.astype(float), axis=0)

    # Harris corner response
    Ixx = gaussian_filter(Ix * Ix, sigma=2)
    Iyy = gaussian_filter(Iy * Iy, sigma=2)
    Ixy = gaussian_filter(Ix * Iy, sigma=2)

    det = Ixx * Iyy - Ixy ** 2
    trace = Ixx + Iyy
    k = 0.04
    response = det - k * trace ** 2

    # Find local maxima
    local_max = maximum_filter(response, size=10)
    corners = (response == local_max) & (response > response.max() * 0.01)

    return corners

corners = detect_corners(gray)

# 3. Contour Detection
def detect_contours(image):
    """Create contour visualization."""
    # Use Laplacian for contours
    laplacian = ndimage.laplace(image.astype(float))
    contours = np.abs(laplacian)
    contours = (contours / contours.max() * 255).astype(np.uint8)
    # Threshold to get cleaner contours
    contours = (contours > 30).astype(np.uint8) * 255
    return contours

contours = detect_contours(gray)

# --- Create the title slide ---
bg_color = "white"
text_color = "#222222"
low_color = '#e74c3c'   # Red
mid_color = '#f39c12'   # Orange

fig = plt.figure(figsize=(16, 9), facecolor=bg_color)

# Main title at top
fig.text(0.5, 0.92, "Low Level & Mid Level Computer Vision",
         fontsize=32, fontweight='bold', color=text_color,
         ha='center', va='center')

# Subtitle
fig.text(0.5, 0.85, "Fundamental Image Processing & Feature Analysis",
         fontsize=14, color='#666666', ha='center', va='center', style='italic')

# Create grid for images
gs = GridSpec(2, 4, figure=fig,
              left=0.05, right=0.95, top=0.78, bottom=0.08,
              hspace=0.35, wspace=0.15)

# --- Low Level Row ---
fig.text(0.03, 0.72, "Low Level", fontsize=18, fontweight='bold',
         color=low_color, ha='left', va='center', rotation=90)

# Original image
ax_orig = fig.add_subplot(gs[0, 0])
ax_orig.imshow(arr)
ax_orig.set_title("Original", fontsize=11, fontweight='bold', color=text_color, pad=5)
ax_orig.set_xticks([])
ax_orig.set_yticks([])
for spine in ax_orig.spines.values():
    spine.set_edgecolor('#cccccc')
    spine.set_linewidth(1)

# Edge Detection
ax_edge = fig.add_subplot(gs[0, 1])
ax_edge.imshow(edges, cmap='gray')
ax_edge.set_title("Edge Detection", fontsize=11, fontweight='bold', color=low_color, pad=5)
ax_edge.set_xticks([])
ax_edge.set_yticks([])
for spine in ax_edge.spines.values():
    spine.set_edgecolor(low_color)
    spine.set_linewidth(2)

# Gaussian Blur
ax_blur = fig.add_subplot(gs[0, 2])
ax_blur.imshow(blurred)
ax_blur.set_title("Gaussian Blur", fontsize=11, fontweight='bold', color=low_color, pad=5)
ax_blur.set_xticks([])
ax_blur.set_yticks([])
for spine in ax_blur.spines.values():
    spine.set_edgecolor(low_color)
    spine.set_linewidth(2)

# Sharpening
ax_sharp = fig.add_subplot(gs[0, 3])
ax_sharp.imshow(sharpened)
ax_sharp.set_title("Sharpening", fontsize=11, fontweight='bold', color=low_color, pad=5)
ax_sharp.set_xticks([])
ax_sharp.set_yticks([])
for spine in ax_sharp.spines.values():
    spine.set_edgecolor(low_color)
    spine.set_linewidth(2)

# --- Mid Level Row ---
fig.text(0.03, 0.32, "Mid Level", fontsize=18, fontweight='bold',
         color=mid_color, ha='left', va='center', rotation=90)

# Original for reference
ax_orig2 = fig.add_subplot(gs[1, 0])
ax_orig2.imshow(arr)
ax_orig2.set_title("Original", fontsize=11, fontweight='bold', color=text_color, pad=5)
ax_orig2.set_xticks([])
ax_orig2.set_yticks([])
for spine in ax_orig2.spines.values():
    spine.set_edgecolor('#cccccc')
    spine.set_linewidth(1)

# Segmentation
ax_seg = fig.add_subplot(gs[1, 1])
ax_seg.imshow(segmented)
ax_seg.set_title("Segmentation", fontsize=11, fontweight='bold', color=mid_color, pad=5)
ax_seg.set_xticks([])
ax_seg.set_yticks([])
for spine in ax_seg.spines.values():
    spine.set_edgecolor(mid_color)
    spine.set_linewidth(2)

# Corner Detection - overlay on original
ax_corner = fig.add_subplot(gs[1, 2])
ax_corner.imshow(arr)
# Overlay corners as red dots
corner_y, corner_x = np.where(corners)
ax_corner.scatter(corner_x, corner_y, c=mid_color, s=8, marker='o', alpha=0.8)
ax_corner.set_title("Corner Detection", fontsize=11, fontweight='bold', color=mid_color, pad=5)
ax_corner.set_xticks([])
ax_corner.set_yticks([])
for spine in ax_corner.spines.values():
    spine.set_edgecolor(mid_color)
    spine.set_linewidth(2)

# Contour Detection
ax_contour = fig.add_subplot(gs[1, 3])
ax_contour.imshow(contours, cmap='gray')
ax_contour.set_title("Contour Detection", fontsize=11, fontweight='bold', color=mid_color, pad=5)
ax_contour.set_xticks([])
ax_contour.set_yticks([])
for spine in ax_contour.spines.values():
    spine.set_edgecolor(mid_color)
    spine.set_linewidth(2)

# Add decorative line under title
line_y = 0.82
fig.add_artist(plt.Line2D([0.2, 0.8], [line_y, line_y],
                          color='#e0e0e0', linewidth=2, transform=fig.transFigure))

# Add brief descriptions at bottom
fig.text(0.25, 0.03,
         "Low Level: Pixel-to-pixel transformations",
         fontsize=10, color=low_color, ha='center', va='center',
         fontweight='bold')
fig.text(0.75, 0.03,
         "Mid Level: Feature extraction & grouping",
         fontsize=10, color=mid_color, ha='center', va='center',
         fontweight='bold')

# Save the slide
out_path = os.path.join(os.path.dirname(__file__), "demo_photos", "lowmid_cv_title_slide.png")
fig.savefig(out_path, dpi=150, facecolor=bg_color, bbox_inches='tight', pad_inches=0.1)
plt.close(fig)

print(f"Title slide saved to: {out_path}")
