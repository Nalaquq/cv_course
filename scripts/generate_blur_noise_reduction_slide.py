"""Generate a slide showing progressive Gaussian blur for noise reduction."""

from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy.ndimage import gaussian_filter
import os

# --- Load image ---
img_path = os.path.join(os.path.dirname(__file__), "demo_photos", "drone quinhagak.png")
img = Image.open(img_path).convert("RGB")

# Resize for display
display_size = (400, 300)
img = img.resize(display_size, Image.LANCZOS)
arr = np.array(img, dtype=np.float64)

# Apply different levels of Gaussian blur
# sigma controls the blur amount
arr_light = np.stack([gaussian_filter(arr[:,:,c], sigma=1.0) for c in range(3)], axis=2)
arr_medium = np.stack([gaussian_filter(arr[:,:,c], sigma=2.5) for c in range(3)], axis=2)
arr_heavy = np.stack([gaussian_filter(arr[:,:,c], sigma=5.0) for c in range(3)], axis=2)

# Convert back to uint8 for display
arr_orig = arr.astype(np.uint8)
arr_light = arr_light.astype(np.uint8)
arr_medium = arr_medium.astype(np.uint8)
arr_heavy = arr_heavy.astype(np.uint8)

bg_color = "white"
text_color = "#222222"
accent_color = "#27ae60"

# --- Create the slide ---
fig = plt.figure(figsize=(16, 9), facecolor=bg_color)

# Main title
fig.text(0.5, 0.95, "Image Blurring and Smoothing",
         fontsize=32, fontweight='bold', color=text_color,
         ha='center', va='center')

# Layout - single row of images, maximized
gs = GridSpec(1, 4, figure=fig,
              width_ratios=[1, 1, 1, 1],
              left=0.03, right=0.97, top=0.88, bottom=0.08,
              wspace=0.08)

# === Four images with increasing blur ===

# Original
ax_orig = fig.add_subplot(gs[0])
ax_orig.imshow(arr_orig)
ax_orig.set_title("Original Image", fontsize=14, fontweight='bold', color=text_color, pad=10)
ax_orig.set_xlabel("σ = 0 (no blur)", fontsize=11, color='#e74c3c', fontweight='bold')
ax_orig.set_xticks([])
ax_orig.set_yticks([])
for spine in ax_orig.spines.values():
    spine.set_edgecolor('#e74c3c')
    spine.set_linewidth(2)

# Light blur
ax_light = fig.add_subplot(gs[1])
ax_light.imshow(arr_light)
ax_light.set_title("Light Blur", fontsize=14, fontweight='bold', color=text_color, pad=10)
ax_light.set_xlabel("σ = 1.0", fontsize=11, color='#f39c12', fontweight='bold')
ax_light.set_xticks([])
ax_light.set_yticks([])
for spine in ax_light.spines.values():
    spine.set_edgecolor('#f39c12')
    spine.set_linewidth(2)

# Medium blur
ax_med = fig.add_subplot(gs[2])
ax_med.imshow(arr_medium)
ax_med.set_title("Medium Blur", fontsize=14, fontweight='bold', color=text_color, pad=10)
ax_med.set_xlabel("σ = 2.5", fontsize=11, color='#3498db', fontweight='bold')
ax_med.set_xticks([])
ax_med.set_yticks([])
for spine in ax_med.spines.values():
    spine.set_edgecolor('#3498db')
    spine.set_linewidth(2)

# Heavy blur
ax_heavy = fig.add_subplot(gs[3])
ax_heavy.imshow(arr_heavy)
ax_heavy.set_title("Heavy Blur", fontsize=14, fontweight='bold', color=text_color, pad=10)
ax_heavy.set_xlabel("σ = 5.0", fontsize=11, color='#27ae60', fontweight='bold')
ax_heavy.set_xticks([])
ax_heavy.set_yticks([])
for spine in ax_heavy.spines.values():
    spine.set_edgecolor('#27ae60')
    spine.set_linewidth(2)

# Save the slide
out_path = os.path.join(os.path.dirname(__file__), "demo_photos", "blur_noise_reduction_slide.png")
fig.savefig(out_path, dpi=150, facecolor=bg_color, bbox_inches='tight', pad_inches=0.1)
plt.close(fig)

print(f"Slide saved to: {out_path}")
