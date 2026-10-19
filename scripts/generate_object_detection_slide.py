"""Generate an overview slide for Object Recognition & Detection."""

import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import matplotlib.patches as patches
from PIL import Image
import numpy as np
import os

# --- Configuration ---
bg_color = "white"
text_color = "#222222"
accent = "#27ae60"
accent2 = "#2980b9"
accent3 = "#8e44ad"

# --- Load the detection image ---
img_path = os.path.join(os.path.dirname(__file__), "demo_photos", "deadly_detection.jpg")
img = Image.open(img_path)

# Resize for display
max_size = 600
scale = max_size / max(img.size)
display_size = (int(img.size[0] * scale), int(img.size[1] * scale))
img = img.resize(display_size, Image.LANCZOS)
arr = np.array(img)

# --- Create the slide ---
fig = plt.figure(figsize=(16, 10), facecolor=bg_color)
gs = GridSpec(3, 2, figure=fig, height_ratios=[0.12, 0.55, 0.33],
              width_ratios=[0.55, 0.45], hspace=0.2, wspace=0.15)

# --- Title ---
ax_title = fig.add_subplot(gs[0, :])
ax_title.set_facecolor(bg_color)
ax_title.axis('off')
ax_title.text(0.5, 0.6, "Object Recognition & Detection",
              fontsize=32, fontweight='bold', color=text_color,
              ha='center', va='center', transform=ax_title.transAxes)
ax_title.text(0.5, 0.05, "High-Level Computer Vision",
              fontsize=14, color='#888888', style='italic',
              ha='center', va='center', transform=ax_title.transAxes)

# --- Detection image ---
ax_img = fig.add_subplot(gs[1, 0])
ax_img.imshow(arr)
ax_img.set_title("Object Detection in Action", fontsize=13, fontweight='bold',
                 color=accent, pad=10)
ax_img.set_xticks([])
ax_img.set_yticks([])
for spine in ax_img.spines.values():
    spine.set_edgecolor(accent)
    spine.set_linewidth(2)

# --- Key concepts panel ---
ax_concepts = fig.add_subplot(gs[1, 1])
ax_concepts.set_facecolor('#f8f9fa')
ax_concepts.axis('off')

# Left accent bar
ax_concepts.add_patch(patches.Rectangle((0, 0), 0.02, 1, transform=ax_concepts.transAxes,
                                         facecolor=accent, edgecolor='none'))

# Section entries: (y_pos, header, header_color, header_size, body_lines)
sections = [
    (0.97, "Core Tasks", accent, 16, []),
    (0.88, "Image Classification", accent2, 13,
     ["Assign a single label to an image",
      "\"This image contains a rifle\""]),
    (0.68, "Object Detection", accent2, 13,
     ["Localize objects with bounding boxes",
      "+ class labels & confidence scores"]),
    (0.48, "Object Recognition", accent2, 13,
     ["Identify specific instances of objects",
      "(e.g., distinguish between rifle models)"]),
]

for y, header, color, size, body_lines in sections:
    ax_concepts.text(0.08, y, header, fontsize=size, color=color,
                     ha='left', va='top', transform=ax_concepts.transAxes,
                     fontfamily='sans-serif', fontweight='bold')
    for j, line in enumerate(body_lines):
        ax_concepts.text(0.10, y - 0.07 - j * 0.06, line, fontsize=11,
                         color=text_color, ha='left', va='top',
                         transform=ax_concepts.transAxes,
                         fontfamily='sans-serif')

# --- Bottom panel: pipeline and key info ---
ax_bottom = fig.add_subplot(gs[2, :])
ax_bottom.set_facecolor(bg_color)
ax_bottom.axis('off')

# Pipeline boxes
pipeline_items = [
    ("Input Image", "#3498db"),
    ("Feature\nExtraction", "#2980b9"),
    ("Region\nProposal", "#8e44ad"),
    ("Classification\n& Localization", "#27ae60"),
    ("Detections\n(class + bbox)", "#e67e22"),
]

box_width = 0.15
box_height = 0.55
start_x = 0.05
y_center = 0.5

for i, (label, color) in enumerate(pipeline_items):
    x = start_x + i * 0.19
    box = patches.FancyBboxPatch((x, y_center - box_height / 2), box_width, box_height,
                                  transform=ax_bottom.transAxes,
                                  boxstyle="round,pad=0.02",
                                  facecolor=color, edgecolor='white',
                                  alpha=0.85, linewidth=2)
    ax_bottom.add_patch(box)
    ax_bottom.text(x + box_width / 2, y_center, label, fontsize=11,
                   color='white', fontweight='bold',
                   ha='center', va='center', transform=ax_bottom.transAxes,
                   linespacing=1.3)

    # Arrow between boxes
    if i < len(pipeline_items) - 1:
        arrow_x = x + box_width + 0.01
        ax_bottom.text(arrow_x + 0.01, y_center, '\u2192', fontsize=22,
                       color='#bdc3c7', ha='center', va='center',
                       transform=ax_bottom.transAxes, fontweight='bold')

# Key methods label
ax_bottom.text(0.5, -0.05, "Key Methods: R-CNN  \u2022  YOLO  \u2022  SSD  \u2022  Faster R-CNN  \u2022  DETR",
               fontsize=12, color='#95a5a6', ha='center', va='top',
               transform=ax_bottom.transAxes, style='italic')

plt.tight_layout()

# Save
out_path = os.path.join(os.path.dirname(__file__), "demo_photos", "object_detection_slide.png")
fig.savefig(out_path, dpi=150, facecolor=bg_color, bbox_inches='tight', pad_inches=0.2)
plt.close(fig)

print(f"Slide saved to: {out_path}")
