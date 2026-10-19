"""Generate a title slide for Canny edge detection pipeline."""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import os

bg_color = "white"
text_color = "#222222"

step_colors = {
    1: "#3498db",  # Blue - Gaussian
    2: "#e74c3c",  # Red - Sobel
    3: "#9b59b6",  # Purple - Magnitude
    4: "#f39c12",  # Orange - NMS
    5: "#1abc9c",  # Teal - Threshold
    6: "#27ae60",  # Green - Final
}

fig = plt.figure(figsize=(16, 9), facecolor=bg_color)

# Main title
fig.text(0.5, 0.92, "Canny Edge Detection",
         fontsize=42, fontweight='bold', color=text_color, ha='center', va='center')

fig.text(0.5, 0.84, "A Multi-Step Image Processing Pipeline",
         fontsize=20, color='#666666', ha='center', va='center', style='italic')

# Pipeline visualization
ax = fig.add_axes([0.05, 0.15, 0.90, 0.62])
ax.set_xlim(0, 10)
ax.set_ylim(0, 6)
ax.axis('off')

# Step boxes - arranged in two rows
steps = [
    (1, "Step 1", "Gaussian\nBlur", "Noise\nReduction"),
    (2, "Step 2", "Gradient\nCalculation", "Sobel\nFilters"),
    (3, "Step 3", "Magnitude &\nDirection", "Edge Strength\n& Angle"),
    (4, "Step 4", "Non-Maximum\nSuppression", "Edge\nThinning"),
    (5, "Step 5", "Double\nThresholding", "Strong vs\nWeak Edges"),
    (6, "Step 6", "Hysteresis", "Edge\nTracking"),
]

# Top row: steps 1-3
# Bottom row: steps 4-6
positions_top = [(0.8, 4.2), (3.5, 4.2), (6.2, 4.2)]
positions_bottom = [(8.9, 4.2), (8.9, 1.5), (6.2, 1.5), (3.5, 1.5), (0.8, 1.5)]

# Actually let's do a snake pattern: 1-2-3 on top, then 4-5-6 on bottom going right to left
# No wait, let's do a cleaner 2-row layout

# Row 1: Steps 1, 2, 3
# Row 2: Steps 4, 5, 6
box_width = 2.5
box_height = 1.8
row1_y = 4.0
row2_y = 1.2
x_positions = [0.8, 3.7, 6.6]

for idx, (step_num, step_label, step_name, step_desc) in enumerate(steps[:3]):
    x = x_positions[idx]
    y = row1_y
    color = step_colors[step_num]

    # Draw box
    box = FancyBboxPatch((x, y), box_width, box_height,
                          boxstyle="round,pad=0.05,rounding_size=0.2",
                          facecolor=color, edgecolor=color, linewidth=3, alpha=0.9)
    ax.add_patch(box)

    # Step label
    ax.text(x + box_width/2, y + box_height - 0.25, step_label,
            fontsize=11, fontweight='bold', color='white', ha='center', va='top')

    # Step name
    ax.text(x + box_width/2, y + box_height/2 + 0.1, step_name,
            fontsize=14, fontweight='bold', color='white', ha='center', va='center',
            linespacing=1.2)

    # Step description
    ax.text(x + box_width/2, y + 0.25, step_desc,
            fontsize=10, color='white', ha='center', va='bottom', alpha=0.9,
            linespacing=1.1)

# Arrows between top row
for i in range(2):
    ax.annotate('', xy=(x_positions[i+1] - 0.1, row1_y + box_height/2),
                xytext=(x_positions[i] + box_width + 0.1, row1_y + box_height/2),
                arrowprops=dict(arrowstyle='->', color='#333333', lw=3))

# Bottom row: Steps 4, 5, 6
for idx, (step_num, step_label, step_name, step_desc) in enumerate(steps[3:]):
    x = x_positions[idx]
    y = row2_y
    color = step_colors[step_num]

    # Draw box
    box = FancyBboxPatch((x, y), box_width, box_height,
                          boxstyle="round,pad=0.05,rounding_size=0.2",
                          facecolor=color, edgecolor=color, linewidth=3, alpha=0.9)
    ax.add_patch(box)

    # Step label
    ax.text(x + box_width/2, y + box_height - 0.25, step_label,
            fontsize=11, fontweight='bold', color='white', ha='center', va='top')

    # Step name
    ax.text(x + box_width/2, y + box_height/2 + 0.1, step_name,
            fontsize=14, fontweight='bold', color='white', ha='center', va='center',
            linespacing=1.2)

    # Step description
    ax.text(x + box_width/2, y + 0.25, step_desc,
            fontsize=10, color='white', ha='center', va='bottom', alpha=0.9,
            linespacing=1.1)

# Arrows between bottom row
for i in range(2):
    ax.annotate('', xy=(x_positions[i+1] - 0.1, row2_y + box_height/2),
                xytext=(x_positions[i] + box_width + 0.1, row2_y + box_height/2),
                arrowprops=dict(arrowstyle='->', color='#333333', lw=3))


# Input/Output labels
ax.text(-0.1, row1_y + box_height/2, "INPUT\nImage",
        fontsize=12, fontweight='bold', color='#666666', ha='right', va='center')
ax.annotate('', xy=(x_positions[0] - 0.1, row1_y + box_height/2),
            xytext=(0.3, row1_y + box_height/2),
            arrowprops=dict(arrowstyle='->', color='#666666', lw=2))

ax.text(x_positions[2] + box_width + 0.6, row2_y + box_height/2, "OUTPUT\nEdges",
        fontsize=12, fontweight='bold', color=step_colors[6], ha='left', va='center')
ax.annotate('', xy=(x_positions[2] + box_width + 0.5, row2_y + box_height/2),
            xytext=(x_positions[2] + box_width + 0.1, row2_y + box_height/2),
            arrowprops=dict(arrowstyle='->', color=step_colors[6], lw=2))

# Footer
fig.text(0.5, 0.06, "Each step builds on the previous — a classic example of an image processing pipeline",
         fontsize=14, color='#666666', ha='center', va='center', style='italic')

# Save
out_path = os.path.join(os.path.dirname(__file__), "demo_photos", "canny_title_slide.png")
fig.savefig(out_path, dpi=150, facecolor=bg_color, bbox_inches='tight', pad_inches=0.1)
plt.close(fig)

print(f"Slide saved to: {out_path}")
