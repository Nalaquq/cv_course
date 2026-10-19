"""Generate a slide explaining edges as gradient changes and Laplacian edge detection."""

from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import matplotlib.patches as patches
from scipy import ndimage
import os

# --- Load image ---
img_path = os.path.join(os.path.dirname(__file__), "demo_photos", "quinhagak_uas_ortho_2.png")
img = Image.open(img_path).convert("L")  # Grayscale

# Resize for display - find a region with good edges
img = img.resize((300, 300), Image.LANCZOS)
arr = np.array(img, dtype=np.float64)

# Find a horizontal line with a strong edge for the cross-section
# Analyze the image to find the best row with strong gradient
gradient_by_row = [np.max(np.abs(np.gradient(arr[row, :]))) for row in range(arr.shape[0])]
cross_section_row = np.argmax(gradient_by_row[50:-50]) + 50  # Avoid edges
profile = arr[cross_section_row, :]

# Compute first derivative (gradient)
first_deriv = np.gradient(profile)

# Compute second derivative (approximates Laplacian in 1D)
second_deriv = np.gradient(first_deriv)

# Find the strongest edge region
abs_deriv = np.abs(first_deriv)
peak_idx = np.argmax(abs_deriv)
edge_start = max(0, peak_idx - 30)
edge_end = min(len(profile), peak_idx + 30)

# Create x-axis for plots
x = np.arange(len(profile))

bg_color = "white"
text_color = "#222222"
edge_color = "#e74c3c"
first_color = "#3498db"
second_color = "#9b59b6"

# --- Create the slide ---
fig = plt.figure(figsize=(16, 9), facecolor=bg_color)

# Main title
fig.text(0.5, 0.96, "Edges = Rapid Changes in Intensity (Gradient)",
         fontsize=26, fontweight='bold', color=text_color,
         ha='center', va='center')

fig.text(0.5, 0.91, "The Laplacian (2nd derivative) finds where these changes occur",
         fontsize=14, color='#666666', ha='center', va='center', style='italic')

# Layout
gs = GridSpec(2, 3, figure=fig, height_ratios=[1, 1],
              width_ratios=[0.35, 0.35, 0.30],
              left=0.05, right=0.95, top=0.86, bottom=0.06,
              hspace=0.30, wspace=0.15)

# === TOP LEFT: Original image with cross-section line ===
ax_img = fig.add_subplot(gs[0, 0])
ax_img.imshow(arr, cmap='gray', vmin=0, vmax=255)

# Draw the cross-section line
ax_img.axhline(y=cross_section_row, color=edge_color, linewidth=2, linestyle='--')
ax_img.text(arr.shape[1] + 5, cross_section_row, 'Cross-section', fontsize=10,
            color=edge_color, va='center', fontweight='bold')

# Mark edge region
rect = patches.Rectangle((edge_start, cross_section_row - 15), edge_end - edge_start, 30,
                          linewidth=2, edgecolor=edge_color, facecolor=edge_color, alpha=0.2)
ax_img.add_patch(rect)

ax_img.set_title("Image with Strong Edge", fontsize=14, fontweight='bold', color=text_color, pad=10)
ax_img.set_xlabel("X (pixels)", fontsize=10)
ax_img.set_ylabel("Y (pixels)", fontsize=10)

# === TOP MIDDLE: Intensity profile (cross-section) ===
ax_profile = fig.add_subplot(gs[0, 1])
ax_profile.fill_between(x, 0, profile, alpha=0.3, color='#333333')
ax_profile.plot(x, profile, color='#333333', linewidth=2.5)

# Highlight the edge region
ax_profile.axvspan(edge_start, edge_end, alpha=0.2, color=edge_color)
ax_profile.annotate('EDGE\n(steep slope)', xy=((edge_start + edge_end)/2, 180),
                    fontsize=11, ha='center', color=edge_color, fontweight='bold')

ax_profile.set_title("Intensity Along Cross-Section", fontsize=14, fontweight='bold',
                     color=text_color, pad=10)
ax_profile.set_xlabel("Position (pixels)", fontsize=10)
ax_profile.set_ylabel("Intensity (0-255)", fontsize=10)
ax_profile.set_ylim(0, 280)
ax_profile.set_xlim(0, len(profile))
ax_profile.grid(True, alpha=0.3)

# === TOP RIGHT: Explanation of gradient ===
ax_explain1 = fig.add_subplot(gs[0, 2])
ax_explain1.axis('off')

explain_text = """WHAT IS AN EDGE?

An edge occurs where pixel
intensity changes rapidly.

• Dark pixels → Light pixels
• Or Light → Dark

The STEEPER the change,
the STRONGER the edge.

Think of it like a cliff:
flat areas = no edge
steep cliff = strong edge"""

ax_explain1.text(0.5, 0.95, explain_text, fontsize=13, color=text_color,
                 ha='center', va='top', transform=ax_explain1.transAxes,
                 linespacing=1.5, fontweight='bold',
                 bbox=dict(boxstyle='round,pad=0.5', facecolor='#fef9e7',
                          edgecolor='#f39c12', linewidth=2))

# === BOTTOM LEFT: First derivative (gradient) ===
ax_first = fig.add_subplot(gs[1, 0])

ax_first.fill_between(x, 0, first_deriv, where=(first_deriv >= 0),
                       alpha=0.3, color='#27ae60', label='Positive (brightening)')
ax_first.fill_between(x, 0, first_deriv, where=(first_deriv < 0),
                       alpha=0.3, color='#e74c3c', label='Negative (darkening)')
ax_first.plot(x, first_deriv, color=first_color, linewidth=2.5)
ax_first.axhline(y=0, color='#999999', linewidth=1)

# Mark the peak (already found earlier as peak_idx)
ax_first.annotate('Peak = Edge!', xy=(peak_idx, first_deriv[peak_idx]),
                  xytext=(peak_idx + 40, first_deriv[peak_idx] * 0.7),
                  fontsize=11, color=first_color, fontweight='bold',
                  arrowprops=dict(arrowstyle='->', color=first_color, lw=2))

ax_first.set_title("1st Derivative (Gradient)", fontsize=14, fontweight='bold',
                   color=first_color, pad=10)
ax_first.set_xlabel("Position (pixels)", fontsize=10)
ax_first.set_ylabel("Rate of Change", fontsize=10)
ax_first.set_xlim(0, len(profile))
ax_first.grid(True, alpha=0.3)
ax_first.legend(loc='lower right', fontsize=9)

# === BOTTOM MIDDLE: Second derivative (Laplacian) ===
ax_second = fig.add_subplot(gs[1, 1])

ax_second.fill_between(x, 0, second_deriv, where=(second_deriv >= 0),
                        alpha=0.3, color='#9b59b6')
ax_second.fill_between(x, 0, second_deriv, where=(second_deriv < 0),
                        alpha=0.3, color='#e67e22')
ax_second.plot(x, second_deriv, color=second_color, linewidth=2.5)
ax_second.axhline(y=0, color='#999999', linewidth=1)

# Find zero crossing near the edge
for i in range(edge_start, edge_end - 1):
    if second_deriv[i] * second_deriv[i+1] < 0:  # Sign change = zero crossing
        ax_second.axvline(x=i, color=second_color, linewidth=2, linestyle='--')
        ax_second.annotate('Zero crossing\n= Edge center!', xy=(i, 0),
                          xytext=(i + 25, 4),
                          fontsize=11, color=second_color, fontweight='bold',
                          arrowprops=dict(arrowstyle='->', color=second_color, lw=2))
        break

ax_second.set_title("2nd Derivative (Laplacian)", fontsize=14, fontweight='bold',
                    color=second_color, pad=10)
ax_second.set_xlabel("Position (pixels)", fontsize=10)
ax_second.set_ylabel("Rate of Rate of Change", fontsize=10)
ax_second.set_xlim(0, len(profile))
ax_second.grid(True, alpha=0.3)

# === BOTTOM RIGHT: Laplacian kernel explanation ===
ax_laplacian = fig.add_subplot(gs[1, 2])
ax_laplacian.axis('off')

# Draw the Laplacian kernel
kernel_ax = fig.add_axes([0.72, 0.28, 0.12, 0.18])
laplacian_kernel = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]])
kernel_colors = np.zeros((3, 3, 3))
for i in range(3):
    for j in range(3):
        if laplacian_kernel[i, j] > 0:
            kernel_colors[i, j] = [0.16, 0.50, 0.73]  # Blue for positive
        elif laplacian_kernel[i, j] < 0:
            kernel_colors[i, j] = [0.91, 0.30, 0.24]  # Red for negative
        else:
            kernel_colors[i, j] = [0.85, 0.85, 0.85]  # Gray for zero

kernel_ax.imshow(kernel_colors)
for i in range(3):
    for j in range(3):
        val = int(laplacian_kernel[i, j])
        color = 'white' if val != 0 else '#333333'
        kernel_ax.text(j, i, f'{val:+d}' if val != 0 else '0',
                      ha='center', va='center', fontsize=12, color=color, fontweight='bold')
kernel_ax.set_xticks([])
kernel_ax.set_yticks([])
kernel_ax.set_title("Laplacian Kernel", fontsize=11, fontweight='bold', color=second_color, pad=5)

# Explanation text
laplacian_text = """THE LAPLACIAN

Computes 2nd derivative
in both X and Y directions.

HOW IT WORKS:
• Compares center pixel
  to its neighbors
• Large difference = edge

WHY USE IT?
• Finds edge locations
  precisely (zero crossings)
• Detects edges in all
  directions at once"""

ax_laplacian.text(0.5, 0.95, laplacian_text, fontsize=12, color=text_color,
                  ha='center', va='top', transform=ax_laplacian.transAxes,
                  linespacing=1.4, fontweight='bold',
                  bbox=dict(boxstyle='round,pad=0.5', facecolor='#f5eef8',
                           edgecolor=second_color, linewidth=2))

# Save the slide
out_path = os.path.join(os.path.dirname(__file__), "demo_photos", "edge_gradient_slide.png")
fig.savefig(out_path, dpi=150, facecolor=bg_color, bbox_inches='tight', pad_inches=0.1)
plt.close(fig)

print(f"Slide saved to: {out_path}")
