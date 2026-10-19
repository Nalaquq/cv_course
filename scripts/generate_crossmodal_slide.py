"""Generate an overview slide for Generative & Cross-Modal Tasks."""

import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import matplotlib.patches as patches
import numpy as np
import os
from PIL import Image

# --- Configuration ---
bg_color = "white"
text_color = "#222222"
accent = "#2c3e50"
color_caption = "#e67e22"
color_vqa = "#27ae60"
color_t2i = "#2980b9"
color_i2i = "#8e44ad"

# Load a demo image for the left-side panels
img_path = os.path.join(os.path.dirname(__file__), "demo_photos", "deadly.JPG")
img = Image.open(img_path)
max_size = 300
scale = max_size / max(img.size)
img = img.resize((int(img.size[0] * scale), int(img.size[1] * scale)), Image.LANCZOS)
img_arr = np.array(img)

fig = plt.figure(figsize=(16, 10), facecolor=bg_color)
gs = GridSpec(3, 4, figure=fig, height_ratios=[0.09, 0.55, 0.36],
              hspace=0.22, wspace=0.18,
              left=0.04, right=0.96, top=0.95, bottom=0.04)

# ── Title ──
ax_title = fig.add_subplot(gs[0, :])
ax_title.axis('off')
ax_title.text(0.5, 0.65, "Generative & Cross-Modal Tasks",
              fontsize=32, fontweight='bold', color=accent,
              ha='center', va='center', transform=ax_title.transAxes)
ax_title.text(0.5, 0.05, "High-Level Computer Vision",
              fontsize=14, color='#888888', style='italic',
              ha='center', va='center', transform=ax_title.transAxes)

# ══════════════════════════════════════════════════════════════════════
# Helpers
# ══════════════════════════════════════════════════════════════════════
def draw_rounded_box(ax, x, y, w, h, color, alpha=0.9, text=None,
                     fontsize=10, text_color='white', fontweight='bold',
                     linespacing=1.2):
    box = patches.FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.015",
        facecolor=color, edgecolor='none', alpha=alpha,
        transform=ax.transAxes, zorder=4)
    ax.add_patch(box)
    if text:
        ax.text(x + w / 2, y + h / 2, text, fontsize=fontsize,
                color=text_color, fontweight=fontweight,
                ha='center', va='center', transform=ax.transAxes,
                zorder=5, linespacing=linespacing)

def draw_arrow_h(ax, x1, x2, y, color='#95a5a6', lw=2):
    ax.annotate('', xy=(x2, y), xytext=(x1, y),
                xycoords='axes fraction', textcoords='axes fraction',
                arrowprops=dict(arrowstyle='->', color=color, lw=lw))

def draw_img_thumbnail(ax, img_arr, x, y, w, h, border_color='#bdc3c7'):
    """Draw an image thumbnail at approximate axes-fraction position."""
    # Use inset_axes for placing an image
    inset = ax.inset_axes([x, y, w, h], transform=ax.transAxes)
    inset.imshow(img_arr)
    inset.set_xticks([])
    inset.set_yticks([])
    for spine in inset.spines.values():
        spine.set_edgecolor(border_color)
        spine.set_linewidth(2)

# ══════════════════════════════════════════════════════════════════════
# 1. Image Captioning
# ══════════════════════════════════════════════════════════════════════
ax1 = fig.add_subplot(gs[1, 0])
ax1.set_facecolor('#fef5ec')
ax1.axis('off')
ax1.set_xlim(0, 1); ax1.set_ylim(0, 1)

ax1.text(0.5, 0.96, "Image\nCaptioning", fontsize=13,
         fontweight='bold', color=color_caption, ha='center', va='top',
         transform=ax1.transAxes, linespacing=1.2)

# Image thumbnail
draw_img_thumbnail(ax1, img_arr, 0.1, 0.45, 0.35, 0.33, border_color=color_caption)

# Arrow
draw_arrow_h(ax1, 0.48, 0.58, 0.60, color=color_caption)

# Model box
draw_rounded_box(ax1, 0.58, 0.50, 0.35, 0.20, '#ecf0f1', alpha=1.0,
                 text='Model', fontsize=10, text_color='#7f8c8d')

# Arrow down from model
ax1.annotate('', xy=(0.75, 0.38), xytext=(0.75, 0.48),
             xycoords='axes fraction', textcoords='axes fraction',
             arrowprops=dict(arrowstyle='->', color=color_caption, lw=2))

# Text output
draw_rounded_box(ax1, 0.05, 0.10, 0.90, 0.25, color_caption, alpha=0.9,
                 text='"A person aiming\na rifle from a boat"',
                 fontsize=10, text_color='white')


for spine in ax1.spines.values():
    spine.set_edgecolor(color_caption); spine.set_linewidth(2)

# ══════════════════════════════════════════════════════════════════════
# 2. Visual Question Answering
# ══════════════════════════════════════════════════════════════════════
ax2 = fig.add_subplot(gs[1, 1])
ax2.set_facecolor('#eafaf1')
ax2.axis('off')
ax2.set_xlim(0, 1); ax2.set_ylim(0, 1)

ax2.text(0.5, 0.96, "Visual Question\nAnswering", fontsize=13,
         fontweight='bold', color=color_vqa, ha='center', va='top',
         transform=ax2.transAxes, linespacing=1.2)

# Image thumbnail (left)
draw_img_thumbnail(ax2, img_arr, 0.05, 0.52, 0.30, 0.28, border_color=color_vqa)

# Question box (right)
draw_rounded_box(ax2, 0.40, 0.58, 0.55, 0.18, '#d5f5e3', alpha=1.0,
                 text='Q: "What weapon\n   is shown?"',
                 fontsize=9, text_color=color_vqa, fontweight='normal')

# Arrows to model
ax2.annotate('', xy=(0.45, 0.45), xytext=(0.20, 0.50),
             xycoords='axes fraction', textcoords='axes fraction',
             arrowprops=dict(arrowstyle='->', color='#bdc3c7', lw=1.5))
ax2.annotate('', xy=(0.55, 0.45), xytext=(0.67, 0.56),
             xycoords='axes fraction', textcoords='axes fraction',
             arrowprops=dict(arrowstyle='->', color='#bdc3c7', lw=1.5))

# Model box
draw_rounded_box(ax2, 0.30, 0.33, 0.40, 0.14, '#ecf0f1', alpha=1.0,
                 text='VQA Model', fontsize=10, text_color='#7f8c8d')

# Arrow down
ax2.annotate('', xy=(0.50, 0.22), xytext=(0.50, 0.32),
             xycoords='axes fraction', textcoords='axes fraction',
             arrowprops=dict(arrowstyle='->', color=color_vqa, lw=2))

# Answer
draw_rounded_box(ax2, 0.10, 0.08, 0.80, 0.16, color_vqa, alpha=0.9,
                 text='A: "Rifle"', fontsize=12, text_color='white')

for spine in ax2.spines.values():
    spine.set_edgecolor(color_vqa); spine.set_linewidth(2)

# ══════════════════════════════════════════════════════════════════════
# 3. Text-to-Image Generation
# ══════════════════════════════════════════════════════════════════════
ax3 = fig.add_subplot(gs[1, 2])
ax3.set_facecolor('#eaf2f8')
ax3.axis('off')
ax3.set_xlim(0, 1); ax3.set_ylim(0, 1)

ax3.text(0.5, 0.96, "Text-to-Image\nGeneration", fontsize=13,
         fontweight='bold', color=color_t2i, ha='center', va='top',
         transform=ax3.transAxes, linespacing=1.2)

# Text prompt box
draw_rounded_box(ax3, 0.05, 0.62, 0.90, 0.16, '#d4e6f1', alpha=1.0,
                 text='"A red boat on\na calm blue ocean"',
                 fontsize=10, text_color=color_t2i, fontweight='normal')

# Arrow down
ax3.annotate('', xy=(0.50, 0.50), xytext=(0.50, 0.60),
             xycoords='axes fraction', textcoords='axes fraction',
             arrowprops=dict(arrowstyle='->', color=color_t2i, lw=2))

# Generator model box
draw_rounded_box(ax3, 0.20, 0.38, 0.60, 0.14, '#ecf0f1', alpha=1.0,
                 text='Generator', fontsize=10, text_color='#7f8c8d')

# Arrow down
ax3.annotate('', xy=(0.50, 0.26), xytext=(0.50, 0.36),
             xycoords='axes fraction', textcoords='axes fraction',
             arrowprops=dict(arrowstyle='->', color=color_t2i, lw=2))

# Synthesized image placeholder
synth_box = patches.FancyBboxPatch(
    (0.20, 0.06), 0.60, 0.22, boxstyle="round,pad=0.015",
    facecolor='#d6eaf8', edgecolor=color_t2i, linewidth=2,
    transform=ax3.transAxes, zorder=3)
ax3.add_patch(synth_box)

# Draw a simple boat scene inside
# Water
ax3.add_patch(patches.Rectangle(
    (0.22, 0.06), 0.56, 0.10, facecolor='#5dade2', alpha=0.5,
    transform=ax3.transAxes, zorder=4))
# Boat hull
boat_x = [0.35, 0.38, 0.62, 0.65]
boat_y = [0.14, 0.10, 0.10, 0.14]
ax3.fill(boat_x, boat_y, color='#e74c3c', transform=ax3.transAxes, zorder=5)
# Mast
ax3.plot([0.50, 0.50], [0.14, 0.24], color='#2c3e50', lw=2,
         transform=ax3.transAxes, zorder=5)
# Sail
sail_x = [0.50, 0.50, 0.58]
sail_y = [0.24, 0.15, 0.15]
ax3.fill(sail_x, sail_y, color='white', alpha=0.9,
         transform=ax3.transAxes, zorder=5)
# Sun
sun = plt.Circle((0.70, 0.24), 0.03, transform=ax3.transAxes,
                 facecolor='#f9e79f', edgecolor='#f39c12', lw=1.5, zorder=5)
ax3.add_patch(sun)

for spine in ax3.spines.values():
    spine.set_edgecolor(color_t2i); spine.set_linewidth(2)

# ══════════════════════════════════════════════════════════════════════
# 4. Image-to-Image Translation
# ══════════════════════════════════════════════════════════════════════
ax4 = fig.add_subplot(gs[1, 3])
ax4.set_facecolor('#f5eef8')
ax4.axis('off')
ax4.set_xlim(0, 1); ax4.set_ylim(0, 1)

ax4.text(0.5, 0.96, "Image-to-Image\nTranslation", fontsize=13,
         fontweight='bold', color=color_i2i, ha='center', va='top',
         transform=ax4.transAxes, linespacing=1.2)

# Source: sketch of a house (left)
sketch_box = patches.FancyBboxPatch(
    (0.05, 0.48), 0.38, 0.30, boxstyle="round,pad=0.015",
    facecolor='white', edgecolor='#bdc3c7', linewidth=2,
    transform=ax4.transAxes, zorder=3)
ax4.add_patch(sketch_box)
ax4.text(0.24, 0.80, "Sketch", fontsize=8, color='#95a5a6',
         ha='center', va='top', transform=ax4.transAxes)

# Sketch house outline
sk_color = '#555555'
# Walls
ax4.plot([0.12, 0.12, 0.36, 0.36, 0.12],
         [0.52, 0.64, 0.64, 0.52, 0.52],
         color=sk_color, lw=1.5, transform=ax4.transAxes, zorder=4)
# Roof
ax4.plot([0.10, 0.24, 0.38], [0.64, 0.73, 0.64],
         color=sk_color, lw=1.5, transform=ax4.transAxes, zorder=4)
# Door
ax4.plot([0.20, 0.20, 0.28, 0.28],
         [0.52, 0.60, 0.60, 0.52],
         color=sk_color, lw=1.5, transform=ax4.transAxes, zorder=4)

# Arrow
draw_arrow_h(ax4, 0.46, 0.54, 0.62, color=color_i2i)
ax4.text(0.50, 0.56, 'pix2pix', fontsize=7, color='#95a5a6', style='italic',
         ha='center', va='top', transform=ax4.transAxes)

# Target: "photo" of a house (right)
photo_box = patches.FancyBboxPatch(
    (0.57, 0.48), 0.38, 0.30, boxstyle="round,pad=0.015",
    facecolor='#d5f5e3', edgecolor=color_i2i, linewidth=2,
    transform=ax4.transAxes, zorder=3)
ax4.add_patch(photo_box)
ax4.text(0.76, 0.80, "Photo", fontsize=8, color='#95a5a6',
         ha='center', va='top', transform=ax4.transAxes)

# Colored house
# Sky
ax4.add_patch(patches.Rectangle(
    (0.59, 0.62), 0.34, 0.14, facecolor='#aed6f1', alpha=0.6,
    transform=ax4.transAxes, zorder=4))
# Walls
house_x = [0.64, 0.64, 0.88, 0.88]
house_y = [0.52, 0.64, 0.64, 0.52]
ax4.fill(house_x, house_y, color='#f0b27a', transform=ax4.transAxes, zorder=4)
# Roof
roof_x = [0.62, 0.76, 0.90]
roof_y = [0.64, 0.73, 0.64]
ax4.fill(roof_x, roof_y, color='#cb4335', transform=ax4.transAxes, zorder=4)
# Door
ax4.add_patch(patches.Rectangle(
    (0.72, 0.52), 0.08, 0.09, facecolor='#6e2c00',
    transform=ax4.transAxes, zorder=5))
# Window
ax4.add_patch(patches.Rectangle(
    (0.82, 0.57), 0.04, 0.04, facecolor='#85c1e9', edgecolor='white', lw=1,
    transform=ax4.transAxes, zorder=5))

# More examples label
draw_rounded_box(ax4, 0.05, 0.26, 0.90, 0.14, '#e8daef', alpha=1.0,
                 text='sketch \u2192 photo  |  day \u2192 night\n'
                      'edges \u2192 texture  |  style transfer',
                 fontsize=9, text_color=color_i2i, fontweight='normal')

# Result
draw_rounded_box(ax4, 0.05, 0.06, 0.90, 0.16, color_i2i, alpha=0.9,
                 text='Domain A \u2192 Domain B', fontsize=12, text_color='white')

for spine in ax4.spines.values():
    spine.set_edgecolor(color_i2i); spine.set_linewidth(2)

# ══════════════════════════════════════════════════════════════════════
# Bottom: Descriptions
# ══════════════════════════════════════════════════════════════════════
desc_data = [
    (color_caption,
     "Generate natural language\n"
     "descriptions of images.\n\n"
     "Input: Image\n"
     "Output: Text caption\n\n"
     "Methods: Show-and-Tell,\n"
     "BLIP, CoCa, GIT"),
    (color_vqa,
     "Answer free-form questions\n"
     "about image content.\n\n"
     "Input: Image + Question\n"
     "Output: Text answer\n\n"
     "Methods: ViLT, BLIP-2,\n"
     "LLaVA, Flamingo"),
    (color_t2i,
     "Synthesize images from\n"
     "text descriptions.\n\n"
     "Input: Text prompt\n"
     "Output: Generated image\n\n"
     "Methods: DALL-E, Stable\n"
     "Diffusion, Imagen, Midjourney"),
    (color_i2i,
     "Transform images across\n"
     "visual domains.\n\n"
     "Input: Image (domain A)\n"
     "Output: Image (domain B)\n\n"
     "Methods: pix2pix, CycleGAN,\n"
     "SPADE, ControlNet"),
]

for i, (color, desc) in enumerate(desc_data):
    ax = fig.add_subplot(gs[2, i])
    ax.set_facecolor('#f8f9fa')
    ax.axis('off')
    ax.add_patch(patches.Rectangle((0, 0), 0.025, 1, transform=ax.transAxes,
                                    facecolor=color, edgecolor='none'))
    ax.text(0.08, 0.92, desc, fontsize=10, color=text_color,
            ha='left', va='top', transform=ax.transAxes,
            fontfamily='sans-serif', linespacing=1.4)

# Save
out_path = os.path.join(os.path.dirname(__file__), "demo_photos",
                        "crossmodal_tasks_slide.png")
fig.savefig(out_path, dpi=150, facecolor=bg_color, bbox_inches='tight',
            pad_inches=0.2)
plt.close(fig)

print(f"Slide saved to: {out_path}")
