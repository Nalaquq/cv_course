"""Generate a slide PNG showing buoy photo as greyscale with pixel intensity and indexing concepts."""

from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, ConnectionPatch
import os

# --- Load and convert image ---
img_path = os.path.join(os.path.dirname(__file__), "demo_photos", "Buoy #2 Patrick SOFAR Deployment.JPG")
img_color = Image.open(img_path).convert("RGB")
img_gray = img_color.convert("L")

# Resize for display
max_h = 700
scale = max_h / img_gray.size[1]
display_size = (int(img_gray.size[0] * scale), int(img_gray.size[1] * scale))
img_gray_display = img_gray.resize(display_size, Image.LANCZOS)
gray_arr = np.array(img_gray_display)

# --- Create figure ---
fig = plt.figure(figsize=(20, 11.25), facecolor="#1a1a2e")  # 16:9

# Main title
fig.text(0.5, 0.96, "Pixel Intensity & Image Indexing", fontsize=32, fontweight="bold",
         color="white", ha="center", va="top", fontfamily="sans-serif")

# Layout: left = image, right = text content
gs = gridspec.GridSpec(1, 2, figure=fig, left=0.03, right=0.97, top=0.90, bottom=0.04,
                       width_ratios=[1, 1.15], wspace=0.06)

# --- LEFT: Greyscale image with colorbar ---
ax_img = fig.add_subplot(gs[0, 0])
im = ax_img.imshow(gray_arr, cmap="gray", vmin=0, vmax=255)
ax_img.set_title("Buoy #2 — Greyscale", fontsize=16, fontweight="bold",
                 color="white", pad=10)
ax_img.axis("off")

# Colorbar
cbar = fig.colorbar(im, ax=ax_img, orientation="horizontal", fraction=0.06, pad=0.04,
                    aspect=30)
cbar.set_label("Pixel Intensity", fontsize=12, color="white", fontweight="bold")
cbar.set_ticks([0, 64, 128, 192, 255])
cbar.ax.tick_params(colors="white", labelsize=10)
cbar.ax.xaxis.label.set_color("white")

# Labels on colorbar
cbar.ax.text(0, -1.8, "0\nNo Light\n(Black)", ha="center", va="top", fontsize=9,
             color="#ff6b6b", fontweight="bold", transform=cbar.ax.get_xaxis_transform())
cbar.ax.text(255, -1.8, "255\nMax Light\n(White)", ha="center", va="top", fontsize=9,
             color="#ffd93d", fontweight="bold", transform=cbar.ax.get_xaxis_transform())

# --- RIGHT: Two text panels ---
gs_right = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0, 1], hspace=0.08,
                                            height_ratios=[1, 1])

# --- Top-right: Pixel Intensity ---
ax_top = fig.add_subplot(gs_right[0, 0])
ax_top.set_xlim(0, 10)
ax_top.set_ylim(0, 10)
ax_top.axis("off")

# Background box
bg1 = FancyBboxPatch((0.1, 0.1), 9.8, 9.8, boxstyle="round,pad=0.3",
                      facecolor="#16213e", edgecolor="#4fc3f7", linewidth=2, alpha=0.95)
ax_top.add_patch(bg1)

ax_top.text(5, 9.3, "Pixel Intensity", fontsize=20, fontweight="bold",
            color="#4fc3f7", ha="center", va="top", fontfamily="sans-serif")

intensity_text = (
    "• Higher value = more light (brighter)\n"
    "• Lower value = less light (darker)\n"
    "• Bounded:\n"
    "      No light  →  0\n"
    "      Sensor max  →  highest value\n\n"
    "• Typical ranges:\n"
    "      [0 – 255]    fits in 1 byte (8 bits)\n"
    "      [0.0 – 1.0]  floating point\n\n"
    "• Each value is called a pixel"
)

ax_top.text(0.7, 8.2, intensity_text, fontsize=13, color="white",
            va="top", ha="left", fontfamily="monospace", linespacing=1.45)

# --- Bottom-right: Indexing ---
ax_bot = fig.add_subplot(gs_right[1, 0])
ax_bot.set_xlim(0, 10)
ax_bot.set_ylim(0, 10)
ax_bot.axis("off")

bg2 = FancyBboxPatch((0.1, 0.1), 9.8, 9.8, boxstyle="round,pad=0.3",
                      facecolor="#16213e", edgecolor="#e67e22", linewidth=2, alpha=0.95)
ax_bot.add_patch(bg2)

ax_bot.text(5, 9.3, "Indexing a Pixel", fontsize=20, fontweight="bold",
            color="#e67e22", ha="center", va="top", fontfamily="sans-serif")

index_text = (
    "(x, y)  — Cartesian coordinates\n"
    "   (3, 6) → column 3, row 6\n\n"
    "(r, c)  — Matrix notation\n"
    "   (3, 6) → row 3, column 6\n\n"
    "  ⚠  Same numbers, different pixel!\n"
    "     (x,y) and (r,c) are transposed"
)

ax_bot.text(0.7, 8.2, index_text, fontsize=13, color="white",
            va="top", ha="left", fontfamily="monospace", linespacing=1.55)

# --- Crop a real region from the greyscale image for the grid ---
# Pick a region with some contrast (around the subject)
crop_rows, crop_cols = 7, 7
crop_r = gray_arr.shape[0] // 3
crop_c = gray_arr.shape[1] // 2
grid_data = gray_arr[crop_r:crop_r + crop_rows, crop_c:crop_c + crop_cols]

# Draw highlight rectangle on main image showing where the crop is from
crop_rect = Rectangle((crop_c - 0.5, crop_r - 0.5), crop_cols, crop_rows,
                       linewidth=3, edgecolor="#e67e22", facecolor="none", zorder=10)
ax_img.add_patch(crop_rect)
ax_img.axis("on")
ax_img.set_xticks([])
ax_img.set_yticks([])
for spine in ax_img.spines.values():
    spine.set_visible(False)

# Label the crop region on the image
ax_img.annotate(f"rows {crop_r}–{crop_r+crop_rows}, cols {crop_c}–{crop_c+crop_cols}",
                xy=(crop_c + crop_cols / 2, crop_r - 2), fontsize=9, color="#e67e22",
                fontweight="bold", ha="center", va="bottom",
                bbox=dict(boxstyle="round,pad=0.2", fc="#1a1a2e", ec="#e67e22", alpha=0.9))

# Small grid diagram showing actual pixel values
ax_grid = fig.add_axes([0.70, 0.045, 0.26, 0.22])
ax_grid.imshow(grid_data, cmap="gray", vmin=0, vmax=255, aspect="equal")

# Print intensity values in each cell
fontsize_grid = max(6, min(9, 100 // max(crop_rows, crop_cols)))
for r in range(crop_rows):
    for c in range(crop_cols):
        val = grid_data[r, c]
        text_color = "white" if val < 128 else "black"
        ax_grid.text(c, r, str(val), ha="center", va="center",
                     fontsize=fontsize_grid, color=text_color, fontweight="bold")

# Highlight (x=3,y=2) which is column 3, row 2
rect_xy = Rectangle((2.5, 1.5), 1, 1, linewidth=2.5, edgecolor="#4fc3f7",
                     facecolor="none", zorder=10)
ax_grid.add_patch(rect_xy)

# Highlight (r=3,c=2) which is row 3, column 2
rect_rc = Rectangle((1.5, 2.5), 1, 1, linewidth=2.5, edgecolor="#e67e22",
                     facecolor="none", zorder=10)
ax_grid.add_patch(rect_rc)

ax_grid.set_xticks(range(crop_cols))
ax_grid.set_xticklabels([str(crop_c + c) for c in range(crop_cols)], fontsize=7, color="white")
ax_grid.set_yticks(range(crop_rows))
ax_grid.set_yticklabels([str(crop_r + r) for r in range(crop_rows)], fontsize=7, color="white")
ax_grid.set_xlabel("col / x", fontsize=9, color="white", labelpad=2)
ax_grid.set_ylabel("row / y", fontsize=9, color="white", labelpad=2)
ax_grid.xaxis.set_ticks_position("top")
ax_grid.xaxis.set_label_position("top")
ax_grid.tick_params(colors="white", length=0)
for spine in ax_grid.spines.values():
    spine.set_color("#e67e22")
    spine.set_linewidth(2)

# Legend for highlighted cells
ax_grid.text(crop_cols + 0.3, 2, f"(x={crop_c+3},y={crop_r+2})", fontsize=8,
             color="#4fc3f7", fontweight="bold", va="center")
ax_grid.text(crop_cols + 0.3, 3, f"(r={crop_r+3},c={crop_c+2})", fontsize=8,
             color="#e67e22", fontweight="bold", va="center")

# Grid lines
for gx in range(crop_cols + 1):
    ax_grid.axvline(x=gx - 0.5, color="#555", linewidth=0.5)
for gy in range(crop_rows + 1):
    ax_grid.axhline(y=gy - 0.5, color="#555", linewidth=0.5)


# --- Save ---
out_path = os.path.join(os.path.dirname(__file__), "demo_photos", "pixel_intensity_indexing_slide.png")
fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
plt.close()
print(f"Slide saved to: {out_path}")
