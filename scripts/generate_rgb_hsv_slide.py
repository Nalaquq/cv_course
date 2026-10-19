"""Generate a slide PNG comparing RGB vs HSV color space tensor visualizations side by side."""

from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.cm as cm
import matplotlib.colors as mcolors
import os

# --- Load image ---
img_path = os.path.join(os.path.dirname(__file__), "demo_photos", "Buoy #2 Patrick SOFAR Deployment.JPG")
img = Image.open(img_path).convert("RGB")

# Downsample for 3D surface mesh
mesh_h, mesh_w = 60, 80
img_small = img.resize((mesh_w, mesh_h), Image.LANCZOS)
arr_small = np.array(img_small)  # (mesh_h, mesh_w, 3), uint8

# Convert to float [0,1] and get HSV
arr_float = arr_small.astype(float) / 255.0
arr_hsv = mcolors.rgb_to_hsv(arr_float)  # (mesh_h, mesh_w, 3), float [0,1]

# --- Create figure ---
TEXT_COLOR = "#333333"
GRID_COLOR = "#bbbbbb"
PANE_EDGE = "#cccccc"
AXIS_LINE = "#999999"

fig = plt.figure(figsize=(20, 11.25), facecolor="white")  # 16:9

# Main title
fig.text(0.5, 0.96, "RGB vs HSV Color Spaces", fontsize=32, fontweight="bold",
         color=TEXT_COLOR, ha="center", va="top", fontfamily="sans-serif")

# Layout: two 3D panels side by side
gs = gridspec.GridSpec(1, 2, figure=fig, left=0.02, right=0.98, top=0.90, bottom=0.04,
                       wspace=0.05)

# Coordinate grids
rows = np.arange(mesh_h)
cols = np.arange(mesh_w)
C, R = np.meshgrid(cols, rows)
channel_gap = 30


def style_3d_axes(ax, ztick_vals, ztick_labels):
    """Apply consistent white-background styling to a 3D axes.

    Axes mapping:  X = Columns,  Y = Channels (depth, front-to-back),  Z = Rows
    """
    ax.tick_params(colors=TEXT_COLOR, labelsize=9)
    ax.xaxis.pane.fill = False
    ax.yaxis.pane.fill = False
    ax.zaxis.pane.fill = False
    ax.xaxis.pane.set_edgecolor(PANE_EDGE)
    ax.yaxis.pane.set_edgecolor(PANE_EDGE)
    ax.zaxis.pane.set_edgecolor(PANE_EDGE)
    ax.xaxis.line.set_color(AXIS_LINE)
    ax.yaxis.line.set_color(AXIS_LINE)
    ax.zaxis.line.set_color(AXIS_LINE)
    ax.set_xlabel("Columns", fontsize=13, color=TEXT_COLOR, labelpad=12)
    ax.set_ylabel("Channels", fontsize=13, color=TEXT_COLOR, labelpad=12)
    ax.set_zlabel("Rows", fontsize=13, color=TEXT_COLOR, labelpad=12)
    ax.set_xticks([0, mesh_w - 1])
    ax.set_xticklabels(["0", str(mesh_w - 1)], fontsize=9, color=TEXT_COLOR)
    ax.set_yticks(ztick_vals)
    ax.set_yticklabels(ztick_labels, fontsize=10, color=TEXT_COLOR)
    ax.set_zticks([0, mesh_h - 1])
    ax.set_zticklabels(["0", str(mesh_h - 1)], fontsize=9, color=TEXT_COLOR)
    ax.invert_zaxis()
    ax.view_init(elev=25, azim=-50)


def plot_layer(ax, y_off, facecolors, label, label_color):
    """Plot one channel layer as a surface in the X-Z plane at depth y_off.

    X = Columns, Y = channel depth (front-to-back), Z = Rows.
    """
    Y = np.full_like(R, y_off, dtype=float)
    ax.plot_surface(C, Y, R, facecolors=facecolors, rstride=1, cstride=1,
                    shade=False, antialiased=False)
    ax.text(mesh_w * 0.85, y_off, mesh_h + 5, label,
            fontsize=13, color=label_color, fontweight="bold",
            ha="center", va="center", zorder=100)


# =====================
# LEFT PANEL: RGB
# =====================
ax_rgb = fig.add_subplot(gs[0, 0], projection="3d", facecolor="white")

rgb_channels = [
    (0 * channel_gap, 2, np.array([0.2, 0.2, 1.0]), "Blue (B)"),
    (1 * channel_gap, 1, np.array([0.2, 1.0, 0.2]), "Green (G)"),
    (2 * channel_gap, 0, np.array([1.0, 0.2, 0.2]), "Red (R)"),
]

for z_off, ch_idx, tint, label in rgb_channels:
    channel_data = arr_small[:, :, ch_idx].astype(float) / 255.0
    facecolors = np.zeros((mesh_h, mesh_w, 4))
    for ci in range(3):
        facecolors[:, :, ci] = channel_data * tint[ci]
    facecolors[:, :, 3] = 0.9
    plot_layer(ax_rgb, z_off, facecolors, label, tint)

style_3d_axes(ax_rgb, [0, channel_gap, 2 * channel_gap], ["B", "G", "R"])
ax_rgb.set_title("RGB Channels", fontsize=18, fontweight="bold",
                 color=TEXT_COLOR, pad=0, y=0.95)

# =====================
# RIGHT PANEL: HSV
# =====================
ax_hsv = fig.add_subplot(gs[0, 1], projection="3d", facecolor="white")

# --- Hue layer (z=0): color each pixel by its hue angle ---
hue_data = arr_hsv[:, :, 0]  # [0,1]
hue_facecolors = cm.hsv(hue_data)  # RGBA from hsv colormap
hue_facecolors[:, :, 3] = 0.9
plot_layer(ax_hsv, 0 * channel_gap, hue_facecolors, "Hue (H)", "#AA3333")

# --- Saturation layer (z=1): magenta/pink tint modulated by saturation ---
sat_data = arr_hsv[:, :, 1]  # [0,1]
magenta_tint = np.array([1.0, 0.2, 0.8])
sat_facecolors = np.zeros((mesh_h, mesh_w, 4))
for ci in range(3):
    sat_facecolors[:, :, ci] = sat_data * magenta_tint[ci]
sat_facecolors[:, :, 3] = 0.9
plot_layer(ax_hsv, 1 * channel_gap, sat_facecolors, "Saturation (S)", "#CC33AA")

# --- Value layer (z=2): greyscale modulated by value ---
val_data = arr_hsv[:, :, 2]  # [0,1]
val_facecolors = np.zeros((mesh_h, mesh_w, 4))
val_facecolors[:, :, 0] = val_data
val_facecolors[:, :, 1] = val_data
val_facecolors[:, :, 2] = val_data
val_facecolors[:, :, 3] = 0.9
plot_layer(ax_hsv, 2 * channel_gap, val_facecolors, "Value (V)", "#666666")

style_3d_axes(ax_hsv, [0, channel_gap, 2 * channel_gap], ["H", "S", "V"])
ax_hsv.set_title("HSV Channels", fontsize=18, fontweight="bold",
                 color=TEXT_COLOR, pad=0, y=0.95)

# --- Save ---
out_path = os.path.join(os.path.dirname(__file__), "demo_photos", "rgb_vs_hsv_slide.png")
fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
plt.close()
print(f"Slide saved to: {out_path}")
