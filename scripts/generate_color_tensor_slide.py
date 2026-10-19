"""Generate a slide PNG showing the color buoy photo and a 3D exploded tensor visualization."""

from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from mpl_toolkits.mplot3d import Axes3D
import os

# --- Load image ---
img_path = os.path.join(os.path.dirname(__file__), "demo_photos", "Buoy #2 Patrick SOFAR Deployment.JPG")
img = Image.open(img_path).convert("RGB")

# Resize for left panel display
max_h = 700
scale = max_h / img.size[1]
display_size = (int(img.size[0] * scale), int(img.size[1] * scale))
img_display = img.resize(display_size, Image.LANCZOS)
img_arr = np.array(img_display)

# Downsample heavily for 3D surface mesh
mesh_h, mesh_w = 60, 80
img_small = img.resize((mesh_w, mesh_h), Image.LANCZOS)
arr_small = np.array(img_small)  # shape (mesh_h, mesh_w, 3)

# --- Create figure ---
fig = plt.figure(figsize=(20, 11.25), facecolor="#1a1a2e")  # 16:9

# Main title
fig.text(0.5, 0.96, "Color Images as 3D Tensors", fontsize=32, fontweight="bold",
         color="white", ha="center", va="top", fontfamily="sans-serif")

# Layout: left = color image, right = 3D tensor
gs = gridspec.GridSpec(1, 2, figure=fig, left=0.03, right=0.97, top=0.90, bottom=0.04,
                       width_ratios=[0.9, 1.1], wspace=0.05)

# --- LEFT: Color image ---
ax_img = fig.add_subplot(gs[0, 0])
ax_img.imshow(img_arr)
ax_img.set_title("RGB Image", fontsize=16, fontweight="bold",
                 color="white", pad=10)
ax_img.axis("off")

# Dimension annotation below image
h, w, c = img_arr.shape
ax_img.text(0.5, -0.06, f"Shape: ({h}, {w}, {c})  —  rows \u00d7 columns \u00d7 channels",
            fontsize=13, color="#aaa", ha="center", va="top",
            transform=ax_img.transAxes, fontfamily="monospace")

# --- RIGHT: 3D exploded tensor ---
ax3d = fig.add_subplot(gs[0, 1], projection="3d", facecolor="#1a1a2e")

# Build coordinate grids for the surface
rows = np.arange(mesh_h)
cols = np.arange(mesh_w)
C, R = np.meshgrid(cols, rows)

# Channel info: (z_offset, channel_index, tint_color, label)
channel_gap = 30  # spacing between layers
channels = [
    (0 * channel_gap, 2, np.array([0.2, 0.2, 1.0]), "Blue (B)"),
    (1 * channel_gap, 1, np.array([0.2, 1.0, 0.2]), "Green (G)"),
    (2 * channel_gap, 0, np.array([1.0, 0.2, 0.2]), "Red (R)"),
]

for z_off, ch_idx, tint, label in channels:
    Z = np.full_like(R, z_off, dtype=float)

    # Build facecolors: use the channel intensity to modulate the tint color
    channel_data = arr_small[:, :, ch_idx].astype(float) / 255.0
    # facecolors needs shape (M-1, N-1, 4) for RGBA — one per quad
    # Or shape (M, N, 4) works with plot_surface when using facecolors
    facecolors = np.zeros((mesh_h, mesh_w, 4))
    for ci in range(3):
        facecolors[:, :, ci] = channel_data * tint[ci]
    facecolors[:, :, 3] = 0.9  # alpha

    ax3d.plot_surface(C, R, Z, facecolors=facecolors, rstride=1, cstride=1,
                      shade=False, antialiased=False)

    # Label at the front edge of each layer
    ax3d.text(mesh_w * 0.85, mesh_h + 5, z_off, label,
              fontsize=13, color=tint, fontweight="bold",
              ha="center", va="center", zorder=100)

# Axis labels
ax3d.set_xlabel("Columns", fontsize=13, color="white", labelpad=12)
ax3d.set_ylabel("Rows", fontsize=13, color="white", labelpad=12)
ax3d.set_zlabel("Channels", fontsize=13, color="white", labelpad=12)

# Ticks
ax3d.set_xticks([0, mesh_w - 1])
ax3d.set_xticklabels(["0", str(mesh_w - 1)], fontsize=9, color="white")
ax3d.set_yticks([0, mesh_h - 1])
ax3d.set_yticklabels(["0", str(mesh_h - 1)], fontsize=9, color="white")
ax3d.set_zticks([0, channel_gap, 2 * channel_gap])
ax3d.set_zticklabels(["B", "G", "R"], fontsize=10, color="white")

# Style the 3D axes
ax3d.tick_params(colors="white", labelsize=9)
ax3d.xaxis.pane.fill = False
ax3d.yaxis.pane.fill = False
ax3d.zaxis.pane.fill = False
ax3d.xaxis.pane.set_edgecolor("#444")
ax3d.yaxis.pane.set_edgecolor("#444")
ax3d.zaxis.pane.set_edgecolor("#444")
ax3d.xaxis.line.set_color("#666")
ax3d.yaxis.line.set_color("#666")
ax3d.zaxis.line.set_color("#666")

# Viewing angle
ax3d.view_init(elev=25, azim=-50)

# Title for 3D panel
ax3d.set_title("3D Matrix", fontsize=16, fontweight="bold",
               color="white", pad=0, y=0.95)

# --- Save ---
out_path = os.path.join(os.path.dirname(__file__), "demo_photos", "color_tensor_slide.png")
fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
plt.close()
print(f"Slide saved to: {out_path}")
