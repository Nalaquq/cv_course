"""Generate an animated GIF showing RGB→HSV conversion with math and tensor crossfade."""

from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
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

# --- Sample pixel (center of downsampled image) ---
py, px = mesh_h // 2, mesh_w // 2
sample_rgb = arr_small[py, px]  # uint8
R_val, G_val, B_val = int(sample_rgb[0]), int(sample_rgb[1]), int(sample_rgb[2])
r_f, g_f, b_f = R_val / 255.0, G_val / 255.0, B_val / 255.0

# Manual HSV computation for the sample pixel
cmax = max(r_f, g_f, b_f)
cmin = min(r_f, g_f, b_f)
delta = cmax - cmin

V_val = cmax
S_val = 0.0 if cmax == 0 else delta / cmax

if delta == 0:
    H_val = 0.0
    hue_branch = "delta=0"
elif cmax == r_f:
    H_val = 60 * (((g_f - b_f) / delta) % 6)
    hue_branch = "max=R"
elif cmax == g_f:
    H_val = 60 * (((b_f - r_f) / delta) + 2)
    hue_branch = "max=G"
else:
    H_val = 60 * (((r_f - g_f) / delta) + 4)
    hue_branch = "max=B"

# --- 3D mesh coordinates ---
rows = np.arange(mesh_h)
cols = np.arange(mesh_w)
C, R_mesh = np.meshgrid(cols, rows)
channel_gap = 30

# --- Style constants ---
TEXT_COLOR = "#333333"
GRID_COLOR = "#bbbbbb"
PANE_EDGE = "#cccccc"
AXIS_LINE = "#999999"
fig_w, fig_h = 20, 11.25

# --- Pre-compute facecolors ---
# RGB facecolors: 3 layers (B at y=0, G at y=gap, R at y=2*gap)
rgb_tints = [
    np.array([0.2, 0.2, 1.0]),  # Blue
    np.array([0.2, 1.0, 0.2]),  # Green
    np.array([1.0, 0.2, 0.2]),  # Red
]
rgb_ch_indices = [2, 1, 0]  # B, G, R channel indices
rgb_labels = ["Blue (B)", "Green (G)", "Red (R)"]
rgb_label_colors = ["#3333CC", "#22AA22", "#CC3333"]

rgb_facecolors = []
for i in range(3):
    ch_data = arr_small[:, :, rgb_ch_indices[i]].astype(float) / 255.0
    fc = np.zeros((mesh_h, mesh_w, 4))
    for ci in range(3):
        fc[:, :, ci] = ch_data * rgb_tints[i][ci]
    fc[:, :, 3] = 0.9
    rgb_facecolors.append(fc)

# HSV facecolors: 3 layers (H at y=0, S at y=gap, V at y=2*gap)
hue_data = arr_hsv[:, :, 0]
hue_fc = cm.hsv(hue_data)
hue_fc[:, :, 3] = 0.9

sat_data = arr_hsv[:, :, 1]
magenta_tint = np.array([1.0, 0.2, 0.8])
sat_fc = np.zeros((mesh_h, mesh_w, 4))
for ci in range(3):
    sat_fc[:, :, ci] = sat_data * magenta_tint[ci]
sat_fc[:, :, 3] = 0.9

val_data = arr_hsv[:, :, 2]
val_fc = np.zeros((mesh_h, mesh_w, 4))
val_fc[:, :, 0] = val_data
val_fc[:, :, 1] = val_data
val_fc[:, :, 2] = val_data
val_fc[:, :, 3] = 0.9

hsv_facecolors = [hue_fc, sat_fc, val_fc]
hsv_labels = ["Hue (H)", "Saturation (S)", "Value (V)"]
hsv_label_colors = ["#AA3333", "#CC33AA", "#666666"]


def style_3d_axes(ax, ytick_vals, ytick_labels):
    """Apply consistent styling to a 3D axes."""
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
    ax.set_yticks(ytick_vals)
    ax.set_yticklabels(ytick_labels, fontsize=10, color=TEXT_COLOR)
    ax.set_zticks([0, mesh_h - 1])
    ax.set_zticklabels(["0", str(mesh_h - 1)], fontsize=9, color=TEXT_COLOR)
    ax.invert_zaxis()
    ax.view_init(elev=25, azim=-50)


def plot_layer(ax, y_off, facecolors, label, label_color):
    """Plot one channel layer as a surface."""
    Y = np.full_like(R_mesh, y_off, dtype=float)
    ax.plot_surface(C, Y, R_mesh, facecolors=facecolors, rstride=1, cstride=1,
                    shade=False, antialiased=False)
    ax.text(mesh_w * 0.85, y_off, mesh_h + 5, label,
            fontsize=13, color=label_color, fontweight="bold",
            ha="center", va="center", zorder=100)


def draw_left_panel(ax, phase):
    """Draw the math/text panel on the left for the given phase."""
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("auto")
    ax.axis("off")

    y = 0.95
    line_gap = 0.065

    # Title
    ax.text(0.5, y, "RGB → HSV Conversion", fontsize=22, fontweight="bold",
            color=TEXT_COLOR, ha="center", va="top", fontfamily="sans-serif")
    y -= 0.07

    # Sample pixel swatch
    swatch_color = (R_val / 255, G_val / 255, B_val / 255)
    rect = plt.Rectangle((0.15, y - 0.08), 0.12, 0.07, facecolor=swatch_color,
                          edgecolor="#333333", linewidth=1.5)
    ax.add_patch(rect)
    ax.text(0.30, y - 0.045, f"Sample pixel: R={R_val}, G={G_val}, B={B_val}",
            fontsize=14, color=TEXT_COLOR, va="center", fontfamily="monospace")
    y -= 0.13

    # Normalized values
    ax.text(0.08, y, f"Normalized: r={r_f:.4f}, g={g_f:.4f}, b={b_f:.4f}",
            fontsize=12, color="#555555", va="top", fontfamily="monospace")
    y -= line_gap

    # Divider line
    ax.axhline(y=y, xmin=0.05, xmax=0.95, color="#cccccc", linewidth=1)
    y -= 0.04

    # Phase 2+: V = max(R,G,B)
    if phase >= 2:
        ax.text(0.08, y, "Step 1:  V = max(r, g, b)", fontsize=14,
                color=TEXT_COLOR, va="top", fontfamily="monospace")
        y -= line_gap
        ax.text(0.14, y, f"V = max({r_f:.4f}, {g_f:.4f}, {b_f:.4f})",
                fontsize=13, color="#555555", va="top", fontfamily="monospace")
        y -= line_gap
        ax.text(0.14, y, f"V = {V_val:.4f}", fontsize=15, fontweight="bold",
                color="#0066CC", va="top", fontfamily="monospace")
        y -= line_gap + 0.02

    # Phase 3+: S = (V - min) / V
    if phase >= 3:
        ax.text(0.08, y, "Step 2:  S = (V − min) / V", fontsize=14,
                color=TEXT_COLOR, va="top", fontfamily="monospace")
        y -= line_gap
        if V_val == 0:
            ax.text(0.14, y, "V = 0  →  S = 0", fontsize=13,
                    color="#555555", va="top", fontfamily="monospace")
        else:
            ax.text(0.14, y,
                    f"S = ({V_val:.4f} − {cmin:.4f}) / {V_val:.4f}",
                    fontsize=13, color="#555555", va="top", fontfamily="monospace")
        y -= line_gap
        ax.text(0.14, y, f"S = {S_val:.4f}", fontsize=15, fontweight="bold",
                color="#CC33AA", va="top", fontfamily="monospace")
        y -= line_gap + 0.02

    # Phase 4+: Hue formula
    if phase >= 4:
        ax.text(0.08, y, "Step 3:  H (hue angle)", fontsize=14,
                color=TEXT_COLOR, va="top", fontfamily="monospace")
        y -= line_gap
        if hue_branch == "delta=0":
            formula_str = "delta=0  →  H = 0°"
        elif hue_branch == "max=R":
            formula_str = f"max=R: H = 60×(((g−b)/Δ) mod 6)"
        elif hue_branch == "max=G":
            formula_str = f"max=G: H = 60×(((b−r)/Δ) + 2)"
        else:
            formula_str = f"max=B: H = 60×(((r−g)/Δ) + 4)"
        ax.text(0.14, y, formula_str, fontsize=12, color="#555555",
                va="top", fontfamily="monospace")
        y -= line_gap
        ax.text(0.14, y, f"H = {H_val:.1f}°", fontsize=15, fontweight="bold",
                color="#CC3333", va="top", fontfamily="monospace")
        y -= line_gap + 0.02

    # Phase 5+: Summary
    if phase >= 5:
        ax.axhline(y=y, xmin=0.05, xmax=0.95, color="#cccccc", linewidth=1)
        y -= 0.04
        ax.text(0.5, y, "Result", fontsize=18, fontweight="bold",
                color=TEXT_COLOR, ha="center", va="top")
        y -= line_gap + 0.01
        ax.text(0.5, y, f"H = {H_val:.1f}°", fontsize=16, fontweight="bold",
                color="#CC3333", ha="center", va="top", fontfamily="monospace")
        y -= line_gap
        ax.text(0.5, y, f"S = {S_val:.4f}", fontsize=16, fontweight="bold",
                color="#CC33AA", ha="center", va="top", fontfamily="monospace")
        y -= line_gap
        ax.text(0.5, y, f"V = {V_val:.4f}", fontsize=16, fontweight="bold",
                color="#0066CC", ha="center", va="top", fontfamily="monospace")


def draw_right_panel(ax, crossfade_t):
    """Draw the 3D tensor panel with crossfade between RGB and HSV."""
    for i in range(3):
        y_off = i * channel_gap
        blended = (1 - crossfade_t) * rgb_facecolors[i] + crossfade_t * hsv_facecolors[i]
        blended = np.clip(blended, 0, 1)

        if crossfade_t < 0.5:
            label = rgb_labels[i]
            lcolor = rgb_label_colors[i]
        else:
            label = hsv_labels[i]
            lcolor = hsv_label_colors[i]

        plot_layer(ax, y_off, blended, label, lcolor)

    if crossfade_t < 0.5:
        ytick_labels = ["B", "G", "R"]
        title = "RGB Channels"
    else:
        ytick_labels = ["H", "S", "V"]
        title = "HSV Channels"

    style_3d_axes(ax, [0, channel_gap, 2 * channel_gap], ytick_labels)
    ax.set_title(title, fontsize=18, fontweight="bold", color=TEXT_COLOR, pad=0, y=0.95)


# Phase definitions: (phase_number, crossfade_t, duration_ms)
phases = [
    (1, 0.0,  2500),
    (2, 0.0,  2500),
    (3, 0.5,  2500),
    (4, 0.85, 2500),
    (5, 1.0,  2500),
    (6, 1.0,  3000),
]


def render_frame(phase, crossfade_t):
    """Render a single frame with left math panel and right 3D tensor panel."""
    fig = plt.figure(figsize=(fig_w, fig_h), facecolor="white", dpi=100)

    # Left panel: text/math (takes ~45% of width)
    ax_left = fig.add_axes([0.02, 0.04, 0.42, 0.88])

    # Right panel: 3D tensor (takes ~52% of width)
    ax_right = fig.add_axes([0.46, 0.04, 0.52, 0.88], projection="3d", facecolor="white")

    draw_left_panel(ax_left, phase)
    draw_right_panel(ax_right, crossfade_t)

    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    frame = Image.frombytes("RGB", (w, h), fig.canvas.tostring_rgb())
    plt.close(fig)
    return frame


# --- Build frames ---
print("Rendering frames...")
frames = []
durations = []

for phase_num, cf_t, dur in phases:
    print(f"  Phase {phase_num}: crossfade={cf_t:.2f}")
    f = render_frame(phase_num, cf_t)
    frames.append(f)
    durations.append(dur)

# Ensure consistent size
target_size = frames[0].size
frames = [f.resize(target_size, Image.LANCZOS) if f.size != target_size else f for f in frames]

# --- Save GIF ---
out_path = os.path.join(os.path.dirname(__file__), "demo_photos", "rgb_to_hsv_conversion.gif")
frames[0].save(
    out_path,
    save_all=True,
    append_images=frames[1:],
    duration=durations,
    loop=0,
)
print(f"GIF saved to: {out_path}")
print(f"Frames: {len(frames)}, size: {target_size}")
