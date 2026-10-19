"""Generate a GIF showing R, G, B channels merging into a full color image."""

from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import os

# --- Load image ---
img_path = os.path.join(os.path.dirname(__file__), "demo_photos", "Buoy #2 Patrick SOFAR Deployment.JPG")
img = Image.open(img_path).convert("RGB")

# Resize for GIF
max_h = 480
scale = max_h / img.size[1]
display_size = (int(img.size[0] * scale), int(img.size[1] * scale))
img = img.resize(display_size, Image.LANCZOS)
arr = np.array(img)

# Extract channels
red = arr[:, :, 0].astype(float)
green = arr[:, :, 1].astype(float)
blue = arr[:, :, 2].astype(float)

bg_color = "white"
fig_w, fig_h = 14, 5.5


def render_frame(r_weight, g_weight, b_weight, title, subtitle=None):
    """Render a frame showing 3 channels on the left and the combined result on the right."""
    fig = plt.figure(figsize=(fig_w, fig_h), facecolor=bg_color)
    # Manually position axes with gaps for +/= symbols
    img_w = 0.19
    img_h = 0.55
    y_pos = 0.22
    gap = 0.045  # space for symbols
    x_starts = [0.03, 0.03 + img_w + gap,
                0.03 + 2 * (img_w + gap),
                0.03 + 3 * (img_w + gap)]
    axes = [fig.add_axes([x, y_pos, img_w, img_h]) for x in x_starts]

    # Red channel
    r_img = np.zeros_like(arr)
    r_img[:, :, 0] = np.clip(red * r_weight, 0, 255).astype(np.uint8)
    axes[0].imshow(r_img)
    alpha_r = 1.0 if r_weight > 0 else 0.25
    axes[0].set_title("Red", fontsize=15, fontweight="bold", color="#cc0000", pad=8, alpha=alpha_r)

    # Green channel
    g_img = np.zeros_like(arr)
    g_img[:, :, 1] = np.clip(green * g_weight, 0, 255).astype(np.uint8)
    axes[1].imshow(g_img)
    alpha_g = 1.0 if g_weight > 0 else 0.25
    axes[1].set_title("Green", fontsize=15, fontweight="bold", color="#008800", pad=8, alpha=alpha_g)

    # Blue channel
    b_img = np.zeros_like(arr)
    b_img[:, :, 2] = np.clip(blue * b_weight, 0, 255).astype(np.uint8)
    axes[2].imshow(b_img)
    alpha_b = 1.0 if b_weight > 0 else 0.25
    axes[2].set_title("Blue", fontsize=15, fontweight="bold", color="#0044cc", pad=8, alpha=alpha_b)

    # Combined result
    combined = np.stack([
        np.clip(red * r_weight, 0, 255),
        np.clip(green * g_weight, 0, 255),
        np.clip(blue * b_weight, 0, 255),
    ], axis=2).astype(np.uint8)
    axes[3].imshow(combined)
    axes[3].set_title("Combined", fontsize=15, fontweight="bold", color="#333333", pad=8)

    # Add a border around the combined panel
    for spine in axes[3].spines.values():
        spine.set_edgecolor("#cc8800")
        spine.set_linewidth(2)

    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_facecolor(bg_color)

    # "+" signs between channels and "=" before combined
    for i, symbol in enumerate(["+", "+", "="]):
        sym_x = x_starts[i] + img_w + gap / 2
        fig.text(sym_x, y_pos + img_h / 2, symbol, fontsize=26, fontweight="bold",
                 color="#333333", ha="center", va="center", fontfamily="sans-serif")

    fig.suptitle(title, fontsize=20, fontweight="bold", color="#222222", y=0.98)
    if subtitle:
        fig.text(0.5, 0.02, subtitle, fontsize=12, color="#666666", ha="center",
                 va="bottom", fontfamily="monospace")

    # No tight_layout needed — axes are manually positioned

    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    frame = Image.frombytes("RGB", (w, h), fig.canvas.tostring_rgb())
    plt.close(fig)
    return frame


# --- Build frames ---
frames = []
durations = []

# Phase 1: Show red channel only
f = render_frame(1, 0, 0, "Step 1: Red Channel", "image[:, :, 0]")
frames.append(f)
durations.append(1500)

# Phase 2: Add green channel
f = render_frame(1, 1, 0, "Step 2: Add Green Channel", "image[:, :, 0] + image[:, :, 1]")
frames.append(f)
durations.append(1500)

# Phase 3: Add blue channel — all three present
f = render_frame(1, 1, 1, "Step 3: Add Blue Channel", "image[:, :, 0] + image[:, :, 1] + image[:, :, 2]")
frames.append(f)
durations.append(2000)

# Phase 4: Hold on full color
f = render_frame(1, 1, 1, "Full Color Image (RGB)", "Shape: (rows, columns, 3)")
frames.append(f)
durations.append(3000)

# Ensure all frames are the same size
target_size = frames[0].size
frames = [f.resize(target_size, Image.LANCZOS) if f.size != target_size else f for f in frames]

# --- Save GIF ---
out_path = os.path.join(os.path.dirname(__file__), "demo_photos", "rgb_channel_merge.gif")
frames[0].save(
    out_path,
    save_all=True,
    append_images=frames[1:],
    duration=durations,
    loop=0,
)
print(f"GIF saved to: {out_path}")
print(f"Frames: {len(frames)}, size: {target_size}")
