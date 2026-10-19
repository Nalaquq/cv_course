"""Generate 7 slides demonstrating HSV channel transformations using the buoy image.

Slide 1: More saturation = intense colors  (S × 2)
Slide 2: More value = lighter image        (V × 2)
Slide 3: Shift hue = shift colors          (H − 0.2)
Slide 4: Set hue to constant color         (H = 0.83, purple)
Slide 5: Set hue to gradient pattern       (H = rainbow gradient)
Slide 6: Increase and threshold saturation  (S boosted + thresholded)
Slide 7: Selective colorization             (greyscale where S < threshold)
"""

from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.cm as cm
import os

# --- Load image ---
img_path = os.path.join(os.path.dirname(__file__),
                        "demo_photos", "Buoy #2 Patrick SOFAR Deployment.JPG")
out_dir = os.path.join(os.path.dirname(__file__), "demo_photos")

img = Image.open(img_path).convert("RGB")
# Resize for display
max_h = 480
scale = max_h / img.size[1]
display_size = (int(img.size[0] * scale), int(img.size[1] * scale))
img = img.resize(display_size, Image.LANCZOS)
arr_rgb = np.array(img).astype(float) / 255.0

# Convert to HSV
arr_hsv = mcolors.rgb_to_hsv(arr_rgb)
H, S, V = arr_hsv[:,:,0], arr_hsv[:,:,1], arr_hsv[:,:,2]

TEXT_COLOR = "#222222"
SUBTITLE_COLOR = "#555555"


def hsv_to_rgb_image(h, s, v):
    """Reconstruct an RGB image from H, S, V arrays (each [0,1])."""
    hsv = np.stack([h, np.clip(s, 0, 1), np.clip(v, 0, 1)], axis=2)
    return np.clip(mcolors.hsv_to_rgb(hsv), 0, 1)


def channel_vis_hue(data):
    """Visualize hue channel as a false-color image using the hsv colormap."""
    return cm.hsv(data)[:, :, :3]


def channel_vis_grey(data):
    """Visualize S or V channel as greyscale RGB."""
    d = np.clip(data, 0, 1)
    return np.stack([d, d, d], axis=2)


def render_slide(title, subtitle, operation_label,
                 h_before, s_before, v_before,
                 h_after, s_after, v_after,
                 modified_channel, code_text=None):
    """
    Render one slide.

    modified_channel: 'H', 'S', or 'V' — which channel was changed (gets highlighted).
    """
    fig = plt.figure(figsize=(20, 11.25), facecolor="white")

    # --- Title ---
    fig.text(0.5, 0.97, title, fontsize=30, fontweight="bold",
             color=TEXT_COLOR, ha="center", va="top", fontfamily="sans-serif")
    fig.text(0.5, 0.925, subtitle, fontsize=16, color=SUBTITLE_COLOR,
             ha="center", va="top", fontfamily="sans-serif")

    # Channel visualizations
    vis_funcs = {"H": channel_vis_hue, "S": channel_vis_grey, "V": channel_vis_grey}
    ch_names = ["H (Hue)", "S (Saturation)", "V (Value)"]
    ch_keys = ["H", "S", "V"]
    before_data = [h_before, s_before, v_before]
    after_data = [h_after, s_after, v_after]
    ch_title_colors = ["#CC3333", "#CC33AA", "#444444"]

    # Layout constants
    ch_w = 0.21
    ch_h = 0.22
    ch_gap = 0.05
    row1_y = 0.64      # "Before" row
    row2_y = 0.38      # "After" row
    ch_x0 = 0.08

    # Row labels
    fig.text(0.03, row1_y + ch_h / 2, "Before", fontsize=14, fontweight="bold",
             color=SUBTITLE_COLOR, ha="center", va="center", rotation=90)
    fig.text(0.03, row2_y + ch_h / 2, "After", fontsize=14, fontweight="bold",
             color=SUBTITLE_COLOR, ha="center", va="center", rotation=90)

    for ci in range(3):
        x = ch_x0 + ci * (ch_w + ch_gap)
        vis_fn = vis_funcs[ch_keys[ci]]

        # Before
        ax_b = fig.add_axes([x, row1_y, ch_w, ch_h])
        ax_b.imshow(vis_fn(before_data[ci]))
        ax_b.set_xticks([]); ax_b.set_yticks([])
        ax_b.set_title(ch_names[ci], fontsize=14, fontweight="bold",
                        color=ch_title_colors[ci], pad=6)
        for spine in ax_b.spines.values():
            spine.set_edgecolor("#cccccc")
            spine.set_linewidth(1)

        # After
        ax_a = fig.add_axes([x, row2_y, ch_w, ch_h])
        ax_a.imshow(vis_fn(after_data[ci]))
        ax_a.set_xticks([]); ax_a.set_yticks([])
        for spine in ax_a.spines.values():
            spine.set_edgecolor("#cccccc")
            spine.set_linewidth(1)

        # Highlight the modified channel
        if ch_keys[ci] == modified_channel:
            for spine in ax_a.spines.values():
                spine.set_edgecolor(ch_title_colors[ci])
                spine.set_linewidth(3)
            # Operation arrow between before and after
            arrow_x = x + ch_w / 2
            from matplotlib.patches import FancyArrowPatch
            arrow = FancyArrowPatch(
                (arrow_x, row1_y - 0.005),
                (arrow_x, row2_y + ch_h + 0.005),
                arrowstyle="-|>", mutation_scale=20,
                color=ch_title_colors[ci], linewidth=2.5,
                transform=fig.transFigure, clip_on=False)
            fig.patches.append(arrow)
            fig.text(arrow_x + 0.04, (row1_y + row2_y + ch_h) / 2,
                     operation_label, fontsize=15, fontweight="bold",
                     color=ch_title_colors[ci], ha="left", va="center")
        else:
            # Show "unchanged" label
            ax_a.text(0.5, 0.5, "unchanged", transform=ax_a.transAxes,
                      fontsize=10, color="#999999", ha="center", va="center",
                      alpha=0.6)

    # --- Bottom row: Original → Result ---
    img_w = 0.30
    img_h = 0.28
    bottom_y = 0.04

    # Original
    ax_orig = fig.add_axes([0.10, bottom_y, img_w, img_h])
    ax_orig.imshow(arr_rgb)
    ax_orig.set_xticks([]); ax_orig.set_yticks([])
    ax_orig.set_title("Original", fontsize=15, fontweight="bold",
                       color=TEXT_COLOR, pad=6)
    for spine in ax_orig.spines.values():
        spine.set_edgecolor("#999999")
        spine.set_linewidth(1.5)

    # Arrow
    from matplotlib.patches import FancyArrowPatch
    arr = FancyArrowPatch(
        (0.10 + img_w + 0.02, bottom_y + img_h / 2),
        (0.10 + img_w + 0.13, bottom_y + img_h / 2),
        arrowstyle="-|>", mutation_scale=25,
        color=TEXT_COLOR, linewidth=3,
        transform=fig.transFigure, clip_on=False)
    fig.patches.append(arr)

    # Result
    result_rgb = hsv_to_rgb_image(h_after, s_after, v_after)
    ax_res = fig.add_axes([0.58, bottom_y, img_w, img_h])
    ax_res.imshow(result_rgb)
    ax_res.set_xticks([]); ax_res.set_yticks([])
    ax_res.set_title("Result", fontsize=15, fontweight="bold",
                      color=TEXT_COLOR, pad=6)
    for spine in ax_res.spines.values():
        spine.set_edgecolor("#cc8800")
        spine.set_linewidth(2)

    # Code/formula text
    if code_text:
        fig.text(0.5, bottom_y + img_h + 0.01, code_text, fontsize=12,
                 color="#336699", ha="center", va="bottom", fontfamily="monospace",
                 bbox=dict(boxstyle="round,pad=0.3", facecolor="#f0f4fa",
                           edgecolor="#aabbcc", linewidth=1))

    return fig


def save_slide(fig, name):
    path = os.path.join(out_dir, name)
    fig.savefig(path, dpi=150, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


# =====================================================================
# Slide 1: More saturation = intense colors (S × 2)
# =====================================================================
print("Slide 1: Saturation × 2")
S_2x = np.clip(S * 2.0, 0, 1)
fig = render_slide(
    "More Saturation = More Intense Colors",
    "Doubling the saturation channel makes colors more vivid",
    "× 2",
    H, S, V,
    H, S_2x, V,
    "S",
    code_text="hsv[:, :, 1] = np.clip(hsv[:, :, 1] * 2.0, 0, 1)"
)
save_slide(fig, "hsv_slide_1_saturation_boost.png")

# =====================================================================
# Slide 2: More value = lighter image (V × 2)
# =====================================================================
print("Slide 2: Value × 2")
V_2x = np.clip(V * 2.0, 0, 1)
fig = render_slide(
    "More Value = Lighter Image",
    "Doubling the value channel increases overall brightness",
    "× 2",
    H, S, V,
    H, S, V_2x,
    "V",
    code_text="hsv[:, :, 2] = np.clip(hsv[:, :, 2] * 2.0, 0, 1)"
)
save_slide(fig, "hsv_slide_2_value_boost.png")

# =====================================================================
# Slide 3: Shift hue = shift colors (H − 0.2)
# =====================================================================
print("Slide 3: Hue shift −0.2")
H_shift = (H - 0.2) % 1.0
fig = render_slide(
    "Shift Hue = Shift Colors",
    "Subtracting 0.2 from hue rotates every color on the color wheel",
    "− 0.2",
    H, S, V,
    H_shift, S, V,
    "H",
    code_text="hsv[:, :, 0] = (hsv[:, :, 0] - 0.2) % 1.0"
)
save_slide(fig, "hsv_slide_3_hue_shift.png")

# =====================================================================
# Slide 4: Set hue to constant (purple ≈ 0.83)
# =====================================================================
print("Slide 4: Set hue to purple")
H_purple = np.full_like(H, 0.83)
fig = render_slide(
    "Set Hue to Your Favorite Color!",
    "Setting all hue values to a single angle recolors the entire image",
    "= 0.83\n(purple)",
    H, S, V,
    H_purple, S, V,
    "H",
    code_text="hsv[:, :, 0] = 0.83  # purple/magenta"
)
save_slide(fig, "hsv_slide_4_hue_constant.png")

# =====================================================================
# Slide 5: Set hue to rainbow gradient pattern
# =====================================================================
print("Slide 5: Hue gradient pattern")
rows, cols = H.shape
H_gradient = np.tile(np.linspace(0, 1, cols, endpoint=False), (rows, 1))
fig = render_slide(
    "Or a Pattern...",
    "Replacing hue with a horizontal gradient creates a rainbow effect",
    "= gradient",
    H, S, V,
    H_gradient, S, V,
    "H",
    code_text="hsv[:, :, 0] = np.linspace(0, 1, width)  # rainbow gradient"
)
save_slide(fig, "hsv_slide_5_hue_gradient.png")

# =====================================================================
# Slide 6: Increase and threshold saturation
# =====================================================================
print("Slide 6: Threshold saturation")
S_thresh = np.where(S > 0.3, 1.0, 0.0)
fig = render_slide(
    "Increase and Threshold Saturation",
    "Thresholding saturation creates a binary mask: fully saturated or fully grey",
    "threshold\n> 0.3 → 1\n≤ 0.3 → 0",
    H, S, V,
    H, S_thresh, V,
    "S",
    code_text="hsv[:, :, 1] = np.where(hsv[:, :, 1] > 0.3, 1.0, 0.0)"
)
save_slide(fig, "hsv_slide_6_saturation_threshold.png")

# =====================================================================
# Slide 7: Selective colorization (keep color where S is high)
# =====================================================================
print("Slide 7: Selective colorization")
# Where saturation is above threshold, keep original; below, make greyscale
sat_mask = S > 0.35
result_7 = arr_rgb.copy()
grey = np.mean(arr_rgb, axis=2, keepdims=True)
grey3 = np.broadcast_to(grey, arr_rgb.shape).copy()
result_7[~sat_mask] = grey3[~sat_mask]

# For the "after" HSV channels, show the mask effect
S_selective = S.copy()
S_selective[~sat_mask] = 0.0

# Custom rendering for slide 7 (result is already RGB, not from HSV reconstruction)
fig = plt.figure(figsize=(20, 11.25), facecolor="white")
fig.text(0.5, 0.97, "Selective Colorization", fontsize=30, fontweight="bold",
         color=TEXT_COLOR, ha="center", va="top", fontfamily="sans-serif")
fig.text(0.5, 0.925,
         "Keep color only where saturation exceeds a threshold; greyscale elsewhere",
         fontsize=16, color=SUBTITLE_COLOR, ha="center", va="top",
         fontfamily="sans-serif")

# Show the saturation mask
mask_w, mask_h = 0.22, 0.22
ax_s = fig.add_axes([0.08, 0.58, mask_w, mask_h])
ax_s.imshow(channel_vis_grey(S), cmap="gray")
ax_s.set_xticks([]); ax_s.set_yticks([])
ax_s.set_title("S (Saturation)", fontsize=14, fontweight="bold", color="#CC33AA", pad=6)
for sp in ax_s.spines.values():
    sp.set_edgecolor("#cccccc"); sp.set_linewidth(1)

ax_m = fig.add_axes([0.38, 0.58, mask_w, mask_h])
ax_m.imshow(sat_mask, cmap="gray")
ax_m.set_xticks([]); ax_m.set_yticks([])
ax_m.set_title("Mask (S > 0.35)", fontsize=14, fontweight="bold", color="#CC33AA", pad=6)
for sp in ax_m.spines.values():
    sp.set_edgecolor("#CC33AA"); sp.set_linewidth(2.5)

# Arrow between S and mask
from matplotlib.patches import FancyArrowPatch
arr_sm = FancyArrowPatch(
    (0.08 + mask_w + 0.01, 0.58 + mask_h / 2),
    (0.38 - 0.01, 0.58 + mask_h / 2),
    arrowstyle="-|>", mutation_scale=20,
    color="#CC33AA", linewidth=2.5,
    transform=fig.transFigure, clip_on=False)
fig.patches.append(arr_sm)
fig.text(0.08 + mask_w + (0.38 - 0.08 - mask_w) / 2, 0.58 + mask_h / 2 + 0.02,
         "threshold", fontsize=13, fontweight="bold", color="#CC33AA",
         ha="center", va="bottom")

# Color key
ax_key = fig.add_axes([0.68, 0.62, 0.10, 0.14])
ax_key.set_xlim(0, 1); ax_key.set_ylim(0, 1)
ax_key.axis("off")
ax_key.add_patch(plt.Rectangle((0.05, 0.55), 0.25, 0.35, fc="white", ec="black", lw=1.5))
ax_key.text(0.4, 0.72, "= keep color", fontsize=11, color=TEXT_COLOR, va="center")
ax_key.add_patch(plt.Rectangle((0.05, 0.1), 0.25, 0.35, fc="black", ec="black", lw=1.5))
ax_key.text(0.4, 0.27, "= greyscale", fontsize=11, color=TEXT_COLOR, va="center")

# Original → Result
img_w, img_h = 0.30, 0.28
bottom_y = 0.04
ax_orig = fig.add_axes([0.10, bottom_y, img_w, img_h])
ax_orig.imshow(arr_rgb)
ax_orig.set_xticks([]); ax_orig.set_yticks([])
ax_orig.set_title("Original", fontsize=15, fontweight="bold", color=TEXT_COLOR, pad=6)
for sp in ax_orig.spines.values():
    sp.set_edgecolor("#999999"); sp.set_linewidth(1.5)

arr_or = FancyArrowPatch(
    (0.10 + img_w + 0.02, bottom_y + img_h / 2),
    (0.10 + img_w + 0.13, bottom_y + img_h / 2),
    arrowstyle="-|>", mutation_scale=25,
    color=TEXT_COLOR, linewidth=3,
    transform=fig.transFigure, clip_on=False)
fig.patches.append(arr_or)

ax_res = fig.add_axes([0.58, bottom_y, img_w, img_h])
ax_res.imshow(result_7)
ax_res.set_xticks([]); ax_res.set_yticks([])
ax_res.set_title("Selective Colorization", fontsize=15, fontweight="bold",
                  color=TEXT_COLOR, pad=6)
for sp in ax_res.spines.values():
    sp.set_edgecolor("#cc8800"); sp.set_linewidth(2)

fig.text(0.5, bottom_y + img_h + 0.01,
         "result[~mask] = greyscale[~mask]  # desaturate low-S pixels",
         fontsize=12, color="#336699", ha="center", va="bottom", fontfamily="monospace",
         bbox=dict(boxstyle="round,pad=0.3", facecolor="#f0f4fa",
                   edgecolor="#aabbcc", linewidth=1))

save_slide(fig, "hsv_slide_7_selective_color.png")

print("\nAll 7 slides generated.")
