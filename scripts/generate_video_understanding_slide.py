"""Generate an overview slide for Sequence & Video Understanding."""

import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import matplotlib.patches as patches
import matplotlib.patheffects as pe
import numpy as np
import os

# --- Configuration ---
bg_color = "white"
text_color = "#222222"
accent = "#2c3e50"
color_action = "#e74c3c"
color_track = "#2980b9"
color_temporal = "#8e44ad"

fig = plt.figure(figsize=(16, 10), facecolor=bg_color)
gs = GridSpec(3, 3, figure=fig, height_ratios=[0.10, 0.55, 0.35],
              hspace=0.25, wspace=0.2,
              left=0.05, right=0.95, top=0.95, bottom=0.05)

# ── Title ──
ax_title = fig.add_subplot(gs[0, :])
ax_title.axis('off')
ax_title.text(0.5, 0.65, "Sequence & Video Understanding",
              fontsize=32, fontweight='bold', color=accent,
              ha='center', va='center', transform=ax_title.transAxes)
ax_title.text(0.5, 0.05, "High-Level Computer Vision",
              fontsize=14, color='#888888', style='italic',
              ha='center', va='center', transform=ax_title.transAxes)

# ══════════════════════════════════════════════════════════════════════
# Helper: draw a "video frame" thumbnail
# ══════════════════════════════════════════════════════════════════════
def draw_frame(ax, x, y, w, h, label=None, color='#bdc3c7', lw=1.5, alpha=1.0):
    """Draw a rounded rectangle representing a video frame."""
    rect = patches.FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.01",
        facecolor='#ecf0f1', edgecolor=color, linewidth=lw, alpha=alpha,
        transform=ax.transAxes)
    ax.add_patch(rect)
    if label:
        ax.text(x + w / 2, y + h / 2, label, fontsize=8, color='#7f8c8d',
                ha='center', va='center', transform=ax.transAxes)

def draw_stickman(ax, cx, cy, scale=1.0, color='#2c3e50', pose='stand'):
    """Draw a simple stick figure."""
    s = 0.03 * scale
    head_r = s * 0.35
    # Head
    circle = plt.Circle((cx, cy + s * 1.2), head_r, transform=ax.transAxes,
                         facecolor=color, edgecolor=color, linewidth=1.5, zorder=5)
    ax.add_patch(circle)
    # Body
    ax.plot([cx, cx], [cy + s * 0.85, cy - s * 0.2], color=color, lw=2,
            transform=ax.transAxes, zorder=5)

    if pose == 'stand':
        # Arms down
        ax.plot([cx - s * 0.5, cx, cx + s * 0.5],
                [cy + s * 0.3, cy + s * 0.6, cy + s * 0.3],
                color=color, lw=2, transform=ax.transAxes, zorder=5)
        # Legs
        ax.plot([cx - s * 0.4, cx, cx + s * 0.4],
                [cy - s * 0.8, cy - s * 0.2, cy - s * 0.8],
                color=color, lw=2, transform=ax.transAxes, zorder=5)
    elif pose == 'run':
        # Arms extended
        ax.plot([cx - s * 0.6, cx, cx + s * 0.4],
                [cy + s * 0.7, cy + s * 0.6, cy + s * 0.2],
                color=color, lw=2, transform=ax.transAxes, zorder=5)
        # Legs split
        ax.plot([cx - s * 0.5, cx, cx + s * 0.5],
                [cy - s * 0.9, cy - s * 0.2, cy - s * 0.6],
                color=color, lw=2, transform=ax.transAxes, zorder=5)
    elif pose == 'kick':
        # Arms up
        ax.plot([cx - s * 0.5, cx, cx + s * 0.5],
                [cy + s * 0.9, cy + s * 0.6, cy + s * 0.9],
                color=color, lw=2, transform=ax.transAxes, zorder=5)
        # One leg extended
        ax.plot([cx - s * 0.3, cx], [cy - s * 0.8, cy - s * 0.2],
                color=color, lw=2, transform=ax.transAxes, zorder=5)
        ax.plot([cx, cx + s * 0.6], [cy - s * 0.2, cy - s * 0.5],
                color=color, lw=2, transform=ax.transAxes, zorder=5)

# ══════════════════════════════════════════════════════════════════════
# 1. Action / Activity Recognition
# ══════════════════════════════════════════════════════════════════════
ax1 = fig.add_subplot(gs[1, 0])
ax1.set_facecolor('#fdf2f2')
ax1.axis('off')
ax1.set_xlim(0, 1)
ax1.set_ylim(0, 1)

# Title
ax1.text(0.5, 0.95, "Action / Activity\nRecognition", fontsize=14,
         fontweight='bold', color=color_action, ha='center', va='top',
         transform=ax1.transAxes, linespacing=1.2)

# Draw 3 frames with different poses
frame_w, frame_h = 0.25, 0.35
frame_positions = [(0.06, 0.38), (0.37, 0.38), (0.68, 0.38)]
poses = ['stand', 'run', 'kick']
frame_labels = ['t=0', 't=1', 't=2']

for (fx, fy), pose, fl in zip(frame_positions, poses, frame_labels):
    draw_frame(ax1, fx, fy, frame_w, frame_h, color=color_action, lw=2)
    draw_stickman(ax1, fx + frame_w / 2, fy + frame_h * 0.35, scale=1.2,
                  color=color_action, pose=pose)
    ax1.text(fx + frame_w / 2, fy - 0.03, fl, fontsize=9, color='#7f8c8d',
             ha='center', va='top', transform=ax1.transAxes)

# Arrows between frames
for i in range(2):
    x_start = frame_positions[i][0] + frame_w + 0.01
    ax1.annotate('', xy=(x_start + 0.08, 0.55),
                 xytext=(x_start, 0.55),
                 xycoords='axes fraction', textcoords='axes fraction',
                 arrowprops=dict(arrowstyle='->', color='#bdc3c7', lw=2))

# Result label
result_box = patches.FancyBboxPatch(
    (0.15, 0.08), 0.7, 0.18, boxstyle="round,pad=0.02",
    facecolor=color_action, edgecolor='none', alpha=0.9,
    transform=ax1.transAxes, zorder=4)
ax1.add_patch(result_box)
ax1.text(0.5, 0.17, 'Label: "Kicking"  \u2714', fontsize=12, color='white',
         fontweight='bold', ha='center', va='center', transform=ax1.transAxes,
         zorder=5)

for spine in ax1.spines.values():
    spine.set_edgecolor(color_action)
    spine.set_linewidth(2)

# ══════════════════════════════════════════════════════════════════════
# 2. Video Object Tracking
# ══════════════════════════════════════════════════════════════════════
ax2 = fig.add_subplot(gs[1, 1])
ax2.set_facecolor('#eaf4fc')
ax2.axis('off')
ax2.set_xlim(0, 1)
ax2.set_ylim(0, 1)

ax2.text(0.5, 0.95, "Video Object\nTracking", fontsize=14,
         fontweight='bold', color=color_track, ha='center', va='top',
         transform=ax2.transAxes, linespacing=1.2)

# Draw 3 frames with a moving bounding box
obj_positions = [(0.35, 0.55), (0.50, 0.50), (0.65, 0.55)]
for i, ((fx, fy), (ox, oy)) in enumerate(zip(frame_positions, obj_positions)):
    draw_frame(ax2, fx, fy, frame_w, frame_h, color=color_track, lw=2)
    # Tracked object (small colored rectangle)
    obj_w, obj_h = 0.06, 0.08
    # Position relative to frame
    obj_x = fx + (ox - 0.3) * 0.4
    obj_y = fy + frame_h * 0.3 + (i - 1) * 0.02
    bbox = patches.FancyBboxPatch(
        (obj_x, obj_y), obj_w, obj_h, boxstyle="round,pad=0.005",
        facecolor='none', edgecolor=color_track, linewidth=2.5,
        transform=ax2.transAxes, zorder=5)
    ax2.add_patch(bbox)
    # Object dot
    ax2.plot(obj_x + obj_w / 2, obj_y + obj_h / 2, 'o', color=color_track,
             markersize=6, transform=ax2.transAxes, zorder=6)
    ax2.text(fx + frame_w / 2, fy - 0.03, f't={i}', fontsize=9,
             color='#7f8c8d', ha='center', va='top', transform=ax2.transAxes)

# Arrows between frames
for i in range(2):
    x_start = frame_positions[i][0] + frame_w + 0.01
    ax2.annotate('', xy=(x_start + 0.08, 0.55),
                 xytext=(x_start, 0.55),
                 xycoords='axes fraction', textcoords='axes fraction',
                 arrowprops=dict(arrowstyle='->', color='#bdc3c7', lw=2))

# Trajectory line across frames (dotted)
traj_x = [0.17, 0.42, 0.72]
traj_y = [0.56, 0.58, 0.56]
ax2.plot(traj_x, traj_y, '--', color=color_track, alpha=0.5, lw=2,
         transform=ax2.transAxes, zorder=3)

# Result label
result_box2 = patches.FancyBboxPatch(
    (0.1, 0.08), 0.8, 0.18, boxstyle="round,pad=0.02",
    facecolor=color_track, edgecolor='none', alpha=0.9,
    transform=ax2.transAxes, zorder=4)
ax2.add_patch(result_box2)
ax2.text(0.5, 0.17, 'Track ID #1  \u2192  Trajectory', fontsize=12, color='white',
         fontweight='bold', ha='center', va='center', transform=ax2.transAxes,
         zorder=5)

for spine in ax2.spines.values():
    spine.set_edgecolor(color_track)
    spine.set_linewidth(2)

# ══════════════════════════════════════════════════════════════════════
# 3. Temporal Action Detection
# ══════════════════════════════════════════════════════════════════════
ax3 = fig.add_subplot(gs[1, 2])
ax3.set_facecolor('#f5eef8')
ax3.axis('off')
ax3.set_xlim(0, 1)
ax3.set_ylim(0, 1)

ax3.text(0.5, 0.95, "Temporal Action\nDetection", fontsize=14,
         fontweight='bold', color=color_temporal, ha='center', va='top',
         transform=ax3.transAxes, linespacing=1.2)

# Draw a filmstrip-like row of small frames
n_frames = 8
strip_y = 0.55
strip_h = 0.2
strip_w = 0.09
gap = 0.005
start_x = 0.06

for i in range(n_frames):
    fx = start_x + i * (strip_w + gap)
    frame_color = '#d5d8dc'
    draw_frame(ax3, fx, strip_y, strip_w, strip_h, color=frame_color, lw=1)
    ax3.text(fx + strip_w / 2, strip_y + strip_h / 2, str(i + 1),
             fontsize=7, color='#aab7b8', ha='center', va='center',
             transform=ax3.transAxes)

# Timeline bar
timeline_y = 0.42
bar_h = 0.07
ax3.add_patch(patches.Rectangle(
    (start_x, timeline_y), n_frames * (strip_w + gap) - gap, bar_h,
    facecolor='#ecf0f1', edgecolor='#bdc3c7', linewidth=1,
    transform=ax3.transAxes))

# Highlight detected action segments
segments = [
    (1, 3, color_action, "Walking"),
    (5, 7, color_temporal, "Running"),
]
for s_start, s_end, seg_color, seg_label in segments:
    seg_x = start_x + s_start * (strip_w + gap)
    seg_w = (s_end - s_start) * (strip_w + gap)
    # Highlight on filmstrip
    ax3.add_patch(patches.Rectangle(
        (seg_x, strip_y), seg_w, strip_h,
        facecolor=seg_color, edgecolor=seg_color, linewidth=2, alpha=0.2,
        transform=ax3.transAxes, zorder=3))
    ax3.add_patch(patches.Rectangle(
        (seg_x, strip_y), seg_w, strip_h,
        facecolor='none', edgecolor=seg_color, linewidth=2.5,
        transform=ax3.transAxes, zorder=4))
    # Highlight on timeline
    ax3.add_patch(patches.FancyBboxPatch(
        (seg_x, timeline_y), seg_w, bar_h,
        boxstyle="round,pad=0.005",
        facecolor=seg_color, edgecolor='none', alpha=0.85,
        transform=ax3.transAxes, zorder=4))
    ax3.text(seg_x + seg_w / 2, timeline_y + bar_h / 2, seg_label,
             fontsize=8, color='white', fontweight='bold',
             ha='center', va='center', transform=ax3.transAxes, zorder=5)

# Time axis label
ax3.annotate('', xy=(start_x + n_frames * (strip_w + gap), 0.37),
             xytext=(start_x, 0.37),
             xycoords='axes fraction', textcoords='axes fraction',
             arrowprops=dict(arrowstyle='->', color='#95a5a6', lw=1.5))
ax3.text(0.5, 0.33, 'Time', fontsize=10, color='#95a5a6', style='italic',
         ha='center', va='top', transform=ax3.transAxes)

# Result label
result_box3 = patches.FancyBboxPatch(
    (0.05, 0.08), 0.9, 0.18, boxstyle="round,pad=0.02",
    facecolor=color_temporal, edgecolor='none', alpha=0.9,
    transform=ax3.transAxes, zorder=4)
ax3.add_patch(result_box3)
ax3.text(0.5, 0.17, 'When + What action occurs', fontsize=12, color='white',
         fontweight='bold', ha='center', va='center', transform=ax3.transAxes,
         zorder=5)

for spine in ax3.spines.values():
    spine.set_edgecolor(color_temporal)
    spine.set_linewidth(2)

# ══════════════════════════════════════════════════════════════════════
# Bottom: Descriptions
# ══════════════════════════════════════════════════════════════════════
desc_data = [
    (color_action,
     "Classifying human actions\n"
     "in video sequences.\n\n"
     "Input: Video clip\n"
     "Output: Action class label\n\n"
     "Methods: 3D CNNs, Two-Stream\n"
     "Networks, Video Transformers"),
    (color_track,
     "Following specific objects\n"
     "across consecutive frames.\n\n"
     "Input: Video + initial bbox\n"
     "Output: Bbox per frame\n\n"
     "Methods: SORT, DeepSORT,\n"
     "SiamFC, ByteTrack"),
    (color_temporal,
     "Localizing when actions\n"
     "occur in untrimmed video.\n\n"
     "Input: Long video\n"
     "Output: (start, end, class)\n\n"
     "Methods: ActionFormer,\n"
     "BMN, G-TAD"),
]

for i, (color, desc) in enumerate(desc_data):
    ax = fig.add_subplot(gs[2, i])
    ax.set_facecolor('#f8f9fa')
    ax.axis('off')
    # Left accent bar
    ax.add_patch(patches.Rectangle((0, 0), 0.02, 1, transform=ax.transAxes,
                                    facecolor=color, edgecolor='none'))
    ax.text(0.08, 0.92, desc, fontsize=10.5, color=text_color,
            ha='left', va='top', transform=ax.transAxes,
            fontfamily='sans-serif', linespacing=1.4)

# Save
out_path = os.path.join(os.path.dirname(__file__), "demo_photos",
                        "video_understanding_slide.png")
fig.savefig(out_path, dpi=150, facecolor=bg_color, bbox_inches='tight',
            pad_inches=0.2)
plt.close(fig)

print(f"Slide saved to: {out_path}")
