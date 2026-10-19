"""Generate an overview slide for Pose & Shape Estimation."""

import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import matplotlib.patches as patches
import numpy as np
import os

# --- Configuration ---
bg_color = "white"
text_color = "#222222"
accent = "#2c3e50"
color_pose = "#e74c3c"
color_hand = "#27ae60"
color_shape = "#2980b9"

fig = plt.figure(figsize=(16, 10), facecolor=bg_color)
gs = GridSpec(3, 3, figure=fig, height_ratios=[0.10, 0.55, 0.35],
              hspace=0.25, wspace=0.2,
              left=0.05, right=0.95, top=0.95, bottom=0.05)

# ── Title ──
ax_title = fig.add_subplot(gs[0, :])
ax_title.axis('off')
ax_title.text(0.5, 0.65, "Pose & Shape Estimation",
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


def draw_joint(ax, x, y, color, size=7, zorder=7):
    ax.plot(x, y, 'o', color=color, markersize=size,
            markeredgecolor='white', markeredgewidth=1.2,
            transform=ax.transAxes, zorder=zorder)


def draw_bone(ax, x1, y1, x2, y2, color, lw=2.5, zorder=6):
    ax.plot([x1, x2], [y1, y2], color=color, lw=lw,
            transform=ax.transAxes, zorder=zorder, solid_capstyle='round')


# ══════════════════════════════════════════════════════════════════════
# 1. Human Pose Estimation
# ══════════════════════════════════════════════════════════════════════
ax1 = fig.add_subplot(gs[1, 0])
ax1.set_facecolor('#fdf2f2')
ax1.axis('off')
ax1.set_xlim(0, 1); ax1.set_ylim(0, 1)

ax1.text(0.5, 0.96, "Human Pose\nEstimation", fontsize=14,
         fontweight='bold', color=color_pose, ha='center', va='top',
         transform=ax1.transAxes, linespacing=1.2)

# Draw a human silhouette (filled body shape) behind the skeleton
body_alpha = 0.12
# Torso
torso_x = [0.32, 0.28, 0.30, 0.38, 0.46, 0.48, 0.44]
torso_y = [0.65, 0.50, 0.38, 0.35, 0.38, 0.50, 0.65]
ax1.fill(torso_x, torso_y, color=color_pose, alpha=body_alpha,
         transform=ax1.transAxes, zorder=2)
# Head silhouette
head_sil = plt.Circle((0.38, 0.72), 0.055, transform=ax1.transAxes,
                       facecolor=color_pose, alpha=body_alpha, zorder=2)
ax1.add_patch(head_sil)

# Skeleton joints (keypoints) - standing pose with slight movement
joints = {
    'head':         (0.38, 0.74),
    'neck':         (0.38, 0.65),
    'r_shoulder':   (0.28, 0.62),
    'l_shoulder':   (0.48, 0.62),
    'r_elbow':      (0.22, 0.52),
    'l_elbow':      (0.54, 0.52),
    'r_wrist':      (0.18, 0.43),
    'l_wrist':      (0.58, 0.44),
    'hip_center':   (0.38, 0.42),
    'r_hip':        (0.32, 0.40),
    'l_hip':        (0.44, 0.40),
    'r_knee':       (0.30, 0.28),
    'l_knee':       (0.46, 0.28),
    'r_ankle':      (0.28, 0.16),
    'l_ankle':      (0.48, 0.16),
}

bones = [
    ('head', 'neck'),
    ('neck', 'r_shoulder'), ('neck', 'l_shoulder'),
    ('r_shoulder', 'r_elbow'), ('l_shoulder', 'l_elbow'),
    ('r_elbow', 'r_wrist'), ('l_elbow', 'l_wrist'),
    ('neck', 'hip_center'),
    ('hip_center', 'r_hip'), ('hip_center', 'l_hip'),
    ('r_hip', 'r_knee'), ('l_hip', 'l_knee'),
    ('r_knee', 'r_ankle'), ('l_knee', 'l_ankle'),
]

# Color limbs by region
bone_colors = {
    ('head', 'neck'): '#e74c3c',
    ('neck', 'r_shoulder'): '#e67e22', ('neck', 'l_shoulder'): '#f1c40f',
    ('r_shoulder', 'r_elbow'): '#e67e22', ('l_shoulder', 'l_elbow'): '#f1c40f',
    ('r_elbow', 'r_wrist'): '#e67e22', ('l_elbow', 'l_wrist'): '#f1c40f',
    ('neck', 'hip_center'): '#e74c3c',
    ('hip_center', 'r_hip'): '#3498db', ('hip_center', 'l_hip'): '#2ecc71',
    ('r_hip', 'r_knee'): '#3498db', ('l_hip', 'l_knee'): '#2ecc71',
    ('r_knee', 'r_ankle'): '#3498db', ('l_knee', 'l_ankle'): '#2ecc71',
}

for (j1, j2) in bones:
    x1, y1 = joints[j1]
    x2, y2 = joints[j2]
    bc = bone_colors.get((j1, j2), color_pose)
    draw_bone(ax1, x1, y1, x2, y2, bc, lw=3)

for name, (jx, jy) in joints.items():
    draw_joint(ax1, jx, jy, color_pose, size=7)

# Label a few keypoints
kp_labels = [
    ('head', 'Head', 0.04, 0.03),
    ('r_wrist', 'Wrist', -0.08, -0.02),
    ('r_knee', 'Knee', -0.09, -0.01),
    ('r_ankle', 'Ankle', -0.09, -0.01),
]
for jname, label, dx, dy in kp_labels:
    jx, jy = joints[jname]
    ax1.annotate(label, xy=(jx, jy), xytext=(jx + dx, jy + dy),
                 xycoords='axes fraction', textcoords='axes fraction',
                 fontsize=8, color='#7f8c8d', ha='center',
                 arrowprops=dict(arrowstyle='-', color='#bdc3c7', lw=0.8))

# Result
draw_rounded_box(ax1, 0.05, 0.04, 0.90, 0.10, color_pose, alpha=0.9,
                 text='17+ body keypoints (x, y, conf)', fontsize=11)

for spine in ax1.spines.values():
    spine.set_edgecolor(color_pose); spine.set_linewidth(2)

# ══════════════════════════════════════════════════════════════════════
# 2. Hand / Face Landmark Detection
# ══════════════════════════════════════════════════════════════════════
ax2 = fig.add_subplot(gs[1, 1])
ax2.set_facecolor('#eafaf1')
ax2.axis('off')
ax2.set_xlim(0, 1); ax2.set_ylim(0, 1)

ax2.text(0.5, 0.96, "Hand / Face\nLandmark Detection", fontsize=14,
         fontweight='bold', color=color_hand, ha='center', va='top',
         transform=ax2.transAxes, linespacing=1.2)

# --- Draw a hand skeleton (left side) ---
# Palm center and finger joints
hand_cx, hand_cy = 0.25, 0.48
hs = 0.9  # hand scale

# Wrist
wrist = (hand_cx, hand_cy - 0.12 * hs)
palm = (hand_cx, hand_cy)

# Finger bases (MCP joints) - spread across top of palm
finger_bases = [
    (hand_cx - 0.08 * hs, hand_cy + 0.06 * hs),   # pinky
    (hand_cx - 0.04 * hs, hand_cy + 0.08 * hs),   # ring
    (hand_cx + 0.00 * hs, hand_cy + 0.09 * hs),   # middle
    (hand_cx + 0.04 * hs, hand_cy + 0.08 * hs),   # index
]
# Finger mids (PIP)
finger_mids = [
    (hand_cx - 0.09 * hs, hand_cy + 0.14 * hs),
    (hand_cx - 0.04 * hs, hand_cy + 0.18 * hs),
    (hand_cx + 0.00 * hs, hand_cy + 0.20 * hs),
    (hand_cx + 0.05 * hs, hand_cy + 0.17 * hs),
]
# Finger tips (DIP/Tip)
finger_tips = [
    (hand_cx - 0.10 * hs, hand_cy + 0.21 * hs),
    (hand_cx - 0.04 * hs, hand_cy + 0.26 * hs),
    (hand_cx + 0.00 * hs, hand_cy + 0.29 * hs),
    (hand_cx + 0.06 * hs, hand_cy + 0.24 * hs),
]
# Thumb
thumb_base = (hand_cx + 0.07 * hs, hand_cy + 0.02 * hs)
thumb_mid = (hand_cx + 0.11 * hs, hand_cy + 0.08 * hs)
thumb_tip = (hand_cx + 0.13 * hs, hand_cy + 0.14 * hs)

# Draw palm connections
hand_color = '#2ecc71'
hand_bone_color = '#82e0aa'

# Wrist to palm to bases
draw_bone(ax2, *wrist, *palm, hand_bone_color, lw=2)
for fb in finger_bases:
    draw_bone(ax2, *palm, *fb, hand_bone_color, lw=2)

# Fingers
for fb, fm, ft in zip(finger_bases, finger_mids, finger_tips):
    draw_bone(ax2, *fb, *fm, hand_bone_color, lw=2)
    draw_bone(ax2, *fm, *ft, hand_bone_color, lw=2)

# Thumb
draw_bone(ax2, *palm, *thumb_base, hand_bone_color, lw=2)
draw_bone(ax2, *thumb_base, *thumb_mid, hand_bone_color, lw=2)
draw_bone(ax2, *thumb_mid, *thumb_tip, hand_bone_color, lw=2)

# Draw joints
all_hand_pts = [wrist, palm] + finger_bases + finger_mids + finger_tips + \
               [thumb_base, thumb_mid, thumb_tip]
for pt in all_hand_pts:
    draw_joint(ax2, *pt, hand_color, size=5)

ax2.text(hand_cx, hand_cy - 0.18 * hs, "21 keypoints",
         fontsize=9, color='#7f8c8d', ha='center', va='top',
         transform=ax2.transAxes)

# --- Draw a face mesh (right side) ---
face_cx, face_cy = 0.72, 0.52
fr = 0.14  # face radius

# Face outline (ellipse)
face_outline = patches.Ellipse(
    (face_cx, face_cy), fr * 1.6, fr * 2.1,
    transform=ax2.transAxes, facecolor='none',
    edgecolor=hand_color, linewidth=2, alpha=0.4, zorder=3)
ax2.add_patch(face_outline)

# Generate landmark dots around facial features
np.random.seed(42)

# Eyes
eye_l_cx, eye_l_cy = face_cx - 0.04, face_cy + 0.04
eye_r_cx, eye_r_cy = face_cx + 0.04, face_cy + 0.04

for ecx, ecy in [(eye_l_cx, eye_l_cy), (eye_r_cx, eye_r_cy)]:
    # Eye outline points
    for angle in np.linspace(0, 2 * np.pi, 8, endpoint=False):
        px = ecx + 0.025 * np.cos(angle)
        py = ecy + 0.012 * np.sin(angle)
        draw_joint(ax2, px, py, hand_color, size=3, zorder=7)
    # Connect eye outline
    eye_pts_x = [ecx + 0.025 * np.cos(a) for a in np.linspace(0, 2 * np.pi, 30)]
    eye_pts_y = [ecy + 0.012 * np.sin(a) for a in np.linspace(0, 2 * np.pi, 30)]
    ax2.plot(eye_pts_x, eye_pts_y, color=hand_color, lw=1, alpha=0.5,
             transform=ax2.transAxes, zorder=6)

# Eyebrows
for ecx, ecy in [(eye_l_cx, eye_l_cy + 0.035), (eye_r_cx, eye_r_cy + 0.035)]:
    brow_x = np.linspace(ecx - 0.03, ecx + 0.03, 5)
    brow_y = [ecy + 0.005 * np.sin(np.pi * (x - brow_x[0]) / (brow_x[-1] - brow_x[0]))
              for x in brow_x]
    ax2.plot(brow_x, brow_y, color=hand_color, lw=1, alpha=0.5,
             transform=ax2.transAxes, zorder=6)
    for bx, by in zip(brow_x, brow_y):
        draw_joint(ax2, bx, by, hand_color, size=3, zorder=7)

# Nose
nose_pts = [(face_cx, face_cy + 0.02), (face_cx - 0.01, face_cy - 0.02),
            (face_cx, face_cy - 0.03), (face_cx + 0.01, face_cy - 0.02)]
for i in range(len(nose_pts) - 1):
    ax2.plot([nose_pts[i][0], nose_pts[i + 1][0]],
             [nose_pts[i][1], nose_pts[i + 1][1]],
             color=hand_color, lw=1, alpha=0.5,
             transform=ax2.transAxes, zorder=6)
for px, py in nose_pts:
    draw_joint(ax2, px, py, hand_color, size=3, zorder=7)

# Mouth
mouth_cx, mouth_cy = face_cx, face_cy - 0.07
mouth_pts_x = [mouth_cx + 0.035 * np.cos(a) for a in np.linspace(0, 2 * np.pi, 12)]
mouth_pts_y = [mouth_cy + 0.015 * np.sin(a) for a in np.linspace(0, 2 * np.pi, 12)]
ax2.plot(mouth_pts_x, mouth_pts_y, color=hand_color, lw=1, alpha=0.5,
         transform=ax2.transAxes, zorder=6)
for mx, my in zip(mouth_pts_x, mouth_pts_y):
    draw_joint(ax2, mx, my, hand_color, size=3, zorder=7)

# Jaw line
jaw_angles = np.linspace(-0.6 * np.pi, -0.4 * np.pi + np.pi, 10)
jaw_x = [face_cx + fr * 0.8 * np.cos(a) for a in jaw_angles]
jaw_y = [face_cy + fr * 1.05 * np.sin(a) for a in jaw_angles]
ax2.plot(jaw_x, jaw_y, color=hand_color, lw=1, alpha=0.4,
         transform=ax2.transAxes, zorder=5)
for jx, jy in zip(jaw_x, jaw_y):
    draw_joint(ax2, jx, jy, hand_color, size=2.5, zorder=7)

ax2.text(face_cx, face_cy - fr * 1.25, "468 landmarks\n(MediaPipe)",
         fontsize=9, color='#7f8c8d', ha='center', va='top',
         transform=ax2.transAxes, linespacing=1.3)

# Divider line
ax2.plot([0.48, 0.48], [0.18, 0.82], '--', color='#d5d8dc', lw=1.5,
         transform=ax2.transAxes, zorder=2)

# Labels
ax2.text(hand_cx, 0.83, "Hand", fontsize=12, fontweight='bold',
         color=hand_color, ha='center', transform=ax2.transAxes)
ax2.text(face_cx, 0.83, "Face", fontsize=12, fontweight='bold',
         color=hand_color, ha='center', transform=ax2.transAxes)

# Result
draw_rounded_box(ax2, 0.05, 0.04, 0.90, 0.10, color_hand, alpha=0.9,
                 text='Dense landmark coordinates per frame', fontsize=11)

for spine in ax2.spines.values():
    spine.set_edgecolor(color_hand); spine.set_linewidth(2)

# ══════════════════════════════════════════════════════════════════════
# 3. Shape from X
# ══════════════════════════════════════════════════════════════════════
ax3 = fig.add_subplot(gs[1, 2])
ax3.set_facecolor('#eaf2f8')
ax3.axis('off')
ax3.set_xlim(0, 1); ax3.set_ylim(0, 1)

ax3.text(0.5, 0.96, "Shape from X", fontsize=14,
         fontweight='bold', color=color_shape, ha='center', va='top',
         transform=ax3.transAxes, linespacing=1.2)

# Draw a sphere with shading to illustrate "shape from shading"
sphere_cx, sphere_cy = 0.30, 0.60
sphere_r = 0.12

# Create a shaded sphere using concentric circles
n_rings = 20
for i in range(n_rings, 0, -1):
    frac = i / n_rings
    r = sphere_r * frac
    # Shift center for light direction (upper-left highlight)
    offset = sphere_r * (1 - frac) * 0.3
    shade = 0.3 + 0.6 * (1 - frac)
    circle = plt.Circle((sphere_cx - offset * 0.5, sphere_cy + offset * 0.5),
                         r, transform=ax3.transAxes,
                         facecolor=plt.cm.Blues(shade), edgecolor='none',
                         zorder=4)
    ax3.add_patch(circle)

ax3.text(sphere_cx, sphere_cy - sphere_r - 0.04, "Shading",
         fontsize=10, color='#7f8c8d', ha='center', va='top',
         transform=ax3.transAxes, style='italic')

# Arrow from 2D to 3D
ax3.annotate('', xy=(0.60, 0.60), xytext=(0.48, 0.60),
             xycoords='axes fraction', textcoords='axes fraction',
             arrowprops=dict(arrowstyle='->', color=color_shape, lw=2.5))
ax3.text(0.54, 0.56, '3D', fontsize=9, color=color_shape,
         ha='center', va='top', transform=ax3.transAxes, fontweight='bold')

# Draw a wireframe sphere (3D result)
wire_cx, wire_cy = 0.75, 0.60
wire_r = 0.12

# Outer circle
circle_out = plt.Circle((wire_cx, wire_cy), wire_r,
                          transform=ax3.transAxes,
                          facecolor='#d6eaf8', edgecolor=color_shape,
                          linewidth=2, zorder=3, alpha=0.5)
ax3.add_patch(circle_out)

# Meridian lines (vertical ellipses)
for offset_frac in [-0.6, -0.2, 0.2, 0.6]:
    ellipse_cx = wire_cx + wire_r * offset_frac
    ellipse_w = wire_r * 0.15
    ellipse_h = wire_r * 2 * np.sqrt(1 - offset_frac**2)
    ell = patches.Ellipse((ellipse_cx, wire_cy), ellipse_w, ellipse_h,
                           transform=ax3.transAxes,
                           facecolor='none', edgecolor=color_shape,
                           linewidth=1, alpha=0.5, zorder=4)
    ax3.add_patch(ell)

# Latitude lines (horizontal ellipses)
for offset_frac in [-0.5, 0.0, 0.5]:
    ellipse_cy = wire_cy + wire_r * offset_frac
    ellipse_w = wire_r * 2 * np.sqrt(1 - offset_frac**2)
    ellipse_h = wire_r * 0.15
    ell = patches.Ellipse((wire_cx, ellipse_cy), ellipse_w, ellipse_h,
                           transform=ax3.transAxes,
                           facecolor='none', edgecolor=color_shape,
                           linewidth=1, alpha=0.5, zorder=4)
    ax3.add_patch(ell)

ax3.text(wire_cx, wire_cy - wire_r - 0.04, "3D Shape",
         fontsize=10, color='#7f8c8d', ha='center', va='top',
         transform=ax3.transAxes, style='italic')

# List the "X" sources
sources = [
    ("Shading", 0.38),
    ("Silhouettes", 0.32),
    ("Stereo", 0.26),
    ("Focus / Defocus", 0.20),
]

for label, sy in sources:
    draw_rounded_box(ax3, 0.08, sy, 0.38, 0.05, color_shape, alpha=0.15,
                     text=label, fontsize=9, text_color=color_shape,
                     fontweight='normal')
    # Small arrow
    ax3.plot(0.48, sy + 0.025, '>', color=color_shape, markersize=5,
             transform=ax3.transAxes, zorder=5)

# 3D output label
draw_rounded_box(ax3, 0.52, 0.20, 0.42, 0.18, '#d6eaf8', alpha=0.8,
                 text='Depth map\nor 3D mesh', fontsize=10,
                 text_color=color_shape, fontweight='normal')

# Result
draw_rounded_box(ax3, 0.05, 0.04, 0.90, 0.10, color_shape, alpha=0.9,
                 text='2D cues  \u2192  3D geometry', fontsize=11)

for spine in ax3.spines.values():
    spine.set_edgecolor(color_shape); spine.set_linewidth(2)

# ══════════════════════════════════════════════════════════════════════
# Bottom: Descriptions
# ══════════════════════════════════════════════════════════════════════
desc_data = [
    (color_pose,
     "Detecting body joint positions\n"
     "from images or video.\n\n"
     "Input: Image / Video\n"
     "Output: Joint coordinates\n\n"
     "Methods: OpenPose, HRNet,\n"
     "MediaPipe, ViTPose"),
    (color_hand,
     "Localizing fine-grained\n"
     "landmarks on hands and faces.\n\n"
     "Input: Cropped hand / face\n"
     "Output: Landmark (x, y) coords\n\n"
     "Methods: MediaPipe Hands,\n"
     "DLIB, FAN, InsightFace"),
    (color_shape,
     "Inferring 3D shape from\n"
     "2D visual cues.\n\n"
     "Input: Image(s) with cues\n"
     "Output: Depth / 3D mesh\n\n"
     "Methods: Shape-from-Shading,\n"
     "MVS, MiDaS, NeRF"),
]

for i, (color, desc) in enumerate(desc_data):
    ax = fig.add_subplot(gs[2, i])
    ax.set_facecolor('#f8f9fa')
    ax.axis('off')
    ax.add_patch(patches.Rectangle((0, 0), 0.02, 1, transform=ax.transAxes,
                                    facecolor=color, edgecolor='none'))
    ax.text(0.08, 0.92, desc, fontsize=10.5, color=text_color,
            ha='left', va='top', transform=ax.transAxes,
            fontfamily='sans-serif', linespacing=1.4)

# Save
out_path = os.path.join(os.path.dirname(__file__), "demo_photos",
                        "pose_shape_slide.png")
fig.savefig(out_path, dpi=150, facecolor=bg_color, bbox_inches='tight',
            pad_inches=0.2)
plt.close(fig)

print(f"Slide saved to: {out_path}")
