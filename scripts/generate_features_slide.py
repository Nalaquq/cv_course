"""Generate a GIF slide about features in computer vision with keypoint matching demo."""

from PIL import Image, ImageDraw
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter, maximum_filter
import os

# --- Load image ---
img_path = os.path.join(os.path.dirname(__file__), "demo_photos", "nalaquq_background.png")
img = Image.open(img_path).convert("RGB")
img_array = np.array(img)
height, width = img_array.shape[:2]

# --- Split image into two overlapping portions ---
overlap = int(width * 0.3)  # 30% overlap
split_point = width // 2

left_img = img_array[:, :split_point + overlap // 2, :]
right_img = img_array[:, split_point - overlap // 2:, :]

# Convert to grayscale for feature detection
def to_grayscale(img):
    return 0.299 * img[:,:,0] + 0.587 * img[:,:,1] + 0.114 * img[:,:,2]

left_gray = to_grayscale(left_img)
right_gray = to_grayscale(right_img)

# --- Simple Harris Corner Detection ---
def harris_corners(gray_img, k=0.04, threshold=0.01, block_size=3):
    """Detect corners using Harris corner detection."""
    # Compute gradients
    Iy, Ix = np.gradient(gray_img)

    # Products of derivatives
    Ixx = gaussian_filter(Ix * Ix, sigma=2)
    Iyy = gaussian_filter(Iy * Iy, sigma=2)
    Ixy = gaussian_filter(Ix * Iy, sigma=2)

    # Harris response
    det = Ixx * Iyy - Ixy * Ixy
    trace = Ixx + Iyy
    R = det - k * trace * trace

    # Threshold and non-maximum suppression
    R_max = maximum_filter(R, size=15)
    corners = (R == R_max) & (R > threshold * R.max())

    # Get corner coordinates
    y_coords, x_coords = np.where(corners)
    responses = R[corners]

    # Sort by response and take top N
    sorted_idx = np.argsort(responses)[::-1][:150]

    return list(zip(x_coords[sorted_idx], y_coords[sorted_idx]))

# --- Simple Feature Descriptor ---
def compute_descriptors(gray_img, keypoints, patch_size=16):
    """Compute simple gradient-based descriptors."""
    descriptors = []
    valid_keypoints = []
    h, w = gray_img.shape
    half = patch_size // 2

    Iy, Ix = np.gradient(gray_img)

    for x, y in keypoints:
        if half <= x < w - half and half <= y < h - half:
            # Extract gradient patches
            patch_x = Ix[y-half:y+half, x-half:x+half]
            patch_y = Iy[y-half:y+half, x-half:x+half]

            # Simple histogram of gradients (8 bins)
            magnitude = np.sqrt(patch_x**2 + patch_y**2)
            angle = np.arctan2(patch_y, patch_x)

            # Create descriptor from gradient histogram
            bins = np.linspace(-np.pi, np.pi, 9)
            hist, _ = np.histogram(angle.flatten(), bins=bins, weights=magnitude.flatten())

            # Normalize
            norm = np.linalg.norm(hist)
            if norm > 0:
                hist = hist / norm

            descriptors.append(hist)
            valid_keypoints.append((x, y))

    return valid_keypoints, np.array(descriptors)

# --- Match Features ---
def match_features(desc1, desc2, threshold=0.7):
    """Match features using simple distance ratio test."""
    matches = []

    for i, d1 in enumerate(desc1):
        distances = np.linalg.norm(desc2 - d1, axis=1)
        sorted_idx = np.argsort(distances)

        if len(sorted_idx) >= 2:
            best = distances[sorted_idx[0]]
            second = distances[sorted_idx[1]]

            if second > 0 and best / second < threshold:
                matches.append((i, sorted_idx[0], best))

    # Sort by distance and keep best matches
    matches.sort(key=lambda x: x[2])
    return matches[:40]

print("Detecting keypoints...")
left_kp = harris_corners(left_gray)
right_kp = harris_corners(right_gray)

print(f"Found {len(left_kp)} keypoints in left image")
print(f"Found {len(right_kp)} keypoints in right image")

print("Computing descriptors...")
left_kp, left_desc = compute_descriptors(left_gray, left_kp)
right_kp, right_desc = compute_descriptors(right_gray, right_kp)

print("Matching features...")
matches = match_features(left_desc, right_desc)
print(f"Found {len(matches)} matches")

# --- Colors ---
bg_color = "white"
text_color = "#222222"
accent_color = "#3498db"
keypoint_color = "#e74c3c"
match_color = "#27ae60"

# --- Render Functions ---
def render_intro_frame(progress):
    """Intro slide about features."""
    fig = plt.figure(figsize=(16, 9), facecolor=bg_color)

    # Title
    fig.text(0.5, 0.92, "Features in Computer Vision",
             fontsize=36, fontweight='bold', color=text_color, ha='center', va='center')

    # Subtitle
    alpha = min(1.0, progress * 2)
    fig.text(0.5, 0.84, "Finding distinctive, repeatable patterns in images",
             fontsize=18, color='#666666', ha='center', va='center', style='italic', alpha=alpha)

    # Main content area
    ax = fig.add_axes([0.08, 0.15, 0.84, 0.62])
    ax.axis('off')

    # Show original full image
    ax.imshow(img_array)
    ax.set_title("What makes a good feature?", fontsize=18, fontweight='bold',
                 color=text_color, pad=15)

    # Bullet points
    if progress > 0.3:
        bullets = [
            ("Distinctive", "Unique local appearance that stands out", "#e74c3c"),
            ("Repeatable", "Can be found reliably across images", "#3498db"),
            ("Compact", "Efficiently describes a local region", "#27ae60"),
        ]

        for i, (title, desc, color) in enumerate(bullets):
            if progress > 0.3 + i * 0.2:
                y_pos = 0.08 - i * 0.025
                fig.text(0.15, y_pos, f"{title}:", fontsize=14, fontweight='bold',
                        color=color, ha='left')
                fig.text(0.28, y_pos, desc, fontsize=13, color=text_color, ha='left')

    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    frame = Image.frombytes("RGB", (w, h), fig.canvas.tostring_rgb())
    plt.close(fig)
    return frame

def render_split_frame(progress):
    """Show the image being split into two overlapping parts."""
    fig = plt.figure(figsize=(16, 9), facecolor=bg_color)

    # Title
    fig.text(0.5, 0.94, "Image Stitching: The Problem",
             fontsize=32, fontweight='bold', color=text_color, ha='center', va='center')

    fig.text(0.5, 0.87, "How do we align and combine overlapping images?",
             fontsize=16, color='#666666', ha='center', va='center', style='italic')

    # Create axes for images
    ax1 = fig.add_axes([0.05, 0.18, 0.42, 0.62])
    ax2 = fig.add_axes([0.53, 0.18, 0.42, 0.62])

    # Animate the split
    offset = int(50 * progress)

    ax1.imshow(left_img)
    ax1.set_title("Left Image", fontsize=16, fontweight='bold', color='#e74c3c', pad=10)
    ax1.axis('off')
    for spine in ax1.spines.values():
        spine.set_visible(True)
        spine.set_edgecolor('#e74c3c')
        spine.set_linewidth(3)

    ax2.imshow(right_img)
    ax2.set_title("Right Image", fontsize=16, fontweight='bold', color='#3498db', pad=10)
    ax2.axis('off')
    for spine in ax2.spines.values():
        spine.set_visible(True)
        spine.set_edgecolor('#3498db')
        spine.set_linewidth(3)

    # Overlap indicator
    if progress > 0.5:
        alpha = min(1.0, (progress - 0.5) * 2)
        fig.text(0.5, 0.12, "These images share an overlapping region!",
                fontsize=16, fontweight='bold', color='#27ae60', ha='center', alpha=alpha)
        fig.text(0.5, 0.07, "We need to find matching points to align them",
                fontsize=14, color=text_color, ha='center', alpha=alpha)

    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    frame = Image.frombytes("RGB", (w, h), fig.canvas.tostring_rgb())
    plt.close(fig)
    return frame

def render_keypoints_frame(progress, show_right=False):
    """Show keypoint detection on images."""
    fig = plt.figure(figsize=(16, 9), facecolor=bg_color)

    # Title
    fig.text(0.5, 0.94, "Step 1: Detect Keypoints",
             fontsize=32, fontweight='bold', color=text_color, ha='center', va='center')

    fig.text(0.5, 0.87, "Find distinctive corners and edges using Harris Corner Detection",
             fontsize=16, color='#666666', ha='center', va='center', style='italic')

    # Create axes
    ax1 = fig.add_axes([0.05, 0.18, 0.42, 0.62])
    ax2 = fig.add_axes([0.53, 0.18, 0.42, 0.62])

    ax1.imshow(left_img)
    ax1.set_title("Left Image", fontsize=16, fontweight='bold', color='#e74c3c', pad=10)
    ax1.axis('off')

    ax2.imshow(right_img)
    ax2.set_title("Right Image", fontsize=16, fontweight='bold', color='#3498db', pad=10)
    ax2.axis('off')

    # Show keypoints progressively
    num_kp_left = int(len(left_kp) * progress)
    num_kp_right = int(len(right_kp) * progress) if show_right else 0

    if num_kp_left > 0:
        for x, y in left_kp[:num_kp_left]:
            circle = plt.Circle((x, y), 8, fill=False, color='#e74c3c', linewidth=2)
            ax1.add_patch(circle)
            ax1.plot(x, y, 'o', color='#e74c3c', markersize=3)

    if num_kp_right > 0:
        for x, y in right_kp[:num_kp_right]:
            circle = plt.Circle((x, y), 8, fill=False, color='#3498db', linewidth=2)
            ax2.add_patch(circle)
            ax2.plot(x, y, 'o', color='#3498db', markersize=3)

    # Info text
    fig.text(0.5, 0.10, f"Keypoints found: Left = {num_kp_left}, Right = {num_kp_right}",
             fontsize=16, fontweight='bold', color=text_color, ha='center')

    fig.text(0.5, 0.05, "Keypoints mark locations with strong gradients in multiple directions",
             fontsize=14, color='#666666', ha='center', style='italic')

    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    frame = Image.frombytes("RGB", (w, h), fig.canvas.tostring_rgb())
    plt.close(fig)
    return frame

def render_matching_frame(progress):
    """Show feature matching between images."""
    fig = plt.figure(figsize=(16, 9), facecolor=bg_color)

    # Title
    fig.text(0.5, 0.94, "Step 2: Match Features",
             fontsize=32, fontweight='bold', color=text_color, ha='center', va='center')

    fig.text(0.5, 0.87, "Find corresponding keypoints between images using descriptors",
             fontsize=16, color='#666666', ha='center', va='center', style='italic')

    # Create combined image view
    combined_height = max(left_img.shape[0], right_img.shape[0])
    combined_width = left_img.shape[1] + right_img.shape[1] + 50
    combined = np.ones((combined_height, combined_width, 3), dtype=np.uint8) * 255

    combined[:left_img.shape[0], :left_img.shape[1]] = left_img
    right_offset = left_img.shape[1] + 50
    combined[:right_img.shape[0], right_offset:right_offset + right_img.shape[1]] = right_img

    ax = fig.add_axes([0.05, 0.15, 0.90, 0.65])
    ax.imshow(combined)
    ax.axis('off')

    # Draw matches progressively
    num_matches = int(len(matches) * progress)

    colors = plt.cm.rainbow(np.linspace(0, 1, len(matches)))

    for i, (idx1, idx2, _) in enumerate(matches[:num_matches]):
        x1, y1 = left_kp[idx1]
        x2, y2 = right_kp[idx2]
        x2 += right_offset

        color = colors[i]

        # Draw line
        ax.plot([x1, x2], [y1, y2], '-', color=color, linewidth=1.5, alpha=0.7)

        # Draw keypoints
        ax.plot(x1, y1, 'o', color=color, markersize=6)
        ax.plot(x2, y2, 'o', color=color, markersize=6)

    # Info text
    fig.text(0.5, 0.08, f"Matched {num_matches} corresponding feature pairs",
             fontsize=16, fontweight='bold', color='#27ae60', ha='center')

    fig.text(0.5, 0.03, "Each line connects the same real-world point seen in both images",
             fontsize=14, color='#666666', ha='center', style='italic')

    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    frame = Image.frombytes("RGB", (w, h), fig.canvas.tostring_rgb())
    plt.close(fig)
    return frame

def render_summary_frame(progress):
    """Summary of feature matching for image stitching."""
    fig = plt.figure(figsize=(16, 9), facecolor=bg_color)

    # Title
    fig.text(0.5, 0.94, "Feature Matching for Image Stitching",
             fontsize=32, fontweight='bold', color=text_color, ha='center', va='center')

    # Pipeline diagram
    ax = fig.add_axes([0.05, 0.55, 0.90, 0.30])
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 2)
    ax.axis('off')

    steps = [
        ("Detect\nKeypoints", "#e74c3c"),
        ("Compute\nDescriptors", "#f39c12"),
        ("Match\nFeatures", "#3498db"),
        ("Estimate\nTransform", "#9b59b6"),
        ("Stitch\nImages", "#27ae60"),
    ]

    box_width = 1.6
    box_height = 1.4
    spacing = 2.0
    start_x = 0.3

    for i, (text, color) in enumerate(steps):
        if progress > i * 0.15:
            alpha = min(1.0, (progress - i * 0.15) * 5)
            x = start_x + i * spacing

            from matplotlib.patches import FancyBboxPatch
            box = FancyBboxPatch((x, 0.3), box_width, box_height,
                                  boxstyle="round,pad=0.05,rounding_size=0.15",
                                  facecolor=color, edgecolor=color,
                                  linewidth=2, alpha=alpha * 0.9)
            ax.add_patch(box)

            ax.text(x + box_width/2, 1.0, text, fontsize=12, fontweight='bold',
                   color='white', ha='center', va='center', alpha=alpha)

            # Arrow
            if i < len(steps) - 1 and progress > (i + 1) * 0.15:
                ax.annotate('', xy=(x + box_width + spacing - box_width + 0.1, 1.0),
                           xytext=(x + box_width + 0.1, 1.0),
                           arrowprops=dict(arrowstyle='->', color='#333333', lw=2))

    # Show matched result
    ax_result = fig.add_axes([0.20, 0.10, 0.60, 0.38])

    # Create combined matched visualization
    combined_height = max(left_img.shape[0], right_img.shape[0])
    combined_width = left_img.shape[1] + right_img.shape[1] + 50
    combined = np.ones((combined_height, combined_width, 3), dtype=np.uint8) * 255
    combined[:left_img.shape[0], :left_img.shape[1]] = left_img
    right_offset = left_img.shape[1] + 50
    combined[:right_img.shape[0], right_offset:right_offset + right_img.shape[1]] = right_img

    ax_result.imshow(combined)
    ax_result.axis('off')

    # Draw all matches
    colors = plt.cm.rainbow(np.linspace(0, 1, len(matches)))
    for i, (idx1, idx2, _) in enumerate(matches):
        x1, y1 = left_kp[idx1]
        x2, y2 = right_kp[idx2]
        x2 += right_offset
        ax_result.plot([x1, x2], [y1, y2], '-', color=colors[i], linewidth=1, alpha=0.6)
        ax_result.plot(x1, y1, 'o', color=colors[i], markersize=4)
        ax_result.plot(x2, y2, 'o', color=colors[i], markersize=4)

    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    frame = Image.frombytes("RGB", (w, h), fig.canvas.tostring_rgb())
    plt.close(fig)
    return frame

# --- Build frames ---
frames = []
durations = []

print("\nGenerating features slide frames...")

# Phase 1: Intro
print("  Phase 1: Introduction...")
for i in range(20):
    progress = i / 19
    frame = render_intro_frame(progress)
    frames.append(frame)
    durations.append(100 if i < 15 else 150)

# Hold intro
for _ in range(15):
    frames.append(render_intro_frame(1.0))
    durations.append(120)

# Phase 2: Split images
print("  Phase 2: Split images...")
for i in range(15):
    progress = i / 14
    frame = render_split_frame(progress)
    frames.append(frame)
    durations.append(80)

# Hold split
for _ in range(12):
    frames.append(render_split_frame(1.0))
    durations.append(120)

# Phase 3: Keypoints on left
print("  Phase 3: Keypoints left...")
for i in range(15):
    progress = i / 14
    frame = render_keypoints_frame(progress, show_right=False)
    frames.append(frame)
    durations.append(60)

# Phase 4: Keypoints on both
print("  Phase 4: Keypoints both...")
for i in range(15):
    progress = i / 14
    frame = render_keypoints_frame(1.0, show_right=True)
    frames[-1] = frame  # Replace last frame
    frame = render_keypoints_frame(progress, show_right=True)
    frames.append(frame)
    durations.append(60)

# Hold keypoints
for _ in range(10):
    frames.append(render_keypoints_frame(1.0, show_right=True))
    durations.append(120)

# Phase 5: Feature matching
print("  Phase 5: Feature matching...")
for i in range(25):
    progress = i / 24
    frame = render_matching_frame(progress)
    frames.append(frame)
    durations.append(100)

# Hold matching
for _ in range(15):
    frames.append(render_matching_frame(1.0))
    durations.append(150)

# Phase 6: Summary
print("  Phase 6: Summary...")
for i in range(20):
    progress = i / 19
    frame = render_summary_frame(progress)
    frames.append(frame)
    durations.append(80)

# Hold summary
for _ in range(20):
    frames.append(render_summary_frame(1.0))
    durations.append(150)

# Ensure all frames same size
target_size = frames[0].size
frames = [f.resize(target_size, Image.LANCZOS) if f.size != target_size else f for f in frames]

# --- Save GIF ---
out_path = os.path.join(os.path.dirname(__file__), "demo_photos", "features_keypoint_matching.gif")
frames[0].save(
    out_path,
    save_all=True,
    append_images=frames[1:],
    duration=durations,
    loop=0,
)
print(f"\nGIF saved to: {out_path}")
print(f"Frames: {len(frames)}, size: {target_size}")
