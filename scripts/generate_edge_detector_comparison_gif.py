"""Generate a GIF comparing different edge detectors: Sobel, Laplacian, DoG, and Canny."""

from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter
import os

# --- Load image ---
img_path = os.path.join(os.path.dirname(__file__), "demo_photos", "quinhagak_uas_ortho_2.png")
img = Image.open(img_path).convert("L")
img = img.resize((500, 500), Image.LANCZOS)
arr = np.array(img, dtype=np.float64)

# ============ EDGE DETECTION METHODS ============

def apply_kernel(image, kernel):
    """Apply convolution kernel to image."""
    h, w = image.shape
    kh, kw = kernel.shape
    pad_h, pad_w = kh // 2, kw // 2
    padded = np.pad(image, ((pad_h, pad_h), (pad_w, pad_w)), mode='reflect')
    output = np.zeros_like(image)
    for i in range(h):
        for j in range(w):
            region = padded[i:i+kh, j:j+kw]
            output[i, j] = np.sum(region * kernel)
    return output

# --- 1. SOBEL ---
sobel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float64)
sobel_y = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float64)

gx = apply_kernel(arr, sobel_x)
gy = apply_kernel(arr, sobel_y)
sobel_edges = np.sqrt(gx**2 + gy**2)
sobel_edges = (sobel_edges / sobel_edges.max() * 255).astype(np.uint8)

# --- 2. LAPLACIAN ---
laplacian_kernel = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float64)
laplacian_edges = apply_kernel(arr, laplacian_kernel)
laplacian_edges = np.abs(laplacian_edges)
laplacian_edges = (laplacian_edges / laplacian_edges.max() * 255).astype(np.uint8)

# --- 3. DIFFERENCE OF GAUSSIAN (DoG) ---
sigma1, sigma2 = 1.0, 2.0
blur1 = gaussian_filter(arr, sigma=sigma1)
blur2 = gaussian_filter(arr, sigma=sigma2)
dog_edges = blur1 - blur2
dog_edges = np.abs(dog_edges)
dog_edges = (dog_edges / dog_edges.max() * 255).astype(np.uint8)

# --- 4. CANNY ---
def canny_edge_detection(image, sigma=1.4, low_thresh_ratio=0.4, high_thresh_ratio=0.15):
    # Step 1: Gaussian blur
    blurred = gaussian_filter(image, sigma=sigma)

    # Step 2: Gradients
    gx = apply_kernel(blurred, sobel_x)
    gy = apply_kernel(blurred, sobel_y)

    # Step 3: Magnitude and direction
    magnitude = np.sqrt(gx**2 + gy**2)
    direction = np.arctan2(gy, gx) * 180 / np.pi

    # Step 4: Non-maximum suppression
    h, w = magnitude.shape
    nms = np.zeros_like(magnitude)
    angle = direction % 180

    for i in range(1, h-1):
        for j in range(1, w-1):
            q, r = 255, 255
            if (0 <= angle[i,j] < 22.5) or (157.5 <= angle[i,j] <= 180):
                q, r = magnitude[i, j+1], magnitude[i, j-1]
            elif 22.5 <= angle[i,j] < 67.5:
                q, r = magnitude[i+1, j-1], magnitude[i-1, j+1]
            elif 67.5 <= angle[i,j] < 112.5:
                q, r = magnitude[i+1, j], magnitude[i-1, j]
            elif 112.5 <= angle[i,j] < 157.5:
                q, r = magnitude[i-1, j-1], magnitude[i+1, j+1]

            if magnitude[i,j] >= q and magnitude[i,j] >= r:
                nms[i,j] = magnitude[i,j]

    # Step 5: Double thresholding
    high_thresh = magnitude.max() * high_thresh_ratio
    low_thresh = high_thresh * low_thresh_ratio
    strong = nms >= high_thresh
    weak = (nms >= low_thresh) & (nms < high_thresh)

    # Step 6: Hysteresis
    output = strong.astype(np.uint8) * 255
    changed = True
    while changed:
        changed = False
        for i in range(1, h-1):
            for j in range(1, w-1):
                if weak[i, j] and output[i, j] == 0:
                    if np.any(output[i-1:i+2, j-1:j+2] == 255):
                        output[i, j] = 255
                        changed = True

    return output

canny_edges = canny_edge_detection(arr)

# ============ EDGE DETECTOR INFO ============

detectors = [
    {
        "name": "Sobel Edge Detection",
        "image": sobel_edges,
        "color": "#e74c3c",
        "description": "Gradient-based • Detects edges using first derivative in X and Y",
        "formula": r"$|G| = \sqrt{G_x^2 + G_y^2}$"
    },
    {
        "name": "Laplacian Edge Detection",
        "image": laplacian_edges,
        "color": "#9b59b6",
        "description": "Second derivative • Detects edges at zero-crossings",
        "formula": r"$\nabla^2 I = \frac{\partial^2 I}{\partial x^2} + \frac{\partial^2 I}{\partial y^2}$"
    },
    {
        "name": "Difference of Gaussian (DoG)",
        "image": dog_edges,
        "color": "#27ae60",
        "description": "Approximates Laplacian of Gaussian • Band-pass filter",
        "formula": r"$DoG = G_{\sigma_1} - G_{\sigma_2}$"
    },
    {
        "name": "Canny Edge Detection",
        "image": canny_edges,
        "color": "#3498db",
        "description": "Multi-step pipeline • Optimal edge detection with thin edges",
        "formula": "Blur → Gradient → NMS → Threshold → Hysteresis"
    },
]

bg_color = "white"
text_color = "#222222"

def render_detector_frame(detector_idx, progress):
    """Render a frame for a specific edge detector."""
    det = detectors[detector_idx]

    fig = plt.figure(figsize=(16, 9), facecolor=bg_color)

    # Title
    fig.text(0.5, 0.94, "Edge Detection Methods Comparison",
             fontsize=28, fontweight='bold', color=text_color, ha='center', va='center')

    # Detector name with color
    fig.text(0.5, 0.86, det["name"],
             fontsize=32, fontweight='bold', color=det["color"], ha='center', va='center')

    # Main image area
    gs = plt.GridSpec(1, 2, figure=fig, width_ratios=[1, 1],
                      left=0.05, right=0.95, top=0.78, bottom=0.18,
                      wspace=0.08)

    # Original image
    ax_orig = fig.add_subplot(gs[0, 0])
    ax_orig.imshow(arr, cmap='gray', vmin=0, vmax=255)
    ax_orig.set_title("Original Image", fontsize=16, fontweight='bold', color=text_color, pad=12)
    ax_orig.set_xticks([])
    ax_orig.set_yticks([])

    # Edge detection result
    ax_edge = fig.add_subplot(gs[0, 1])
    ax_edge.imshow(det["image"], cmap='gray', vmin=0, vmax=255, alpha=progress)
    ax_edge.set_title("Detected Edges", fontsize=16, fontweight='bold', color=det["color"], pad=12)
    ax_edge.set_xticks([])
    ax_edge.set_yticks([])
    for spine in ax_edge.spines.values():
        spine.set_edgecolor(det["color"])
        spine.set_linewidth(3)

    # Description and formula
    fig.text(0.5, 0.10, det["description"],
             fontsize=16, color=text_color, ha='center', va='center', fontweight='bold')

    fig.text(0.5, 0.04, det["formula"],
             fontsize=14, color=det["color"], ha='center', va='center', fontweight='bold')

    # Progress indicator (which detector we're on)
    indicator_y = 0.82
    for i, d in enumerate(detectors):
        x = 0.35 + i * 0.10
        if i == detector_idx:
            fig.text(x, indicator_y, "●", fontsize=20, color=d["color"], ha='center', va='center')
        else:
            fig.text(x, indicator_y, "○", fontsize=16, color='#cccccc', ha='center', va='center')

    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    frame = Image.frombytes("RGB", (w, h), fig.canvas.tostring_rgb())
    plt.close(fig)
    return frame


# --- Build frames ---
frames = []
durations = []

print("Generating edge detector comparison frames...")

for det_idx in range(len(detectors)):
    print(f"  Detector {det_idx + 1}/{len(detectors)}: {detectors[det_idx]['name']}")

    # Fade in
    for i in range(15):
        progress = i / 14
        frame = render_detector_frame(det_idx, progress)
        frames.append(frame)
        durations.append(60)

    # Hold
    for i in range(25):
        frame = render_detector_frame(det_idx, 1.0)
        frames.append(frame)
        durations.append(120)

# Add extra hold on Canny (the last one)
for i in range(15):
    frame = render_detector_frame(3, 1.0)
    frames.append(frame)
    durations.append(150)

# Ensure all frames same size
target_size = frames[0].size
frames = [f.resize(target_size, Image.LANCZOS) if f.size != target_size else f for f in frames]

# --- Save GIF ---
out_path = os.path.join(os.path.dirname(__file__), "demo_photos", "edge_detector_comparison.gif")
frames[0].save(
    out_path,
    save_all=True,
    append_images=frames[1:],
    duration=durations,
    loop=0,
)
print(f"\nGIF saved to: {out_path}")
print(f"Frames: {len(frames)}, size: {target_size}")
