"""Generate a static slide summarizing Harris corner detection limitations."""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle
import os

# --- Colors ---
bg_color = "white"
text_color = "#222222"
warning_color = "#e74c3c"
accent_color = "#f39c12"
solution_color = "#27ae60"

fig = plt.figure(figsize=(16, 9), facecolor=bg_color)

# Title
fig.text(0.5, 0.93, "Limitations of Harris Corner Detection",
         fontsize=36, fontweight='bold', color=text_color, ha='center')

fig.text(0.5, 0.86, "Understanding when Harris corners may not be the best choice",
         fontsize=16, color='#666666', ha='center', style='italic')

# Main limitations
limitations = [
    {
        "title": "Not Scale Invariant",
        "desc": "A corner detected at one image size may not\nbe detected if the image is scaled up or down",
        "icon": "🔍",
        "solution": "Use SIFT, SURF, or ORB instead"
    },
    {
        "title": "Threshold Sensitivity",
        "desc": "Results depend heavily on the choice of k parameter\n(typically 0.04-0.06) and response threshold",
        "icon": "⚙️",
        "solution": "Requires tuning per application"
    },
    {
        "title": "Computationally Intensive",
        "desc": "Computing gradients and matrix operations\nat every pixel can be slow for large images",
        "icon": "⏱️",
        "solution": "Use FAST corners for real-time needs"
    },
    {
        "title": "Sensitive to Noise",
        "desc": "Gradient-based detection can amplify noise,\nleading to false corners in noisy images",
        "icon": "📶",
        "solution": "Pre-filter with Gaussian blur"
    },
    {
        "title": "No Descriptor",
        "desc": "Harris only detects corner locations—it doesn't\nprovide a way to describe/match them",
        "icon": "🏷️",
        "solution": "Pair with SIFT/ORB descriptors"
    },
    {
        "title": "Edge Response",
        "desc": "Strong edges can sometimes produce\nweak corner responses (false positives)",
        "icon": "📐",
        "solution": "Use stricter thresholding"
    },
]

# Draw limitations in 2 columns
for i, lim in enumerate(limitations):
    col = i % 2
    row = i // 2

    x = 0.08 + col * 0.48
    y = 0.68 - row * 0.24

    # Box background
    box = FancyBboxPatch((x - 0.02, y - 0.08), 0.44, 0.20,
                         boxstyle="round,pad=0.02,rounding_size=0.02",
                         facecolor=warning_color, alpha=0.08,
                         edgecolor=warning_color, linewidth=2,
                         transform=fig.transFigure)
    fig.add_artist(box)

    # Number circle
    fig.text(x + 0.02, y + 0.08, str(i + 1),
             fontsize=16, fontweight='bold', color='white', ha='center', va='center',
             bbox=dict(boxstyle='circle,pad=0.3', facecolor=warning_color, edgecolor='none'))

    # Title
    fig.text(x + 0.06, y + 0.08, lim["title"],
             fontsize=15, fontweight='bold', color=warning_color, ha='left', va='center')

    # Description
    fig.text(x + 0.02, y - 0.01, lim["desc"],
             fontsize=11, color=text_color, ha='left', va='top', linespacing=1.3)

    # Solution
    fig.text(x + 0.02, y - 0.055, "→ " + lim["solution"],
             fontsize=10, color=solution_color, ha='left', va='top', fontweight='bold')

# Save
out_path = os.path.join(os.path.dirname(__file__), "demo_photos", "harris_limitations_slide.png")
fig.savefig(out_path, dpi=150, facecolor=bg_color, bbox_inches='tight', pad_inches=0.1)
plt.close(fig)

print(f"Slide saved to: {out_path}")
