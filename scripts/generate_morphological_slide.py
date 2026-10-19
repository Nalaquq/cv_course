"""Generate a static slide showing morphological operations side by side."""

from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import binary_erosion, binary_dilation, binary_opening, binary_closing
from scipy.ndimage import grey_erosion, grey_dilation, grey_opening, grey_closing
import os

# --- Load image ---
img_path = os.path.join(os.path.dirname(__file__), "demo_photos", "Buoy #2 Patrick SOFAR Deployment.JPG")
img = Image.open(img_path).convert("L")  # Grayscale
img = img.resize((400, 270), Image.LANCZOS)
img_array = np.array(img)

# Define kernel (structuring element)
kernel = np.ones((5, 5), dtype=np.uint8)

# Apply morphological operations on grayscale image
erosion = grey_erosion(img_array, size=(5, 5))
dilation = grey_dilation(img_array, size=(5, 5))
opening = grey_opening(img_array, size=(5, 5))
closing = grey_closing(img_array, size=(5, 5))

# --- Colors ---
bg_color = "white"
text_color = "#222222"

# Create figure
fig = plt.figure(figsize=(16, 9), facecolor=bg_color)

# Title
fig.text(0.5, 0.95, "Morphological Operations",
         fontsize=36, fontweight='bold', color=text_color, ha='center', va='center')

fig.text(0.5, 0.89, "Fundamental operations for processing binary and grayscale images",
         fontsize=16, color='#666666', ha='center', va='center', style='italic')

# Create 5 subplots in a row
operations = [
    ("Original", img_array, "#333333"),
    ("Erosion", erosion, "#e74c3c"),
    ("Dilation", dilation, "#3498db"),
    ("Opening", opening, "#27ae60"),
    ("Closing", closing, "#9b59b6"),
]

# Position images
for i, (name, image, color) in enumerate(operations):
    ax = fig.add_axes([0.03 + i * 0.19, 0.38, 0.17, 0.42])
    ax.imshow(image, cmap='gray')
    ax.set_title(name, fontsize=16, fontweight='bold', color=color, pad=10)
    ax.axis('off')

    # Add colored border
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_edgecolor(color)
        spine.set_linewidth(3)

# Add descriptions below each image
descriptions = [
    "Input image",
    "Shrinks bright regions\nRemoves small objects",
    "Expands bright regions\nFills small holes",
    "Erosion → Dilation\nRemoves noise",
    "Dilation → Erosion\nFills gaps",
]

for i, (desc, (_, _, color)) in enumerate(zip(descriptions, operations)):
    fig.text(0.03 + i * 0.19 + 0.085, 0.32, desc,
             fontsize=11, color=color, ha='center', va='top',
             fontweight='bold', linespacing=1.3)

# Formula/notation row
formulas = [
    "A",
    "A ⊖ B",
    "A ⊕ B",
    "(A ⊖ B) ⊕ B",
    "(A ⊕ B) ⊖ B",
]

for i, (formula, (_, _, color)) in enumerate(zip(formulas, operations)):
    fig.text(0.03 + i * 0.19 + 0.085, 0.22, formula,
             fontsize=14, color=color, ha='center', va='center',
             fontweight='bold', family='monospace',
             bbox=dict(boxstyle='round,pad=0.3', facecolor=color, alpha=0.15, edgecolor=color))

# Bottom explanation
fig.text(0.5, 0.12, "A = Input image    B = Structuring element (5×5 kernel)    ⊖ = Erosion    ⊕ = Dilation",
         fontsize=14, color='#666666', ha='center', style='italic')

fig.text(0.5, 0.06, "Morphological operations probe the image with a structuring element to modify shapes and remove noise",
         fontsize=13, color=text_color, ha='center')

# Save
out_path = os.path.join(os.path.dirname(__file__), "demo_photos", "morphological_operations_slide.png")
fig.savefig(out_path, dpi=150, facecolor=bg_color, bbox_inches='tight', pad_inches=0.1)
plt.close(fig)

print(f"Slide saved to: {out_path}")
