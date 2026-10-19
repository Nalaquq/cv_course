"""Generate GIF slides explaining Harris Corner Detection for non-mathematicians."""

from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, Rectangle, FancyBboxPatch, Circle, FancyArrowPatch
from matplotlib.lines import Line2D
from scipy.ndimage import gaussian_filter, sobel
import os

# --- Load image ---
img_path = os.path.join(os.path.dirname(__file__), "demo_photos", "Buoy #2 Patrick SOFAR Deployment.JPG")
img = Image.open(img_path).convert("RGB")
img = img.resize((400, 270), Image.LANCZOS)
img_array = np.array(img)
gray = 0.299 * img_array[:,:,0] + 0.587 * img_array[:,:,1] + 0.114 * img_array[:,:,2]

# --- Colors ---
bg_color = "white"
text_color = "#222222"
corner_color = "#27ae60"
edge_color = "#e74c3c"
flat_color = "#3498db"
highlight_color = "#f39c12"

def generate_slide_gif(render_func, out_name, fade_frames=15, hold_frames=20):
    """Generate a single slide GIF."""
    frames = []
    durations = []

    for i in range(fade_frames):
        progress = i / (fade_frames - 1)
        frame = render_func(progress)
        frames.append(frame)
        durations.append(80)

    for _ in range(hold_frames):
        frame = render_func(1.0)
        frames.append(frame)
        durations.append(150)

    target_size = frames[0].size
    frames = [f.resize(target_size, Image.LANCZOS) if f.size != target_size else f for f in frames]

    out_path = os.path.join(os.path.dirname(__file__), "demo_photos", out_name)
    frames[0].save(
        out_path,
        save_all=True,
        append_images=frames[1:],
        duration=durations,
        loop=0,
    )
    print(f"  Saved: {out_name}")
    return out_path

# ============ SLIDE 1: Introduction ============
def render_slide1(progress):
    """Introduction to Harris Corner Detection."""
    fig = plt.figure(figsize=(16, 9), facecolor=bg_color)

    fig.text(0.5, 0.92, "Harris Corner Detection",
             fontsize=40, fontweight='bold', color=text_color, ha='center')

    fig.text(0.5, 0.84, "A mathematical way to find corners in images",
             fontsize=18, color='#666666', ha='center', style='italic')

    # Show image
    ax = fig.add_axes([0.30, 0.25, 0.40, 0.50])
    ax.imshow(img_array)
    ax.axis('off')

    # The question
    if progress > 0.3:
        alpha = min(1.0, (progress - 0.3) * 2)
        fig.text(0.5, 0.15, "How can we automatically find corners?",
                fontsize=20, fontweight='bold', color=corner_color, ha='center', alpha=alpha)

    if progress > 0.6:
        alpha = min(1.0, (progress - 0.6) * 2.5)
        fig.text(0.5, 0.08, "We need a way to measure how 'corner-like' each pixel is",
                fontsize=16, color=text_color, ha='center', alpha=alpha)

    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    frame = Image.frombytes("RGB", (w, h), fig.canvas.tostring_rgb())
    plt.close(fig)
    return frame

# ============ SLIDE 2: The Core Idea ============
def render_slide2(progress):
    """The core intuition - sliding window."""
    fig = plt.figure(figsize=(16, 9), facecolor=bg_color)

    fig.text(0.5, 0.94, "The Core Idea",
             fontsize=36, fontweight='bold', color=text_color, ha='center')

    fig.text(0.5, 0.87, "Slide a small window around and measure how much the image changes",
             fontsize=16, color='#666666', ha='center', style='italic')

    # Create three examples
    flat_img = np.ones((80, 80)) * 150
    edge_img = np.ones((80, 80)) * 100
    edge_img[:, 40:] = 200
    corner_img = np.ones((80, 80)) * 100
    corner_img[40:, 40:] = 200

    examples = [
        ("Flat Region", flat_img, flat_color, "No change\nin any direction", "NOT a corner"),
        ("Edge", edge_img, edge_color, "Change in ONE\ndirection only", "NOT a corner"),
        ("Corner", corner_img, corner_color, "Change in ALL\ndirections", "IS a corner!"),
    ]

    for i, (name, img, color, change_text, result) in enumerate(examples):
        if progress > i * 0.25:
            alpha = min(1.0, (progress - i * 0.25) * 3)

            ax = fig.add_axes([0.08 + i * 0.31, 0.42, 0.25, 0.35])
            ax.imshow(img, cmap='gray', vmin=0, vmax=255)
            ax.set_title(name, fontsize=16, fontweight='bold', color=color, pad=10)
            ax.axis('off')

            # Draw window
            rect = Rectangle((30, 30), 20, 20, fill=False, edgecolor='yellow', linewidth=3)
            ax.add_patch(rect)

            # Draw arrows showing movement directions
            arrows_data = [
                (40, 40, 15, 0),   # right
                (40, 40, -15, 0),  # left
                (40, 40, 0, 15),   # down
                (40, 40, 0, -15),  # up
            ]
            for ax_x, ay, dx, dy in arrows_data:
                ax.annotate('', xy=(ax_x + dx, ay + dy), xytext=(ax_x, ay),
                           arrowprops=dict(arrowstyle='->', color='yellow', lw=2, alpha=0.7))

            # Change description
            fig.text(0.08 + i * 0.31 + 0.125, 0.35, change_text,
                    fontsize=12, color=text_color, ha='center', va='top',
                    linespacing=1.3, alpha=alpha)

            # Result
            fig.text(0.08 + i * 0.31 + 0.125, 0.22, result,
                    fontsize=14, fontweight='bold', color=color, ha='center',
                    alpha=alpha,
                    bbox=dict(boxstyle='round,pad=0.4', facecolor=color, alpha=0.2 * alpha))

    # Key insight
    if progress > 0.8:
        alpha = min(1.0, (progress - 0.8) * 5)
        fig.text(0.5, 0.10, "Key Insight: Corners show significant change when sliding in ANY direction",
                fontsize=16, fontweight='bold', color=corner_color, ha='center', alpha=alpha)

    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    frame = Image.frombytes("RGB", (w, h), fig.canvas.tostring_rgb())
    plt.close(fig)
    return frame

# ============ SLIDE 3: Image Gradients ============
def render_slide3(progress):
    """Explain image gradients."""
    fig = plt.figure(figsize=(16, 9), facecolor=bg_color)

    fig.text(0.5, 0.94, "Step 1: Compute Image Gradients",
             fontsize=32, fontweight='bold', color=text_color, ha='center')

    fig.text(0.5, 0.87, "The gradient tells us how quickly intensity changes at each pixel",
             fontsize=16, color='#666666', ha='center', style='italic')

    # Compute gradients on real image
    blurred = gaussian_filter(gray, sigma=1.5)
    Ix = sobel(blurred, axis=1)  # Horizontal gradient
    Iy = sobel(blurred, axis=0)  # Vertical gradient

    # Show original, Ix, Iy
    ax1 = fig.add_axes([0.05, 0.35, 0.28, 0.42])
    ax1.imshow(img_array)
    ax1.set_title("Original Image", fontsize=14, fontweight='bold', color=text_color, pad=10)
    ax1.axis('off')

    if progress > 0.3:
        alpha = min(1.0, (progress - 0.3) * 2)
        ax2 = fig.add_axes([0.36, 0.35, 0.28, 0.42])
        ax2.imshow(np.abs(Ix), cmap='Reds', alpha=alpha)
        ax2.set_title("Horizontal Gradient (Ix)", fontsize=14, fontweight='bold',
                     color=edge_color, pad=10)
        ax2.axis('off')

        fig.text(0.50, 0.28, "Detects vertical edges\n(horizontal change)",
                fontsize=11, color=edge_color, ha='center', alpha=alpha)

    if progress > 0.5:
        alpha = min(1.0, (progress - 0.5) * 2)
        ax3 = fig.add_axes([0.67, 0.35, 0.28, 0.42])
        ax3.imshow(np.abs(Iy), cmap='Blues', alpha=alpha)
        ax3.set_title("Vertical Gradient (Iy)", fontsize=14, fontweight='bold',
                     color=flat_color, pad=10)
        ax3.axis('off')

        fig.text(0.81, 0.28, "Detects horizontal edges\n(vertical change)",
                fontsize=11, color=flat_color, ha='center', alpha=alpha)

    # Explanation
    if progress > 0.7:
        alpha = min(1.0, (progress - 0.7) * 3)
        fig.text(0.5, 0.15, "Ix = rate of change going left/right",
                fontsize=14, color=edge_color, ha='center', fontweight='bold', alpha=alpha)
        fig.text(0.5, 0.09, "Iy = rate of change going up/down",
                fontsize=14, color=flat_color, ha='center', fontweight='bold', alpha=alpha)

    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    frame = Image.frombytes("RGB", (w, h), fig.canvas.tostring_rgb())
    plt.close(fig)
    return frame

# ============ SLIDE 4: The Structure Tensor ============
def render_slide4(progress):
    """Explain the structure tensor (M matrix)."""
    fig = plt.figure(figsize=(16, 9), facecolor=bg_color)

    fig.text(0.5, 0.94, "Step 2: Build the Structure Tensor",
             fontsize=32, fontweight='bold', color=text_color, ha='center')

    fig.text(0.5, 0.87, "Combine gradients into a 2×2 matrix that describes local structure",
             fontsize=16, color='#666666', ha='center', style='italic')

    # The matrix formula
    ax = fig.add_axes([0.25, 0.45, 0.50, 0.35])
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    ax.axis('off')

    # Matrix visualization
    if progress > 0.2:
        alpha = min(1.0, (progress - 0.2) * 2)

        # M =
        ax.text(1.5, 3.5, "M  =", fontsize=28, fontweight='bold', color=text_color,
               ha='center', va='center', alpha=alpha)

        # Matrix brackets and elements
        bracket_props = dict(fontsize=60, color=text_color, alpha=alpha, ha='center', va='center')
        ax.text(2.5, 3.5, "[", **bracket_props)
        ax.text(6.5, 3.5, "]", **bracket_props)

        # Matrix elements
        elements = [
            (3.5, 4.5, "Ix²", edge_color, "How much horizontal change?"),
            (5.5, 4.5, "Ix·Iy", highlight_color, "Diagonal change?"),
            (3.5, 2.5, "Ix·Iy", highlight_color, "Diagonal change?"),
            (5.5, 2.5, "Iy²", flat_color, "How much vertical change?"),
        ]

        for x, y, text, color, _ in elements:
            ax.text(x, y, text, fontsize=22, fontweight='bold', color=color,
                   ha='center', va='center', alpha=alpha)

    # What each element means
    if progress > 0.5:
        alpha = min(1.0, (progress - 0.5) * 2)

        explanations = [
            (0.20, 0.32, "Ix²", edge_color, "Measures horizontal intensity change"),
            (0.50, 0.32, "Iy²", flat_color, "Measures vertical intensity change"),
            (0.80, 0.32, "Ix·Iy", highlight_color, "Measures diagonal change"),
        ]

        for x, y, symbol, color, text in explanations:
            fig.text(x, y, f"{symbol}:", fontsize=14, fontweight='bold', color=color,
                    ha='center', alpha=alpha)
            fig.text(x, y - 0.05, text, fontsize=12, color=text_color,
                    ha='center', alpha=alpha)

    # Key point
    if progress > 0.75:
        alpha = min(1.0, (progress - 0.75) * 4)
        fig.text(0.5, 0.12, "This matrix captures how intensity changes in a local window",
                fontsize=16, fontweight='bold', color=text_color, ha='center', alpha=alpha)
        fig.text(0.5, 0.06, "(Values are summed/averaged over a small neighborhood)",
                fontsize=13, color='#666666', ha='center', style='italic', alpha=alpha)

    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    frame = Image.frombytes("RGB", (w, h), fig.canvas.tostring_rgb())
    plt.close(fig)
    return frame

# ============ SLIDE 5: Eigenvalues Intuition ============
def render_slide5(progress):
    """Explain eigenvalues with visual intuition."""
    fig = plt.figure(figsize=(16, 9), facecolor=bg_color)

    fig.text(0.5, 0.94, "Step 3: Analyze the Matrix",
             fontsize=32, fontweight='bold', color=text_color, ha='center')

    fig.text(0.5, 0.87, "The matrix has two special numbers called eigenvalues (λ₁ and λ₂)",
             fontsize=16, color='#666666', ha='center', style='italic')

    # Explanation without heavy math
    ax = fig.add_axes([0.1, 0.30, 0.80, 0.50])
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    ax.axis('off')

    if progress > 0.1:
        alpha = min(1.0, (progress - 0.1) * 2)

        # Simple explanation
        ax.text(5, 5.2, "Think of eigenvalues as measuring intensity change",
               fontsize=18, fontweight='bold', color=text_color, ha='center', alpha=alpha)
        ax.text(5, 4.5, "in the two principal directions of the neighborhood",
               fontsize=16, color='#666666', ha='center', style='italic', alpha=alpha)

    if progress > 0.3:
        alpha = min(1.0, (progress - 0.3) * 2)
        ax.text(2.5, 3.3, "λ₁", fontsize=36, fontweight='bold', color=edge_color,
               ha='center', va='center', alpha=alpha)
        ax.text(2.5, 2.4, "Change in\nDirection 1", fontsize=14, color=edge_color,
               ha='center', va='center', alpha=alpha, linespacing=1.2)

    if progress > 0.45:
        alpha = min(1.0, (progress - 0.45) * 2)
        ax.text(7.5, 3.3, "λ₂", fontsize=36, fontweight='bold', color=flat_color,
               ha='center', va='center', alpha=alpha)
        ax.text(7.5, 2.4, "Change in\nDirection 2", fontsize=14, color=flat_color,
               ha='center', va='center', alpha=alpha, linespacing=1.2)

    if progress > 0.6:
        alpha = min(1.0, (progress - 0.6) * 2)
        ax.text(5, 1.2, "These two directions are perpendicular to each other",
               fontsize=14, color='#666666', ha='center', style='italic', alpha=alpha)

    # Key insight box
    if progress > 0.75:
        alpha = min(1.0, (progress - 0.75) * 4)
        fig.text(0.5, 0.15, "λ₁ and λ₂ tell us how much the image changes",
                fontsize=18, fontweight='bold', color=text_color, ha='center', alpha=alpha)
        fig.text(0.5, 0.08, "in the two most important directions at each pixel",
                fontsize=16, color=corner_color, ha='center', fontweight='bold', alpha=alpha)

    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    frame = Image.frombytes("RGB", (w, h), fig.canvas.tostring_rgb())
    plt.close(fig)
    return frame

# ============ SLIDE 6: The Three Cases ============
def render_slide6(progress):
    """Show the three cases based on eigenvalues."""
    fig = plt.figure(figsize=(16, 9), facecolor=bg_color)

    fig.text(0.5, 0.94, "The Three Cases",
             fontsize=32, fontweight='bold', color=text_color, ha='center')

    fig.text(0.5, 0.87, "What do different combinations of λ₁ and λ₂ mean?",
             fontsize=16, color='#666666', ha='center', style='italic')

    cases = [
        ("Flat Region", flat_color, "λ₁ ≈ 0\nλ₂ ≈ 0", "Both small",
         "No change in\nany direction", (0.3, 0.3)),
        ("Edge", edge_color, "λ₁ >> 0\nλ₂ ≈ 0", "One large,\none small",
         "Change in only\none direction", (2.0, 0.3)),
        ("Corner", corner_color, "λ₁ >> 0\nλ₂ >> 0", "Both large",
         "Change in\nboth directions", (2.0, 2.0)),
    ]

    for i, (name, color, eigenvals, eigen_desc, meaning, (e1, e2)) in enumerate(cases):
        if progress > i * 0.25:
            alpha = min(1.0, (progress - i * 0.25) * 2.5)

            # Ellipse visualization
            ax = fig.add_axes([0.08 + i * 0.31, 0.45, 0.25, 0.32])
            ax.set_xlim(-3, 3)
            ax.set_ylim(-3, 3)
            ax.set_aspect('equal')
            ax.axis('off')

            # Draw ellipse based on eigenvalues
            ellipse = Ellipse((0, 0), width=e1*2, height=e2*2, angle=45,
                             fill=False, edgecolor=color, linewidth=4, alpha=alpha)
            ax.add_patch(ellipse)

            # Center point
            ax.plot(0, 0, 'o', color=color, markersize=8, alpha=alpha)

            # Axes
            ax.axhline(y=0, color='gray', linestyle='--', alpha=0.3)
            ax.axvline(x=0, color='gray', linestyle='--', alpha=0.3)

            ax.set_title(name, fontsize=18, fontweight='bold', color=color, pad=10)

            # Eigenvalue description
            fig.text(0.08 + i * 0.31 + 0.125, 0.40, eigenvals,
                    fontsize=13, color=color, ha='center', fontweight='bold',
                    linespacing=1.3, alpha=alpha)

            fig.text(0.08 + i * 0.31 + 0.125, 0.28, eigen_desc,
                    fontsize=12, color=text_color, ha='center',
                    linespacing=1.2, alpha=alpha)

            fig.text(0.08 + i * 0.31 + 0.125, 0.18, meaning,
                    fontsize=12, color=color, ha='center', fontweight='bold',
                    linespacing=1.2, alpha=alpha,
                    bbox=dict(boxstyle='round,pad=0.3', facecolor=color, alpha=0.15 * alpha))

    # Key insight
    if progress > 0.85:
        alpha = min(1.0, (progress - 0.85) * 6)
        fig.text(0.5, 0.07, "The ellipse shows how much intensity changes in each direction",
                fontsize=14, color='#666666', ha='center', style='italic', alpha=alpha)

    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    frame = Image.frombytes("RGB", (w, h), fig.canvas.tostring_rgb())
    plt.close(fig)
    return frame

# ============ SLIDE 7: The λ₁-λ₂ Space ============
def render_slide7(progress):
    """Show the eigenvalue space diagram."""
    fig = plt.figure(figsize=(16, 9), facecolor=bg_color)

    fig.text(0.5, 0.94, "Visualizing the Decision",
             fontsize=32, fontweight='bold', color=text_color, ha='center')

    fig.text(0.5, 0.87, "Plot λ₁ vs λ₂ to see where corners, edges, and flat regions fall",
             fontsize=16, color='#666666', ha='center', style='italic')

    # Create the λ₁-λ₂ plot
    ax = fig.add_axes([0.15, 0.15, 0.70, 0.65])
    ax.set_xlim(-0.5, 5)
    ax.set_ylim(-0.5, 5)
    ax.set_xlabel("λ₁ (eigenvalue 1)", fontsize=14, fontweight='bold')
    ax.set_ylabel("λ₂ (eigenvalue 2)", fontsize=14, fontweight='bold')
    ax.set_aspect('equal')

    # Draw regions
    if progress > 0.1:
        alpha = min(1.0, (progress - 0.1) * 2)

        # Flat region (near origin)
        flat_circle = Circle((0.3, 0.3), 0.5, facecolor=flat_color, alpha=0.3 * alpha,
                             edgecolor=flat_color, linewidth=2)
        ax.add_patch(flat_circle)
        ax.text(0.3, 0.3, "Flat", fontsize=12, fontweight='bold', color=flat_color,
               ha='center', va='center', alpha=alpha)

    if progress > 0.3:
        alpha = min(1.0, (progress - 0.3) * 2)

        # Edge regions (along axes)
        from matplotlib.patches import FancyBboxPatch
        edge_h = FancyBboxPatch((1.5, -0.2), 3, 0.8, boxstyle="round,pad=0.1",
                                facecolor=edge_color, alpha=0.3 * alpha,
                                edgecolor=edge_color, linewidth=2)
        ax.add_patch(edge_h)
        ax.text(3, 0.2, "Edge", fontsize=12, fontweight='bold', color=edge_color,
               ha='center', va='center', alpha=alpha)

        edge_v = FancyBboxPatch((-0.2, 1.5), 0.8, 3, boxstyle="round,pad=0.1",
                                facecolor=edge_color, alpha=0.3 * alpha,
                                edgecolor=edge_color, linewidth=2)
        ax.add_patch(edge_v)
        ax.text(0.2, 3, "Edge", fontsize=12, fontweight='bold', color=edge_color,
               ha='center', va='center', rotation=90, alpha=alpha)

    if progress > 0.5:
        alpha = min(1.0, (progress - 0.5) * 2)

        # Corner region (upper right)
        corner_region = FancyBboxPatch((1.5, 1.5), 3, 3, boxstyle="round,pad=0.1",
                                       facecolor=corner_color, alpha=0.3 * alpha,
                                       edgecolor=corner_color, linewidth=3)
        ax.add_patch(corner_region)
        ax.text(3, 3, "CORNER", fontsize=16, fontweight='bold', color=corner_color,
               ha='center', va='center', alpha=alpha)

    # Draw the λ₁ = λ₂ line for reference
    if progress > 0.7:
        alpha = min(1.0, (progress - 0.7) * 3)
        ax.plot([0, 5], [0, 5], '--', color='gray', alpha=0.5 * alpha, linewidth=2)
        ax.text(4.2, 4.5, "λ₁ = λ₂", fontsize=10, color='gray', alpha=alpha)

    ax.grid(True, alpha=0.3)

    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    frame = Image.frombytes("RGB", (w, h), fig.canvas.tostring_rgb())
    plt.close(fig)
    return frame

# ============ SLIDE 8: The Harris Response Formula ============
def render_slide8(progress):
    """Explain the Harris response formula."""
    fig = plt.figure(figsize=(16, 9), facecolor=bg_color)

    fig.text(0.5, 0.94, "Step 4: Compute the Corner Response",
             fontsize=32, fontweight='bold', color=text_color, ha='center')

    fig.text(0.5, 0.87, "Instead of computing eigenvalues directly, Harris found a shortcut",
             fontsize=16, color='#666666', ha='center', style='italic')

    ax = fig.add_axes([0.1, 0.35, 0.80, 0.45])
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    ax.axis('off')

    # The formula
    if progress > 0.2:
        alpha = min(1.0, (progress - 0.2) * 2)
        ax.text(5, 5, "R = det(M) - k · trace(M)²",
               fontsize=32, fontweight='bold', color=corner_color,
               ha='center', va='center', alpha=alpha,
               bbox=dict(boxstyle='round,pad=0.5', facecolor=corner_color, alpha=0.1 * alpha))

    # What det and trace mean
    if progress > 0.4:
        alpha = min(1.0, (progress - 0.4) * 2)

        ax.text(2.5, 3.2, "det(M) = λ₁ · λ₂", fontsize=18, color=highlight_color,
               ha='center', fontweight='bold', alpha=alpha)
        ax.text(2.5, 2.4, "Product of eigenvalues", fontsize=14, color=text_color,
               ha='center', alpha=alpha)

        ax.text(7.5, 3.2, "trace(M) = λ₁ + λ₂", fontsize=18, color=flat_color,
               ha='center', fontweight='bold', alpha=alpha)
        ax.text(7.5, 2.4, "Sum of eigenvalues", fontsize=14, color=text_color,
               ha='center', alpha=alpha)

    if progress > 0.6:
        alpha = min(1.0, (progress - 0.6) * 2)
        ax.text(5, 1.2, "k ≈ 0.04 to 0.06 (a tuning parameter)",
               fontsize=14, color='#666666', ha='center', style='italic', alpha=alpha)

    # Interpretation
    if progress > 0.75:
        alpha = min(1.0, (progress - 0.75) * 4)
        fig.text(0.5, 0.22, "R > 0  →  Corner", fontsize=16, fontweight='bold',
                color=corner_color, ha='center', alpha=alpha)
        fig.text(0.5, 0.15, "R < 0  →  Edge", fontsize=16, fontweight='bold',
                color=edge_color, ha='center', alpha=alpha)
        fig.text(0.5, 0.08, "|R| ≈ 0  →  Flat", fontsize=16, fontweight='bold',
                color=flat_color, ha='center', alpha=alpha)

    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    frame = Image.frombytes("RGB", (w, h), fig.canvas.tostring_rgb())
    plt.close(fig)
    return frame

# ============ SLIDE 9: Why This Formula Works ============
def render_slide9(progress):
    """Geometric intuition for why the formula works."""
    fig = plt.figure(figsize=(16, 9), facecolor=bg_color)

    fig.text(0.5, 0.94, "Why Does This Work?",
             fontsize=32, fontweight='bold', color=text_color, ha='center')

    ax = fig.add_axes([0.1, 0.20, 0.80, 0.65])
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 7)
    ax.axis('off')

    # Visual explanation
    cases = [
        (1.7, 5, "Corner", corner_color, "λ₁ big, λ₂ big", "det = big × big = BIG\ntrace² = (big + big)² = big\nR = BIG - big = POSITIVE"),
        (5, 5, "Edge", edge_color, "λ₁ big, λ₂ small", "det = big × small = small\ntrace² = (big + small)² ≈ big²\nR = small - big = NEGATIVE"),
        (8.3, 5, "Flat", flat_color, "λ₁ small, λ₂ small", "det = small × small = tiny\ntrace² = (small + small)² = tiny\nR = tiny - tiny ≈ ZERO"),
    ]

    for i, (x, y, name, color, eigenval_text, calc) in enumerate(cases):
        if progress > i * 0.25:
            alpha = min(1.0, (progress - i * 0.25) * 2.5)

            # Name
            ax.text(x, y + 1.2, name, fontsize=18, fontweight='bold', color=color,
                   ha='center', alpha=alpha)

            # Eigenvalue situation
            ax.text(x, y + 0.5, eigenval_text, fontsize=12, color=text_color,
                   ha='center', alpha=alpha)

            # Calculation box
            ax.text(x, y - 1.5, calc, fontsize=11, color=color,
                   ha='center', va='top', alpha=alpha, linespacing=1.4,
                   bbox=dict(boxstyle='round,pad=0.4', facecolor=color, alpha=0.15 * alpha))

    # Summary
    if progress > 0.85:
        alpha = min(1.0, (progress - 0.85) * 6)
        ax.text(5, 0.5, "The formula elegantly separates corners (R > 0) from edges (R < 0) and flat regions (R ≈ 0)",
               fontsize=14, fontweight='bold', color=text_color, ha='center', alpha=alpha)

    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    frame = Image.frombytes("RGB", (w, h), fig.canvas.tostring_rgb())
    plt.close(fig)
    return frame

# ============ SLIDE 10: Applied to Real Image ============
def render_slide10(progress):
    """Show Harris detection on the buoy image."""
    fig = plt.figure(figsize=(16, 9), facecolor=bg_color)

    fig.text(0.5, 0.94, "Harris Corner Detection in Action",
             fontsize=32, fontweight='bold', color=text_color, ha='center')

    # Compute Harris corners
    from scipy.ndimage import maximum_filter

    blurred = gaussian_filter(gray, sigma=1.5)
    Iy, Ix = np.gradient(blurred)
    Ixx = gaussian_filter(Ix * Ix, sigma=2)
    Iyy = gaussian_filter(Iy * Iy, sigma=2)
    Ixy = gaussian_filter(Ix * Iy, sigma=2)

    k = 0.04
    det = Ixx * Iyy - Ixy * Ixy
    trace = Ixx + Iyy
    R = det - k * trace * trace

    # Show the Harris response
    ax1 = fig.add_axes([0.05, 0.22, 0.42, 0.58])
    ax1.imshow(img_array)
    ax1.set_title("Original Image", fontsize=16, fontweight='bold', color=text_color, pad=10)
    ax1.axis('off')

    ax2 = fig.add_axes([0.53, 0.22, 0.42, 0.58])

    if progress < 0.5:
        # Show Harris response heatmap
        alpha = min(1.0, progress * 2)
        R_display = np.clip(R, 0, R.max())  # Only show positive (corners)
        ax2.imshow(R_display, cmap='hot', alpha=alpha)
        ax2.set_title("Corner Response (R)", fontsize=16, fontweight='bold',
                     color=highlight_color, pad=10)
        ax2.axis('off')
    else:
        # Show detected corners
        alpha = min(1.0, (progress - 0.5) * 2)

        R_max = maximum_filter(R, size=15)
        corners = (R == R_max) & (R > 0.01 * R.max())
        y_coords, x_coords = np.where(corners)
        responses = R[corners]
        sorted_idx = np.argsort(responses)[::-1][:80]
        corner_points = list(zip(x_coords[sorted_idx], y_coords[sorted_idx]))

        ax2.imshow(img_array)
        ax2.set_title("Detected Corners", fontsize=16, fontweight='bold',
                     color=corner_color, pad=10)
        ax2.axis('off')

        num_corners = int(len(corner_points) * alpha)
        for x, y in corner_points[:num_corners]:
            circle = Circle((x, y), 5, fill=False, edgecolor=corner_color, linewidth=2)
            ax2.add_patch(circle)

    # Steps summary
    if progress > 0.8:
        alpha = min(1.0, (progress - 0.8) * 5)
        fig.text(0.5, 0.12, "1. Compute gradients → 2. Build M matrix → 3. Calculate R → 4. Find peaks",
                fontsize=14, fontweight='bold', color=text_color, ha='center', alpha=alpha)

    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    frame = Image.frombytes("RGB", (w, h), fig.canvas.tostring_rgb())
    plt.close(fig)
    return frame

# ============ SLIDE 11: Summary ============
def render_slide11(progress):
    """Summary slide."""
    fig = plt.figure(figsize=(16, 9), facecolor=bg_color)

    fig.text(0.5, 0.92, "Harris Corner Detection: Summary",
             fontsize=36, fontweight='bold', color=text_color, ha='center')

    # Pipeline
    steps = [
        ("1", "Compute\nGradients", "Ix and Iy", edge_color),
        ("2", "Build\nMatrix M", "Ix², Iy², Ix·Iy", highlight_color),
        ("3", "Compute\nResponse R", "det - k·trace²", corner_color),
        ("4", "Find\nPeaks", "Local maxima", flat_color),
    ]

    for i, (num, title, detail, color) in enumerate(steps):
        if progress > i * 0.15:
            alpha = min(1.0, (progress - i * 0.15) * 3)
            x = 0.12 + i * 0.22

            # Step box
            box = FancyBboxPatch((x - 0.08, 0.52), 0.16, 0.25,
                                 boxstyle="round,pad=0.02",
                                 facecolor=color, alpha=0.85 * alpha,
                                 edgecolor=color, linewidth=2,
                                 transform=fig.transFigure)
            fig.add_artist(box)

            fig.text(x, 0.72, num, fontsize=20, fontweight='bold', color='white',
                    ha='center', alpha=alpha)
            fig.text(x, 0.62, title, fontsize=13, fontweight='bold', color='white',
                    ha='center', linespacing=1.2, alpha=alpha)

            fig.text(x, 0.47, detail, fontsize=11, color=color, ha='center',
                    fontweight='bold', alpha=alpha)

            # Arrow
            if i < len(steps) - 1 and progress > (i + 1) * 0.15:
                fig.text(x + 0.11, 0.64, "→", fontsize=30, color='#333333',
                        ha='center', va='center')

    # Key takeaways
    if progress > 0.7:
        alpha = min(1.0, (progress - 0.7) * 3)

        takeaways = [
            "Corners have high intensity change in ALL directions",
            "The structure tensor M captures local gradient structure",
            "R > 0 indicates corners, R < 0 indicates edges",
        ]

        for i, text in enumerate(takeaways):
            fig.text(0.5, 0.32 - i * 0.07, f"• {text}",
                    fontsize=14, color=text_color, ha='center', alpha=alpha)

    if progress > 0.9:
        alpha = min(1.0, (progress - 0.9) * 10)
        fig.text(0.5, 0.08, "Harris corners are repeatable, distinctive, and precisely localizable!",
                fontsize=16, fontweight='bold', color=corner_color, ha='center', alpha=alpha)

    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    frame = Image.frombytes("RGB", (w, h), fig.canvas.tostring_rgb())
    plt.close(fig)
    return frame

# ============ GENERATE ALL SLIDES ============
print("Generating Harris Corner Detection explainer slides...")

print("Slide 1: Introduction...")
generate_slide_gif(render_slide1, "harris_slide01_intro.gif", fade_frames=15, hold_frames=20)

print("Slide 2: Core idea...")
generate_slide_gif(render_slide2, "harris_slide02_core_idea.gif", fade_frames=25, hold_frames=25)

print("Slide 3: Image gradients...")
generate_slide_gif(render_slide3, "harris_slide03_gradients.gif", fade_frames=25, hold_frames=25)

print("Slide 4: Structure tensor...")
generate_slide_gif(render_slide4, "harris_slide04_structure_tensor.gif", fade_frames=25, hold_frames=25)

print("Slide 5: Eigenvalues intuition...")
generate_slide_gif(render_slide5, "harris_slide05_eigenvalues.gif", fade_frames=25, hold_frames=25)

print("Slide 6: Three cases...")
generate_slide_gif(render_slide6, "harris_slide06_three_cases.gif", fade_frames=25, hold_frames=25)

print("Slide 7: Lambda space...")
generate_slide_gif(render_slide7, "harris_slide07_lambda_space.gif", fade_frames=25, hold_frames=25)

print("Slide 8: Harris response formula...")
generate_slide_gif(render_slide8, "harris_slide08_formula.gif", fade_frames=25, hold_frames=25)

print("Slide 9: Why it works...")
generate_slide_gif(render_slide9, "harris_slide09_why_works.gif", fade_frames=25, hold_frames=25)

print("Slide 10: Applied example...")
generate_slide_gif(render_slide10, "harris_slide10_applied.gif", fade_frames=30, hold_frames=25)

print("Slide 11: Summary...")
generate_slide_gif(render_slide11, "harris_slide11_summary.gif", fade_frames=25, hold_frames=30)

print("\nAll 11 Harris Corner Detection slides generated!")
