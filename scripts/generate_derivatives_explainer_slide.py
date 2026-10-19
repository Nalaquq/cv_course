"""Generate a slide explaining first and second derivatives for non-calculus audience."""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import FancyArrowPatch
import os

bg_color = "white"
text_color = "#222222"
first_deriv_color = "#e74c3c"  # Red
second_deriv_color = "#9b59b6"  # Purple
slope_color = "#3498db"  # Blue

# --- Create the slide ---
fig = plt.figure(figsize=(16, 9), facecolor=bg_color)

# Main title
fig.text(0.5, 0.96, "Understanding Derivatives: It's Just About Change!",
         fontsize=28, fontweight='bold', color=text_color,
         ha='center', va='center')

fig.text(0.5, 0.91, "No calculus required — just the idea of measuring how things change",
         fontsize=14, color='#666666', ha='center', va='center', style='italic')

# Layout
gs = GridSpec(2, 3, figure=fig, height_ratios=[1, 1],
              width_ratios=[1, 1, 1],
              left=0.05, right=0.95, top=0.86, bottom=0.06,
              hspace=0.35, wspace=0.20)

# === TOP LEFT: Slope review (rise over run) ===
ax_slope = fig.add_subplot(gs[0, 0])

# Draw a simple line
x_line = np.array([0, 4])
y_line = np.array([1, 3])
ax_slope.plot(x_line, y_line, color=slope_color, linewidth=3)

# Draw rise and run
ax_slope.plot([1, 3], [1.5, 1.5], 'k--', linewidth=2, label='Run')
ax_slope.plot([3, 3], [1.5, 2.5], 'k--', linewidth=2, label='Rise')

# Annotations
ax_slope.annotate('Run = 2', xy=(2, 1.3), fontsize=12, ha='center', color=text_color)
ax_slope.annotate('Rise = 1', xy=(3.4, 2.0), fontsize=12, ha='left', color=text_color)

# Points
ax_slope.plot([1, 3], [1.5, 2.5], 'o', color=slope_color, markersize=10)

ax_slope.set_xlim(-0.5, 5)
ax_slope.set_ylim(0, 4)
ax_slope.set_title("You Already Know This!\nSlope = Rise ÷ Run", fontsize=14, fontweight='bold',
                   color=slope_color, pad=10)
ax_slope.set_xlabel("x", fontsize=11)
ax_slope.set_ylabel("y", fontsize=11)
ax_slope.grid(True, alpha=0.3)

# Formula
ax_slope.text(2.5, 3.5, "Slope = 1/2 = 0.5", fontsize=14, fontweight='bold',
              color=slope_color, ha='center',
              bbox=dict(boxstyle='round,pad=0.3', facecolor='#ebf5fb', edgecolor=slope_color))

# === TOP MIDDLE: First Derivative ===
ax_first = fig.add_subplot(gs[0, 1])

# Draw a curve
x_curve = np.linspace(0, 4, 100)
y_curve = 0.5 * (x_curve - 2)**2 + 1

ax_first.plot(x_curve, y_curve, color='#333333', linewidth=3)

# Draw tangent lines at different points
for x_pt, label_pos in [(1, 'left'), (2, 'center'), (3, 'right')]:
    y_pt = 0.5 * (x_pt - 2)**2 + 1
    slope = (x_pt - 2)  # derivative of the curve

    # Tangent line
    x_tan = np.array([x_pt - 0.6, x_pt + 0.6])
    y_tan = slope * (x_tan - x_pt) + y_pt
    ax_first.plot(x_tan, y_tan, color=first_deriv_color, linewidth=2.5, linestyle='-')
    ax_first.plot(x_pt, y_pt, 'o', color=first_deriv_color, markersize=8)

# Labels
ax_first.annotate('Steep\ndownhill', xy=(0.7, 2.2), fontsize=10, ha='center', color=first_deriv_color)
ax_first.annotate('Flat\n(no change)', xy=(2, 0.5), fontsize=10, ha='center', color=first_deriv_color)
ax_first.annotate('Steep\nuphill', xy=(3.3, 2.2), fontsize=10, ha='center', color=first_deriv_color)

ax_first.set_xlim(-0.2, 4.2)
ax_first.set_ylim(0, 3.5)
ax_first.set_title("1st Derivative = Slope at Each Point", fontsize=14, fontweight='bold',
                   color=first_deriv_color, pad=10)
ax_first.set_xlabel("x", fontsize=11)
ax_first.set_ylabel("y", fontsize=11)
ax_first.grid(True, alpha=0.3)

# Explanation box
ax_first.text(2, 3.2, "How FAST is y changing?", fontsize=12, fontweight='bold',
              color=first_deriv_color, ha='center',
              bbox=dict(boxstyle='round,pad=0.3', facecolor='#fdedec', edgecolor=first_deriv_color))

# === TOP RIGHT: Second Derivative ===
ax_second = fig.add_subplot(gs[0, 2])

# Draw two curves - one curving up, one curving down
x_curve = np.linspace(0, 2, 50)

# Curve bending upward (positive second derivative)
y_up = 0.5 * x_curve**2 + 0.5
ax_second.plot(x_curve + 0.2, y_up, color='#333333', linewidth=3)

# Curve bending downward (negative second derivative)
y_down = -0.5 * x_curve**2 + 3
ax_second.plot(x_curve + 2, y_down, color='#333333', linewidth=3)

# Annotations with arrows
ax_second.annotate('Curving UP\n(getting steeper)', xy=(1.2, 1.5), fontsize=11, ha='center',
                   color=second_deriv_color, fontweight='bold')
ax_second.annotate('Curving DOWN\n(getting flatter)', xy=(3, 2.5), fontsize=11, ha='center',
                   color=second_deriv_color, fontweight='bold')

ax_second.set_xlim(-0.2, 4.5)
ax_second.set_ylim(0, 3.5)
ax_second.set_title("2nd Derivative = How Slope Changes", fontsize=14, fontweight='bold',
                    color=second_deriv_color, pad=10)
ax_second.set_xlabel("x", fontsize=11)
ax_second.set_ylabel("y", fontsize=11)
ax_second.grid(True, alpha=0.3)

# Explanation box
ax_second.text(2.2, 0.4, "Is the slope increasing or decreasing?", fontsize=11, fontweight='bold',
               color=second_deriv_color, ha='center',
               bbox=dict(boxstyle='round,pad=0.3', facecolor='#f5eef8', edgecolor=second_deriv_color))

# === BOTTOM: Real-world analogy ===
ax_analogy = fig.add_subplot(gs[1, :])
ax_analogy.axis('off')

# Create a visual analogy with car driving
analogy_text = """
REAL-WORLD EXAMPLE: Driving a Car

"""
ax_analogy.text(0.5, 0.98, analogy_text, fontsize=16, fontweight='bold', color=text_color,
                ha='center', va='top', transform=ax_analogy.transAxes)

# Three columns of explanation
col_width = 0.30
col_start = [0.08, 0.38, 0.68]

# Position
ax_analogy.text(col_start[0], 0.75, "POSITION", fontsize=16, fontweight='bold', color=slope_color,
                ha='left', va='top', transform=ax_analogy.transAxes)
ax_analogy.text(col_start[0], 0.60, "Where you are\n\n\"I'm at mile marker 50\"",
                fontsize=13, color=text_color,
                ha='left', va='top', transform=ax_analogy.transAxes, linespacing=1.5)

# Arrow 1
ax_analogy.annotate('', xy=(0.34, 0.65), xytext=(0.28, 0.65),
                    xycoords='axes fraction', textcoords='axes fraction',
                    arrowprops=dict(arrowstyle='->', color=first_deriv_color, lw=3))

# First derivative = Speed
ax_analogy.text(col_start[1], 0.75, "1st DERIVATIVE", fontsize=16, fontweight='bold', color=first_deriv_color,
                ha='left', va='top', transform=ax_analogy.transAxes)
ax_analogy.text(col_start[1], 0.60, "= SPEED\nHow fast position changes\n\n\"I'm going 60 mph\"",
                fontsize=13, color=text_color,
                ha='left', va='top', transform=ax_analogy.transAxes, linespacing=1.5)

# Arrow 2
ax_analogy.annotate('', xy=(0.64, 0.65), xytext=(0.58, 0.65),
                    xycoords='axes fraction', textcoords='axes fraction',
                    arrowprops=dict(arrowstyle='->', color=second_deriv_color, lw=3))

# Second derivative = Acceleration
ax_analogy.text(col_start[2], 0.75, "2nd DERIVATIVE", fontsize=16, fontweight='bold', color=second_deriv_color,
                ha='left', va='top', transform=ax_analogy.transAxes)
ax_analogy.text(col_start[2], 0.60, "= ACCELERATION\nHow fast speed changes\n\n\"I'm speeding up!\"",
                fontsize=13, color=text_color,
                ha='left', va='top', transform=ax_analogy.transAxes, linespacing=1.5)

# Key insight box at bottom
insight_text = ("KEY INSIGHT:  The 1st derivative tells you the rate of change.  "
                "The 2nd derivative tells you if that change is speeding up or slowing down.")
ax_analogy.text(0.5, 0.08, insight_text, fontsize=14, fontweight='bold', color='white',
                ha='center', va='center', transform=ax_analogy.transAxes,
                bbox=dict(boxstyle='round,pad=0.5', facecolor='#2c3e50', edgecolor='#2c3e50'))

# Save the slide
out_path = os.path.join(os.path.dirname(__file__), "demo_photos", "derivatives_explainer_slide.png")
fig.savefig(out_path, dpi=150, facecolor=bg_color, bbox_inches='tight', pad_inches=0.1)
plt.close(fig)

print(f"Slide saved to: {out_path}")
