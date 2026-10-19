"""
Generate Forward Pass slide(s): Pixels → Hidden Features → Prediction.

Shows how different MNIST digits activate different neurons in hidden layers,
creating a unique path through the network for each image.

Separate script from generate_nn_basics_slides.py.
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle
from PIL import Image

# ── Paths ────────────────────────────────────────────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(SCRIPT_DIR, "demo_photos")
os.makedirs(OUT_DIR, exist_ok=True)

# ── Style ────────────────────────────────────────────────────────────
BG = "white"
TEXT = "#222222"
SUB = "#555555"
ACCENT = "#3498db"
ACCENT2 = "#e74c3c"
GREEN = "#27ae60"
ORANGE = "#f39c12"
PURPLE = "#9b59b6"
PANEL_BG = "#F8F9FA"
GRID_COLOR = "#CCCCCC"
FIG_SIZE = (16, 9)
DPI = 150

# ── Helpers ──────────────────────────────────────────────────────────

def fig_to_pil(fig):
    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    frame = Image.frombytes("RGB", (w, h), fig.canvas.tostring_rgb())
    plt.close(fig)
    return frame


def save_gif(frames, durations, name):
    target = frames[0].size
    frames = [f.resize(target, Image.LANCZOS) if f.size != target else f
              for f in frames]
    durations[-1] = 60_000
    out = os.path.join(OUT_DIR, name)
    frames[0].save(out, save_all=True, append_images=frames[1:],
                   duration=durations, loop=1, optimize=True)
    print(f"  Saved: {out}")


def make_synthetic_digit(d, size=28):
    """Render digit d into a size x size numpy array."""
    render_size = 140
    fig_tmp = plt.figure(figsize=(1, 1), dpi=render_size)
    ax_tmp = fig_tmp.add_axes([0, 0, 1, 1])
    ax_tmp.set_xlim(0, 1)
    ax_tmp.set_ylim(0, 1)
    ax_tmp.axis("off")
    ax_tmp.set_facecolor("black")
    fig_tmp.patch.set_facecolor("black")
    ax_tmp.text(0.5, 0.28, str(d), fontsize=100, color="white",
                ha="center", va="center", fontweight="bold",
                fontfamily="serif")
    fig_tmp.canvas.draw()
    w, h = fig_tmp.canvas.get_width_height()
    buf = np.frombuffer(fig_tmp.canvas.tostring_rgb(), dtype=np.uint8)
    buf = buf.reshape(h, w, 3)
    plt.close(fig_tmp)
    gray = buf[:, :, 0].astype(float) / 255.0
    img = Image.fromarray((gray * 255).astype(np.uint8), mode="L")
    img = img.resize((size, size), Image.LANCZOS)
    return np.array(img).astype(float) / 255.0


# ── Activation patterns per digit ───────────────────────────────────
# Each digit gets a deterministic but unique set of "fired" neurons
# in each hidden layer. We use seeded randomness so patterns differ
# per digit but are reproducible.

def get_activation_pattern(digit, layer_sizes):
    """Return list of arrays — one per layer — with activation strengths
    in [0, 1] for each neuron. Input layer is uniform 0.5, output layer
    peaks at the correct digit."""
    rng = np.random.RandomState(seed=42 + digit * 7)
    activations = []
    for li, n in enumerate(layer_sizes):
        if li == 0:
            # Input layer: all moderately active (pixels fed in)
            activations.append(np.full(n, 0.6))
        elif li == len(layer_sizes) - 1:
            # Output layer: peak at correct class
            a = rng.uniform(0.02, 0.12, size=n)
            a[digit] = rng.uniform(0.75, 0.95)
            activations.append(a)
        else:
            # Hidden layers: sparse activation — some neurons fire strongly
            a = rng.uniform(0.0, 0.15, size=n)
            n_active = max(2, n // 4)
            hot = rng.choice(n, size=n_active, replace=False)
            a[hot] = rng.uniform(0.5, 1.0, size=n_active)
            activations.append(a)
    return activations


# Feature labels for hidden neurons that "fire"
HIDDEN1_FEATURES = [
    "edges", "curves", "corners", "loops",
    "strokes", "diagonals", "horizontals", "verticals",
]
HIDDEN2_FEATURES = [
    "top loop", "bottom curve", "vertical bar", "cross stroke",
    "open top", "closed bottom", "slant", "hook",
]


# ── Main slide generation ───────────────────────────────────────────

def make_forward_pass_slide():
    """Generate the forward pass GIF showing unique paths per digit."""
    frames, durs = [], []

    layer_display = [5, 8, 6, 10]   # neurons shown per layer
    layer_labels = ["Input\n(784 pixels)", "Hidden 1\n(128)", "Hidden 2\n(64)", "Output\n(10)"]
    layer_colors_base = [ACCENT, PURPLE, PURPLE, GREEN]
    x_positions = np.linspace(1.0, 8.5, 4)  # network x range within the axes

    digits_to_show = [3, 7, 5, 0]

    for digit in digits_to_show:
        activations = get_activation_pattern(digit, layer_display)
        digit_img = make_synthetic_digit(digit)

        # Probabilities for the prediction bar
        probs = activations[-1]

        # Phases: show activation propagating layer by layer
        phases = ["input", "hidden1", "hidden2", "output"]

        for pi, phase_up_to in enumerate(phases):
            active_up_to = pi  # 0=input, 1=hidden1, 2=hidden2, 3=output

            fig = plt.figure(figsize=FIG_SIZE, facecolor=BG)

            # ── Title ──
            fig.text(0.5, 0.95, "The Forward Pass: Pixels → Prediction",
                     fontsize=30, fontweight="bold", color=TEXT, ha="center")
            fig.text(0.5, 0.895,
                     "Each image activates a unique path through the network",
                     fontsize=16, color=SUB, ha="center", style="italic")

            # ── MNIST digit thumbnail (top-left area) ──
            ax_img = fig.add_axes([0.02, 0.70, 0.12, 0.20])
            ax_img.imshow(digit_img, cmap="gray_r", vmin=0, vmax=1)
            ax_img.set_xticks([])
            ax_img.set_yticks([])
            ax_img.set_title(f'Input: digit "{digit}"', fontsize=11,
                             color=ACCENT, fontweight="bold")
            for spine in ax_img.spines.values():
                spine.set_edgecolor(ACCENT)
                spine.set_linewidth(2)

            # ── Info panel (left side, below digit) ──
            ax_info = fig.add_axes([0.02, 0.06, 0.14, 0.60])
            ax_info.set_xlim(0, 10)
            ax_info.set_ylim(0, 10)
            ax_info.axis("off")
            ax_info.add_patch(FancyBboxPatch(
                (0.1, 0.1), 9.8, 9.8,
                boxstyle="round,pad=0.4",
                facecolor=PANEL_BG, edgecolor=ACCENT, lw=2))

            info_lines = [
                (9.0, "At Each Layer", 13, ACCENT, "bold"),
                (7.8, "1. Multiply by\n    weights", 10, TEXT, "normal"),
                (6.2, "2. Add bias", 10, TEXT, "normal"),
                (5.0, "3. Apply activation\n    (ReLU / softmax)", 10, TEXT, "normal"),
                (3.4, "4. Pass to next\n    layer", 10, TEXT, "normal"),
                (1.5, "Unique path\nper image!", 11, GREEN, "bold"),
            ]
            for yp, txt, fs, col, fw in info_lines:
                ax_info.text(5, yp, txt, fontsize=fs, color=col,
                             ha="center", fontweight=fw, wrap=True)

            # ── Network diagram ──
            ax = fig.add_axes([0.18, 0.14, 0.50, 0.72])
            ax.set_xlim(0, 10)
            ax.set_ylim(0, 10)
            ax.axis("off")

            # Compute node positions
            all_positions = []
            for li, ns in enumerate(layer_display):
                ys = np.linspace(1.5, 9.0, ns)
                x = x_positions[li]
                all_positions.append([(x, y) for y in ys])

            # Draw connections
            for li in range(3):
                for ni, (x1, y1) in enumerate(all_positions[li]):
                    for nj, (x2, y2) in enumerate(all_positions[li + 1]):
                        if li < active_up_to:
                            # Active connections: brightness depends on source activation
                            src_act = activations[li][ni]
                            dst_act = activations[li + 1][nj]
                            strength = src_act * dst_act
                            if strength > 0.15:
                                alpha = min(0.8, 0.2 + strength * 0.6)
                                lw = 0.5 + strength * 2.0
                                ax.plot([x1, x2], [y1, y2], color=ORANGE,
                                        lw=lw, alpha=alpha, zorder=2)
                            else:
                                ax.plot([x1, x2], [y1, y2], color=GRID_COLOR,
                                        lw=0.4, alpha=0.15, zorder=1)
                        elif li == active_up_to and li < 3:
                            # Currently propagating — dim everything
                            ax.plot([x1, x2], [y1, y2], color=GRID_COLOR,
                                    lw=0.4, alpha=0.15, zorder=1)
                        else:
                            ax.plot([x1, x2], [y1, y2], color=GRID_COLOR,
                                    lw=0.3, alpha=0.08, zorder=1)

            # Draw nodes with activation-dependent fill
            for li in range(4):
                for ni, (x, y) in enumerate(all_positions[li]):
                    is_active = li <= active_up_to
                    act_val = activations[li][ni] if is_active else 0.0

                    if is_active and act_val > 0.3:
                        # Fired neuron: filled with layer color, alpha ~ activation
                        fc = layer_colors_base[li]
                        alpha = 0.4 + act_val * 0.6
                        lw = 2.5
                    elif is_active:
                        # Active but not strongly firing
                        fc = "white"
                        alpha = 0.6
                        lw = 1.5
                    else:
                        # Inactive
                        fc = "white"
                        alpha = 0.25
                        lw = 1.0

                    circ = Circle((x, y), 0.22,
                                  facecolor=fc if (is_active and act_val > 0.3) else "white",
                                  edgecolor=layer_colors_base[li],
                                  lw=lw, alpha=alpha, zorder=4)
                    ax.add_patch(circ)

                    # Glow ring for strongly fired neurons
                    if is_active and act_val > 0.6:
                        glow = Circle((x, y), 0.32, facecolor="none",
                                      edgecolor=ORANGE, lw=1.5,
                                      alpha=0.5 * act_val, zorder=3)
                        ax.add_patch(glow)

                # Layer labels below
                ax.text(x_positions[li], 0.6, layer_labels[li], fontsize=9,
                        ha="center", color=layer_colors_base[li], fontweight="bold",
                        alpha=1.0 if li <= active_up_to else 0.3)

            # Feature annotations for active hidden layers
            if active_up_to >= 1:
                # Annotate a couple fired neurons in hidden 1
                features = HIDDEN1_FEATURES
                for ni, (x, y) in enumerate(all_positions[1]):
                    if activations[1][ni] > 0.5 and ni < len(features):
                        ax.text(x + 0.35, y + 0.1, features[ni],
                                fontsize=7, color=PURPLE, alpha=0.8,
                                fontweight="bold", va="center")

            if active_up_to >= 2:
                features = HIDDEN2_FEATURES
                for ni, (x, y) in enumerate(all_positions[2]):
                    if activations[2][ni] > 0.5 and ni < len(features):
                        ax.text(x + 0.35, y + 0.1, features[ni],
                                fontsize=7, color=PURPLE, alpha=0.8,
                                fontweight="bold", va="center")

            # Pulse arrow showing current propagation
            if 0 < active_up_to < 4:
                ax.annotate("",
                            xy=(x_positions[active_up_to] - 0.35, 9.7),
                            xytext=(x_positions[active_up_to - 1] + 0.35, 9.7),
                            arrowprops=dict(arrowstyle="->,head_width=0.3",
                                            color=ORANGE, lw=2.5))
                ax.text((x_positions[active_up_to] + x_positions[active_up_to - 1]) / 2,
                        9.95, "multiply → add bias → activate",
                        fontsize=9, ha="center", color=ORANGE, fontweight="bold")

            # ── Prediction bar chart (right side, separate from network) ──
            if "output" in phases[:pi + 1]:
                ax_bar = fig.add_axes([0.74, 0.18, 0.22, 0.60])
                colors_bar = [GRID_COLOR] * 10
                colors_bar[digit] = GREEN
                bars = ax_bar.barh(range(10), probs, color=colors_bar, height=0.7)
                ax_bar.set_yticks(range(10))
                ax_bar.set_yticklabels([str(i) for i in range(10)], fontsize=10)
                ax_bar.invert_yaxis()
                ax_bar.set_xlim(0, 1)
                ax_bar.set_xlabel("Confidence", fontsize=9, color=SUB)
                ax_bar.set_title("Prediction", fontsize=13, color=GREEN,
                                 fontweight="bold", pad=8)
                ax_bar.spines["top"].set_visible(False)
                ax_bar.spines["right"].set_visible(False)
                ax_bar.tick_params(colors=SUB)

                # Highlight winning class
                ax_bar.text(probs[digit] + 0.03, digit,
                            f'"{digit}"  ✓',
                            fontsize=12, color=GREEN, fontweight="bold",
                            va="center")
            else:
                # Placeholder: show empty bar area with "?" to hint prediction comes
                ax_bar = fig.add_axes([0.74, 0.18, 0.22, 0.60])
                ax_bar.set_xlim(0, 1)
                ax_bar.set_ylim(-0.5, 9.5)
                ax_bar.set_yticks(range(10))
                ax_bar.set_yticklabels([str(i) for i in range(10)], fontsize=10,
                                        color=GRID_COLOR)
                ax_bar.invert_yaxis()
                ax_bar.set_title("Prediction", fontsize=13, color=GRID_COLOR,
                                 fontweight="bold", pad=8)
                ax_bar.spines["top"].set_visible(False)
                ax_bar.spines["right"].set_visible(False)
                ax_bar.tick_params(colors=GRID_COLOR)
                ax_bar.text(0.5, 4.5, "?", fontsize=40, color=GRID_COLOR,
                            ha="center", va="center", alpha=0.4)

            # ── Formula bar (bottom) ──
            formula = r"$a^{(\ell)}$ = σ( $W^{(\ell)}$ · $a^{(\ell-1)}$ + $b^{(\ell)}$ )"
            fig.text(0.48, 0.04, formula,
                     fontsize=13, color=TEXT, ha="center",
                     bbox=dict(boxstyle="round,pad=0.3", facecolor=PANEL_BG,
                               edgecolor=ACCENT, lw=1))

            frames.append(fig_to_pil(fig))
            durs.append(1800 if pi < 3 else 2500)

        # Extra hold frame on the final output for this digit
        # (already handled by last phase duration being longer)

    save_gif(frames, durs, "forward_pass_feature_paths.gif")


# ── Entry point ─────────────────────────────────────────────────────
if __name__ == "__main__":
    print("Generating forward pass feature-path slides...")
    make_forward_pass_slide()
    print("Done.")
