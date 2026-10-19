"""Generate rotating GIFs of the RGB cube and HSV cylinder color spaces."""

from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import art3d
import matplotlib.colors as mcolors
import os

out_dir = os.path.join(os.path.dirname(__file__), "demo_photos")

# ---------- shared settings ----------
N_FRAMES = 72           # 72 frames × 120 ms ≈ 8.6 s per revolution
FRAME_DURATION = 120    # ms per frame
FIG_W, FIG_H = 8, 8    # square figure
DPI = 100
TEXT_COLOR = "#333333"
ELEV = 25               # fixed elevation for the camera


# ======================================================================
# RGB CUBE
# ======================================================================
def build_rgb_cube_frame(azim):
    """Render one frame of the rotating RGB cube at the given azimuth."""
    fig = plt.figure(figsize=(FIG_W, FIG_H), facecolor="white", dpi=DPI)
    ax = fig.add_subplot(111, projection="3d", facecolor="white")

    # --- Scatter points filling the cube interior ---
    n = 12  # points per axis → 12^3 = 1728 points
    vals = np.linspace(0, 1, n)
    rr, gg, bb = np.meshgrid(vals, vals, vals, indexing="ij")
    rr, gg, bb = rr.ravel(), gg.ravel(), bb.ravel()
    colors = np.column_stack([rr, gg, bb])
    ax.scatter(rr, gg, bb, c=colors, s=38, alpha=0.85, edgecolors="none", depthshade=True)

    # --- Draw the six faces of the cube as colored surfaces ---
    face_n = 30  # resolution per face edge
    u = np.linspace(0, 1, face_n)
    v = np.linspace(0, 1, face_n)
    U, V = np.meshgrid(u, v)

    faces = [
        # (X, Y, Z,  R, G, B)  — each as (face_n, face_n) arrays
        (U, V, np.zeros_like(U), U, V, np.zeros_like(U)),              # B=0  face
        (U, V, np.ones_like(U),  U, V, np.ones_like(U)),               # B=1  face
        (U, np.zeros_like(U), V, U, np.zeros_like(U), V),              # G=0  face
        (U, np.ones_like(U),  V, U, np.ones_like(U),  V),              # G=1  face
        (np.zeros_like(U), U, V, np.zeros_like(U), U, V),              # R=0  face
        (np.ones_like(U),  U, V, np.ones_like(U),  U, V),              # R=1  face
    ]
    for X, Y, Z, Fr, Fg, Fb in faces:
        fc = np.zeros((*X.shape, 4))
        fc[:, :, 0] = Fr
        fc[:, :, 1] = Fg
        fc[:, :, 2] = Fb
        fc[:, :, 3] = 0.6
        ax.plot_surface(X, Y, Z, facecolors=fc, rstride=1, cstride=1,
                        shade=False, antialiased=False)

    # --- Draw thin black wireframe edges of the cube ---
    for s in [0, 1]:
        for t in [0, 1]:
            ax.plot([0, 1], [s, s], [t, t], color="black", linewidth=0.6, alpha=0.4)
            ax.plot([s, s], [0, 1], [t, t], color="black", linewidth=0.6, alpha=0.4)
            ax.plot([s, s], [t, t], [0, 1], color="black", linewidth=0.6, alpha=0.4)

    # --- Axis labels & styling ---
    ax.set_xlabel("Red", fontsize=14, color="#cc0000", fontweight="bold", labelpad=10)
    ax.set_ylabel("Green", fontsize=14, color="#008800", fontweight="bold", labelpad=10)
    ax.set_zlabel("Blue", fontsize=14, color="#0044cc", fontweight="bold", labelpad=10)
    ax.set_xticks([0, 0.5, 1])
    ax.set_xticklabels(["0", "128", "255"], fontsize=9, color=TEXT_COLOR)
    ax.set_yticks([0, 0.5, 1])
    ax.set_yticklabels(["0", "128", "255"], fontsize=9, color=TEXT_COLOR)
    ax.set_zticks([0, 0.5, 1])
    ax.set_zticklabels(["0", "128", "255"], fontsize=9, color=TEXT_COLOR)
    ax.tick_params(colors=TEXT_COLOR, labelsize=9)
    for pane in [ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane]:
        pane.fill = False
        pane.set_edgecolor("#cccccc")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_zlim(0, 1)

    ax.set_title("RGB Color Cube", fontsize=20, fontweight="bold", color=TEXT_COLOR,
                  pad=12)
    ax.view_init(elev=ELEV, azim=azim)

    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    frame = Image.frombytes("RGB", (w, h), fig.canvas.tostring_rgb())
    plt.close(fig)
    return frame


# ======================================================================
# HSV CYLINDER
# ======================================================================
def build_hsv_cylinder_frame(azim):
    """Render one frame of the rotating HSV cylinder at the given azimuth."""
    fig = plt.figure(figsize=(FIG_W, FIG_H), facecolor="white", dpi=DPI)
    ax = fig.add_subplot(111, projection="3d", facecolor="white")

    # --- Outer curved surface (S=1, varying H and V) ---
    n_h, n_v = 80, 40
    theta = np.linspace(0, 2 * np.pi, n_h)
    z_vals = np.linspace(0, 1, n_v)
    T, Z = np.meshgrid(theta, z_vals)
    X_cyl = np.cos(T)
    Y_cyl = np.sin(T)

    # Color: H = theta/(2pi), S = 1, V = z
    fc_outer = np.zeros((*T.shape, 4))
    for i in range(n_v):
        for j in range(n_h):
            h = T[i, j] / (2 * np.pi)
            s = 1.0
            v = Z[i, j]
            r, g, b = mcolors.hsv_to_rgb([h, s, v])
            fc_outer[i, j] = [r, g, b, 0.85]
    ax.plot_surface(X_cyl, Y_cyl, Z, facecolors=fc_outer, rstride=1, cstride=1,
                    shade=False, antialiased=False)

    # --- Top disc (V=1, varying H and S) ---
    n_r = 20
    r_vals = np.linspace(0, 1, n_r)
    R_disc, T_disc = np.meshgrid(r_vals, theta)
    X_top = R_disc * np.cos(T_disc)
    Y_top = R_disc * np.sin(T_disc)
    Z_top = np.ones_like(X_top)

    fc_top = np.zeros((*R_disc.shape, 4))
    for i in range(len(theta)):
        for j in range(n_r):
            h = T_disc[i, j] / (2 * np.pi)
            s = R_disc[i, j]
            v = 1.0
            r, g, b = mcolors.hsv_to_rgb([h, s, v])
            fc_top[i, j] = [r, g, b, 0.9]
    ax.plot_surface(X_top, Y_top, Z_top, facecolors=fc_top, rstride=1, cstride=1,
                    shade=False, antialiased=False)

    # --- Bottom disc (V=0, all black) ---
    Z_bot = np.zeros_like(X_top)
    fc_bot = np.zeros((*R_disc.shape, 4))
    fc_bot[:, :, 3] = 0.9  # black with alpha
    ax.plot_surface(X_top, Y_top, Z_bot, facecolors=fc_bot, rstride=1, cstride=1,
                    shade=False, antialiased=False)

    # --- Cutaway wedge: show a radial cross-section slice ---
    # Two radial faces at theta=0 and theta=pi/2 (a 90-degree wedge removed)
    wedge_start = 0.0
    wedge_end = np.pi / 2
    # Only draw the cross-section if those faces are reasonably visible
    # We'll draw two radial slices as flat rectangles
    for angle in [wedge_start, wedge_end]:
        n_s = 25
        r_line = np.linspace(0, 1, n_s)
        z_line = np.linspace(0, 1, n_v)
        R_sl, Z_sl = np.meshgrid(r_line, z_line)
        X_sl = R_sl * np.cos(angle)
        Y_sl = R_sl * np.sin(angle)

        fc_sl = np.zeros((*R_sl.shape, 4))
        for i in range(n_v):
            for j in range(n_s):
                h = angle / (2 * np.pi)
                s = R_sl[i, j]
                v = Z_sl[i, j]
                r, g, b = mcolors.hsv_to_rgb([h, s, v])
                fc_sl[i, j] = [r, g, b, 0.9]
        ax.plot_surface(X_sl, Y_sl, Z_sl, facecolors=fc_sl, rstride=1, cstride=1,
                        shade=False, antialiased=False)

    # --- Axis annotations ---
    # Value arrow along the vertical, offset outside the cylinder so it's never occluded
    ax.plot([-1.25, -1.25], [-1.25, -1.25], [0, 1.0], color="#333333", linewidth=1.5)
    ax.text(-1.25, -1.25, 1.08, "Value", fontsize=13, color="#333333", fontweight="bold",
            ha="center", va="bottom")

    # Saturation arrow along a radius on the top disc
    arrow_angle = np.pi / 4  # 45 degrees (middle of the cutaway)
    ax.plot([0, 1.15 * np.cos(arrow_angle)],
            [0, 1.15 * np.sin(arrow_angle)],
            [1, 1], color="#CC33AA", linewidth=1.5)
    ax.text(1.25 * np.cos(arrow_angle), 1.25 * np.sin(arrow_angle), 1.0,
            "Saturation", fontsize=12, color="#CC33AA", fontweight="bold",
            ha="center", va="center")

    # Hue: small curved arrow on the top rim
    arc_t = np.linspace(0, 1.8 * np.pi, 60)
    arc_r = 1.12
    ax.plot(arc_r * np.cos(arc_t), arc_r * np.sin(arc_t),
            np.full_like(arc_t, 1.0), color="#CC3333", linewidth=1.2, alpha=0.7)
    ax.text(arc_r * np.cos(1.8 * np.pi) - 0.15,
            arc_r * np.sin(1.8 * np.pi) + 0.1, 1.0,
            "Hue", fontsize=12, color="#CC3333", fontweight="bold",
            ha="center", va="center")

    # --- Styling ---
    ax.set_xlim(-1.4, 1.4)
    ax.set_ylim(-1.4, 1.4)
    ax.set_zlim(-0.05, 1.3)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_zticks([0, 0.5, 1])
    ax.set_zticklabels(["0", "0.5", "1"], fontsize=9, color=TEXT_COLOR)
    ax.tick_params(colors=TEXT_COLOR, labelsize=9)
    for pane in [ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane]:
        pane.fill = False
        pane.set_edgecolor("#cccccc")
    ax.xaxis.line.set_color("#cccccc")
    ax.yaxis.line.set_color("#cccccc")
    ax.zaxis.line.set_color("#999999")

    ax.set_title("HSV Color Cylinder", fontsize=20, fontweight="bold", color=TEXT_COLOR,
                  pad=12)
    ax.view_init(elev=ELEV, azim=azim)

    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    frame = Image.frombytes("RGB", (w, h), fig.canvas.tostring_rgb())
    plt.close(fig)
    return frame


# ======================================================================
# Generate GIFs
# ======================================================================
azimuths = np.linspace(-60, -60 + 360, N_FRAMES, endpoint=False)

print(f"Rendering {N_FRAMES} RGB cube frames...")
rgb_frames = []
for i, az in enumerate(azimuths):
    if i % 12 == 0:
        print(f"  frame {i+1}/{N_FRAMES}")
    rgb_frames.append(build_rgb_cube_frame(az))

rgb_path = os.path.join(out_dir, "rgb_cube_rotating.gif")
rgb_frames[0].save(
    rgb_path, save_all=True, append_images=rgb_frames[1:],
    duration=FRAME_DURATION, loop=0,
)
print(f"Saved: {rgb_path}  ({len(rgb_frames)} frames)")

print(f"\nRendering {N_FRAMES} HSV cylinder frames...")
hsv_frames = []
for i, az in enumerate(azimuths):
    if i % 12 == 0:
        print(f"  frame {i+1}/{N_FRAMES}")
    hsv_frames.append(build_hsv_cylinder_frame(az))

hsv_path = os.path.join(out_dir, "hsv_cylinder_rotating.gif")
hsv_frames[0].save(
    hsv_path, save_all=True, append_images=hsv_frames[1:],
    duration=FRAME_DURATION, loop=0,
)
print(f"Saved: {hsv_path}  ({len(hsv_frames)} frames)")
