"""Generate animated GIF showing geometric transformation from RGB cube to HSV cylinder.

Recreates the 4-step process from the lecture slide:
  1. Tilt cube (white-black diagonal vertical)
  2. Squash colors to same plane
  3. Expand base → hexagonal prism
  4. Smooth cylinder → HSV color space
"""

from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import os

out_dir = os.path.join(os.path.dirname(__file__), "demo_photos")

# --- Figure settings ---
FIG_W, FIG_H = 12, 10
DPI = 100
ELEV, AZIM = 22, -55

# --- Vertex definitions ---
# 0=Black, 1=Red, 2=Green, 3=Blue, 4=Yellow, 5=Magenta, 6=Cyan, 7=White
V_COLORS = ["black", "#cc0000", "#00aa00", "#0044cc",
            "#cccc00", "#cc00cc", "#00cccc", "#ffffff"]
V_EDGE   = ["#666666", "#990000", "#006600", "#003399",
            "#999900", "#990099", "#009999", "#888888"]
V_NAMES  = ["K", "R", "G", "B", "Y", "M", "C", "W"]

# Original cube edges (12 edges)
EDGES = [(0,1),(0,2),(0,3),(1,4),(1,5),(2,4),(2,6),(3,5),(3,6),(4,7),(5,7),(6,7)]

# Hexagonal ring: order around the ring and edge pairs
HEX_ORDER = [1, 4, 2, 6, 3, 5]  # R, Y, G, C, B, M
HEX_RING  = [(1,4),(4,2),(2,6),(6,3),(3,5),(5,1)]

# Spokes from K to lower ring, and upper ring to W
SPOKES_LOWER = [(0,1),(0,2),(0,3)]    # K→R, K→G, K→B
SPOKES_UPPER = [(4,7),(5,7),(6,7)]    # Y→W, M→W, C→W

s3h = np.sqrt(3) / 2  # ≈ 0.866

# =====================================================================
# Key vertex positions at each stage
# =====================================================================

# Stage 0: Original cube (centered at origin, side=1)
pos_cube = np.array([
    [-0.5,-0.5,-0.5], [ 0.5,-0.5,-0.5], [-0.5, 0.5,-0.5], [-0.5,-0.5, 0.5],
    [ 0.5, 0.5,-0.5], [ 0.5,-0.5, 0.5], [-0.5, 0.5, 0.5], [ 0.5, 0.5, 0.5],
])

# Stage 1: Tilted cube – rotate so (1,1,1) diagonal → vertical z-axis
R_mat = np.array([
    [1/np.sqrt(2), -1/np.sqrt(2), 0],
    [1/np.sqrt(6),  1/np.sqrt(6), -2/np.sqrt(6)],
    [1/np.sqrt(3),  1/np.sqrt(3),  1/np.sqrt(3)]
])
pos_tilt = (R_mat @ pos_cube.T).T

# Stage 2: Squashed – move all 6 chromatic vertices to z=0
pos_squash = pos_tilt.copy()
for i in [1,2,3,4,5,6]:
    pos_squash[i, 2] = 0.0

# Stages 3 & 4: vertex dot positions stay the same as stage 2
pos_prism = pos_squash.copy()
pos_cyl   = pos_squash.copy()

# Hexagonal ring geometry (from squashed positions)
hex_r = np.sqrt(pos_squash[1,0]**2 + pos_squash[1,1]**2)
hex_vertex_xy = np.array([[pos_squash[i,0], pos_squash[i,1]] for i in HEX_ORDER])


# =====================================================================
# Outline helpers (hexagon ↔ circle morph)
# =====================================================================

def outline_points(n_per_edge, vertex_xy, morph_t, r):
    """Return (N,2) array of outline points.  morph_t=0 → hexagon, 1 → circle."""
    n_v = len(vertex_xy)
    hex_pts = []
    for k in range(n_v):
        p1 = vertex_xy[k]
        p2 = vertex_xy[(k+1) % n_v]
        for j in range(n_per_edge):
            t = j / n_per_edge
            hex_pts.append((1-t)*p1 + t*p2)
    hex_pts = np.array(hex_pts)
    angles = np.arctan2(hex_pts[:,1], hex_pts[:,0])
    circ_pts = np.column_stack([r*np.cos(angles), r*np.sin(angles)])
    return (1-morph_t)*hex_pts + morph_t*circ_pts


def draw_outline(ax, z, morph_t, color="grey", ls="--", alpha=0.5, lw=1.0):
    """Draw a closed outline at height z (hex→circle controlled by morph_t)."""
    pts = outline_points(15, hex_vertex_xy, morph_t, hex_r)
    pts = np.vstack([pts, pts[0]])  # close the loop
    ax.plot(pts[:,0], pts[:,1], np.full(len(pts), z),
            color=color, linestyle=ls, linewidth=lw, alpha=alpha)


def draw_vlines(ax, morph_t, n_lines, alpha=0.35):
    """Draw vertical lines from -s3h to +s3h at evenly-spaced angles."""
    if morph_t < 1e-6:
        # Pure hexagon: vertical lines only at hex vertices
        for vxy in hex_vertex_xy:
            ax.plot([vxy[0],vxy[0]], [vxy[1],vxy[1]], [-s3h, s3h],
                    color="grey", linewidth=0.8, linestyle="--", alpha=alpha)
    else:
        angles = np.linspace(0, 2*np.pi, n_lines, endpoint=False)
        # Build hex radii at these angles for interpolation
        pts_hex = outline_points(15, hex_vertex_xy, 0, hex_r)
        hex_angles = np.arctan2(pts_hex[:,1], pts_hex[:,0])
        for a in angles:
            # Hex radius at this angle: find nearest hex outline point
            r_hex = hex_r  # approximate (all close for regular hex)
            r_circ = hex_r
            rr = (1-morph_t)*r_hex + morph_t*r_circ
            x, y = rr*np.cos(a), rr*np.sin(a)
            ax.plot([x,x], [y,y], [-s3h, s3h],
                    color="grey", linewidth=0.7, linestyle="--", alpha=alpha)


def lerp(a, b, t):
    return (1-t)*a + t*b


def ease(t):
    """Smooth ease in-out."""
    return (1 - np.cos(t * np.pi)) / 2


# =====================================================================
# Render one frame
# =====================================================================

def render_frame(positions, title, subtitle, mode,
                 prism_t=0.0, cyl_t=0.0):
    """
    mode: 'cube' | 'bipyramid' | 'prism_trans' | 'prism' | 'cyl_trans' | 'cylinder'
    prism_t: 0→1 bipyramid→prism transition
    cyl_t:   0→1 hex→circle transition
    """
    fig = plt.figure(figsize=(FIG_W, FIG_H), facecolor="white", dpi=DPI)
    ax = fig.add_subplot(111, projection="3d", facecolor="white")

    # --- wireframe ---
    if mode in ("cube", "bipyramid"):
        for i, j in EDGES:
            ax.plot(*zip(positions[i], positions[j]),
                    color="grey", linewidth=1.0, linestyle="--", alpha=0.5)

    elif mode == "prism_trans":
        t = prism_t
        # Hex ring always visible
        for i, j in HEX_RING:
            ax.plot(*zip(positions[i], positions[j]),
                    color="grey", linewidth=1.0, linestyle="--", alpha=0.5)
        # Lower spokes morph: K→vi  becomes  vertical at vi's (x,y)
        for _, vi in SPOKES_LOWER:
            bp_s, bp_e = positions[0], positions[vi]
            pr_s = np.array([positions[vi][0], positions[vi][1], -s3h])
            pr_e = np.array([positions[vi][0], positions[vi][1],  s3h])
            ax.plot(*zip(lerp(bp_s, pr_s, t), lerp(bp_e, pr_e, t)),
                    color="grey", linewidth=1.0, linestyle="--", alpha=0.5)
        # Upper spokes morph: vi→W  becomes  vertical at vi's (x,y)
        for vi, _ in SPOKES_UPPER:
            bp_s, bp_e = positions[vi], positions[7]
            pr_s = np.array([positions[vi][0], positions[vi][1], -s3h])
            pr_e = np.array([positions[vi][0], positions[vi][1],  s3h])
            ax.plot(*zip(lerp(bp_s, pr_s, t), lerp(bp_e, pr_e, t)),
                    color="grey", linewidth=1.0, linestyle="--", alpha=0.5)
        # Top/bottom hexagonal outlines fade in
        if t > 0.05:
            draw_outline(ax,  s3h, 0, alpha=0.4*t)
            draw_outline(ax, -s3h, 0, alpha=0.4*t)

    elif mode == "prism":
        for i, j in HEX_RING:
            ax.plot(*zip(positions[i], positions[j]),
                    color="grey", linewidth=1.0, linestyle="--", alpha=0.5)
        draw_vlines(ax, 0, 6, alpha=0.4)
        draw_outline(ax,  s3h, 0, alpha=0.4)
        draw_outline(ax, -s3h, 0, alpha=0.4)

    elif mode == "cyl_trans":
        t = cyl_t
        draw_outline(ax,    0, t, alpha=0.5, lw=1.2)
        draw_outline(ax,  s3h, t, alpha=0.4)
        draw_outline(ax, -s3h, t, alpha=0.4)
        n_vl = 6 + int(t * 18)
        draw_vlines(ax, t, n_vl, alpha=0.3)

    elif mode == "cylinder":
        draw_outline(ax,    0, 1.0, alpha=0.5, lw=1.2)
        draw_outline(ax,  s3h, 1.0, alpha=0.4)
        draw_outline(ax, -s3h, 1.0, alpha=0.4)
        # Extra mid-height rings
        for zh in [-s3h/2, s3h/2]:
            draw_outline(ax, zh, 1.0, alpha=0.2, lw=0.7)
        draw_vlines(ax, 1.0, 24, alpha=0.25)
        # HSV dimension labels
        lx, ly = -hex_r - 0.35, -hex_r - 0.35
        ax.plot([lx,lx], [ly,ly], [-s3h, s3h], color="#333", linewidth=1.5)
        ax.text(lx, ly, s3h + 0.08, "Value", fontsize=12, color="#333",
                fontweight="bold", ha="center", va="bottom")
        sa = np.pi / 4
        ax.plot([0, (hex_r+0.15)*np.cos(sa)],
                [0, (hex_r+0.15)*np.sin(sa)],
                [s3h, s3h], color="#CC33AA", linewidth=1.5)
        ax.text((hex_r+0.3)*np.cos(sa), (hex_r+0.3)*np.sin(sa), s3h,
                "Saturation", fontsize=11, color="#CC33AA", fontweight="bold",
                ha="center")
        arc_t = np.linspace(0, 1.7*np.pi, 50)
        arc_r = hex_r + 0.12
        ax.plot(arc_r*np.cos(arc_t), arc_r*np.sin(arc_t),
                np.full(50, s3h), color="#CC3333", linewidth=1.0, alpha=0.6)
        ax.text(arc_r*np.cos(1.7*np.pi) - 0.1,
                arc_r*np.sin(1.7*np.pi) + 0.15, s3h,
                "Hue", fontsize=11, color="#CC3333", fontweight="bold",
                ha="center")

    # --- vertex dots ---
    for i in range(8):
        ax.scatter(*positions[i], c=[V_COLORS[i]], s=300,
                   edgecolors=V_EDGE[i], linewidths=2.0, zorder=10,
                   depthshade=False)
        center = np.mean(positions, axis=0)
        d = positions[i] - center
        d_norm = d / (np.linalg.norm(d) + 1e-8)
        lbl_pos = positions[i] + d_norm * 0.16
        ax.text(*lbl_pos, V_NAMES[i], fontsize=11, color=V_EDGE[i],
                fontweight="bold", zorder=11, ha="center")

    # --- styling ---
    lim = 1.3
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_zlim(-lim, lim)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
    for pane in [ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane]:
        pane.fill = False
        pane.set_edgecolor("#eeeeee")
    for line in [ax.xaxis.line, ax.yaxis.line, ax.zaxis.line]:
        line.set_color("#eeeeee")
    ax.view_init(elev=ELEV, azim=AZIM)

    fig.suptitle(title, fontsize=24, fontweight="bold", color="#222", y=0.96)
    fig.text(0.5, 0.90, subtitle, fontsize=15, color="#555", ha="center",
             fontstyle="italic")

    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    frame = Image.frombytes("RGB", (w, h), fig.canvas.tostring_rgb())
    plt.close(fig)
    return frame


# =====================================================================
# Build animation frames
# =====================================================================
N_TRANS  = 10   # interpolation frames per transition
TRANS_DT = 80   # ms per transition frame

frames   = []
durations = []

def add_hold(pos, title, sub, mode, dur, **kw):
    print(f"  hold: {sub}")
    frames.append(render_frame(pos, title, sub, mode, **kw))
    durations.append(dur)

def add_transition(pos_a, pos_b, title, sub, mode, **kw):
    print(f"  transition: {sub}")
    for i in range(N_TRANS):
        t = ease((i+1) / N_TRANS)
        pos = lerp(pos_a, pos_b, t)
        frames.append(render_frame(pos, title, sub, mode,
                                   prism_t=kw.get("prism_t_fn", lambda _: 0)(t),
                                   cyl_t=kw.get("cyl_t_fn", lambda _: 0)(t)))
        durations.append(TRANS_DT)


TITLE = "Geometric RGB → HSV Transformation"

# Phase 0: Original RGB cube
print("Phase 0: RGB Cube")
add_hold(pos_cube, TITLE,
         "RGB Color Cube", "cube", 3000)

# Transition 0→1: tilt
print("Transition 0→1: tilting")
add_transition(pos_cube, pos_tilt, TITLE,
               "Step 1: Tilt cube, add seams", "cube")

# Phase 1: Tilted cube
print("Phase 1: Tilted")
add_hold(pos_tilt, TITLE,
         "Step 1: Tilt cube (white–black diagonal vertical)", "bipyramid", 3000)

# Transition 1→2: squash
print("Transition 1→2: squashing")
add_transition(pos_tilt, pos_squash, TITLE,
               "Step 2: Squash colors to same plane", "bipyramid")

# Phase 2: Squashed bipyramid
print("Phase 2: Squashed")
add_hold(pos_squash, TITLE,
         "Step 2: Squash colors to same plane", "bipyramid", 3000)

# Transition 2→3: bipyramid → prism
print("Transition 2→3: expanding base")
for i in range(N_TRANS):
    t = ease((i+1) / N_TRANS)
    frames.append(render_frame(pos_prism, TITLE,
                               "Step 3: Expand base",
                               "prism_trans", prism_t=t))
    durations.append(TRANS_DT)

# Phase 3: Hexagonal prism
print("Phase 3: Prism")
add_hold(pos_prism, TITLE,
         "Step 3: Expand base → hexagonal prism", "prism", 3000)

# Transition 3→4: hex prism → cylinder
print("Transition 3→4: smoothing")
for i in range(N_TRANS):
    t = ease((i+1) / N_TRANS)
    frames.append(render_frame(pos_cyl, TITLE,
                               "Step 4: Smooth cylinder",
                               "cyl_trans", cyl_t=t))
    durations.append(TRANS_DT)

# Phase 4: Cylinder (HSV)
print("Phase 4: Cylinder")
add_hold(pos_cyl, TITLE,
         "Step 4: Smooth cylinder → HSV color space", "cylinder", 4000)

# --- Save ---
target_size = frames[0].size
frames = [f.resize(target_size, Image.LANCZOS) if f.size != target_size else f
          for f in frames]

out_path = os.path.join(out_dir, "rgb_to_hsv_geometric.gif")
frames[0].save(out_path, save_all=True, append_images=frames[1:],
               duration=durations, loop=0)
print(f"\nGIF saved to: {out_path}")
print(f"Frames: {len(frames)}, size: {target_size}")
