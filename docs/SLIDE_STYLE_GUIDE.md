# Slide Style Guide

Style conventions for all slide-generation scripts in this course.
This file is the single source of truth — when converting these scripts
into a reusable Python library, read defaults from here.

---

## Layout & Dimensions

| Property | Value | Notes |
|---|---|---|
| **Aspect ratio** | 16:9 | Standard for PowerPoint / Google Slides |
| **Figure size** | `(16, 9)` inches | Matplotlib `figsize` |
| **DPI** | 150 | Gives 2400 × 1350 px output — crisp on 1080p projectors |
| **Output format (static)** | PNG | For title / intro slides |
| **Output format (animated)** | GIF | For any slide with step-by-step reveals or motion |

## GIF Behaviour

| Property | Value | Notes |
|---|---|---|
| **Loop** | `loop=1` | Play once, then stop (no restart) |
| **Last-frame hold** | 60 000 ms (60 s) | Keeps final frame visible while lecturing |
| **Frame duration (animation)** | 500 ms | Slow enough to follow during a lecture |
| **Frame duration (hold)** | 800 ms | Used for intermediate pauses between phases |

## Colours

| Token | Hex | Usage |
|---|---|---|
| `BG` | `#FFFFFF` (white) | Figure and slide background — always white |
| `TEXT` | `#222222` | Primary text (titles, body) |
| `SUB` | `#555555` | Subtitles, annotations, secondary labels |
| `ACCENT` | `#3498DB` | Primary accent — headings, panel borders, vector colour 1 |
| `ACCENT2` | `#E74C3C` | Secondary accent — contrasting highlights, vector colour 2 |
| `GREEN` | `#27AE60` | Positive / correct / result colour |
| `ORANGE` | `#F39C12` | Warnings, intermediate steps, scalars |
| `PURPLE` | `#9B59B6` | Tertiary accent — magnitude, special callouts |
| `PANEL_BG` | `#F8F9FA` | Light grey fill for info-panel boxes |
| `GRID_COLOR` | `#CCCCCC` | Plot grid lines (dashed, thin) |

## Typography

| Element | Size | Weight | Colour |
|---|---|---|---|
| Slide title | 30–32 pt | Bold | `TEXT` |
| Subtitle | 14–17 pt | Normal / Italic | `SUB` |
| Panel heading | 17–20 pt | Bold | `ACCENT` |
| Body text | 12–15 pt | Normal | `TEXT` or `SUB` |
| Math / monospace | 15–22 pt | Bold | Varies by context |
| Axis labels | 12–14 pt | Normal | `SUB` |

- Prefer `fontfamily="sans-serif"` for body text.
- Use `fontfamily="monospace"` for plain numbers and code.
- Use Unicode symbols (`√`, `×`, `²`, `⃗`) instead of LaTeX
  `\begin{bmatrix}` — matplotlib's mathtext does not support all
  LaTeX environments.

### Subscripts & Variable Names

- **Always use matplotlib mathtext** for subscripted variables:
  `r"$x_1$"`, `r"$x_2$"`, `r"$w_1 x_1 + w_2 x_2$"`.
- **Never use Unicode subscript characters** (`x₁`, `x₂`) for
  displayed equations or table headers — they render as tiny
  same-baseline glyphs, not true subscripts, and look squished
  in most fonts.
- Unicode subscripts (`₁`, `₂`) are acceptable only inside
  inline annotation strings where mathtext would be awkward
  (e.g. `"slot 1"` labels).

## Slide Structure

Each slide follows a two-panel layout:

```
┌─────────────────────────────────────────────────┐
│                  Title (centred)                 │
│               Subtitle (centred)                │
├──────────────┬──────────────────────────────────┤
│              │                                  │
│  Info panel  │         Animated area            │
│  (static     │    (GIF phases appear here)      │
│   text)      │                                  │
│              │                                  │
├──────────────┴──────────────────────────────────┤
│              Bottom bar (optional)              │
└─────────────────────────────────────────────────┘
```

- **Info panel** — left ~30 % of the figure, light background
  (`PANEL_BG`), rounded border (`ACCENT`). Contains static
  explanatory text that never changes across GIF frames.
- **Animated area** — right ~65 % of the figure. Content builds up
  phase-by-phase; each phase fades in via alpha ramp.
- **Bottom bar** — optional; used for progress labels or "next" hints.

## Avoiding Overlapping Text & Elements

Overlapping content is the most common visual bug. Follow these rules:

### Use `fig.text()` over sub-axes for text-only regions

- When the right-hand (algebra) side of a slide contains only text
  and symbols — **not** a Cartesian plot — use `fig.text()` with
  figure-level coordinates instead of creating a separate `Axes`.
- Axes with `ylim(0, 10)` coordinate spaces make it easy for
  `_draw_col_vector()` brackets and text to extend beyond the axes
  boundary and overlap neighbouring rows.

### Keep column vectors small in dense layouts

- In summary / multi-row slides, prefer inline text notation
  (`[4, 3]`) over rendered column vectors with brackets.
- If column vectors are needed, use small `fontsize` (11–14),
  tight `row_gap` (0.5–0.7), and small `bracket_width` (0.12–0.15).

### Leave vertical gaps between rows

- When stacking multiple content rows (e.g. a checkpoint slide),
  define explicit `row_tops` in figure coordinates and leave at
  least **0.02** figure-units of padding between rows.
- A safe row height is **0.17** with **0.04** gap.

### Don't overlay axes on top of each other

- Avoid creating a second `fig.add_axes()` at the same position to
  "cover" previous content with a white rectangle. This causes
  z-order issues and partial transparency artefacts.
- Instead, gate content behind `if phase_name in phases_done` checks
  so earlier content simply isn't drawn once a later phase takes over.

### Test at full resolution

- Always generate and visually inspect the output GIF at the actual
  `DPI=150` / `FIG_SIZE=(16, 9)` resolution before considering a
  slide done. Overlap may not be visible in reduced previews.

## Spacing & White Space

Slides should feel open and easy to read, never cramped. White space
is a feature, not wasted area. Follow these guidelines:

### Plan the vertical layout first

- Before placing elements, identify the usable vertical range
  (typically `0.08`–`0.85` in figure coordinates, between the
  title/subtitle and the bottom bar).
- Count the elements that need to stack vertically and divide the
  available space evenly. Don't cluster elements near the top and
  leave the bottom half empty.

### Minimum gaps between stacked elements

| Between … | Minimum gap (figure coords) |
|---|---|
| Section label → its box/content | **0.02** |
| Box bottom → next label or element | **0.04** |
| Stacked content rows | **0.04** |
| Last content element → bottom bar | **0.04** |

These are minimums — prefer **larger** gaps when space allows.

### Spread, don't cluster

- If a slide has three vertical elements (e.g. equation A → arrow →
  equation B) and 0.30 figure-units of vertical space, don't pack
  them into the top 0.15 and leave 0.15 blank. Instead, distribute
  them across the full 0.30 so each gap is roughly equal.
- A simple approach: define `top` and `bottom` bounds, then space
  N elements at `top - i * (top - bottom) / (N - 1)`.

### Horizontal breathing room

- Text and boxes should never touch the figure edge. Keep at least
  **0.02** figure-units of horizontal margin on each side.
- Inside a two-panel layout, leave a **0.03–0.05** gap between the
  info panel's right edge and the animated area's left edge.
- Table columns should have enough width that numbers don't crowd
  each other — a minimum column width of **0.08** figure-units for
  single- or double-digit numbers.

### Font size vs. available space

- Don't use large fonts (20+ pt) in tight spaces. If elements are
  close together, reduce font size before reducing spacing.
- A good heuristic: each line of text at 14 pt needs roughly
  **0.03** figure-units of vertical space; at 20 pt it needs
  **0.045**.

### Prefer fewer, larger elements over many small ones

- If content doesn't fit comfortably on one slide, split it into
  two slides rather than shrinking everything to fit.
- A slide with 3–5 well-spaced elements is more effective than
  one with 8–10 cramped elements.

## File Naming

```
<topic>_slide<number>_<short_name>.<ext>

Examples:
  perceptron_slide01_neuron.png
  perceptron_slide02b_activation.gif
  eigen_03_shear.gif
```

## Output Directory

All generated files are saved to `demo_photos/` relative to the
script's own directory.

---

*Update this file whenever a new convention is established.*
