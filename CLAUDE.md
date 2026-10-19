# CV Course — Claude Context

## What This Is
Course materials for **"Computer Vision & Remote Sensing" (Spring 2025)** at Hampden-Sydney College, taught by Sean Gleason. Also contains early prep for a **Prompt Engineering** course.

## Directory Layout

```
cv_course/
├── Lectures/           # PowerPoint lecture decks (.pptx), Lectures 1–11
├── scripts/            # ~80 Python scripts that generate slide PNGs/GIFs
├── demo_photos/        # ~248 output images/GIFs produced by scripts
├── notebooks/          # Jupyter labs (Camera Basics, Edges/Features, ML Concepts, Segmentation)
├── Midterm/            # Oral exam questions, rubrics, study guide, presentation guide
├── Final Project/      # Final grades discussion
├── PDF Readings/       # Szeliski textbook, KNN paper, other PDFs
├── docs/               # SLIDE_STYLE_GUIDE.md, course PDF, misc
└── prompt_engineering_course_description.txt
```

## Slide-Generation Scripts

All scripts live in `scripts/` and output to `scripts/demo_photos/` (some also reference `demo_photos/` at repo root).

### Common Pattern
Every script follows roughly the same structure:
1. Matplotlib figure at `figsize=(16, 9)`, `dpi=150` → 2400×1350 px
2. Phase-based animation: frames accumulate via `phases_done` set
3. Saved as PNG (static) or GIF (animated, `loop=1`, 60s last-frame hold)

### Style Guide
Full spec in `docs/SLIDE_STYLE_GUIDE.md`. Key values:
- **Colors**: BG `#FFFFFF`, TEXT `#222222`, SUB `#555555`, ACCENT `#3498DB`, ACCENT2 `#E74C3C`, GREEN `#27AE60`, ORANGE `#F39C12`, PURPLE `#9B59B6`, PANEL_BG `#F8F9FA`
- **Layout**: 16:9, two-panel (left info ~30%, right animated ~65%), optional bottom bar
- **Typography**: Title 30-32pt bold, subtitle 14-17pt, body 12-15pt, sans-serif default, mathtext for subscripts (never Unicode subscripts in equations)
- **GIF**: `loop=1`, last frame 60000ms hold, animation frames 500ms, hold frames 800ms
- **Naming**: `<topic>_slide<NN>_<short_name>.<ext>`

### Topics Covered by Scripts (grouped by lecture area)
- **Image basics**: pixel intensity, color tensors, RGB/HSV, 3D surfaces
- **Filtering**: box blur, Gaussian blur, sharpening, kernels, noise reduction, resizing
- **Edges**: Sobel, Canny (full pipeline), Laplacian, DoG, edge comparison, derivatives
- **Features**: Harris corners, feature descriptors, NMS, RANSAC, homography, matching
- **Morphology**: morphological ops
- **ML Concepts**: KNN, PCA (intro/covariance/eigenvectors/matrix), SVM, decision trees, random forests, XGBoost, curse of dimensionality, parametric vs non-parametric
- **Neural Networks**: perceptron, NN basics, forward pass, backprop, learning rate, batch size, cost landscape, softmax, CNN, FC problem
- **High-level CV**: object detection, detection metrics, segmentation, video understanding, cross-modal, pose/shape
- **Linear Algebra**: matrix-vector intro, eigen concepts, transforms

## Notebooks
- `Camera_Basics_Lab_DeepMapping.ipynb` — camera/lens fundamentals
- `Edges_Features_Corners_Lab_DeepMapping.ipynb` — edge detection, feature matching
- `ML_Concepts_Lab_KNN_PCA_SVM_DeepMapping.ipynb` — classical ML for CV
- `Segmentation_Lab_DeepMapping.ipynb` — image segmentation

## Key Conventions
- Scripts use `PIL`, `numpy`, `matplotlib` (and occasionally `cv2`, `scipy`)
- Output directory: `demo_photos/` relative to the script
- See memory for additional slide anti-patterns (label overlap, declutter on phase transitions, etc.)
