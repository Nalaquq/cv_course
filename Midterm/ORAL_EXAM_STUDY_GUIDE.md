# Deep Vision & Mapping — Oral Exam Study Guide
**Spring 2025 | Computer Vision & Remote Sensing**

> This guide covers the key concepts, vocabulary, and ideas from the course. For each topic, references to the relevant lecture slides and demo images are provided so you can revisit the material. The oral exam will ask you to **define, explain, and connect** these concepts — not just recite definitions.

---

## Table of Contents
1. [Philosophy of Vision & Perception](#1-philosophy-of-vision--perception)
2. [Human Vision Systems](#2-human-vision-systems)
3. [Color & Light](#3-color--light)
4. [Camera Basics & Projection](#4-camera-basics--projection)
5. [Image Representation](#5-image-representation)
6. [Image Filtering & Kernels](#6-image-filtering--kernels)
7. [Edge Detection](#7-edge-detection)
8. [Features, Corners & Matching](#8-features-corners--matching)
9. [High-Level Computer Vision](#9-high-level-computer-vision)
10. [Machine Learning: Perceptron & K-NN](#10-machine-learning-perceptron--k-nn)
11. [Machine Learning: PCA & SVMs](#11-machine-learning-pca--svms)
12. [3D Reconstruction & Deep Mapping](#12-3d-reconstruction--deep-mapping)

---

## 1. Philosophy of Vision & Perception

*Reference: Lecture 1 — The Phenomenology of Perception; Lecture 2 — Vision; Lecture 3 — The Cyborg's Dilemma*
*Reading: Nagel, "What Is It Like to Be a Bat?" (1974)*

### Core Vocabulary

**Qualia**
: The subjective, first-person character of an experience — what it *feels like* to see red, hear music, or feel pain. Qualia are private and cannot be fully communicated in objective language. (Nagel, pg. 436; Lect. 1, Slide 5)

**Phenomenology**
: The philosophical study of the structure of subjective, first-person conscious experience. Associated with Merleau-Ponty. (Nagel, pg. 437; Lect. 1, Slide 5)

**Reductionism**
: The view that all mental phenomena (including qualia and consciousness) can be fully explained by and reduced to physical, objective processes in the brain. (Nagel, pg. 435; Lect. 1, Slide 5)

**Physicalism**
: The metaphysical position that everything — including the mind — is ultimately physical. A form of reductionism. (Lect. 1, Slide 5)

**Mind/Body Dualism**
: The view that the mind and the body are fundamentally different kinds of things (e.g., Descartes). Contrast with physicalism. (Lect. 1, Slide 5)

**Nagel's Argument ("What Is It Like to Be a Bat?")**
: Nagel argues that even if we knew everything physical about how a bat echolocates, we could never know what it is *like* to experience the world that way. This is used to challenge reductionism: objective facts alone cannot capture subjective experience. (Lect. 1, Slides 13–15, 27)

### Presence & The Cyborg's Dilemma

**The Cyborg's Dilemma**
: Experiences of "being there" depend on the type, quality, and integration of sensory feedback. When that sensory input is mediated by technology (cameras, VR headsets, drones), what kind of presence is possible? (Lect. 3, Slide 36)

**Physical Presence (Telepresence)**
: The sense of "I am there." Strongest when there is a 1-to-1 ratio between motoric commands and resulting action; involves proprioceptive and haptic feedback. (Goertz, 1982; Minsky, 1980; Lect. 3, Slides 38–39)

**Self Presence**
: Not "I am there," but "this is me." A sense of body ownership — can be extended to non-organic entities through VR. (Biocca, 1997; Lect. 3, Slide 40)

**Social Presence**
: The sense that other minds are present in a mediated environment. (Lee 2004a; Lect. 3, Slide 37)

**Embodied Cognition**
: The theory that cognition is shaped by having a body and sensorimotor capacities, not just by abstract computation. (Varela et al., 1991; Dreyfus, 1972; Lect. 3, Slide 41)

**Body Image / Body Schema**
: A representation of one's own body in space — its location, affordances, and potential for action. Not static; can be extended (e.g., Rubber Hand Illusion, VR avatars). (Biocca, 1997; Lect. 3, Slides 44–46)

**Progressive Embodiment**
: Biocca's (1997) thesis that as VR systems improve, the body increasingly accepts virtual extensions as part of itself. (Lect. 3, Slide 49)

**Optic Ataxia vs. Agnosia (Patient DF)**
: Two dissociations showing the dorsal ("where/how") and ventral ("what") visual streams are distinct. Optic ataxia: can perceive objects but cannot act on them correctly. Agnosia (Patient DF): cannot consciously perceive shape/size, but motor actions toward objects are fine. (Goodale, 2008; Lect. 3, Slides 53–54)

> **Exam Tip:** Be prepared to explain how the bat thought experiment challenges both reductionism and AI claims about machine vision. Be able to connect qualia to discussions of drones, VR, and telepresence.

---

## 2. Human Vision Systems

*Reference: Lecture 2 — Vision; Lecture 3 — The Cyborg's Dilemma*
*Reading: "Light & The Eye" (handprint.com); Ancient Secrets of Computer Vision (Redmon, 2016)*

### Eye Anatomy & Evolution

**Eyespots**
: The earliest form of photoreception — photoreceptive proteins embedded directly in muscle tissue. No nerves or brain. Only detect ambient light levels (no acuity). Found in Euglena, snails. (Lect. 2, Slides 40–42)

**Pit Eyes**
: An evolutionary step up — photosensitive cells in a pit that block some light directions, giving rudimentary spatial acuity. Very common (28 of 33 animal phyla); found in flatworms. (Lect. 2, Slides 43–44)

**Complex Eyes (Image-Forming Eyes)**
: High-acuity eyes capable of perceiving shapes and objects. Evolved in only 6 of 33 phyla but found in 96% of known species. More than 10 distinct mechanisms; all cameras are based on these principles. (Lect. 2, Slides 45, 50)

**Acuity**
: The spatial resolution of a vision system — how fine a detail it can distinguish.

**Rods**
: ~120 million photoreceptors in the human retina. Sensitive to single photons; operate in low-light conditions; monochrome (no color); slow response; saturate in bright light; take ~7 minutes to fully dark-adapt. (Lect. 2, Slide 56; Lect. 4, Slide 32)

**Cones**
: ~6 million photoreceptors; require many photons; fast response; responsible for color and fine-detail vision; mostly concentrated in the fovea. Three types: S (short/blue, ~445 nm), M (medium/green, ~540 nm), L (long/greenish-yellow, ~565 nm). (Lect. 2, Slide 57; Lect. 4, Slide 32)

**Fovea**
: A 1.5 mm region at the center of the retina densely packed with cones (200,000 cones/mm²). Responsible for highest visual acuity. You move your eyes so that the region of interest falls on the fovea. (Lect. 2, Slide 58)

**Peripheral Vision**
: Rod-dominated; low acuity; poor color discrimination; effective at night and for motion detection. (Lect. 2, Slide 59)

**Fixational Eye Movement**
: Because photoreceptors adapt to constant stimuli, the eye continually makes small movements: *microsaccades* (short jumps), *ocular drift* (slow constant movement), *microtremors* (tiny vibrations). This keeps the retinal image changing to prevent adaptation. (Lect. 2, Slide 61)

**The Visual Cortex and Brains**
: As eyes became more complex, visual cortices expanded alongside them — suggesting brains coevolved with sensors. Some animals (jellyfish) have visual input but no brain. (Lect. 2, Slide 62)

> **Exam Tip:** Know the rod vs. cone tradeoffs. Be able to explain why peripheral vision is bad at color but good at night. Connect the evolution of the eye to how cameras were designed.

---

## 3. Color & Light

*Reference: Lecture 4 — Color; Lecture 5 — Camera Basics*
*Reading: "Color Vision" (handprint.com)*

### Physics of Light

**Incident Light**
: The light that falls on a surface. Its spectral composition affects the perceived color of every object in the scene. (Lect. 4, Slides 18–19)

**Albedo**
: The proportion of incident light reflected by a surface. A white surface has high albedo; a black surface has near-zero albedo. Critical in remote sensing for interpreting satellite and aerial imagery. (Lect. 4, Slide 24)

**Snell's Law**
: Describes how light bends (refracts) when passing between media of different densities. Governs how lenses work. (Lect. 4, Slide 20)

**Dispersion**
: The separation of white light into component wavelengths (colors) as it passes through a prism — caused by different wavelengths refracting at slightly different angles. (Lect. 4, Slide 22)

**Metamers**
: Two physically different mixtures of wavelengths that produce the *same* perceived color. Explains why RGB screens can simulate millions of colors with just three primaries — they fool the eye. (Lect. 4, Slide 29; Lect. 5, Slide 6)

### Human Color Perception

**Trichromacy**
: Human color vision depends on three cone types (S, M, L). All perceived colors arise from the *combination* of responses across these three channels — millions of colors from three receptors. (Lect. 4, Slide 39)

**CIE Diagram (1931)**
: A mathematical model of human color perception. Maps all colors perceivable by a "standard observer" into a 2D chromaticity diagram. Provides the theoretical foundation for all modern color spaces. (Lect. 4, Slide 41; Lect. 5, Slide 9)

**Grassmann's Laws**
: The rules of linear color mixing — color is additive and linear. Foundation for all colorimetry and digital color spaces. (Lect. 4/5, Color Spaces slides)

### Color Spaces

**RGB**
: Additive color space used by screens and cameras. Each pixel is described by three values: Red (0–255), Green (0–255), Blue (0–255). sRGB is gamma-compressed (non-linear) to match human perception of brightness. Not every real-world color can be represented. (Lect. 5, Slide 11; `demo_photos/color_tensor_slide.png`, `rgb_vs_hsv_slide.png`)

**HSV (Hue, Saturation, Value)**
: A perceptually intuitive color space. *Hue* = which color; *Saturation* = how vivid/pure the color; *Value* = how bright. Useful for color-based filtering, image augmentation, and robotics. (Lect. 5, Slides 50–55; `demo_photos/rgb_vs_hsv_slide.png`, `rgb_to_hsv_geometric.gif`)

**Additive vs. Subtractive Color**
: Additive (RGB): combining lights. Subtractive (CMYK): combining pigments/inks. Screens use additive; printers use subtractive. (Lect. 4, Slide 45)

**Color Tensor**
: A color image is a 3D array (tensor) with dimensions Height × Width × Channels (e.g., H × W × 3 for RGB). This data structure is fundamental to all deep learning on images. (Lect. 5, Slide 54; `demo_photos/color_tensor_slide.png`)

> **Exam Tip:** Know why metamers matter for machine vision (cameras don't see colors the same way eyes do). Be able to explain when you'd use HSV instead of RGB and why.

---

## 4. Camera Basics & Projection

*Reference: Lecture 5 — Camera Basics; Lecture 7 — Mid and High Level CV*
*See also: `docs/Lecture 5_ Camera Basics.jpg`; `demo_photos/camera_projection_slide.png`*

### Pinhole Camera Model

**Pinhole Camera**
: The simplest camera model — a light-tight box with a small hole. Each point in the scene maps to exactly one point on the image plane. No lens needed; infinite depth of field; very little light passes through. (Lect. 5, Slide 16; `demo_photos/aperture_dof_diagram.png`)

**Camera Obscura**
: The historical precursor to the modern camera. A dark room (or box) with a pinhole that projects an inverted image of the outside world onto the opposite wall. (Lect. 5, Slide 17)

**Retinal Projection**
: The biological equivalent of the pinhole camera. The eye's lens focuses light onto the retina, producing an inverted image that the brain flips. (Lect. 5, Slide 15)

### Aperture, Lens & Depth

**Aperture (F-Stop)**
: The size of the opening that lets light into the camera. Larger aperture (smaller f-number) = more light, shallower depth of field. Smaller aperture = less light, greater depth of field; at very small apertures, diffraction softens the image. (Lect. 5, Slides 19–21)

**Focal Length**
: The distance between the lens and the image plane when focused at infinity. Short focal length = wide field of view (wide-angle). Long focal length = narrow field of view (telephoto). (Lect. 5, Slides 29–30)

**Depth of Field (DoF)**
: The range of distances that appear acceptably sharp in an image. Controlled by aperture: wide aperture → shallow DoF (background blur); narrow aperture → deep DoF (everything sharp). (Lect. 5, Slides 26–28; `demo_photos/aperture_dof_diagram.png`)

**Bokeh**
: The aesthetic quality of the out-of-focus blur in a photograph. Created by a wide aperture. (Lect. 5, Slide 28)

**Lens (vs. Pinhole)**
: A lens focuses parallel rays onto a single focal point at distance *f* (the focal length). Allows much more light than a pinhole while maintaining focus. Lenses are typically spherical (easier to manufacture). (Lect. 5, Slide 23)

### Projection Geometry

**Homogeneous Coordinates**
: A mathematical convention that adds a third coordinate to 2D points (x, y → [x, y, 1]) so that projective transformations (including perspective projection) can be expressed as matrix multiplications. (Lect. 7, Slide 41; `demo_photos/transform_projective_slide.png`)

**Homography**
: A 3×3 matrix that describes the mapping between two planar views of the same scene (e.g., taken from different camera angles). Foundation for image stitching, mosaics, and orthophotos. (Lect. 7, Slide 42; `demo_photos/homography_explainer_slides` series)

**Image Transforms**
: Geometric operations on images:
- *Translation* — shift
- *Euclidean* — translation + rotation
- *Similarity* — translation + rotation + uniform scale
- *Affine* — translation + rotation + scale + shear (parallel lines preserved)
- *Projective* — most general; perspective effects

(`demo_photos/transform_translation_slide.png` through `transform_projective_slide.png`)

> **Exam Tip:** Be able to explain what a homography is and where it is used in the course (e.g., UAV orthomosiacs). Know the tradeoff between aperture size and image quality.

---

## 5. Image Representation

*Reference: Lecture 7; Lecture 8; `demo_photos/pixel_intensity_indexing_slide.png`*

**Pixel**
: The smallest discrete unit of a digital image. Its value represents intensity (grayscale) or a color triplet (RGB). The word combines "picture element." (Lect. 7; `demo_photos/pixel_intensity_indexing_slide.png`)

**Image as a Matrix**
: A grayscale image is a 2D matrix of integers (typically 0–255). A color image is a 3D tensor of shape H × W × 3. (Lect. 5, Slide 54; `demo_photos/color_tensor_slide.png`)

**Pixel Indexing**
: Images are indexed [row, column] — top-left is [0, 0]. Row index increases downward; column increases rightward. (demo_photos/pixel_intensity_indexing_slide.png`)

**Intensity**
: The brightness value of a pixel. In an 8-bit image, ranges from 0 (black) to 255 (white).

**Resizing / Interpolation**
: Changing image dimensions requires re-sampling. Methods include nearest-neighbor (fast, blocky), bilinear, and bicubic interpolation (smoother). (`demo_photos/resizing_algorithms_slide.png`)

---

## 6. Image Filtering & Kernels

*Reference: Lecture 7 — Mid and High Level CV*
*See: `demo_photos/common_kernels_slide.png`, `box_blur_slide.png`, `blur_comparison.gif`*

**Filtering**
: The process of forming a new image whose pixel values are derived from a local neighborhood of the original. Used for noise reduction, blurring, sharpening, and edge detection — and is the core operation in Convolutional Neural Networks. (Lect. 7, Slide 3)

**Convolution Kernel**
: A small matrix (e.g., 3×3) that slides over an image. At each position, the kernel values are multiplied element-wise with the underlying pixel values, and the results are summed to produce the output pixel. The choice of kernel determines the effect. (Lect. 7, Slides 5–6; `demo_photos/common_kernels_slide.png`)

**Box Blur (Mean Filter)**
: A kernel where all values are equal (e.g., a 3×3 kernel of all 1/9). Replaces each pixel with the average of its neighbors. Fast but produces a slightly blocky blur. (`demo_photos/box_blur_slide.png`, `box_blur_demo.gif`)

**Gaussian Blur**
: A blur kernel that weights central pixels more heavily using a Gaussian (bell-curve) distribution. Produces smoother, more natural-looking blur. Standard preprocessing step before edge detection. (`demo_photos/blur_comparison.gif`)

**Sharpening Filter**
: A kernel that enhances edges and fine details by subtracting a blurred version of the image from the original. (`demo_photos/sharpen_filter_demo.gif`)

**Why Blur Before Edge Detection?**
: Noise in images creates spurious intensity differences that look like edges. Blurring first reduces noise so that only true edges (large, real intensity changes) remain.

**Associativity of Convolution**
: Applying two kernels in sequence (e.g., blur then edge detect) is equivalent to applying their combined kernel in a single pass. Computationally efficient. (`demo_photos/kernel_associative_slide.png`)

---

## 7. Edge Detection

*Reference: Lecture 7; demo_photos sobel/canny/laplacian series*

**Edge**
: A location in an image where intensity changes sharply — typically corresponding to object boundaries, depth discontinuities, or changes in surface orientation. Formally: edges are places where the image derivative is large. (Lect. 7, Slides 10–14)

**Image Derivative / Gradient**
: The rate of change of pixel intensity. A large gradient magnitude = a strong edge. The gradient also has a direction (perpendicular to the edge). (Lect. 7, Slide 14; `demo_photos/derivatives_explainer_slide.png`)

**Sobel Operator**
: A pair of 3×3 kernels that approximate the image gradient in the horizontal (Gx) and vertical (Gy) directions. The gradient magnitude is √(Gx² + Gy²). Sensitive to noise. (`demo_photos/sobel_edge_detection.gif`, `demo_photos/edge_gradient_slide.png`)

**Laplacian**
: A second-derivative edge detector. Finds edges at zero-crossings. The Laplacian of Gaussian (LoG) smooths first to reduce noise. (`demo_photos/laplacian_edge.gif`)

**Difference of Gaussians (DoG)**
: Approximates the Laplacian of Gaussian by subtracting two blurred versions of the image (blurred with different sigma values). Cheaper to compute. (`demo_photos/dog_edge_detection.gif`)

### The Canny Edge Detector

The gold-standard multi-step edge detection algorithm. (`demo_photos/canny_edge_detection.gif` and step GIFs)

| Step | Description | Demo |
|------|-------------|------|
| 1. Gaussian Blur | Remove noise | `canny_step1_blur.gif` |
| 2. Gradient | Compute Sobel gradients (magnitude & direction) | `canny_step2_gradient.gif` |
| 3. Gradient Magnitude | Combined magnitude image | `canny_step3_magnitude.gif` |
| 4. Non-Maximum Suppression (NMS) | Thin edges to single-pixel width | `canny_step4_nms.gif` |
| 5. Thresholding | Separate strong/weak/non edges | `canny_step5_threshold.gif` |
| 6. Hysteresis | Keep weak edges connected to strong edges | `canny_step6_hysteresis.gif` |

**Non-Maximum Suppression (NMS)**
: In the context of edge detection: along the gradient direction, keep a pixel only if it has the highest gradient magnitude among its neighbors. Thins wide edge responses into single-pixel-wide edges. (Also used in object detection to eliminate duplicate bounding boxes.) (`demo_photos/nms_slide*` series)

> **Exam Tip:** Walk through each step of Canny from memory. Explain *why* each step is needed.

---

## 8. Features, Corners & Matching

*Reference: Lecture 7; demo_photos harris/features/ransac/homography series*

**Feature / Interest Point**
: A distinctive, repeatable location in an image — a point that can be reliably found again across different views, scales, or lighting conditions. Good features are at corners and textured regions, not on flat surfaces or simple edges. (`demo_photos/cv_levels_slide.png`, `demo_photos/features_slide*.png`)

**Why Corners?**
: On a flat region, the image patch looks the same if you shift in any direction — not distinctive. On an edge, the patch looks the same along the edge direction. At a **corner**, the patch changes in all directions — it is uniquely locatable. (`demo_photos/corner_slide*` series)

### Harris Corner Detector

Works by analyzing the **structure tensor** (second moment matrix) of local image gradients. (`demo_photos/harris_explainer_slides` series, `harris_gradient_slide.png`, `harris_matching_gif.gif`)

- **Flat region**: both eigenvalues small
- **Edge**: one eigenvalue large, one small
- **Corner**: both eigenvalues large → Harris responds strongly

**Limitations of Harris**: Not scale-invariant (a corner at one scale may be an edge at another). (`demo_photos/harris_limitations_slide.png`)

### Feature Descriptors

A descriptor encodes the appearance of the region around an interest point as a compact vector so that matching across images is possible.

**HOG (Histogram of Oriented Gradients)**
: Divides the patch into cells; counts the distribution of gradient directions in each cell. Robust to small illumination changes. Used in pedestrian detection (Dalal & Triggs, 2005). (`demo_photos/descriptor_hog_demo.gif`)

**SIFT (Scale-Invariant Feature Transform)**
: Uses DoG for detection; builds a 128-dimensional descriptor from gradient orientations. Scale and rotation invariant. (`demo_photos/descriptor_sift_demo.gif`)

**ORB (Oriented FAST and Rotated BRIEF)**
: Fast binary descriptor; suitable for real-time applications. (`demo_photos/descriptor_orb_demo.gif`)

### RANSAC

**RANSAC (Random Sample Consensus)**
: An algorithm for robustly fitting a model to data that contains outliers. Repeatedly: (1) randomly sample the minimum number of points needed to fit the model, (2) count how many total points are consistent (inliers), (3) keep the best fit. Used to estimate homographies from matched features when some matches are incorrect. (`demo_photos/ransac_slide*` series)

> **Exam Tip:** Be able to explain why RANSAC is needed — what happens if you naively use all matched feature points to estimate a homography?

---

## 9. High-Level Computer Vision

*Reference: Lecture 7 — Mid and High Level CV*
*See: `demo_photos/object_detection_slide.png`, `demo_photos/segmentation_slide.png`*

**Object Detection**
: Locating and classifying objects in an image, typically by producing bounding boxes and class labels. Contrasted with image classification (whole image label) and segmentation (pixel-level label). (`demo_photos/object_detection_landscape.png`)

**Segmentation**
: Assigning a class label to every pixel in an image. *Semantic segmentation*: every pixel gets a class. *Instance segmentation*: distinguishes individual object instances. (`demo_photos/segmentation_slide.png`, `buoy_segmented.jpg`)

**SAM (Segment Anything Model)**
: Zero-shot segmentation model from Meta (2023). Can segment any object given a prompt (point, box, or text) with no task-specific training. (Lect. 7, Slide 76)

**Zero-Shot Learning**
: A model that can generalize to categories or tasks it was not explicitly trained on, using learned representations from related tasks.

**Domain Randomization**
: A training strategy for object detectors where the background, lighting, and context of training images are randomized to improve robustness and generalization. Used in the Nunalleq artifact detection project. (Lect. 7, Slide 71)

**Pose Detection**
: Estimating the position of body keypoints (joints, etc.) in an image. (Lect. 7, Slide 78; `demo_photos/pose_shape_slide.png`)

**Video Understanding**
: Analyzing sequences of frames to understand motion, actions, and temporal context. (Lect. 7, Slide 77; `demo_photos/video_understanding_slide.png`)

**CV Levels**
: Computer vision is often described at three levels:
- *Low level*: pixels, filtering, edges
- *Mid level*: features, corners, correspondences, geometry
- *High level*: objects, scenes, semantic understanding, 3D structure

(`demo_photos/cv_levels_slide.png`)

---

## 10. Machine Learning: Perceptron & K-NN

*Reference: Lecture 8 — Machine Learning Pt. 1*
*See: `demo_photos/perceptron_slide*` series, `demo_photos/cod_slide*` series*

### The Perceptron

**Perceptron**
: The simplest neural network unit, inspired by a biological neuron. Takes a weighted sum of inputs plus a bias, passes it through an activation function, and produces a binary output. Forms the building block of all neural networks. (`demo_photos/perceptron_slide01_neuron.png`)

**Weights & Bias**
: *Weights* determine how much each input feature contributes to the output. *Bias* shifts the decision boundary. Both are learned during training. (`demo_photos/perceptron_slide02_weights_bias.png`)

**Dot Product**
: The operation at the heart of the perceptron: multiply corresponding elements of two vectors and sum. Geometrically, it measures how aligned two vectors are. (`demo_photos/perceptron_slide03_dot_product_intro.gif`)

**Vectors**
: Ordered lists of numbers. In ML, data points (e.g., pixels) are represented as vectors. Length (magnitude) is computed via the Pythagorean theorem: ||v|| = √(v₁² + v₂² + ... + vₙ²). (`demo_photos/perceptron_slide02d_vectors_as_arrays.gif`)

**Unit Vector**
: A vector scaled to have magnitude 1. Used to represent direction alone. (`demo_photos/perceptron_slide02f_unit_vectors.gif`)

**Hyperplane**
: In N dimensions, a hyperplane is an (N−1)-dimensional subspace that divides the space into two halves. A perceptron learns a hyperplane as its decision boundary. (`demo_photos/perceptron_slide04_hyperplane.gif`)

**XOR Limitation**
: A single perceptron cannot solve the XOR problem — it is not linearly separable. This limitation drove the development of multi-layer networks. (`demo_photos/perceptron_slide07_xor_limitation.gif`)

**Image as Numbers**
: A digital image can be flattened into a single vector (e.g., a 28×28 image becomes a 784-element vector). This is the input to early ML classifiers. (`demo_photos/perceptron_slide08_image_is_numbers.gif`, `perceptron_slide09_flatten.gif`)

### K-Nearest Neighbors (K-NN)

**K-Nearest Neighbors**
: A non-parametric classifier that classifies a new point by looking at the *k* most similar training examples and taking a vote. No explicit training phase — the entire training set is the model. (Lect. 8, Slide 54; `demo_photos/perceptron_slide_voronoi.gif`)

**Voronoi Cells**
: The regions of space closest to each seed point. In 1-NN classification, every point in a Voronoi cell is classified with the label of that cell's seed. (Lect. 8, Slide 57; `demo_photos/perceptron_slide_voronoi.gif`)

**Distance Metrics**
- *Euclidean Distance*: straight-line distance. √((x₂−x₁)² + (y₂−y₁)²)
- *Manhattan Distance*: sum of absolute differences along each axis. |x₂−x₁| + |y₂−y₁|

(Lect. 8, Slide 58; `demo_photos/perceptron_slide_voronoi_distance.gif`)

**Curse of Dimensionality**
: As the number of dimensions increases, the volume of the space grows exponentially. Data becomes increasingly sparse; distances become less meaningful; K-NN and other distance-based methods deteriorate rapidly. (Lect. 8, Slide 74; `demo_photos/cod_slide01` through `cod_slide05` series)

**Parametric vs. Non-Parametric Models**
: *Parametric*: learns a fixed set of parameters (e.g., weights) that summarize the data; fast at inference (e.g., perceptron, SVM). *Non-parametric*: keeps all training data; no fixed parameter count (e.g., K-NN). (`demo_photos/param_slide01` through `param_slide04`)

> **Exam Tip:** Explain the curse of dimensionality in your own words and why it matters for image classification. Know the difference between Euclidean and Manhattan distance and when each might be preferred.

---

## 11. Machine Learning: PCA & SVMs

*Reference: Lecture 9 — Machine Learning Pt. 2*
*See: `demo_photos/pca_*` series, `demo_photos/svm_slide*` series, `demo_photos/eigen_*` series*

### Principal Component Analysis (PCA)

**High-Dimensional Data (p ≫ n)**
: When the number of features p is much greater than the number of observations n, traditional ML methods fail. Images are inherently high-dimensional (each pixel is a feature). (Lect. 9, Slide 41)

**Eigenvalue / Eigenvector**
: For a matrix A, an eigenvector **v** is a vector that only *scales* (not rotates) when multiplied by A: A**v** = λ**v**. The scalar λ is the eigenvalue. Introduced by David Hilbert; "eigen" means "unique/own" in German. (Lect. 9, Slide 48; `demo_photos/eigen_concept_slides.png`, `eigen_explainer_slides.png`)

**Covariance Matrix**
: A square matrix capturing how much each pair of variables in a dataset varies together. Its diagonal entries are variances; off-diagonal entries are covariances. (`demo_photos/pca_cov_slide01` through `pca_cov_slide03`)

**PCA (Principal Component Analysis)**
: Finds the eigenvectors of the data's covariance matrix. These **principal components** are the directions of maximum variance in the data. By projecting onto the top-k eigenvectors, dimensionality is reduced while preserving maximum variance. (Lect. 9, Slides 59–65; `demo_photos/pca_slide01` through `pca_slide03`)

*In plain English*: PCA finds the "most interesting" directions in your data and lets you drop the least important ones.

**Dimensionality Reduction**
: Representing high-dimensional data in fewer dimensions while preserving structure. PCA reduces 4D iris data to 2D while still separating species. (Lect. 9, Slide 72; `demo_photos/pca_eigen_slide03_reduction.gif`)

**Variance Explained**
: Each principal component accounts for some fraction of total variance. A scree plot shows this. Keep enough components to explain ~90–95% of variance. (`demo_photos/pca_eigen_slide02_variance_explained.gif`)

### Support Vector Machines (SVMs)

**Support Vector Machine (SVM)**
: A supervised classifier that finds the **optimal separating hyperplane** — the one that maximizes the margin between the two classes. (Lect. 9, Slides 74–79; `demo_photos/svm_slide01_title.png`)

**Margin**
: The distance between the decision hyperplane and the nearest training points from each class. SVMs maximize this margin. Wider margin = better generalization. (`demo_photos/svm_slide03_margin.gif`, `svm_slide05_max_margin.gif`)

**Support Vectors**
: The training points that lie on the margin boundaries — the only points that determine the position of the hyperplane. (`demo_photos/svm_slide04_support_vectors.gif`)

**Soft Margin (C parameter)**
: Real data is rarely perfectly separable. The soft-margin SVM allows some misclassifications, trading off margin width against classification error, controlled by hyperparameter C. (`demo_photos/svm_slide08_soft_margin.gif`)

**Kernel Trick**
: SVMs can classify non-linearly separable data by implicitly mapping features to a higher-dimensional space where they *are* linearly separable — without ever explicitly computing the high-dimensional coordinates. (`demo_photos/svm_slide09_kernel_trick.gif`, `svm_slide10_1d_lifting.gif`)

**Common Kernels**:
- *Linear*: standard dot product; for linearly separable data
- *RBF (Radial Basis Function)*: Gaussian kernel; handles non-linear boundaries; most commonly used
- *Polynomial*: degree-d polynomial decision boundary

(`demo_photos/svm_slide12_kernel_comparison.gif`, `svm_slide13_rbf_heatmap.gif`)

**SVM vs. Perceptron**
: A perceptron finds *any* separating hyperplane; an SVM finds the *maximum-margin* one. SVMs generalize better. (`demo_photos/svm_slide02_perceptron_recap.gif`)

> **Exam Tip:** Be able to explain what a support vector is and why maximizing margin leads to better generalization. Know what the kernel trick does conceptually (even if you don't memorize the math).

---

## 12. 3D Reconstruction & Deep Mapping

*Reference: Lecture 3 — The Cyborg's Dilemma; Course Intro slides*
*See: `demo_photos/3d_surface*`, `demo_photos/quinhagak_uas_ortho_2.png`*

**Point Cloud**
: A set of 3D coordinates (x, y, z) representing the surface of an object or environment. Generated by LiDAR, structured light, or computed from images via photogrammetry. (Lect. 3, Slide 27)

**Structure from Motion (SfM) / Photogrammetry**
: Recovering 3D structure from a set of 2D images taken from different viewpoints. Key steps: detect features → match across images → estimate camera positions → triangulate 3D points. Produces point clouds and dense meshes from drone imagery. (Lect. 3, Slide 28)

**NeRF (Neural Radiance Fields)**
: A neural network that learns to represent a 3D scene as a continuous volumetric function. Given (x, y, z, θ, φ) — camera position and viewing direction — it outputs (R, G, B) color and volume density (α/albedo). Enables photorealistic novel view synthesis. (Lect. 3, Slide 29)

**Gaussian Splatting**
: Represents a 3D scene as a set of 3D Gaussian distributions (splats), each defined by a mean (position μ) and a 3D covariance matrix (Σ). Extremely fast rendering, enabling real-time VR. (Lect. 3, Slide 30)

**LiDAR (Light Detection and Ranging)**
: An active sensor that emits laser pulses and measures the time of return to calculate distances. Produces accurate point clouds; used in autonomous vehicles, forestry, archaeology, and precision mapping. (Lect. 2, Slide 17; Lect. 3, Slide 11)

**UAS Orthomosaic**
: A georeferenced, orthorectified (distortion-corrected) image mosaic created from overlapping drone photographs. Each pixel corresponds to a known geographic coordinate. Used extensively in the Quinhagak field work. (`demo_photos/quinhagak_uas_ortho_2.png`; Lect. 7, Slide 63)

**SLAM (Simultaneous Localization and Mapping)**
: A computational problem in robotics/CV: build a map of an unknown environment while simultaneously tracking position within it. (Lect. 7, Slide 81)

---

## Quick Reference: Key Formulas

| Concept | Formula | Notes |
|---------|---------|-------|
| Vector magnitude | `‖v‖ = √(v₁² + v₂² + vₙ²)` | Pythagorean theorem in N-D |
| Dot product | `a·b = Σ aᵢbᵢ = ‖a‖‖b‖cos(θ)` | Zero if perpendicular |
| Euclidean distance | `d = √(Σ(xᵢ−yᵢ)²)` | Straight-line distance |
| Manhattan distance | `d = Σ\|xᵢ−yᵢ\|` | Grid/taxi-cab distance |
| Eigenvector equation | `Av = λv` | A = matrix, v = eigenvector, λ = eigenvalue |
| Gradient magnitude | `\|∇I\| = √(Gx² + Gy²)` | Combines Sobel x and y responses |

---

## Key Thinkers & Sources

| Person | Contribution |
|--------|-------------|
| Thomas Nagel | "What Is It Like to Be a Bat?" — qualia, limits of reductionism |
| Merleau-Ponty | Phenomenology of perception; embodied cognition |
| Frank Biocca | Self-presence, progressive embodiment in VR |
| Andy Clark | Efference-based forward models; cybernetic extension of the self |
| Joseph Redmon | YOLO object detector; Ancient Secrets of Computer Vision lectures |
| John Snow | 1854 cholera mapping — original nearest-neighbor spatial analysis |
| David Hilbert | Eigenvalues and eigenvectors |
| James Clerk Maxwell | Trilinear mixing triangle; color geometry |
| Vilayanur Ramachandran | Body transfer illusions; phantom limb pain |
| Mel Goodale | Dorsal/ventral visual streams; optic ataxia; Patient DF |

---

## Key Demo Slides to Review

| Topic | File(s) in `demo_photos/` |
|-------|--------------------------|
| Levels of CV | `cv_levels_slide.png` |
| Color tensor (image as 3D array) | `color_tensor_slide.png` |
| RGB vs. HSV | `rgb_vs_hsv_slide.png`, `rgb_to_hsv_geometric.gif` |
| Camera aperture & DoF | `aperture_dof_diagram.png` |
| Sobel gradients | `sobel_edge_detection.gif` |
| Canny pipeline | `canny_step1_blur.gif` → `canny_step6_hysteresis.gif` |
| Corner detection | `corner_slide1_intro.gif` → `corner_slide8_summary.gif` |
| Feature descriptors | `descriptor_sift_demo.gif`, `descriptor_hog_demo.gif` |
| RANSAC | `ransac_slide1_random_sampling.gif` → `ransac_slide4_cv_application.gif` |
| Perceptron / neural net | `perceptron_slide01_neuron.png`, `perceptron_slide04_hyperplane.gif` |
| Curse of dimensionality | `cod_slide01` → `cod_slide05` |
| PCA | `pca_slide01_original_data.gif` → `pca_slide03_projection.gif` |
| SVM margin | `svm_slide03_margin.gif`, `svm_slide04_support_vectors.gif` |
| NMS (bounding boxes) | `nms_slide5_bounding_box.gif`, `nms_slide6_summary.gif` |
| Morphological ops | `morphological_ops_slide.png` |
| UAS orthomosaic | `quinhagak_uas_ortho_2.png` |

---

*Study guide compiled from course lectures, slide materials, and demo outputs. Spring 2025.*
