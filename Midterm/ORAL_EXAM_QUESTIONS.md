# Deep Vision & Mapping — Oral Exam Question Bank
**Spring 2025 | Instructor Copy**

> **Format:** Ask the opening question first. Listen for key concepts. Use the drill-downs to probe depth or recover if the answer is shallow. You do not need to ask every drill-down — select 2–3 based on the student's response.

---

## Topic 1: Philosophy of Vision & Perception

**Opening Question**
> *"Nagel argues that even a complete physical description of bat echolocation would leave something out. What is that 'something,' and why does it matter for how we think about machine vision?"*

**Drill-Downs**
- What does the word *qualia* mean? Give me an example.
- What is the difference between physicalism and mind-body dualism? Which view does Nagel challenge?
- How does the Cyborg's Dilemma connect the philosophy of perception to practical systems like drones or VR?
- What is the difference between physical presence, self-presence, and social presence? Which do you think a drone operator experiences?
- Patient DF could reach out and grasp objects correctly but could not consciously identify their shape. What does this tell us about the visual system?

---

## Topic 2: Human Vision Systems

**Opening Question**
> *"Walk me through what happens to a photon of light from the moment it enters your eye to the moment you consciously perceive something."*

**Drill-Downs**
- What is the difference between a rod and a cone? Name at least three ways they differ.
- Why is your peripheral vision bad at reading but good at detecting motion in the dark?
- What is the fovea, and why does your eye constantly move even when you think you're looking at something still?
- How did eyes evolve? What is the difference between an eyespot, a pit eye, and a complex eye in terms of what they can and cannot do?
- How does the evolution of vision in animals inform how engineers designed cameras?

---

## Topic 3: Color & Light

**Opening Question**
> *"I'm looking at a red apple on my screen. The screen has no red pigment — it only has red, green, and blue LEDs. How is it possible that I'm seeing exactly the right shade of red?"*

**Drill-Downs**
- What is a metamer? Why does it matter for machine vision?
- What are the three types of cones in the human eye, and roughly what wavelengths do they respond to?
- What is the difference between additive and subtractive color mixing? Give a real-world example of each.
- When would you convert an image from RGB to HSV? What does each channel in HSV tell you?
- What is the CIE chromaticity diagram, and what problem was it designed to solve?

---

## Topic 4: Camera Basics & Projection

**Opening Question**
> *"What is a pinhole camera, and what tradeoffs does it make compared to a camera with a lens?"*

**Drill-Downs**
- If I open the aperture wider, what happens to depth of field? What happens to the amount of light hitting the sensor?
- What is focal length, and how does it affect the field of view?
- What is a homography? Give me a real example of when you would compute one.
- What are homogeneous coordinates, and why do we need them for projection?
- Walk me through the hierarchy of image transforms from translation up to projective. What does each one preserve?

---

## Topic 5: Image Representation

**Opening Question**
> *"If I hand you a color photograph in code, what data structure are you actually working with? Describe it precisely."*

**Drill-Downs**
- What is a pixel? What values can it take in an 8-bit grayscale image? In an RGB image?
- How are pixels indexed in a NumPy array — specifically, which axis is rows versus columns, and where is the origin?
- If I have a 1920×1080 RGB image, how many numbers are in the array? What shape is it?
- What is interpolation in the context of resizing an image? Why does the method matter?

---

## Topic 6: Image Filtering & Kernels

**Opening Question**
> *"What is a convolution kernel, and how does applying one to an image work? Walk me through the arithmetic on a single output pixel."*

**Drill-Downs**
- What kernel would produce a blur? What kernel would sharpen an image?
- What is the difference between a box blur and a Gaussian blur? When would you prefer one over the other?
- Why do we blur an image *before* running edge detection rather than after?
- What does it mean that convolution is associative? Why is that useful computationally?
- How does filtering in traditional image processing connect to what happens inside a convolutional neural network?

---

## Topic 7: Edge Detection

**Opening Question**
> *"What is an edge in an image mathematically, and how does the Canny edge detector find them?"*

**Drill-Downs**
- What is the image gradient, and what two pieces of information does it give you at every pixel?
- What is the Sobel operator? What would happen to its output if the image had a lot of noise?
- Walk me through each step of the Canny pipeline and explain *why* each step is necessary — not just what it does.
- What is non-maximum suppression in the context of edge detection? What problem does it solve?
- What is hysteresis thresholding, and how is it different from setting a single threshold?

---

## Topic 8: Features, Corners & Matching

**Opening Question**
> *"Why are corners better than edges or flat regions as features for matching two images of the same scene?"*

**Drill-Downs**
- How does the Harris corner detector work? What is the structure tensor telling you, and how do eigenvalues distinguish a flat region, an edge, and a corner?
- What is a feature descriptor? Why isn't the raw pixel patch around a corner sufficient for matching across images?
- What makes SIFT different from Harris? What problem does SIFT solve that Harris doesn't?
- What is RANSAC, and why do we need it when estimating a homography from matched features?
- What goes wrong if you skip RANSAC and just use all your matched feature pairs directly?

---

## Topic 9: High-Level Computer Vision

**Opening Question**
> *"What is the difference between image classification, object detection, and segmentation? Give me an example where each is the right tool."*

**Drill-Downs**
- What is the difference between semantic segmentation and instance segmentation?
- What is non-maximum suppression in the context of object detection bounding boxes? Why is it necessary?
- What is zero-shot learning? Why is it significant for models like SAM?
- What is domain randomization, and what problem does it solve for training object detectors?
- How do the three levels of computer vision — low, mid, and high — build on each other? Where does edge detection fit? Where does object detection fit?

---

## Topic 10: Machine Learning — Perceptron & K-NN

**Opening Question**
> *"Explain how a perceptron makes a classification decision. Start from the raw inputs and walk through to the output."*

**Drill-Downs**
- What is a hyperplane? In 2D, what does it look like? Why is it the perceptron's decision boundary?
- What is the XOR problem, and why does it show the limits of a single perceptron?
- How does K-nearest neighbors classify a new point? What is the role of K?
- What is the curse of dimensionality, and why does it hurt K-NN specifically?
- What is the difference between a parametric model and a non-parametric model? Is K-NN parametric or non-parametric, and what are the consequences of that?

---

## Topic 11: Machine Learning — PCA & SVMs

**Opening Question**
> *"I have a dataset of face images, each 100×100 pixels. That's 10,000 features per image. Why is that a problem, and what can PCA do about it?"*

**Drill-Downs**
- What is an eigenvector, and what does it mean geometrically? What is the corresponding eigenvalue?
- What does the covariance matrix of a dataset capture? What do its eigenvectors represent in PCA?
- How do you decide how many principal components to keep?
- What is a support vector machine, and how is it different from a perceptron in terms of which hyperplane it finds?
- What is the kernel trick? Why does it allow SVMs to classify non-linearly separable data without explicitly computing high-dimensional features?

---

## Topic 12: 3D Reconstruction & Deep Mapping

**Opening Question**
> *"You have a drone that has photographed an archaeological site from many overlapping angles. Walk me through how you go from those 2D images to a 3D model of the site."*

**Drill-Downs**
- What is a point cloud? What are two different ways to generate one?
- What is the difference between Structure from Motion and LiDAR for generating 3D data? When might you prefer each?
- What is an orthomosaic? How is it different from a regular aerial photograph, and why is it more useful for mapping?
- What is a NeRF? What inputs does it take, and what does it output?
- What is Gaussian splatting, and how does it differ from NeRF in terms of representation and rendering speed?
- What is SLAM, and what makes it hard?

---

## Scoring Notes

| Response Quality | Notes |
|-----------------|-------|
| **Strong** | Answers with correct terminology, can explain *why*, makes connections to other topics |
| **Adequate** | Gets the core idea right but needs prompting for detail or precision |
| **Weak** | Names the concept but cannot explain mechanism; or confuses related concepts |
| **No response** | Blank or clearly never encountered the concept |

> Probe further with drill-downs before marking a student weak — some students need a moment to locate the concept. If they cannot answer after 2 follow-ups, move on and note the gap.

---

*Deep Vision & Mapping · Spring 2025 · Hampden-Sydney College*
