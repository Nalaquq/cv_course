# Final Project Guide
## Deep Vision & Mapping | Spring 2025

**Overall weight:** 35% of your course grade
**Components:**

| Component | Weight (of course grade) | Format |
|-----------|--------------------------|--------|
| Final Presentation | 10% | Pass/Fail · 7–10 minutes |
| Exit Interview | 5% | One-on-one meeting with instructor |
| Final Written/Multimedia Report | 20% | Graded report (see rubric) |

**Due dates:** See Canvas for your assigned presentation date and report deadline.

---

## How This Works

This is a contract-style evaluation designed collaboratively with your class. The three components build on each other:

1. **You present** your project to the class (Pass/Fail).
2. **We meet** to discuss feedback from your presentation and finalize the direction of your report.
3. **You submit** a polished written or multimedia report that tells the full story of your project.

The presentation is your chance to think out loud. The exit interview is your chance to course-correct. The report is where you demonstrate mastery.

---

## Part 1 — Final Presentation (10% · Pass/Fail)

**Length:** 7–10 minutes
**Format:** Slides (PowerPoint or Google Slides)
**Evaluation:** Pass/Fail — you must address all required elements to pass.

Your presentation is a concise, honest account of your project: what you set out to do, what happened, and what you learned. This is not a sales pitch. Candor about failures and pivots is valued.

### Required Elements

Your presentation must address **all eight** of the following. You may organize them across slides however you wish, but every item must be clearly covered.

---

#### 1. Problem Statement
**What problem did you set out to solve?**

State the problem in one or two sentences. Be specific — name the sensor, the data, the target, and the intended output. This should be the same problem (or a clear evolution of it) from your midterm presentation.

---

#### 2. Motivation
**Why were you interested in solving this problem?**

Connect to your professional goals, course themes, or personal curiosity. This is the "so what?" — help your audience understand why this mattered to you.

---

#### 3. Pipeline & Approach
**How did you break the problem into a series of tasks, steps, or pipeline?**

Show the pipeline from raw input to final output. Use a diagram, flowchart, or numbered list. Every step should be something you can explain if asked.

```
Example:
  Raw UAV imagery → Preprocessing (resize, denoise)
      → Feature extraction (SIFT) → Matching & RANSAC
      → Orthomosaic generation → Georeferencing → Output map
```

---

#### 4. What Worked
**Which tasks were successful?**

Show concrete results. Include figures, maps, screenshots, metrics, or before/after comparisons. Name the specific algorithms or techniques that produced these results and explain *why* they worked for your problem.

---

#### 5. What Didn't Work
**What was difficult? What skills were too specialized? Where did you get stuck?**

Be specific and honest. Did an algorithm fail to converge? Was data collection harder than expected? Did you discover that a technique required domain knowledge you didn't have? This is one of the most valuable parts of your presentation — learning to diagnose and communicate failure is a professional skill.

---

#### 6. Related Work & Literature
**What other approaches or literature did you find along the way?**

Name at least two sources (peer-reviewed papers, credible technical reports, or well-documented open-source projects) that you encountered during your work. Explain briefly how they relate to your approach — did they inspire a pivot? Confirm your method? Suggest an alternative you didn't try?

---

#### 7. Pivots
**Did you have to change direction? Why?**

If your project evolved from its midterm plan, explain the pivot clearly: what was the original plan, what forced the change, and what did you do instead. If you stayed on course, say so and explain why your original plan held up.

---

#### 8. Recommendations & Remaining Work
**What would you recommend for someone continuing this work? What do you still need to complete?**

This is forward-looking. If a future student picked up your project, what should they do first? What tools, datasets, or skills would you point them toward? Be honest about what remains unfinished.

---

### Presentation Delivery Standards

- Use a **consistent, professional slide template**
- Minimum font size: **24pt body, 32pt headings**
- Limit each slide to **one main idea**
- Use high-resolution images only — label every figure with a title and source
- **Speak from notes or memory** — do not read from the slides
- Stay within **7–10 minutes**. Practice out loud beforehand.

### What "Pass" Means

You pass if you:
- Address all eight required elements
- Stay within the time limit
- Demonstrate that you engaged seriously with the project (even if results were limited)
- Can answer basic follow-up questions about your work

You fail if you:
- Skip required elements
- Cannot explain your own pipeline or results
- Clearly did not engage with the project beyond surface level
- Significantly exceed or fall short of the time limit

---

## Part 2 — Exit Interview (5%)

**Format:** One-on-one meeting with the instructor
**Scheduled:** After your presentation, before the report deadline

The exit interview is a brief, conversational progress check. Its purpose is to:

1. **Discuss feedback** from your final presentation
2. **Identify** any remaining gaps or adjustments for your report
3. **Confirm** the scope, format, and deliverables of your final report

### What to Bring

- Notes from your presentation and any audience questions you received
- A draft outline or rough draft of your report
- Any remaining questions about scope, formatting, or expectations

### Evaluation

This is scored holistically on a 0–100 scale (mapped to the 5% course weight):

| Score | Level | Descriptor |
|-------|-------|------------|
| **90–100** | Excellent | Arrives prepared with a clear plan for the report. Engages thoughtfully with feedback. Asks specific, productive questions. Demonstrates strong command of the project and its connection to course material. |
| **75–89** | Proficient | Prepared but needs guidance on one or two aspects of the report. Responds well to feedback. General understanding of the project is solid. |
| **60–74** | Developing | Minimally prepared. Needs significant guidance on report direction. Understanding of the project or course connections is shallow. |
| **0–59** | Insufficient | Unprepared. Cannot articulate a plan for the report. Little evidence of engagement with the project since the presentation. |

---

## Part 3 — Final Written/Multimedia Report (20%)

**Format:** Written report (PDF or Google Doc) OR multimedia equivalent (with instructor approval)
**Length:** No strict page count — quality and completeness matter more than length. A typical strong report runs 8–15 pages including figures.
**Citation style:** Chicago Author-Date (per syllabus)

Your report is the capstone artifact of this course. It should tell the complete story of your project: why you chose it, how you approached it, what you found, and what it means.

### Required Sections

Your report must include **all ten** of the following sections.

---

#### 1. Introduction — Why This Problem Matters
Explain the problem and its real-world significance. Why is this an interesting or important problem set? Who benefits from progress in this area? Set up the rest of the report by framing the stakes clearly.

---

#### 2. Literature Review — Who Else Is Working in This Space
Summarize at least **three peer-reviewed sources** relevant to your project. For each source, identify:
- The problem they studied
- The dataset or data they used
- The method or pipeline they applied
- Their key finding or result

Identify **gaps, limitations, or open questions** in the existing work — and explain how your project fits into that landscape.

---

#### 3. Problem Statement
State the specific problem you set out to solve. This should be refined from your midterm — tighter, more precise, informed by what you've learned.

---

#### 4. Motivation
Why were you personally interested in this problem? How does it connect to your professional goals or intellectual curiosity?

---

#### 5. Methodology — How You Tackled the Problem
Describe your approach in enough detail that someone could replicate it. Include:
- What data you collected or obtained, and from where
- How you preprocessed the data
- Which algorithms, techniques, or tools you used, and *why*
- Your complete pipeline from raw input to final output

Use diagrams, code snippets, or flowcharts where they aid clarity.

---

#### 6. Results
Present what you found. Include figures, maps, tables, metrics, or visualizations. Label everything. Let the results speak — show, don't just tell.

---

#### 7. Failures, Limitations & Pivots
What didn't work? What was harder than expected? Did you have to change direction? What skills or tools were beyond your current reach? Be specific and analytical — don't just say "it was hard." Explain *what* failed, *why* it failed, and *what you tried* before moving on.

---

#### 8. Recommendations
If someone were to continue this work, what should they do? What tools, datasets, methods, or skills would you recommend? What would you do differently with more time or experience?

---

#### 9. Connection to Course Content
Explicitly connect your project to at least **two course themes** from the list below. Don't just name-drop — explain how a concept from the course was applied, tested, or illuminated by your project work.

**Course Themes:**
- Phenomenology of perception / qualia
- Human vs. machine vision
- Color spaces and spectral information
- Camera geometry, projection, and calibration
- Image filtering, edge detection, noise
- Feature extraction and matching (Harris, SIFT, RANSAC, homography)
- Classification (K-NN, Perceptron, SVM)
- Dimensionality reduction (PCA)
- Object detection and segmentation
- 3D reconstruction (SfM, NeRF, Gaussian splatting)
- UAV/remote sensing workflows
- Deep mapping and geospatial data
- Neural networks and deep learning

---

#### 10. Project Repository & Deliverables
Where is your work stored? Provide links to:
- Code repositories (GitHub, Google Colab, etc.)
- Datasets (if publicly shareable)
- Final outputs (maps, models, visualizations, deployed tools)
- Any other artifacts produced during the project

If materials cannot be shared publicly, explain why and describe what exists.

---

### Formatting Standards

- **Title page** with your name, project title, course name, and date
- **Headings** for each required section
- **Figures** must include captions, labels, and sources
- **Citations** in Chicago Author-Date format throughout; full references list at the end
- **Proofread** — spelling, grammar, and formatting errors reflect poorly on the work

---

## Common Mistakes That Cost Points

1. **Skipping the literature review.** "I couldn't find papers on my topic" is not acceptable. Every project connects to published research — come to office hours if you need help finding sources.

2. **Presenting results without showing them.** "My classifier worked well" means nothing without a confusion matrix, accuracy score, or example output. Show the evidence.

3. **Glossing over failures.** Saying "some things didn't work" without specifics wastes the most valuable learning opportunity. Name the failure, diagnose it, and explain what you tried.

4. **No connection to course content.** Your project must engage with what we studied. If you can't connect it to at least two course themes, the project scope may have drifted too far.

5. **Missing repository or deliverables.** "I have it on my laptop" is not a deliverable. Your work must be accessible and documented.

6. **Going over time on the presentation.** Practice. A presentation that runs 13 minutes because you didn't rehearse reflects poorly on preparation.

---

## Office Hours & Support

Use office hours throughout the project — not just the week before the deadline.

**Office hours:** T/TH 8–10 am, 3:30–5 pm, and by appointment.

Bring to office hours:
- Specific questions (not "I need help with my project")
- Draft materials — an outline, figures, code, or a partial report
- Evidence of what you've tried so far

The Rhetoric Studio ([hsc.mywconline.com](http://hsc.mywconline.com)) is available for presentation practice, Sunday–Thursday, noon to midnight.

---

*Deep Vision & Mapping · Spring 2025 · Hampden-Sydney College*
