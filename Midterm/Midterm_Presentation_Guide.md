# Midterm Presentation Guide
## Deep Vision & Mapping | Spring 2025

**Presentation length:** 7–9 minutes + Q&A
**Format:** PowerPoint (or Google Slides exported as .pptx)
**Due:** See Canvas for your assigned speaking date

---

## Overview

Your midterm presentation is the first milestone of your final project. Its purpose is to **convince your instructor and peers that you have a viable, well-researched project plan** and the conceptual foundation to execute it.

You are not expected to have results yet. You *are* expected to demonstrate:

- Genuine curiosity about a problem
- A clear connection to course material
- Evidence that you have done real research (not just skimmed Wikipedia)
- A realistic, step-by-step plan for the rest of the semester

> **Tip:** The oral exam and the presentation are closely linked. The stronger your command of the course concepts, the more convincingly you can argue for your project approach.

---

## Slide Structure

Your presentation must include **five sections** in this order. Suggested slide counts are given — stay within them.

---

### Section 1 — The Project (2–3 slides)

**What project are you considering, and how does it connect to the course?**

Your project should involve cameras, imagery, or visual data in some form. It does not have to be purely technical — design, policy, and communication projects are welcome, as long as they engage course themes seriously.

#### Required Content

- **State the problem clearly.** What is broken, missing, underexplored, or worth improving? A strong problem statement is specific: not "I want to study drones" but "I want to detect coastal erosion in tundra wetlands using UAV orthomosaics and change-detection algorithms."
- **Explain the real-world stakes.** Why does this problem matter? Who benefits if it is solved?
- **Connect to at least two course themes.** Choose from the list below and explain the connection in your own words — do not simply name-drop.

#### Course Themes Checklist

Check at least one of these concepts applies to your project:

- [ ] Phenomenology of perception / qualia (what does *seeing* this problem require?)
- [ ] The limits of human vs. machine vision
- [ ] Color spaces and spectral information (RGB, HSV, multispectral, LiDAR)
- [ ] Camera geometry, projection, and calibration
- [ ] Low-level image processing (filtering, edge detection, noise)
- [ ] Feature extraction and matching (Harris, SIFT, RANSAC, homography)
- [ ] Classification (K-NN, Perceptron, SVM)
- [ ] High-Level Vision
- [ ] Dimensionality reduction (PCA)
- [ ] Object detection and segmentation
- [ ] 3D reconstruction (SfM, NeRF, Gaussian splatting)
- [ ] UAV/remote sensing workflows and orthomosaics
- [ ] Deep mapping and geospatial data

#### Slide Design Notes

- Include **one strong visual** — a photograph, map, or diagram that shows the problem context
- Avoid walls of text; use bullet points of 7 words or fewer
- If your project is field-based, show the field site

---

### Section 2 — Your Technical Approach (2 slides)

**What specific algorithms, concepts, or approaches do you plan to use?**

This section demonstrates that you understand *how* your project will work, not just *what* it will do.

#### Required Content

- Name at least **two specific algorithms or techniques** from the course
- For each, explain in one sentence *why* it is appropriate for your problem
- Describe your intended **data pipeline** from raw input to final output
- Be honest about what you do not yet know — identify the hardest technical challenge you anticipate

#### Pipeline Template

Use a diagram or table to show your data flow. For example:

```
Raw imagery (UAV/camera)
        ↓
Preprocessing (resize, color space conversion, noise reduction)
        ↓
Feature extraction (e.g., SIFT, edge detection, segmentation)
        ↓
Model / analysis (e.g., SVM classifier, PCA reduction, homography)
        ↓
Output (map, classification report, 3D model, annotated image)
```

Adapt this to your project. Every step should be something you can explain.

#### Questions to Answer on These Slides

1. What is your input data, and how will you collect or obtain it?
2. What preprocessing will the data require?
3. Which algorithm(s) will do the core analytical work?
4. What does "success" look like — what is the output?

---

### Section 3 — Literature Review (2–3 slides)

**How are other researchers tackling this problem?**

You must demonstrate that you have read actual research — not blog posts, not YouTube videos, not ChatGPT summaries. Primary sources (journal articles, conference papers) are required. The UCI ML Repository, Google Scholar, Semantic Scholar, and arXiv are your starting points.

#### Required Content

- Summarize **at least three sources** (peer-reviewed papers or credible technical reports)
- For each source, identify:
  - The problem they studied
  - The dataset they used
  - The algorithm or pipeline they applied
  - Their key result or finding
- Note any **gaps, limitations, or open questions** in the existing work — this is where your project fits

#### Citation Format

Use a formal citation style (e.g., **IEE** or **APA**). Every source cited on a slide must appear in a references slide at the end.

**Example in-text:**
> "Lim et al. (2022) applied UAV-based remote sensing to monitor heritage landscapes in the Yukon-Kuskokwim Delta, achieving sub-meter spatial resolution using SfM photogrammetry."

**Example references slide entry:**
> Lim, J.S., Gleason, S., Williams, M., Linares Matás, G.J., Marsden, D., Jones, W., 2022. UAV-Based Remote Sensing for Managing Alaskan Native Heritage Landscapes in the Yukon-Kuskokwim Delta. *Remote Sensing* 14, 728. https://doi.org/10.3390/rs14030728

#### Where to Search

| Resource | Best For |
|----------|----------|
| [Google Scholar](https://scholar.google.com) | General academic search, citation counts |
| [Semantic Scholar](https://www.semanticscholar.org) | AI/CV papers, linked citations |
| [arXiv cs.CV](https://arxiv.org/list/cs.CV/recent) | Preprints in computer vision |
| [IEEE Xplore](https://ieeexplore.ieee.org) | Engineering and remote sensing journals |
| [Papers with Code](https://paperswithcode.com) | Benchmarks, code, state-of-the-art comparisons |
| [UCI ML Repository](https://archive.ics.uci.edu) | Datasets with associated papers |

#### Common Mistakes to Avoid

- **Do not cite Wikipedia, Towards Data Science, or Medium** as primary sources
- **Do not summarize a paper you have not actually read** — I will ask follow-up questions
- **Do not present others' results as your own plan** — clearly distinguish what they did from what you intend to do

---

### Section 4 — Professional Value (1 slide)

**How will this project benefit you professionally?**

This course is built around applied, portfolio-worthy work. This slide should be personal and specific.

#### Required Content

- Name a specific **career goal, field, or industry** you are targeting
- Explain concretely how this project builds a skill or credential relevant to that goal
- Identify **one deliverable** — a GitHub repository, a map, a deployed tool, a published dataset, a report — that you will have at the end of the semester

#### Prompts to Help You Think

- Would you show this project in a job interview or graduate school application? Why?
- Does it demonstrate a technical skill (Python, GIS, computer vision) that employers want?
- Does it connect to a research lab, NGO, or company whose work you admire?
- Could it be extended into a thesis, publication, or capstone project?

#### Example Answers

> "I want to work in wildlife conservation technology. This project builds a species detection pipeline using SVM and image segmentation that I can demo at interviews with organizations like ESRI, Planet Labs, or the Nature Conservancy. My deliverable will be a documented GitHub repo with a working classifier and a short technical write-up."

> "I am applying to graduate programs in geospatial intelligence. Implementing a Gaussian splatting workflow for a real archaeological site demonstrates exactly the 3D reconstruction skills that programs like GMU GEOINT and Penn State MGIS value. My deliverable will be a processed model I can embed in my application portfolio."

---

### Section 5 — Project Plan (1–2 slides)

**What is your step-by-step plan for the rest of the semester?**

Vague plans fail. This slide should be specific enough that someone else could check your progress against it.

#### Required Content

- A **week-by-week timeline** from now through the end of the semester
- Each milestone should produce a **concrete artifact** (collected data, working code, a visualization, a draft section)
- Identify your **two biggest risks** and how you will address them if they materialize

#### Timeline Template

| Weeks | Milestone | Deliverable |
|-------|-----------|-------------|
| 1–2   | Data collection / acquisition | Raw dataset confirmed and loaded |
| 3–4   | Preprocessing pipeline | Clean, processed data; EDA notebook |
| 5–6   | First algorithm implemented | Working prototype with baseline results |
| 7–8   | Evaluation and iteration | Comparison of approaches, accuracy metrics |
| 9–10  | Visualization and write-up | Figures, maps, or outputs for portfolio |
| 11–12 | Final polish and presentation prep | Complete project + final presentation |

Adapt the rows to your project's actual phases. Not all projects follow this exact sequence.

#### Risk Planning

Identify two things that could go wrong and how you will respond:

| Risk | Likelihood | Mitigation |
|------|-----------|------------|
| Data collection takes longer than expected | High | Identify a backup public dataset (e.g., from Kaggle, UCI, or open government portals) |
| Algorithm does not converge or performs poorly | Medium | Start with a simpler baseline; consult office hours early |
| Software/hardware limitations | Low | Use Google Colab for GPU access; request lab resources in advance |

---

### Closing Slide — References

List all sources cited during your presentation in Chicago Author-Date format.

Every URL must be a working link. Every paper must include a DOI or stable URL.

---

## Presentation Delivery Standards

### Visual Design

- Use a **consistent, professional template** (no default Office themes without modification)
- Minimum font size: **24pt body, 32pt headings**
- Limit each slide to **one main idea**
- Use high-resolution images only — no blurry screenshots
- Label every figure, map, or chart with a title and source

### Delivery

- Speak **from notes or memory** — do not read from the slides
- Make eye contact with your audience, not the screen
- Pace yourself: 7–9 minutes means roughly **1–1.5 minutes per slide**
- Practice at the Rhetoric Studio before your speaking date (required — see syllabus)

### Handling Questions

You will receive 2–4 questions after your presentation. Expect questions in these areas:

- *"Can you explain how [algorithm] works in more detail?"* — Know your algorithms at the conceptual level, not just the name
- *"Why did you choose [approach] over [alternative]?"* — Be able to defend your choices
- *"What would you do differently if [X] doesn't work?"* — Show you have thought about failure
- *"What does [paper you cited] actually say?"* — Do not cite things you have not read

If you do not know an answer, say so honestly — and say what you *would* do to find out.

---

## Grading Criteria

| Criterion | Weight | What We Are Looking For |
|-----------|--------|------------------------|
| **Problem clarity & course connection** | 20% | Specific, well-framed problem; genuine engagement with course themes |
| **Technical depth** | 25% | Correct use of algorithms; realistic pipeline; awareness of tradeoffs |
| **Literature review quality** | 20% | Real primary sources; accurate summaries; critical analysis of gaps |
| **Professional framing** | 10% | Specific career relevance; concrete deliverable named |
| **Plan realism** | 15% | Week-level specificity; risks identified; milestones are achievable |
| **Delivery & design** | 10% | Slides are clean; delivery is practiced; time is within range |

---

## Common Mistakes That Cost Points

1. **Vague problem statement.** "I want to use computer vision to help the environment" — too broad. Specify the sensor, the target, the location, and the output.

2. **Algorithms named but not explained.** Saying "I will use a convolutional neural network" without being able to explain what a convolution is will hurt you in Q&A.

3. **Literature review of secondary sources.** Blog posts, textbook summaries, and AI-generated text are not literature. Find the original papers.

4. **No concrete deliverable.** "By the end of the semester I will have learned a lot" is not a deliverable. Name the artifact.

5. **Timeline with no milestones.** "I will work on it throughout the semester" is not a plan.

6. **Going over time.** Practice out loud. A presentation that runs 11 minutes because you did not rehearse reflects poorly on preparation.

---

## Office Hours & Support

Use office hours early. Do not wait until the week of your presentation to ask whether your project is feasible.

Bring to office hours:
- A draft of your problem statement (one sentence)
- A list of 3–5 papers you are considering
- Your proposed pipeline diagram

The Rhetoric Studio ([hsc.mywconline.com](http://hsc.mywconline.com)) is available Sunday–Thursday, noon to midnight. You are required to make at least one appointment before your presentation date. Bring a draft of your slides.

