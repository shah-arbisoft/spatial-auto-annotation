<h1 align="center">Spatial Auto-Annotation</h1>

<p align="center">
  <b>Give it a photo. It finds the objects, places them in 3D and writes down how they relate:<br>
  what is on, under, beside, in front of, behind or near what. Nobody labels anything by hand.</b>
</p>

<p align="center">
  <a href="https://github.com/shah-arbisoft/spatial-auto-annotation/actions/workflows/tests.yml"><img src="https://github.com/shah-arbisoft/spatial-auto-annotation/actions/workflows/tests.yml/badge.svg" alt="Tests"></a>
  <img src="https://img.shields.io/badge/Python-3.11%20%7C%203.12-3776AB?logo=python&logoColor=white" alt="Python 3.11 and 3.12">
  <img src="https://img.shields.io/badge/PyTorch-2.5-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch 2.5">
  <img src="https://img.shields.io/badge/Docker-pinned%20image-2496ED?logo=docker&logoColor=white" alt="Docker, pinned image">
  <a href="dissertation/abstract.md"><img src="https://img.shields.io/badge/MSc%20dissertation-85%25-8957e5" alt="MSc dissertation, 85%"></a>
</p>

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/readme/scene-to-relationships-dark.png">
  <img src="assets/readme/scene-to-relationships-light.png" alt="Three steps on one real photo. First, eleven objects are found and boxed: books, bottles, cubes, a box and a remote. Second, the same objects are placed on a map seen from above. Third, relationships are listed: cube 5 on box 4, book 2 under cube 10, bottle 7 left of box 4, bottle 1 right of box 4, remote 3 in front of bottle 1, bottle 7 behind book 8, cube 9 near remote 3. The full output has 266 relationships, including all 15 that a person marked.">
</picture>
</p>

A robot needs to know that a cube is sitting *on* a box before it picks the box up. AI models learn that from relationships labelled by hand, which is slow work: in the dataset I used, people had labelled only about one pair of objects in ten. This pipeline checks every pair by itself and saves the results in the same file formats.

I'm Shah Hussain, and I built this for my MSc Data Science dissertation at the University of Surrey. The dissertation was marked 85% and the degree was awarded with Distinction.

**Built with:** Python, PyTorch, SAM 2, Depth Anything v2, YOLOv10, Grounding DINO, Gemini API, NumPy, Docker, GitHub Actions and pytest.

## Results at a glance

| Result | What it means |
|---:|:---|
| **81%** | of the 8,926 relationships people had marked were found by the pipeline |
| **5 minutes** | to label 836 photos on one 6 GB consumer graphics card, 20 times as densely as the manual labels |
| **83% vs 45%** | of human-marked relationships found, against Gemini 3.1 Pro on the same 30 photos |
| **25 of 25** | safe robot plans when its labels are combined with Gemini's, the same score as with human labels |

<sub>Measured with the dataset's own object boxes, to test the relationship rules on their own. The <a href="#known-limits">known limits</a> give the figure for raw photos.</sub>

## Architecture

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/readme/architecture-dark.png">
  <img src="assets/readme/architecture-light.png" alt="Architecture. A photo goes to two branches of neural networks on the GPU: one finds objects with YOLOv10m or Grounding DINO and outlines them with SAM 2, the other estimates depth with Depth Anything v2. Fixed rules in NumPy then place each object in 3D, apply seven rules, drop impossible results and flag unsure ones. The output is a scene graph in Visual Genome JSON, YOLO and HDF5. The results are checked five ways: human labels, a blind review, Gemini models, model training and robot planning.">
</picture>
</p>

**Neural networks only measure. Fixed rules decide.** Every label can be traced back to a measurement and a threshold, so when one is wrong you can see why. The networks are off-the-shelf models; the rest is my work.

| Step | What happens | Code |
|:---|:---|:---|
| Find objects | YOLOv10m or Grounding DINO. [Any other detector](docs/CUSTOM_DETECTOR.md) can be plugged in. | [detectors.py](src/detectors.py) |
| Outline each one | SAM 2 turns each box into an outline of the object | [segment.py](src/segment.py) |
| Estimate depth | Depth Anything v2 Small, from a single photo | [depth.py](src/depth.py) |
| Place in 3D | The centre of the outline plus its median depth | [geometry.py](src/geometry.py) |
| Decide | Seven rules on every pair of objects, then a check that drops impossible results and flags unsure ones | [predicates.py](src/predicates.py) |
| Export | Visual Genome JSON, YOLO text files and HDF5 | [writers.py](src/writers.py) |

## How well it works

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/readme/recall-by-relationship-dark.png">
  <img src="assets/readme/recall-by-relationship-light.png" alt="Share of human-marked relationships found, this pipeline against Gemini 3.1 Pro. Near 100% against 38%, right of 94% against 39%, left of 92% against 47%, on 86% against 74%, under 81% against 77%, behind 66% against 14%, in front of 65% against 24%.">
</picture>
</p>

Both had the same photos, the same object boxes and the same definitions. Gemini was slightly more precise when it did answer (39% of its answers matched a human label, against 35%), but most of what it missed, it never mentioned.

Across the whole dataset the pipeline finds 85% of each relationship type on average, and 74% for the three annotators whose labels were never used to tune it.

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/readme/robot-planning-dark.png">
  <img src="assets/readme/robot-planning-light.png" alt="Scenes out of 25 where the robot's plan was safe. Object names only: 0. With Gemini's relationships: 20. With this pipeline's relationships: 19. With both automatic sources: 25. With human relationships: 25.">
</picture>
</p>

In this test a language model plans how to pick up an object that has something else resting on it. A plan is safe if it moves the top object first. Told only the object names, it never did. The two automatic sources failed on different scenes, so together they covered all 25. This was an exploratory test of plans on paper, with no physical robot.

## Known limits

- **"On" and "under" need a human check.** In a blind review of 191 claims, only 54% of the "on" and "under" ones held up. The other five types scored 79% to 100%.
- **Finding the objects is the weak link.** From raw photos with an off-the-shelf detector, it finds 38% of the human-marked relationships. Where both objects are detected, it is back to 85%.
- **Front and behind are hard from one camera.** It finds 70% of them. Two of the nine annotators used the opposite convention, and once those are aligned the figure is 91%.
- **It matches human labels for training a model, but does not beat them.** On the REACT++ benchmark, with three runs each, the two came out level (0.292 against 0.293 mean recall), and the margin of error is wide.

## Engineering

- **Tested on every push.** 66 tests run in about a second. One of them invents 2,000 random scenes and checks that nothing is ever both on and under, or left and right of, the same object.
- **Settings from data, not guesswork.** Every threshold lives in [one config file](configs/default.yaml). The key ones were fitted on six annotators' labels and checked on the other three.
- **Quick to change.** The GPU step runs once and its measurements are saved, so a new rule can be tried on the whole dataset in about 20 seconds without a GPU.
- **LLM evaluation.** Two Gemini models were called through the API and scored against human labels. Every reply is saved in the repository, so the scores can be re-checked without a key.
- **Reproducible.** Fixed seeds, pinned versions and a Docker image. Even the pictures on this page are [drawn from the saved results](scripts/make_readme_figures.py).
- **Private by default.** Faces are pixelated before any photo leaves the project.

The bug I learned most from: the photos were stored upside down, with a flag telling viewers to rotate them. Every test passed while the depth readings were wrong. I found it by drawing the boxes on a photo and looking at it, and I have checked real output by eye after every big change since.

## Try it

The rules and their tests need no GPU:

```bash
git clone https://github.com/shah-arbisoft/spatial-auto-annotation.git
cd spatial-auto-annotation
pip install numpy PyYAML pytest
pytest -q
```

To label your own photo, use Python 3.11 or 3.12 and an NVIDIA GPU. The top of [requirements.txt](requirements.txt) explains the PyTorch and SAM 2 install.

```bash
pip install -r requirements.txt
python scripts/annotate_image.py photo.jpg --prompts "cup,laptop,plant"
```

It writes a JSON file and a copy of the photo with the boxes and relationships drawn on.

## Find your way around

| Page | What is there |
|:---|:---|
| [How it works](docs/HOW_IT_WORKS.md) | The whole pipeline explained with worked examples |
| [The seven rules](docs/predicate_spec.md) | Exact definitions, thresholds and the evidence behind them |
| [Reproducing the results](docs/REPRODUCING.md) | Setup, Docker, the Gemini runs and the benchmark |
| [The dissertation](dissertation/abstract.md) | The abstract, with every chapter in the same folder |
| [Fact-check the robot](https://github.com/shah-arbisoft/robot-factcheck) | A small web game I built so anyone could check the labels ([play it](https://shah-arbisoft.github.io/robot-factcheck/)) |

`src/` holds the pipeline, `eval/` the experiments, `scripts/` the command-line tools, `tests/` the tests and `outputs/` the saved results.

## About me

I'm a Python engineer in the UK with nearly four years of building data pipelines and backend services in production. I'm open to Python, backend and data engineering roles.

[LinkedIn](https://www.linkedin.com/in/shah-hussain-03255a15b) · [Email](mailto:shahhussain2044@gmail.com) · [More of my work](https://github.com/shah-arbisoft)

## Credits

The photos come from [A Spatial Relationship Aware Dataset for Robotics](https://arxiv.org/abs/2506.12525) (Wang, Pham, Guo and Zhou, 2025), CC BY 4.0. The ones shown here are cropped, with boxes added.

Model licences: SAM 2 and Depth Anything v2 Small are Apache 2.0 (the larger Depth Anything models are non-commercial), and YOLO from Ultralytics is AGPL-3.0.
