<div align="center">

<h1><img src="assets/logo.png" alt="Spatial-RSI logo" height="44" align="absmiddle"> Spatial-RSI</h1>

<h3>📐 Recursive Harness Evolution for Agentic Spatial Reasoning</h3>

<p>
<b>🧩 Abstraction</b> &nbsp;•&nbsp;
<b>🔬 Conjecture</b> &nbsp;•&nbsp;
<b>🔁 Recursion</b>
</p>

</div>

<br>

**Spatial-RSI** is a spatial harness that recursively evolves itself through geometric feedback from **SimSpace**, a simulator that maps the spatial structure of a query to abstract scenes.

<img src="assets/teaser.png" alt="Geometric feedback corrects a spatial agent's workflow" width="100%">

**Geometric feedback corrects a spatial agent's workflow.** *Left:* Three agents answer one question, and geometric feedback on simulated scenes exposes the left-right mix-up. *Right:* Spatial-RSI scores highest on nine benchmarks.

## ✨ Highlights

- 🧩 **Abstraction.** A spatial schema records the input modality, requested capability, and reference frame of a query.
- 🔬 **Conjecture.** Every change to a workflow is a hypothesis. Geometric feedback and empirical validation decide its adoption.
- 🔁 **Recursion.** Memory retains the current workflow, scene collection, and validation execution experience of each schema and benchmark.

## 🧭 Overview

<img src="assets/overview.png" alt="Overview of Spatial-RSI" width="100%">

**Overview of Spatial-RSI.** *Left:* Abstraction assigns the input question a spatial schema, and the solver answers it by following the workflow in the memory of that schema. *Right:* The evolver writes a revised workflow, the harness compares its answers on SimSpace scenes with the computed answers, and a revision without regression is validated on labeled questions about real images and videos.

| Step | Section | Code in `spatial_rsi/` |
|:--|:--|:--|
| Abstraction | *Representing Spatial Problems in SimSpace* | `schema.py`, `simspace/` |
| Conjecture | *Revising Workflows with Geometric Feedback* | `workflow.py`, `simspace/transformations.py`, `geometric_feedback.py`, `empirical_validation.py` |
| Recursion | *Recursive Evolution of Workflows and Scenes* | `memory.py`, `inference.py` |

The settings of workflow adoption are in `configs/spatial_rsi.yaml`.

## 🔧 Setup

Python 3.11 or 3.12.

```bash
pip install -e ".[test]"
python -m pytest tests -q
```

## 🚀 SimSpace

```bash
bash scripts/simspace.sh
```

The script builds example scenes for direction and relative position, renders their views, and computes the reference answer of each scene and of its transformed versions. Output goes to `outputs/simspace/`.

<p align="center"><img src="assets/simspace_scenes.gif" alt="SimSpace example scenes" width="100%"></p>

| Transformation | Effect on the scene | Direction (Camera) | Direction (Object) |
|:--|:--|:--|:--|
| Scaling | Multiplies distances by 1.5 and keeps directions | Same | Same |
| Reflection | Exchanges left and right | Left ↔ Right | Left ↔ Right |
| Permutation | Exchanges target and reference | Reversed | Recomputed |

## 📝 Citation

```bibtex
@misc{spatialrsi,
  title  = {Spatial-RSI: Recursive Harness Evolution for Agentic Spatial Reasoning},
  author = {{The Spatial-RSI authors}}
}
```
