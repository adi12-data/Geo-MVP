<p align="center">
  <img src="assets/banner.png" width="100%" alt="GeoMVP: Geometry-Guided Model-Based View Planning for 3D Surface Coverage">
</p>

<p align="center">
  <b>Arkaprabha Chakraborty</b><sup>1</sup> &nbsp;&nbsp;
  <b>Soumyajoy Kundu</b><sup>2</sup> &nbsp;&nbsp;
  <b>Aditya Khandelwal</b><sup>3</sup>
  <br>
  <sub>
    <sup>1</sup> Chennai Mathematical Institute, Chennai &nbsp;
    <sup>2</sup> Indian Institute of Science, Bengaluru &nbsp;
    <sup>3</sup> Datakulture, Sedin Technologies Pvt. Ltd., Chennai
  </sub>
</p>

<p align="center">
  <a href="https://arxiv.org/submit/8622026/view">
    <img alt="arXiv" src="https://img.shields.io/badge/arXiv-Preprint-b31b1b?logo=arxiv&logoColor=white">
  </a>
  <a href="https://iris.shaastra.org/">
    <img alt="IRIS 2027" src="https://img.shields.io/badge/IRIS%202027-Poster%20Presentation-1e3a8a">
  </a>
  <img alt="Springer LNEE" src="https://img.shields.io/badge/Springer%20LNEE-Under%20Review-orange">
  <img alt="Code" src="https://img.shields.io/badge/Code-Coming%20Soon-64748b?logo=github&logoColor=white">
</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.10%2B-3776ab?logo=python&logoColor=white">
  <img alt="License" src="https://img.shields.io/badge/License-MIT-green">
  <img alt="Open3D" src="https://img.shields.io/badge/Open3D-Ray%20Casting-blue">
  <img alt="Demo" src="https://img.shields.io/badge/Demo-Streamlit-ff4b4b?logo=streamlit&logoColor=white">
  <a href="https://modelnet.cs.princeton.edu/#">
  <img alt="Dataset" src="https://img.shields.io/badge/Dataset-ModelNet40-orange">
  </a>
</p>


If you already have the 3D model of a part, you can decide where the cameras go before you install any of them. GeoMVP takes a mesh and picks a small set of views that covers its surface and sees it close to head-on.

<div align="center">
<table>
  <tr>
    <td align="center" width="50%">
      <a href="https://arxiv.org/submit/8622026/view"><img src="assets/paper_thumbnail.png" height="340" alt="First pages of the GeoMVP paper"></a><br>
      <a href="https://arxiv.org/submit/8622026/view"><b>Read the paper on arXiv</b></a>
    </td>
    <td align="center" width="50%">
      <a href="poster/GeoMVP_Poster_IRIS2027.pdf"><img src="assets/poster_thumbnail.png" height="340" alt="GeoMVP poster for IRIS 2027"></a><br>
      <a href="poster/GeoMVP_Poster_IRIS2027.pdf"><b>See the poster</b></a>
    </td>
  </tr>
</table>
</div>

## Same number of cameras, better angles

<table>
  <tr>
    <td width="50%"><img src="assets/figures/fig1_uniform_sampling.png" alt="A cup surrounded by 27 evenly spread cameras. Part of the inside is orange, seen only at a grazing angle."></td>
    <td width="50%"><img src="assets/figures/fig2_geomvp.png" alt="The same cup with 27 cameras placed by GeoMVP. The whole surface is green, seen at a good angle."></td>
  </tr>
  <tr>
    <td align="center"><b>Evenly spread (Fibonacci sphere)</b><br>90.0% of the surface seen well</td>
    <td align="center"><b>GeoMVP</b><br>100.0% of the surface seen well</td>
  </tr>
</table>

"Seen well" means a viewing-angle cosine of at least 0.70, so the camera is within about 45° of the surface normal. This is one example mesh with 27 cameras each. Averages over 400 meshes are [below](#results).

## How it works

<p align="center">
  <img src="assets/figures/fig7_pipeline_diagram.png" width="100%" alt="The four steps of GeoMVP: seeding, two greedy stages, pruning, and the final camera set">
</p>

1. **Seed.** Start with 26 views on a sphere, plus up to 8 near places where the mesh bends most.
2. **Cover.** Add the view with the largest gain until 90% of the area is seen at cos θ ≥ 0.40.
3. **Refine.** Go back to patches that are covered but not yet seen well, and raise the bar to cos θ ≥ 0.70.
4. **Prune.** Drop views that overlap too much, as long as the covered area stays above a floor.

## Results

Share of the surface seen at each viewing-angle threshold, averaged over 400 ModelNet40 meshes. Every method uses the same number of cameras on each mesh, except the two rings (rounded up to an even number) and the fixed six-view rig.

| Method | Cameras | Seen at all | cos θ ≥ 0.40 | cos θ ≥ 0.60 | cos θ ≥ 0.70 |
|:--|--:|--:|--:|--:|--:|
| **GeoMVP** | **48.6** | **80.0** | **78.8** | **77.5** | **76.7** |
| Fibonacci sphere | 48.6 | 78.5 | 76.7 | 75.1 | 73.9 |
| Farthest-point sampling | 48.6 | 78.6 | 76.6 | 75.0 | 73.6 |
| Random sphere | 48.6 | 78.2 | 75.9 | 73.5 | 71.5 |
| Dual ring, ±30° | 49.2 | 77.0 | 73.8 | 68.7 | 63.2 |
| Six views, fixed | 6.0 | 66.5 | 58.5 | 55.7 | 53.1 |
| Dual ring, ±60° | 49.2 | 75.2 | 66.9 | 48.3 | 37.3 |

- At cos θ ≥ 0.70, GeoMVP is 2.8 points ahead of Fibonacci (95% CI 2.4 to 3.2) and best in 39 of 40 object classes.
- With 48.6 cameras it reaches 98% of what a 300-camera Fibonacci sphere covers.
- Pruning takes the set from 56.9 cameras to 48.6 with no loss at cos θ ≥ 0.70.

<p align="center">
  <img src="assets/figures/fig10_ablation_scatter.png" width="100%" alt="Coverage against mean camera count. GeoMVP sits above the Fibonacci curve at 48.6 cameras and 76.7 percent. Variants with a count-based pruning floor fall below the curve.">
</p>

The pruning floor matters a lot. Our first version measured it by triangle count. It kept only 16.4 cameras, but lost 11.8 points of coverage. Measuring the floor by area fixed that.

### Limits

- You need the mesh in advance.
- All tests are on ModelNet40, where 10 of the 400 meshes are watertight. We haven't tried physical scans.
- We haven't tested curvature seeding against uniform seeding, so we can't say how much it helps.
- Planning takes about 229 seconds per mesh on a CPU.

## What's in this repository

| Path | Contents |
|:--|:--|
| [`poster/`](poster) | The IRIS 2027 poster, ready to print |
| [`assets/figures/`](assets/figures) | Figures from the poster |
| [`docs/index.html`](docs/index.html) | Interactive 3D camera plans. Download the file and open it in a browser. Its charts use the numbers in `results/` |
| [`results/`](results) | Raw numbers from a run on a different set of 400 meshes. See the [note](results/README.md) on how they differ from the paper |

The planner and the experiment scripts aren't here yet. We'll add them with setup instructions, under the MIT license.

## Citation

```bibtex
@misc{chakraborty2027geomvp,
  title  = {GeoMVP: Geometry-Guided Model-Based View Planning for 3D Surface Coverage},
  author = {Chakraborty, Arkaprabha and Kundu, Soumyajoy and Khandelwal, Aditya},
  year   = {2027},
  note   = {Accepted for poster presentation at IRIS 2027}
}
```

## Contact

Questions are welcome: open an issue, or write to arkaprabhac.mds2025@cmi.ac.in.
