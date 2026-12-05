# SDHE: Sample-perturbed differential hypergraph entropy for identifying critical states in complex biological systems

## Overview

Complex biological systems often transition from one state to another, with the critical state representing a key window for early warning and timely intervention, yet detecting the impending transition from limited samples remains difficult. Existing network-based approaches primarily characterize pairwise relationships and may overlook the coordinated, higher-order molecular reorganization that occurs before observable phenotypic changes.

In this study, we introduce sample-perturbed differential hypergraph entropy (SDHE), a computational framework for identifying critical states and associated signaling modules at the individual sample level. SDHE constructs a phenotype-specific differential hypergraph and uses changes in hyperedge entropy to quantify how each sample perturbs higher-order molecular associations relative to a stable reference state. By integrating these changes into a sample-specific entropy score, SDHE captures higher-order molecular perturbations associated with emerging biological instability.

![SDHE workflow for identifying the critical state from changes in hyperedge entropy](Overview.png)

## Usage

**Step 1. Set up the environment**

From the repository directory, create the environment and activate it. Conda installs the packages listed in [environment.yaml](environment.yaml).

```bash
conda env create -f environment.yaml
conda activate sdhe
```

**Step 2. Prepare the input data**

The example data are stored in `./data/`.

Organize your input files as shown below.

```text
SDHE/
├── run.ipynb
├── environment.yaml
└── data/
    └── <dataset>/
        ├── reference.tsv.gz
        ├── cases.tsv.gz
        └── stages.tsv
```

**Step 3. Calculate SDHE to identify the critical state**

Open `run.ipynb` in JupyterLab and select **Run All Cells**. To launch it from the repository directory, use the following command. [Open the notebook](run.ipynb)

```bash
python -m jupyterlab run.ipynb
```

The notebook writes its results to `results/`.

- `sample_sdhe.csv` gives the SDHE of each case. `stage_summary.csv` gives the sample count and mean SDHE for each stage.
- `sdhe_curve.png` shows the stage means, and `sdhe_boxplot.png` shows the sample distributions with those means connected by a line. Both figures are also saved as PDF. Every case is included in the boxplots and stage means.
- `edge_abs_delta_entropy_array.csv` gives each sample's absolute entropy change (Local SDHE) for each hyperedge, indexed by its center gene. `stage_hypergraphs.json` records the center and members of each stage's hyperedges, and `edge_weights_all.pkl.gz` stores the sample-specific weights of their members.

<!-- Example output figure -->

## Citation

Liu X, Zhong J, Liu R. SDHE: Sample-perturbed differential hypergraph entropy for identifying critical states in complex biological systems.

## Contact

- Xiaobei Liu: [ma_liuxiaobei@mail.scut.edu.cn](mailto:ma_liuxiaobei@mail.scut.edu.cn)
- Jiayuan Zhong: [Zjiayuan@foshan.edu.cn](mailto:Zjiayuan@foshan.edu.cn)
