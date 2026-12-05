"""Read expression data, build interaction networks, and summarize and plot SDHE."""

import gzip
from pathlib import Path
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


BOX_COLORS = [
    "#8DB6D2", "#F0A06B", "#91A8D0", "#4C72B0",
    "#78A890", "#C78DBD", "#E2C568", "#72B7B2",
]


def read_expression(path):
    # Read the original header before pandas disambiguates duplicate sample IDs.
    header = pd.read_csv(path, sep="\t", header=None, nrows=1, dtype=str, na_filter=False).iloc[0]
    if header.iloc[0] != "gene" or len(header) < 2:
        raise ValueError("Expected a gene column followed by sample columns")
    if header.duplicated().any() or header.iloc[1:].str.strip().eq("").any():
        raise ValueError("Expression matrices must have unique, nonempty sample IDs")
    if hasattr(path, "seek"):
        path.seek(0)
    frame = pd.read_csv(path, sep="\t", converters={"gene": str}, float_precision="round_trip")
    if frame["gene"].str.strip().eq("").any():
        raise ValueError("Expression matrices must have a nonempty gene ID in every row")
    return frame.set_index("gene").astype(np.float32)


def _string_files(directory, species):
    names = {"human": "9606", "homo sapiens": "9606", "人": "9606", "人类": "9606",
             "mouse": "10090", "mus musculus": "10090", "小鼠": "10090", "鼠": "10090"}
    species = str(species).strip().lower()
    taxid = names.get(species, species)
    if not taxid.isdecimal():
        raise ValueError("Use 'human', 'mouse' or a numeric NCBI taxonomy ID for species")
    directory = Path(directory)
    files = {p.name.removesuffix(".gz"): p for p in sorted(directory.glob(f"{taxid}.*"))
             if p.is_file() and p.name.endswith((".txt", ".txt.gz"))}

    # Use the study's source pair when it is present, then look for a matching release.
    preferred = {"9606": ("9606.protein.aliases.v10.5.txt", "9606.protein.links.v10.5.txt"),
                 "10090": ("10090.mmuAliase.txt", "10090.protein.links.txt")}
    if taxid in preferred and all(name in files for name in preferred[taxid]):
        return tuple(files[name] for name in preferred[taxid])
    releases = {}
    for name in files:
        match = re.fullmatch(rf"{taxid}\.protein\.aliases(?:\.v(\d+(?:\.\d+)*))?\.txt", name)
        links = name.replace(".aliases", ".links")
        if match and links in files:
            version = tuple(map(int, match[1].split("."))) if match[1] else ()
            releases[version] = (files[name], files[links])
    if not releases:
        raise FileNotFoundError(f"Missing a matching pair of STRING aliases and links files "
                                f"for taxon {taxid} in {directory}")
    return releases[max(releases)]


def _open_text(path):
    opener = gzip.open if path.suffix == ".gz" else open
    return opener(path, "rt", encoding="utf-8-sig", errors="replace")


def build_ppi_edges(genes, species, confidence, string_dir):
    """Return unique undirected STRING edges labeled with the input gene IDs.

    Aliases match case-insensitively. Each protein takes the last matching alias
    in the source file. Gene IDs equal after stripping and uppercasing use the
    first input spelling. Confidence is on the 0–1 scale.
    """
    if not 0 <= confidence <= 1:
        raise ValueError("confidence must be between 0 and 1")
    cutoff = round(confidence * 1000)
    aliases, links = _string_files(string_dir, species)
    panel = {}
    for gene in genes:
        key = str(gene).strip().upper()
        if key:
            panel.setdefault(key, gene)

    protein_genes = {}
    with _open_text(aliases) as stream:
        for line in stream:
            if line.startswith("#"):
                continue
            fields = line.rstrip("\r\n").split("\t") if "\t" in line else line.split()
            # Some mouse exports store the taxonomy ID in a separate column.
            offset = int(len(fields) >= 3 and fields[0].strip().isdigit())
            if len(fields) < offset + 2:
                continue
            alias = fields[offset + 1].strip().upper()
            if alias in panel:
                protein_genes[fields[offset].strip().split(".", 1)[-1]] = alias

    edges = set()
    with _open_text(links) as stream:
        header = next((line.lstrip().lstrip("#").split() for line in stream if line.strip()), [])
        if "combined_score" not in header:
            raise ValueError(f"Expected a combined_score column in {links}")
        score_column = header.index("combined_score")
        min_fields = max(2, score_column + 1)
        for line in stream:
            fields = line.split()
            if len(fields) < min_fields:
                continue
            a = protein_genes.get(fields[0].split(".", 1)[-1])
            b = protein_genes.get(fields[1].split(".", 1)[-1])
            if a is None or b is None or a == b:
                continue
            try:
                score = int(float(fields[score_column]))
            except (ValueError, OverflowError):
                continue
            if score >= cutoff:
                edges.add(tuple(sorted((a, b))))
    return [(panel[a], panel[b]) for a, b in sorted(edges)]


def stage_labels(stages):
    """Shorten a shared 'Stage ' prefix and preserve all other stage labels."""
    labels = [str(stage) for stage in stages]
    if all(label.startswith("Stage ") and label[6:].strip() for label in labels):
        return [label[6:] for label in labels]
    return labels


def fit_stage_labels(ax):
    """Give crowded labels vertical space without changing plots that already fit."""
    fig = ax.figure
    ticks = ax.get_xticklabels()
    bounds = [tick.get_window_extent() for tick in ticks]
    if not bounds:
        return
    gap = fig.dpi * 0.05
    if (bounds[0].x0 >= 0 and bounds[-1].x1 <= fig.bbox.width
            and all(a.x1 + gap <= b.x0 for a, b in zip(bounds, bounds[1:]))):
        return

    width, height = fig.get_size_inches()
    left, bottom, ax_width, ax_height = ax.get_position().bounds
    xmin, xmax = ax.get_xlim()
    step = ax.bbox.width / (xmax - xmin)
    width *= max(1, (max(box.height for box in bounds) + gap) / step)
    extra_height = max(box.width for box in bounds) / fig.dpi
    fig.set_size_inches(width, height + extra_height)
    for tick in ticks:
        tick.set_rotation(90)
    if fig.get_layout_engine() is None:
        ax.set_position([left, (bottom * height + extra_height) / (height + extra_height),
                         ax_width, ax_height * height / (height + extra_height)])


def summarize(scores, order):
    """Return the sample count and mean SDHE for each stage."""
    rows = []
    for stage in order:
        values = scores.loc[scores["stage"].eq(stage), "SDHE"]
        rows.append({"stage": stage, "n": len(values), "mean_SDHE": values.mean()})
    return pd.DataFrame(rows, columns=["stage", "n", "mean_SDHE"])


def plot_curve(summary, output):
    stages = summary["stage"].tolist()
    positions = np.arange(1, len(stages) + 1)
    with plt.rc_context({"font.family": "sans-serif", "font.size": 10, "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False}):
        fig, ax = plt.subplots(figsize=(max(4.5, 0.85 * len(stages)), 3.6), layout="constrained")
        ax.plot(positions, summary["mean_SDHE"], color="#D62728", marker="D", lw=1.8)
        ax.set_xticks(positions, stage_labels(stages))
        ax.set_xlim(0.55, len(stages) + 0.45)
        ax.set_xlabel("Stage")
        ax.set_ylabel("SDHE")
        fit_stage_labels(ax)
        for fmt in ["png", "pdf"]:
            fig.savefig(output / f"sdhe_curve.{fmt}", dpi=300)
        plt.close(fig)


def plot_boxplot(scores, summary, output):
    """Save the case distributions and stage means as a PNG and vector PDF."""
    stages = summary["stage"].tolist()
    labels = stage_labels(stages)
    values = [
        scores.loc[scores["stage"].eq(stage), "SDHE"].to_numpy()
        for stage in stages
    ]
    positions = np.arange(1, len(stages) + 1)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)

    with plt.style.context("default"), plt.rc_context({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
        "pdf.fonttype": 42,
    }):
        width, height = 10.0, 7.6
        left, right, bottom, top = 1.8, 0.35, 1.2, 0.4
        fig = plt.figure(figsize=(width, height), dpi=300, layout="none")
        ax = fig.add_axes([left / width, bottom / height,
                           (width - left - right) / width, (height - bottom - top) / height])
        boxplot = ax.boxplot(
            values, positions=positions, widths=0.62, patch_artist=True, showfliers=False,
            tick_labels=labels, medianprops={"color": "#3F3F3F", "linewidth": 5},
            whiskerprops={"color": "#555555", "linewidth": 4},
            capprops={"color": "#555555", "linewidth": 4},
            boxprops={"edgecolor": "#4A4A4A", "linewidth": 4},
        )
        for i, box in enumerate(boxplot["boxes"]):
            box.set_facecolor(BOX_COLORS[i % len(BOX_COLORS)])
            box.set_alpha(0.88)
        ax.plot(positions, summary["mean_SDHE"], color="#D62728",
                linewidth=5, marker="D", markersize=9, zorder=4)
        ax.set_xlabel("Stage", fontsize=28, fontweight="bold")
        ax.set_ylabel("SDHE", fontsize=28, fontweight="bold")
        ax.tick_params(axis="both", labelsize=28)
        ax.grid(False)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_linewidth(4)
        fit_stage_labels(ax)
        for ext in ("png", "pdf"):
            fig.savefig(output / f"sdhe_boxplot.{ext}", dpi=300, facecolor="white")
        plt.close(fig)
