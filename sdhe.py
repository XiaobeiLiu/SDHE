"""Sample-perturbed differential hypergraph entropy (SDHE)."""

import numpy as np
import pandas as pd


def _pcc(expression):
    """Pearson correlations between gene rows. Constant rows have undefined PCC."""
    with np.errstate(invalid="ignore", divide="ignore"):
        matrix = np.corrcoef(expression).astype(np.float32)
    np.fill_diagonal(matrix, np.nan)
    return matrix


def _stage_edges(reference_pcc, stage_pcc, interactions, n_reference, threshold):
    """Select PPI edges using the reference-normalized change in correlation."""
    left, right = interactions.T
    r0 = reference_pcc[left, right]
    delta = stage_pcc[left, right] - r0
    denominator = np.maximum(1 - r0**2, np.float32(1e-12))
    # Evaluate the reference-scaled statistic in float32 before comparing S in float64.
    scale = n_reference - 1
    statistic = delta / (denominator / np.float32(scale))
    scores = np.abs(statistic).astype(np.float64) / scale
    return interactions[scores > threshold]


def _centered_hyperedges(n_genes, edges):
    """Map each retained triangle union to the first gene that formed it."""
    neighbors = [set() for _ in range(n_genes)]
    for left, right in edges:
        neighbors[left].add(right)
        neighbors[right].add(left)

    candidates = {}
    for center, adjacent in enumerate(neighbors):
        members = {node for node in adjacent if not adjacent.isdisjoint(neighbors[node])}
        if members:
            candidates.setdefault(frozenset(members | {center}), center)

    return {center: np.array(sorted(members), dtype=int) for members, center in candidates.items()
            if not any(members < other for other in candidates)}


def _entropy(pcc, member_rows, member_pairs, n_gene_rows, *, return_weights=False):
    """Compute normalized Shannon entropy, optionally retaining the incidence weights."""
    # Each actual hyperedge has one column. Retain the gene row order for summation.
    weights = np.zeros((n_gene_rows, max(2, len(member_rows))), dtype=np.float32)
    for k, (rows, (left, right)) in enumerate(zip(member_rows, member_pairs)):
        values = np.abs(pcc[left, right])
        if np.isfinite(values).all():
            weights[rows, k] = values.mean(axis=1)
        else:
            for row, correlations in zip(rows, values):
                finite = correlations[np.isfinite(correlations)]
                if finite.size:
                    weights[row, k] = finite.mean()

    totals = weights.sum(axis=0)
    active = totals > 0
    entropy = np.zeros(weights.shape[1], dtype=np.float32)
    w = weights[:, active]
    eps = 1e-12
    probabilities = w / (totals[active] + eps)
    counts = (w > 0).sum(axis=0)
    raw = -(probabilities * np.log(probabilities + eps)).sum(axis=0)
    entropy[active] = np.divide(raw, np.log(counts) + eps,
                                out=np.zeros_like(raw), where=counts >= 2)
    entropy = entropy[:len(member_rows)].astype(np.float64)
    if return_weights:
        return entropy, [weights[rows, k] for k, rows in enumerate(member_rows)]
    return entropy


def _local_pairs(members):
    """Row-wise lookup of correlations with all other members of a hyperedge."""
    size = len(members)
    grid = np.broadcast_to(members, (size, size))
    others = grid[~np.eye(size, dtype=bool)].reshape(size, size - 1)
    return members[:, None], others


def run_sdhe(reference, cases, stages, ppi_edges, threshold=None, *, return_details=False):
    """Return sample, stage and SDHE for each column of `cases`, in input order.

    `reference` and `cases` are gene-by-sample expression DataFrames with the
    same ordered gene IDs and disjoint sample IDs. `stages` is a Series indexed
    by case sample ID. `ppi_edges` contains undirected gene ID pairs. `threshold`
    is a nonnegative cutoff for the stage-level score S (strict inequality).
    Its default is 2/N, where N is the number of reference samples.

    All samples in a stage define its hypergraph. Each sample is then appended
    individually to the reference group to perturb the weights on that hypergraph.
    SDHE sums the absolute local entropy changes over its hyperedges.

    With return_details=True, return (scores, signed_deltas, edge_weights,
    stage_hypergraphs). Each signed_deltas row is one sample, with a column for
    each possible center gene. Absent hyperedges have NaN entries. edge_weights
    maps sample -> edge ID -> member gene -> mean absolute perturbed PCC
    (this weight is normalized within its hyperedge before entropy is computed).
    stage_hypergraphs maps stage -> edge ID -> {center_gene, members}.
    The integer after 'e' in an edge ID is the center's zero-based gene row.
    """
    if reference.shape[1] < 2 or reference.shape[0] < 2 or cases.shape[1] == 0:
        raise ValueError("Provide at least two genes, two reference samples and one case sample")
    if threshold is None:
        threshold = 2.0 / reference.shape[1]
    if not np.isfinite(threshold) or threshold < 0:
        raise ValueError("threshold must be a finite, nonnegative number")
    if not reference.index.is_unique or not reference.index.equals(cases.index):
        raise ValueError("Expression matrices need the same unique gene IDs in the same order")
    if (not reference.columns.is_unique or not cases.columns.is_unique
            or not reference.columns.intersection(cases.columns).empty):
        raise ValueError("Reference and case sample IDs must be unique and disjoint")
    if not stages.index.is_unique:
        raise ValueError("Provide one stage per case sample ID")
    stages = stages.reindex(cases.columns)
    if stages.isna().any():
        raise ValueError("Missing stage for at least one case sample")

    ref = reference.to_numpy(dtype=np.float32)
    case = cases.to_numpy(dtype=np.float32)
    if not np.isfinite(ref).all() or not np.isfinite(case).all():
        raise ValueError("Expression matrices must contain only finite numbers")
    gene_index = {gene: i for i, gene in enumerate(reference.index)}
    interactions = {tuple(sorted((gene_index[a], gene_index[b]))) for a, b in ppi_edges
                    if a != b and a in gene_index and b in gene_index}
    interactions = np.array(sorted(interactions), dtype=int).reshape(-1, 2)
    r0 = _pcc(ref)
    scores = np.zeros(case.shape[1])
    if return_details:
        signed_deltas = np.full((case.shape[1], len(ref)), np.nan, dtype=np.float64)
        edge_weights = {sample: {} for sample in cases.columns}
        stage_hypergraphs = {}

    for stage in stages.unique():
        positions = np.flatnonzero(stages.to_numpy() == stage)
        augmented = np.concatenate((ref, case[:, positions]), axis=1)
        selected = _stage_edges(r0, _pcc(augmented), interactions, ref.shape[1], threshold)
        centered = _centered_hyperedges(len(ref), selected)
        edges = list(centered.values())
        if return_details:
            centers = np.array(list(centered), dtype=int)
            graph = {
                f"e{center}": {"center_gene": reference.index[center],
                               "members": reference.index[members].tolist()}
                for center, members in centered.items()
            }
            stage_hypergraphs[stage] = graph
        if not edges:
            continue

        # Only genes belonging to a retained hyperedge enter sample entropy.
        genes = np.unique(np.concatenate(edges))
        member_pairs = [_local_pairs(np.searchsorted(genes, members)) for members in edges]
        baseline = _entropy(r0[np.ix_(genes, genes)], edges, member_pairs, len(ref))
        sample_matrix = np.empty((len(genes), ref.shape[1] + 1), dtype=np.float32)
        sample_matrix[:, :-1] = ref[genes]
        for position in positions:
            sample_matrix[:, -1] = case[genes, position]
            result = _entropy(_pcc(sample_matrix), edges, member_pairs, len(ref),
                              return_weights=return_details)
            if return_details:
                perturbed, weights = result
                edge_weights[cases.columns[position]] = {
                    edge_id: dict(zip(info["members"], values.tolist()))
                    for (edge_id, info), values in zip(graph.items(), weights)
                }
            else:
                perturbed = result
            delta = perturbed - baseline
            scores[position] = np.abs(delta).sum()
            if return_details:
                signed_deltas[position, centers] = delta

    sample_scores = pd.DataFrame({"sample": cases.columns, "stage": stages.to_numpy(), "SDHE": scores})
    if return_details:
        local = pd.DataFrame(signed_deltas, index=cases.columns.rename("sample"),
                             columns=reference.index)
        return sample_scores, local, edge_weights, stage_hypergraphs
    return sample_scores
