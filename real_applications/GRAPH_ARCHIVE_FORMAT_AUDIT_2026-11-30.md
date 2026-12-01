# Similarity archive format check, 2026-11-30

The archived `cluster2026/scripts/build_knn_balltree.py` writes
`edge_index` with shape `(2, E)`, `edge_weight` with shape `(E,)`, and
`num_nodes` into its NPZ graph. The earlier
`scripts/preprocessing/compute_similarity.py` writes `edges` with shape
`(E, 2)` and `weights` with shape `(E,)`. Scipy also has its own sparse NPZ
format. All three appear in this codebase.

The existing `io_bottleneck_analyzer/core/data_loader.py` supported only
Scipy sparse NPZ. A read of the actual
`cluster2026/data/1K_knn_balltree/k50/similarity_graph.npz` failed with
`ValueError: The file ... does not contain a sparse array or matrix.`
Its inspected keys are `edge_index`, `edge_weight`, `num_nodes`, `features`,
and `target`; its edge index shape is `(2, 50000)` and it reports 1000 nodes.

The loader now accepts both project NPZ layouts, checks edge and weight
shapes, node bounds and the declared node count, and converts to CSR. On
the real 1K archive, the repaired loader returned shape `(1000, 1000)`
with 50,000 stored edges. Saved edge `(0, 201)` has weight
`1.017439842224121` in both the archive and loaded matrix. The focused
suite in `scripts/test/test_similarity_matrix_formats.py` passed all four
tests on 2026-11-30.
