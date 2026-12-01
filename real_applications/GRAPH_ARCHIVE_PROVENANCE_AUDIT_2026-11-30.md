# Archived 1K graph provenance check, 2026-11-30

This check concerns the paper's k-nearest-neighbor graph construction and
the Cluster reviewers' reproducibility questions. The input was
`data/other/1K/aiio_sample_1000.csv` (SHA-256
`ad1da2f37a570ecaf56171394d7ea58e9c87d55869a81384844092419633ae4c`).
The archived graph was
`cluster2026/data/1K_knn_balltree/k50/similarity_graph.npz` (SHA-256
`f68fff45771ff31c24a71862b810cfdd5bd3f2be42122f31e31a31dba2cebee2`).

On 2026-11-30, the current `cluster2026/scripts/build_knn_balltree.py`
completed on this real input with `--k-list 50 --n-jobs 4`. Its output is
under `/work/hdd/bdau/mbanisharifdehkordi/bench_scratch/graphxio_archive_builder_verify_2026-11-30/`.
Its graph NPZ has SHA-256
`44f77b33cc2034ce442cfede3e50c281a4bc1036b3514bd2c7a07195da038994`.
The new graph and archive have identical saved edge weights, features,
targets, and node counts. Their edge-index arrays differ at 87 positions
in 30 source rows. The archive has 30 self edges; the new graph has none.
The neighbor sets match for 970 of 1,000 source rows.

A direct query with `NearestNeighbors(algorithm='ball_tree', leaf_size=40,
n_neighbors=51, n_jobs=16, metric='euclidean')`, followed by
`kneighbors(X, n_neighbors=51)` and removal of the first returned neighbor,
reproduced every archived edge index and edge weight. In tied-distance
rows, dropping the first entry can leave the query node among the next
50 entries. The script's default calls `kneighbors(X=None,
n_neighbors=50)` and checks that no self neighbor remains. These are
different graph construction procedures.

The builder now exposes `--neighbor-query archived-skip-first` for exact
archive replay. A complete run on the same 1K input with this flag
produced arrays identical to the archive for all five saved NPZ fields:
`edge_index`, `edge_weight`, `num_nodes`, `features`, and `target`. The
output is under
`/work/hdd/bdau/mbanisharifdehkordi/bench_scratch/graphxio_archive_legacy_final_2026-11-30/`.
The default nonself mode remains for new graphs. A separate real-input
smoke with `--k-list 2 --no-standardize` produced 2,000 edges and no self
edges. The focused neighbor-query test passed on 2026-11-30. Exact
archive replay does not remove the 30 self edges from historical results;
the paper must describe or revisit that graph if it relies on the archive.

The archived launcher group is also not ready for a runnable public source
release. `slurm/baseline/` points to the nonexistent
`/work/hdd/bdau/mbanisharifdehkordi/IO/GNN_4_IO_5` directory and calls
scripts in the excluded `aiio-master/` copy. Eight
`cluster2026/slurm/` training templates remove a cache directory with
`rm -rf`; `cluster2026/env.sh` suppresses environment activation errors.
The archive contains fixed local paths and result directories that are
excluded from Git. A syntax-only check of 26 Python files, 43 shell
files, and 34 YAML files found no parse errors; it does not establish that
the jobs run. The archived scripts and launchers remain local pending a
source and environment repair with a real run.
