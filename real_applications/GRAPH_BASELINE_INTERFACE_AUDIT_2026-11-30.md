# Graph baseline interface check, 2026-11-30

The Cluster reviewers asked whether the reported effect comes from GAT or
another graph layer. `cluster2026/scripts/train_baseline.py` imports
`src/models/baselines.py` for SAGE, GIN, GINE, TransformerConv, and GCN.
These are architectural controls for the paper claim. They must use the
same supervised row set, target shape, split, and training loop as GAT.

The saved `GraphBaselineNetwork.forward` applies `squeeze(-1)` to the
predictor output. A three-node source smoke returned shape `(3,)`, while
`IOPerformanceGAT.forward` and the current trainer use `(3, 1)`. The
mini-batch trainer now rejects the mismatch rather than broadcasting it.
The constructor's `dtype` argument also left all parameters at float32. A
float64 smoke failed with `RuntimeError: mat1 and mat2 must have the same
dtype, but got Double and Float`. The interface repair removes the squeeze
and converts model parameters and inputs to the requested dtype. Test all
supported operators on a graph with saved edge weights, then run one
train/evaluate step with the actual trainer. These checks are not evidence
that any graph baseline beats GAT.

On 2026-11-30, all seven tests in
`scripts/test/test_graph_baseline_interface.py` passed in the shared
Python environment. The test covers one training and evaluation step for
SAGE, GIN, GINE, TransformerConv, GAT, and GCN, plus a float64 forward
pass. It does not establish a performance ranking.

The old `slurm/baseline/` scripts are a separate AIIO baseline launcher.
They refer to `/work/hdd/bdau/mbanisharifdehkordi/IO/GNN_4_IO_5` and
`aiio-master/`, which are not the current GraphXIO repository or a published
dependency. Do not use those scripts for a paper comparison until their
source and environment are repaired and a real smoke run passes.
