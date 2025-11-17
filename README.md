## OCLN Overlapping Community Detection

This project recreates the OCLN algorithm from
*A Local-Neighborhood Information Based Overlapping Community Detection Algorithm for Large-scale Complex Networks*
(Cheng et al., IEEE/ACM Transactions on Networking) and applies it to the provided LFR benchmark datasets.

### Project Layout

- `ocln.py` – core implementation of the three-phase OCLN algorithm (initialization, expansion, filtering),
  plus helpers for loading data and evaluating the Omega Index.
- `run_ocln.py` – CLI entry point that loads the datasets, runs the detector, writes the detected
  communities, and exports a JSON summary (size statistics + Omega Index when ground truth is provided).
- `compare_algorithms.py` – reproduces paper-sourced runtime/community-count comparisons between OCLN and
  SCP/LFM/LC/FOCS/NISE on the Amazon, DBLP, and YouTube graphs, emitting publication-ready plots.
- `lfr_1000_edges.csv` – undirected edge list for 1k-node LFR benchmark network.
- `lfr_1000_communities.csv` – overlapping ground-truth communities for the same network.

### Usage

1. Ensure dependencies are installed (only `pypdf` was required to inspect the paper; the algorithm itself uses Python stdlib).
2. From the repository root, run:

   ```
   python run_ocln.py --edges lfr_1000_edges.csv --truth lfr_1000_communities.csv
   ```

   Optional flags:

   - `--p` – controls local-neighborhood expansion aggressiveness (default `4.0`, as recommended in the paper).
   - `--beta` – belonging coefficient threshold for community filtering (default `0.2`).
   - `--communities_out` – CSV output path for predicted memberships.
   - `--summary_out` – JSON report path.

3. Inspect:
   - `ocln_predicted_communities.csv` for `(community_id, node)` assignments.
   - `ocln_summary.json` for size stats and the Omega Index versus the ground truth cover.

### Paper Comparison Plots

Run:

```
python compare_algorithms.py
```

The script encodes the Table 4 values from the OCLN paper, then outputs:

- `comparison_outputs/*_comparison.png` – paired bar charts (runtime vs. number of detected communities)
  for Amazon, DBLP, and YouTube across SCP/LFM/LC/FOCS/NISE/OCLN.
- `comparison_outputs/comparison_summary.json` – relative speedups of each algorithm vs. OCLN per dataset.

### Notes

- The implementation follows Algorithms 1–4 and the local connectedness strength definition (Eq. 7) from the paper.
- The Omega Index implementation offers a practical overlapping-partition quality indicator for the provided dataset.
- For larger datasets, the script keeps the linear-time behavior emphasized in the research by only evaluating neighbors
  of newly added nodes during expansion.


