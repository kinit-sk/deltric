# DelTriC Reassignment Lab

A local investigation workspace for anomaly reassignment. Uses the existing
DelTriC Python environment and a browser; there is no frontend build, CDN,
database service, or extra server dependency.

From the repository root:

```bash
./deltric_lab/run.sh
```

The launcher opens `http://127.0.0.1:8765`. Use `--no-browser` to keep the
launcher from opening a tab, or `--port 8766` if the port is occupied. Stop
the server with Ctrl+C. Saved work stays on disk.

## Cloud deployment (tailnet-only)

The lab runs on the KInIT cloud at **http://10.200.0.168:8765** for everyone
on the KInIT VPN/tailnet. No application login: the address comes from the
`ext02-vpn` floating-IP pool, which is only routed through the VPN, and the
`deltric-lab` security group admits port 8765 only from the VPN subnet
(`10.200.0.0/24`), the tailnet range (`100.64.0.0/10`), and the internal
`192.168.2.0/24` network.

- VM `deltric-lab`, CPU flavor `SCS-4V-16-50` (4 vCPU, 16 GB), Ubuntu 24.04,
  50 GB persistent boot volume; no GPU. SSH via `ssh-icmp` with the
  `martin-senkyr-key` key pair (`~/.ssh/id_ed25519_kinit`).
- Code and development datasets live in `~/deltric` on the VM (holdout,
  source, and raw directories excluded, as in the local runner). Recorded
  case JSONs had their `source` paths rewritten to the VM checkout.
- Python env `deltric_minimal/.venv` pins the same versions as the laptop
  venv (numpy 2.5.2, scipy 1.18.0, scikit-learn 1.9.0, umap-learn 0.5.12,
  numba 0.67.0, matplotlib 3.11.1, networkx 3.6.1, pandas 3.0.5,
  statsmodels 0.14.6); pins in `~/requirements-lab.txt`.
- systemd unit `deltric-lab.service` runs
  `server.py --host 0.0.0.0 --port 8765 --public-host 10.200.0.168 --no-browser`
  with single-threaded BLAS/numba. Restart: `sudo systemctl restart deltric-lab`;
  logs: `journalctl -u deltric-lab`.
- Saved work (cases, experiments, notes, workspaces) persists on the VM
  volume and is shared by all tailnet users. To sync new local work, rsync
  `deltric_lab/data/` and any new datasets, then restart the service.

Connect first: `sudo tailscale up --login-server http://vpn.cloud.kinit.sk
--accept-routes` (see the KInIT cluster wiki). The server still rejects
foreign `Host` headers and cross-origin requests.

## Investigating a case

1. Open a recorded dataset. **Findings** lists absorbed anomalies, member-likeness
   rejections, normal claims that disagree with the source majority, and normals
   still unassigned. Sort by cost or claim order, or search for a point ID. A row
   opens Explore at the relevant claim or final decision.
2. In **Explore**, choose **After / before**, **After / truth**, or
   **Active / recorded** from the comparison selector. **Plot settings** contains
   graph layers, source-cluster focus, linked cameras, and PNG export. Scroll to
   zoom, drag to pan, click to inspect, or Shift-drag to select a region. **Focus
   mode** expands the plot.
3. Switch between reassignment and the reconstructed **Full pipeline**.
   **First harm** opens the first absorbed anomaly. **Next normal claim** cycles
   through claims whose truth matches the destination's fixed-source majority.
   Space plays or pauses, arrows step, F fits, S splits, and Escape clears selection.
4. The inspector shows the claim or proposal path and the cost of each hop.
   For a member-likeness rejection, it lists the checks that fired, the measured
   spacing and centroid distance, their thresholds, and neighbor votes.
   **Queue attempts** also shows budget, ownership, and single-hop-cap evidence.
5. **Cost anatomy** compares accepted claim costs, hop ratios, and source
   contamination. Click a ratio point to inspect it. **Experiments** compares
   saved runs and can recalculate a run's settings on the latest recorded case.
   **Findings → Changes vs recorded default** shows whose final assignment differs.
6. **Point link** opens a shareable dataset, run, point, and frame. Opening a
   point link leaves the saved workspace alone. A link to the recorded default
   follows later refreshes of that case. Saved experiment links use their frozen
   baseline. **Notebook** saves observations with the run, point, and frame.
   **Export evidence** downloads metrics, claims, rejections, queue attempts,
   notes, and the visible workspace.

In the refreshed **Gaia NGC 2632** run, reassignment recovered nine normals,
absorbed no true anomalies, and rejected 11 proposals. For a run with both
outcomes, compare **Absorbed anomalies** and **Member-likeness rejections** in
**Gaia IC 2391**.

## Normal examples

Reassignment also recovers normal points. Comparing those claims with the
harmful ones shows what a healthy claim looks like. Choose **Normal examples**
in the dataset filter, or sort by **Best Δ F1**. **Normal claim** in the replay
bar (or **Inspect a normal claim** in the empty inspector) steps to the next
claim of a true normal whose destination's fixed normal sources mostly share
its truth label. Repeated clicks cycle through these claims. The point filter
separates **Normal claims · majority match** from **mismatch**, and the
inspector states the destination's majority label.

| Dataset (search term) | What to look at |
| --- | --- |
| `blobs_varied_density__d2__n2000__anom10` | Reassignment helps: F1 0.51 → 0.72, ARI 0.73 → 0.91. All 199 normal claims match; only 4 anomalies are absorbed. Point 1136 (claim 3) is a one-hop claim from source 828 into cluster 66: 368 fixed sources, no anomalies, cost 2.37. |
| `11_v2_moons_2d_2500__anom10` | F1 +0.13. All 149 normal claims match, but 29 anomalies are absorbed. This mixed case shows good and bad claims side by side. Normal claims start at claim 9 (point 1057). |
| `other/square` | A clean run: 146 normal claims, all matching, and no anomalies in the data. |
| `gaia_ic_2391` | Two normal claims and five absorbed anomalies survive the check. Eight proposals are rejected. Compare the decisions with NGC 2632. |
| `varied_2d_5c` | 351 normal claims; 47 land in a cluster with a different majority label. Use the **mismatch** filter to see where clean claims still go to the wrong cluster. |
| `adbench_mammography` | F1 +0.17. Of 3,204 accepted claims, 18 are true anomalies. A further 260 proposals were rejected. |
| `candidates/colleague/training/2d__other__hdbscan` | F1 −0.10: 98 anomalies absorbed with no rejections — native 2-D skips the member-likeness phase, so the cost gate alone decides. |
| `testing/real_world/hcv` | The check rejected 14 of 18 proposals; compare its rejection reasons with the Gaia clusters. |
| `59_h2mg_64_50`, `61_h2mg_64_70` | High-dimensional (64-D) Gaussian mixtures without labelled anomalies: 112 / 127 recovered points, ARI-only evaluation. |

A majority match is evidence, not proof. Gaia cases contain only one normal
class, so every normal claim matches there.

## Label review

From the repository root on branch `testing`, run with Python 3.10+

```bash
python3 deltric_lab/server.py --review-only
```

Open http://127.0.0.1:8765/review if the browser does not open automatically.
The plots are included. No VPN, package installation or raw datasets are needed.
Enter a unique name and complete the 17 default cases (including one reserve).
Use the same name to resume. When the page shows 17 of 17 saved, download
the CSV at the bottom and send it back privately. The export includes all
reviewers on this local copy. Nothing syncs to the VM. Local annotation files
are ignored by Git.

`/review` (the **Label review** link in the header) is a blind annotation page
for the paper split (`deltric_minimal/data/paper_split/split.csv`). Each set is
shown as a UMAP and a t-SNE embedding colored by truth class, plus raw
coordinates for native 2-D sets. No clustering result or score is shown. By
default the page lists only the sets that need a manual verdict. A set needs one
when no method without a given k (DelTriC, HDBSCAN, UMAP+HDBSCAN, OPTICS)
reaches `ari_all >= 0.2`. The remaining sets are accepted. Reviewers enter a
name, then pick a verdict per set (follows structure / partly / no structure /
can't tell) and can add a comment. Each reviewer sees only their own verdicts.
All verdicts are stored in `data/label_review/annotations/` and can be downloaded
from `/api/label-review/export.csv`.

To regenerate the plots:

```bash
# local sets (laptop)
deltric_minimal/.venv/bin/python deltric_minimal/studies/label_review_embeddings.py \
    --out deltric_minimal/studies/results/label_review/emb --jobs 4
# D-numbered sets: sbatch deltric_minimal/slurm/label_review_embeddings.sh on Perun,
# then copy results/label_review_emb/*.npz to .../label_review/emb_perun
deltric_minimal/.venv/bin/python deltric_minimal/studies/label_review_plots.py \
    --emb deltric_minimal/studies/results/label_review/emb deltric_minimal/studies/results/label_review/emb_perun \
    --out deltric_lab/data/label_review
```

Then rsync `deltric_lab/data/label_review/{manifest.json,img}` to the VM. Leave
out `annotations/`, because the VM copy holds the reviewers' verdicts.

## Dataset runs

**All development data** lists repository `.npz` datasets. Open an unrecorded
dataset and select a time limit (10–900 seconds, default 180). The runner launches
the current estimator in a separate process and writes a case and log. Existing
cases offer **Record fresh case**. Matching fingerprints reuse the evaluation
cache. Holdout, raw, and source directories are excluded, as in the original
diagnostics runner. Inputs need `X` and `y`; `y < 0` denotes a true anomaly.
Place additional compatible datasets under `deltric_minimal/data/`, and reload
the app. Without true anomalies, F1 is unavailable rather than zero.

Existing diagnostic cases are read from
`deltric_minimal/studies/results/reassignment_diagnostics/cases/`. The Lab
prefers its own published recordings when both caches contain a dataset. The
**Needs refresh** dataset filter finds older fingerprints. **Refresh case**
always runs the current estimator and publishes the result after the Lab
independently verifies the recorded labels, claims, and rejections. An
interrupted or failed refresh leaves the previous recording available.

From the repository root, recalculate the existing cache and reapply saved
experiment settings to the refreshed cases:

```bash
./deltric_lab/run.sh --refresh-cache --refresh-experiments --workers 2 --timeout 900
```

This command processes recorded development datasets. It prints each result,
stores per-case logs under `data/logs/`, and exits nonzero on failure.
Recalculated experiments are saved as linked runs, keeping the original run
IDs and frozen snapshots available for notes and point links.

## Files and persistence

```text
deltric_lab/
  run.sh               Local launcher
  server.py            HTTP endpoints, saved records, local background jobs
  engine.py            Production queue observation and evidence calculations
  cases.py             Case discovery, refresh, and atomic publication
  test_engine.py       Trace and cost correctness tests
  static/
    index.html         Workspace interface
    style.css          Workspace layout and responsive styles
    app.js             Canvas navigation, replay, inspectors, saved state
  data/                Generated local work; ignored by Git
    cases/             Active case metadata and immutable array artifacts
    experiments/       Immutable results and settings (.npz + .json)
    snapshots/         Frozen baseline graph/data used by experiments
    notes/             Editable observations and evidence links (.json)
    workspaces/        Camera, selection, frame, layers, draft, active run
    logs/              Dataset-run output
    exports/           Run evidence bundles
```

The Python engine observes the production stages with `sys.settrace`, including
the exact ownership, budget, hop-cap, and member-likeness branches. It does not
replace them with a second implementation. Browser jobs run one at a time. The command-line batch can run multiple
case recordings in parallel. By default the server binds to loopback and accepts
same-origin local requests; `--host`/`--public-host` extend this to a named
interface and hostname for the tailnet deployment. The interface makes no
external requests.

## Interpretation and current limits

- ARI and anomaly scores in the cards are computed at the exact visible frame.
  Quality-chart lines use the recorded sampled timeline. Source-cluster and
  cost-anatomy summaries describe the complete active run.
- “Normal claimed” does not mean correct cluster assignment. Ground truth is
  used only for scoring/explanation; independent truth and cluster IDs can have
  different colors.
- Inspector truth badges are neutral. The current-frame outcome is green for
  a true anomaly left unassigned, red for an assigned true anomaly, and amber
  for an unassigned normal. An assigned normal still needs its cluster checked.
- Claim paths follow each panel's view: current claims for replay, complete
  active/recorded traces for final comparisons, and none before reassignment or
  in ground truth. Arrows point from the winning parent to the claimed point.
- Graph edges represent topology. Cost calculations use standardized original
  features, not distances on the displayed projection. The frontier layer shows
  unassigned neighbors reachable in one further hop within the remaining budget;
  it is not a sorted live heap display.
- Hypothetical independent routes ignore competing ownership. They do not prove
  that a candidate should win. The route comparator is only exposed for the
  cost-gate stage with density floor off; evolved runs show their actual
  proposals, hop-cap blocks, and member-likeness rejections instead.
- The evolved stage's member-likeness check runs after the whole proposal
  phase, so its queue evidence is faded until the replay reaches the final
  claim. Native 2-D data is length-faithful: no hop cap and no check phase.
  Above 2-D the reach shrinks with dimension (shown as **Evolved budget** in
  the inspector); the frontier layer uses that effective budget.
- Upstream stages show reconstructed memberships, not every internal pruning or
  growth decision. The detailed queue evidence concerns reassignment.
- Experiments offer both shipped stages (evolved and cost gate) and the cost
  gate's density-floor variant. Entirely new reassignment algorithms require
  adding engine support. Perun execution is intentionally deferred; the
  case/experiment format can later support imported remote runs.

Run evidence tests:

```bash
deltric_minimal/.venv/bin/python deltric_lab/test_engine.py
```

Checks cover production parity, competing ownership, over-budget attempts,
temporal visibility, cumulative hop arithmetic, zero reach, density floor,
fixed sources, exact rejection evidence, and retention after a refresh timeout.

Browser regressions (with the local server running) also verify actual canvas
edge coordinates, multi-hop selections, temporal outcomes, filters, projections,
separate recorded/active traces, comparison presets, Findings, and point links:

```bash
playwright-cli open http://127.0.0.1:8765
playwright-cli run-code "$(cat deltric_lab/test_browser.js)"
```

The browser check intercepts workspace writes to preserve saved investigations.
