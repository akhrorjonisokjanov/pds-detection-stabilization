# Post-hoc Detection Stabilization (PDS)

[![DOI](https://zenodo.org/badge/github/1506677952.svg)](https://doi.org/10.5281/zenodo.25516448)

Code, cached detections, and results for the paper

> A. A. U. Isokjanov, T.-K. Kim, and T. Kim, "Post-hoc Detection Stabilization: Reducing Fragmentation of
> NMS-Free Object Detectors in Video by Output-Level Coasting," manuscript, 2026.

PDS runs after a fixed detector and needs no training. In each frame it matches the detections to the boxes kept
from the previous frame (Hungarian assignment on IoU, threshold τ = 0.3). A box that finds no match is emitted
at its last position for up to a_max = 3 frames.

## Repository layout

```
experiments/                 scripts that produce every number, table, and figure in the paper
experiments/pds_v3_cache/    cached detections, 11 MOT17/MOT20 sequences x 2 detectors
experiments/pds_v8_cache/    cached detections, 8 MOT15 sequences x 2 detectors
results/                     the summary JSON and per-sequence CSV files used in the paper
CHECKSUMS.sha256             SHA-256 of every cached detection file
```

## Data

MOT17, MOT20, and MOT15 are not included. Download them from https://motchallenge.net/ (CC BY-NC-SA 3.0)
and arrange them as

```
<PDS_DATA_ROOT>/MOT17/MOT17/train/MOT17-02-DPM/ ...
<PDS_DATA_ROOT>/MOT20/train/MOT20-01/ ...
<PDS_DATA_ROOT>/MOT15/train/KITTI-13/ ...
```

then set the environment variable `PDS_DATA_ROOT` to that folder (default `C:\tqm\datasets`).

Main sequences: MOT17-02, -04, -05, -09, -10, -11, -13 (DPM) and MOT20-01, -02, -03, -05.
External check: MOT15 KITTI-13, KITTI-17, PETS09-S2L1, TUD-Campus, TUD-Stadtmitte.

## Detectors

The public Ultralytics COCO weights, used without fine-tuning. Ultralytics downloads them on first use.

| Weights | SHA-256 |
|---|---|
| `rtdetr-l.pt` | `6de60b10d4bc566f00cda0f5b4d64afe4b66d48dc9695d2171effb7859d8e73f` |
| `yolo26l.pt` | `9fe3c544f2b19bebad7ea41e76d7ad3d88b7c2f10d11d24430c5311f6b32db26` |

YOLO26-L ran in its one-to-one (end-to-end) mode. Ultralytics 8.4.138 selects this mode when `predict` gets no
head or NMS argument. Later releases default to the one-to-many head with NMS, so pass `nms=False` there.

## Environment

Python 3.10, PyTorch 2.5.1, Ultralytics 8.4.138, SciPy 1.15.3:

```
pip install -r requirements.txt
```

We ran everything on Windows with an Intel Core i9-13900K and an NVIDIA RTX 3060. A GPU is needed only for
detector inference (`pds_v3.py`, `pds_v7_nms_and_runs.py`, `pds_v8_external.py`, part D of
`pds_v11_ap_rule_and_policies.py`, `pds_v13_check.py`, and `pds_v4_extra.py --latency`).

## Cached detections

`pds_v3.py` runs each detector once per sequence and stores the person-class detections with confidence
≥ 0.05, in the order `predict` returns them, as `pds_v3_cache/{detector}_{sequence}.pkl` (22 files).
`pds_v8_external.py` does the same for MOT15 in `pds_v8_cache/`. Both folders are included, so every script
except the detector runs can be reproduced without a GPU. Their checksums are in `CHECKSUMS.sha256`; check them
with `cd experiments && sha256sum -c ../CHECKSUMS.sha256`.

## Running the scripts

Run them from `experiments/`. They load the shared functions from `pds_v3.py` and `seq_nms.py`, and resume where
they stopped if interrupted. Delete a script's `*_progress.json` to start it again from scratch.

| Script | What it computes |
|---|---|
| `pds_v3.py` | Detection cache; raw detector, PDS, trackers, Seq-NMS, mechanism variants, and hysteresis; Wilcoxon tests with Holm correction; age-budget sweep; slot counts |
| `pds_v4_extra.py` | Threshold sweep, hyperparameter grid, fresh and coasted boxes, data for the age-budget model, score-replacement AP, detector latency |
| `pds_v5_matched.py` | Raw detector at the mean precision or recall of PDS |
| `pds_v6_tau.py` | Association-threshold sweep and pedestrians per frame |
| `pds_v7_nms_and_runs.py` | YOLO26-L with and without NMS, coasting runs, trackers at matched precision |
| `pds_v8_external.py` | MOT15 external check and weight checksums |
| `pds_v9_trackpred.py` | Trackers that also emit predicted boxes |
| `pds_v10_operating.py` | Operating points and identity of retained boxes |
| `pds_v11_ap_rule_and_policies.py` | VOC vs. greedy AP rule, three output policies from one tracker run, KITTI-13 vs. ADL-Rundle-8, head check |
| `pds_v12_cross_dataset.py` | Settings chosen on one dataset and evaluated on the other; frame-rate check |
| `pds_v13_check.py` | Threshold crossings of the cached YOLO26-L boxes; MOT15 annotation gaps |
| `pds_v14_gaps.py` | Change in fragment error split by gap type |
| `pds_v15_kitti.py` | KITTI-13 failure analysis |
| `pds_v16_rescore.py` | Retained boxes ranked last, re-matched and fixed-label AP |

Some code comments are in Korean.

## Citation and license

The archived release of this repository is at https://doi.org/10.5281/zenodo.25516448 (version 1.0.0:
https://doi.org/10.5281/zenodo.25516449). Citation details are in `CITATION.cff`. The code is released under the MIT License. The MOTChallenge data keep
their own license.
