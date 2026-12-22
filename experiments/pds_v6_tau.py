r"""
pds_v6_tau: Sensitivity to the association threshold tau, and per-sequence density.

 1  PDS (a_max = 3, input 0.25) with tau = 0.1, 0.2, 0.3, 0.4, 0.5: fragment error, AP@0.5, precision, recall
    (tau = 0.3 reproduces the main result).
 2  Per-sequence comparison with the raw detector at 0.25: sequences improved, Wilcoxon p.
 3  Pedestrians per frame of each sequence (evaluated annotations, all frames listed in seqinfo.ini).

Usage:   python pds_v6_tau.py     (needs pds_v3.py, seq_nms.py, pds_v3_cache/)
Output:  pds_v6_summary.json, pds_v6_per_sequence.csv
"""
import os, json, pickle, time, configparser, csv
import numpy as np
from scipy.stats import wilcoxon

_src = open("pds_v3.py", encoding="utf-8").read()
exec(_src.split("# ============================================================ 실행")[0])

TAUS = [0.1, 0.2, 0.3, 0.4, 0.5]
PROG = "pds_v6_progress.json"
T0 = time.time()
print("시작합니다. 단계마다 진행 상황이 출력됩니다.", flush=True)
prog = json.load(open(PROG, encoding="utf-8")) if os.path.exists(PROG) else {}
def save(): json.dump(prog, open(PROG, "w", encoding="utf-8"), indent=1)
KEEP = ("ef_card_ign", "ap_ign", "prec_ign", "rec_ign")

seq_ids = [(ds, root, s) for ds, root, ss in DATASETS for s in ss]

# ---------------------------------------------------------------- 밀도
density = {}
for ds, root, seq in seq_ids:
    d = os.path.join(root, seq); c = configparser.ConfigParser(); c.read(os.path.join(d, "seqinfo.ini"))
    n_frames = int(c["Sequence"]["seqLength"])
    tracks, gtf, ign = load_gt(os.path.join(d, "gt", "gt.txt"))
    n_boxes = sum(len(v) for v in gtf.values())
    density[seq] = dict(dataset=ds, frames=n_frames, boxes=n_boxes, density=n_boxes / n_frames)
    print(f"  밀도 {seq}: {n_boxes / n_frames:.1f} ({n_boxes} boxes / {n_frames} frames)", flush=True)
pooled = {}
for ds in ("MOT17", "MOT20"):
    b = sum(v["boxes"] for v in density.values() if v["dataset"] == ds)
    f = sum(v["frames"] for v in density.values() if v["dataset"] == ds)
    pooled[ds] = b / f
    print(f"  {ds} 전체(pooled): {b / f:.1f}  (논문 표 II: MOT17 21.1, MOT20 127.0)", flush=True)

# ---------------------------------------------------------------- tau
for det, _, _ in DETECTORS:
    for ds, root, seq in seq_ids:
        todo = [t for t in TAUS if f"{det}|{seq}|PDS-tau{t}" not in prog]
        if not todo and f"{det}|{seq}|Raw" in prog: continue
        print(f"[{det}/{seq}] (경과 {(time.time() - T0) / 60:.1f} min)", flush=True)
        tracks, gtf, ign = load_gt(os.path.join(root, seq, "gt", "gt.txt"))
        dets = pickle.load(open(os.path.join(CACHE, f"{det}_{seq}.pkl"), "rb"))
        k = f"{det}|{seq}|Raw"
        if k not in prog:
            v = evaluate(tracks, gtf, ign, {f: [(*x, 0) for x in v if x[0] >= CONF_OUT] for f, v in dets.items()})
            prog[k] = {m: float(v[m]) for m in KEEP}; save()
        for t in todo:
            out, _, _, _ = run_stream(PDS(max_age=3, tau=t), dets, CONF_OUT)
            v = evaluate(tracks, gtf, ign, out)
            prog[f"{det}|{seq}|PDS-tau{t}"] = {m: float(v[m]) for m in KEEP}; save()
            r = prog[f"{det}|{seq}|PDS-tau{t}"]
            print(f"    tau {t}: E_F {r['ef_card_ign']:.4f} AP {r['ap_ign']:.4f} "
                  f"P {r['prec_ign']:.3f} R {r['rec_ign']:.3f}", flush=True)

# ---------------------------------------------------------------- 요약
summary = dict(density=density, density_pooled=pooled, tau={})
rows = []
for det, _, _ in DETECTORS:
    seqs = [s for _, _, s in seq_ids]
    raw = {m: np.array([prog[f"{det}|{s}|Raw"][m] for s in seqs]) for m in KEEP}
    summary["tau"][det] = {"Raw": {m: float(raw[m].mean()) for m in KEEP}}
    for t in TAUS:
        x = {m: np.array([prog[f"{det}|{s}|PDS-tau{t}"][m] for s in seqs]) for m in KEEP}
        dEF, dAP = x["ef_card_ign"] - raw["ef_card_ign"], x["ap_ign"] - raw["ap_ign"]
        summary["tau"][det][str(t)] = dict(
            **{m: float(x[m].mean()) for m in KEEP},
            ef_rel_change_pct=float(100 * (x["ef_card_ign"].mean() / raw["ef_card_ign"].mean() - 1)),
            n_ef_lower=int((dEF < 0).sum()), n_ap_higher=int((dAP > 0).sum()), n_seq=len(seqs),
            p_ef=float(wilcoxon(dEF).pvalue), p_ap=float(wilcoxon(dAP).pvalue))
        for i, s in enumerate(seqs):
            rows.append([det, s, t] + [x[m][i] for m in KEEP] + [raw[m][i] for m in KEEP])
        r = summary["tau"][det][str(t)]
        print(f"[{det}] tau {t}: E_F {r['ef_card_ign']:.4f} ({r['ef_rel_change_pct']:+.1f}%, {r['n_ef_lower']}/11 감소, "
              f"p={r['p_ef']:.4f})  AP {r['ap_ign']:.4f} ({r['n_ap_higher']}/11 상승, p={r['p_ap']:.4f})")

json.dump(summary, open("pds_v6_summary.json", "w", encoding="utf-8"), indent=1)
with open("pds_v6_per_sequence.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.writer(fh)
    w.writerow(["detector", "sequence", "tau"] + [f"pds_{m}" for m in KEEP] + [f"raw_{m}" for m in KEEP])
    w.writerows(rows)
print(f"\nDone ({(time.time() - T0) / 60:.1f} min): pds_v6_summary.json, pds_v6_per_sequence.csv")
