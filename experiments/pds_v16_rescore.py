r"""
pds_v16_rescore: Retained boxes ranked last: re-matched and fixed-label AP.

For KITTI-13, the other four independent MOT15 sequences, and ADL-Rundle-8, both detectors, the PDS output
(a_max = 3, threshold 0.25) is evaluated with its own scores ("inherited") and with every retained box ranked
below every fresh box ("last"). For each: AP, precision, recall, true positives, boxes whose TP/FP status
changes, and the AP of "last" with the labels of "inherited" held fixed. A self-check recomputes the inherited
AP from its own labels.

Usage:   python pds_v16_rescore.py     (needs pds_v3.py, pds_v8_cache/, MOT15)
Output:  pds_v16_summary.json
"""
import os, json, pickle
import numpy as np

_src = open("pds_v3.py", encoding="utf-8").read()
exec(_src.split("# ============================================================ 실행")[0])

ROOT15, CACHE8 = os.path.join(os.environ.get("PDS_DATA_ROOT", r"C:\tqm\datasets"), "MOT15", "train"), "pds_v8_cache"
SEQS = ["KITTI-13", "KITTI-17", "PETS09-S2L1", "TUD-Campus", "TUD-Stadtmitte", "ADL-Rundle-8"]
DETS = ("RT-DETR-L", "YOLO26-L")

def load_gt15(path):
    tracks, frames = {}, {}
    for line in open(path):
        q = line.strip().split(",")
        if len(q) < 7 or float(q[6]) == 0: continue
        f, tid = int(q[0]), int(q[1]); x, y, w, h = map(float, q[2:6]); b = (x, y, x + w, y + h)
        tracks.setdefault(tid, {})[f] = b; frames.setdefault(f, []).append((tid, b))
    return tracks, frames, {}

def ap_fixed(items, G):
    """items: list of (score, frame, k, label) -> all-point interpolated AP with labels held fixed,
    same tie order as accuracy(): (-score, frame, k)."""
    items = sorted(items, key=lambda x: (-x[0], x[1], x[2]))
    tp = np.array([it[3] for it in items], float)
    ct = np.cumsum(tp); cf = np.cumsum(1 - tp); rec = ct / max(G, 1); prec = ct / np.maximum(ct + cf, 1e-9)
    mr = np.concatenate(([0.], rec, [1.])); mp = np.concatenate(([0.], prec, [0.]))
    for i in range(len(mp) - 2, -1, -1): mp[i] = max(mp[i], mp[i + 1])
    idx = np.where(mr[1:] != mr[:-1])[0]
    return float(np.sum((mr[idx + 1] - mr[idx]) * mp[idx + 1]))

def ranked_last(P):
    fresh = [p[0] for v in P.values() for p in v if p[5] == 0]
    lo = min(fresh) if fresh else 0.25
    return {f: [p if p[5] == 0 else (lo * 0.5 - 1e-6 * p[5], *p[1:]) for p in v] for f, v in P.items()}

S = {}
for det in DETS:
    for seq in SEQS:
        tracks, gtf, ign = load_gt15(os.path.join(ROOT15, seq, "gt", "gt.txt"))
        dets = pickle.load(open(os.path.join(CACHE8, f"{det}_{seq}.pkl"), "rb"))
        P = run_stream(PDS(3), dets, CONF_OUT)[0]
        L = ranked_last(P)
        G = sum(len(v) for v in gtf.values())
        (ai, pi, ri), fi = accuracy(P, gtf, return_tp=True)
        (al, pl, rl), fl = accuracy(L, gtf, return_tp=True)
        keys = [(f, k) for f, v in P.items() for k in range(len(v))]
        tp_i = int(sum(fi[x] for x in keys)); tp_l = int(sum(fl[x] for x in keys))
        tp2fp = int(sum(1 for x in keys if fi[x] == 1 and fl[x] == 0))
        fp2tp = int(sum(1 for x in keys if fi[x] == 0 and fl[x] == 1))
        ret = [(f, k) for f, v in P.items() for k, p in enumerate(v) if p[5] > 0]
        check_i = ap_fixed([(P[f][k][0], f, k, fi[(f, k)]) for f, k in keys], G)
        fixed_l = ap_fixed([(L[f][k][0], f, k, fi[(f, k)]) for f, k in keys], G)
        r = dict(G=G, n_boxes=len(keys), n_retained=len(ret),
                 retained_tp_inherited=int(sum(fi[x] for x in ret)), retained_tp_last=int(sum(fl[x] for x in ret)),
                 inherited=dict(ap=ai, prec=pi, rec=ri, tp=tp_i, ap_selfcheck=check_i),
                 last=dict(ap=al, prec=pl, rec=rl, tp=tp_l, ap_fixed_labels=fixed_l),
                 tp_to_fp=tp2fp, fp_to_tp=fp2tp)
        S[f"{det}|{seq}"] = r
        print(f"[{det} {seq}] inherited AP {ai:.4f} (selfcheck {check_i:.4f}) P {pi:.4f} R {ri:.4f} TP {tp_i} | "
              f"last AP {al:.4f} fixed-label AP {fixed_l:.4f} P {pl:.4f} R {rl:.4f} TP {tp_l} | "
              f"TP->FP {tp2fp} FP->TP {fp2tp} | retained {len(ret)} (TP {r['retained_tp_inherited']} -> {r['retained_tp_last']})",
              flush=True)

json.dump(S, open("pds_v16_summary.json", "w", encoding="utf-8"), indent=1)
print("done -> pds_v16_summary.json")
