r"""
pds_v14_gaps: Where the reduction in fragment error comes from.

For every trajectory (>= 3 annotated frames), the per-frame status (detected / missed) of the raw detector (0.25)
and of PDS (a_max = 3, input 0.25) is computed with the evaluation of the paper. Each run of frames missed by
the raw detector is classified as interior (detected right before and after; length 1, 2, 3, >= 4), leading,
trailing, or never detected. For each class: runs, runs fully filled by PDS, frames filled, and the contribution
to the change in fragment error (every transition is assigned to the run it touches, or to "detected" when the
raw detector detected both frames), so the contributions sum to E_F(PDS) - E_F(raw) for each sequence.
Data: the 11 MOT17/MOT20 sequences, KITTI-13 and ADL-Rundle-8, both detectors.

Usage:   python pds_v14_gaps.py     (needs pds_v3.py, pds_v3_cache/, pds_v8_cache/, MOT15)
Output:  pds_v14_summary.json
"""
import os, json, pickle
import numpy as np

_src = open("pds_v3.py", encoding="utf-8").read()
exec(_src.split("# ============================================================ 실행")[0])

ROOT15, CACHE8 = os.path.join(os.environ.get("PDS_DATA_ROOT", r"C:\tqm\datasets"), "MOT15", "train"), "pds_v8_cache"
DETS = ("RT-DETR-L", "YOLO26-L")
MAIN = [(r, s) for _, r, ss in DATASETS for s in ss]
CLASSES = ["interior1", "interior2", "interior3", "interior4+", "leading", "trailing", "never", "detected"]

def load_gt15(path):
    tracks, frames = {}, {}
    for line in open(path):
        q = line.strip().split(",")
        if len(q) < 7 or float(q[6]) == 0: continue
        f, tid = int(q[0]), int(q[1]); x, y, w, h = map(float, q[2:6]); b = (x, y, x + w, y + h)
        tracks.setdefault(tid, {})[f] = b; frames.setdefault(f, []).append((tid, b))
    return tracks, frames, {}

def runs_of_zero(r):
    out, i, t = [], 0, len(r)
    while i < t:
        if r[i] == 0:
            j = i
            while j + 1 < t and r[j + 1] == 0: j += 1
            if i == 0 and j == t - 1: c = "never"
            elif i == 0: c = "leading"
            elif j == t - 1: c = "trailing"
            else: L = j - i + 1; c = f"interior{L}" if L <= 3 else "interior4+"
            out.append((i, j, c)); i = j + 1
        else: i += 1
    return out

def analyse(tracks, gtf, ign, raw, pds):
    sr = detected_sets(gtf, remove_ignored(raw, gtf, ign), "card")
    sp = detected_sets(gtf, remove_ignored(pds, gtf, ign), "card")
    runs = {c: dict(runs=0, full=0, frames=0, filled=0) for c in CLASSES if c != "detected"}
    contrib = {c: 0.0 for c in CLASSES}; trans = {c: dict(raw=0, pds=0) for c in CLASSES}
    lost = 0; K = 0; ef_r = ef_p = 0.0
    for tid, fb in tracks.items():
        fr = sorted(fb)
        if len(fr) < 3: continue
        K += 1; n = len(fr) - 1
        r = [1 if tid in sr.get(f, ()) else 0 for f in fr]; q = [1 if tid in sp.get(f, ()) else 0 for f in fr]
        lost += sum(1 for a, b in zip(r, q) if a == 1 and b == 0)
        cls_of = {}
        for i, j, c in runs_of_zero(r):
            L = j - i + 1; fill = sum(q[i:j + 1])
            runs[c]["runs"] += 1; runs[c]["frames"] += L; runs[c]["filled"] += fill; runs[c]["full"] += int(fill == L)
            for k in range(i, j + 1): cls_of[k] = c
        for k in range(1, len(fr)):
            dr = int(r[k] != r[k - 1]); dq = int(q[k] != q[k - 1])
            c = cls_of.get(k - 1) if r[k - 1] == 0 else cls_of.get(k, "detected")
            if r[k - 1] == 1 and r[k] == 1: c = "detected"
            trans[c]["raw"] += dr; trans[c]["pds"] += dq; contrib[c] += (dq - dr) / n
        ef_r += sum(r[k] != r[k - 1] for k in range(1, len(fr))) / n
        ef_p += sum(q[k] != q[k - 1] for k in range(1, len(fr))) / n
    linger = []
    for tid, fb in tracks.items():
        end = max(fb); bx = fb[end]; c = 0
        for g in (1, 2, 3):
            P = [p for p in pds.get(end + g, []) if p[5] > 0]
            if P and iou_matrix_vec([bx], [p[1:5] for p in P])[0].max() >= 0.5: c += 1
            else: break
        linger.append(c)
    return dict(K=K, ef_raw=ef_r / K, ef_pds=ef_p / K, contrib={c: v / K for c, v in contrib.items()},
                runs=runs, transitions=trans, raw_detected_pds_missed=lost, frames_past_end=float(np.mean(linger)))

def one(det, root, seq, cache, loader):
    tracks, gtf, ign = loader(os.path.join(root, seq, "gt", "gt.txt"))
    dets = pickle.load(open(os.path.join(cache, f"{det}_{seq}.pkl"), "rb"))
    raw = {f: [(*x, 0) for x in v if x[0] >= CONF_OUT] for f, v in dets.items()}
    pds = run_stream(PDS(3), dets, CONF_OUT)[0]
    return analyse(tracks, gtf, ign, raw, pds)

def summarise(rows):
    out = dict(ef_raw=float(np.mean([r["ef_raw"] for r in rows])), ef_pds=float(np.mean([r["ef_pds"] for r in rows])))
    out["delta_ef"] = out["ef_pds"] - out["ef_raw"]
    out["contrib"] = {c: float(np.mean([r["contrib"][c] for r in rows])) for c in CLASSES}
    out["check_sum_of_contrib"] = float(sum(out["contrib"].values()))
    out["runs"] = {c: {k: int(sum(r["runs"][c][k] for r in rows)) for k in ("runs", "full", "frames", "filled")} for c in rows[0]["runs"]}
    out["transitions"] = {c: {k: int(sum(r["transitions"][c][k] for r in rows)) for k in ("raw", "pds")} for c in CLASSES}
    out["raw_detected_pds_missed"] = int(sum(r["raw_detected_pds_missed"] for r in rows))
    out["frames_past_end"] = float(np.mean([r["frames_past_end"] for r in rows]))
    out["trajectories"] = int(sum(r["K"] for r in rows))
    return out

S = {}
for det in DETS:
    per = {seq: one(det, root, seq, CACHE, load_gt) for root, seq in MAIN}
    S[f"{det}|MOT17"] = summarise([v for s, v in per.items() if s.startswith("MOT17")])
    S[f"{det}|MOT20"] = summarise([v for s, v in per.items() if s.startswith("MOT20")])
    S[f"{det}|main11"] = summarise(list(per.values()))
    S[f"{det}|main11|per_sequence"] = per
    for seq in ("KITTI-13", "ADL-Rundle-8"):
        S[f"{det}|{seq}"] = summarise([one(det, ROOT15, seq, CACHE8, load_gt15)])
    for key in (f"{det}|main11", f"{det}|KITTI-13", f"{det}|ADL-Rundle-8"):
        v = S[key]
        print(f"\n[{key}] E_F {v['ef_raw']:.4f} -> {v['ef_pds']:.4f} (delta {v['delta_ef']:+.4f}, check {v['check_sum_of_contrib']:+.4f})", flush=True)
        for c in CLASSES:
            rr = v["runs"].get(c)
            extra = f" runs {rr['runs']:6d} full {rr['full']:6d} frames {rr['frames']:7d} filled {rr['filled']:7d}" if rr else ""
            print(f"   {c:<11} contrib {v['contrib'][c]:+.4f}{extra}", flush=True)
        print(f"   raw-detected frames missed by PDS {v['raw_detected_pds_missed']}, frames past track end {v['frames_past_end']:.2f}", flush=True)

json.dump(S, open("pds_v14_summary.json", "w", encoding="utf-8"), indent=1)
print("\ndone -> pds_v14_summary.json")
