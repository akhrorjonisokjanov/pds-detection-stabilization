r"""
pds_v15_kitti: KITTI-13 failure analysis (five independent MOT15 sequences and ADL-Rundle-8, both detectors).

 R1 The same PDS boxes with only the scores of retained boxes changed: inherited, ranked below every fresh box,
    drawn from fresh scores (seed 0), ranked above every fresh box. AP@0.5 of each, with the raw detector and
    the 100 ms budget for reference.
 R2 Retained false positives by class: duplicate (IoU >= 0.5 with a pedestrian already matched), displaced
    (0.1 <= max IoU < 0.5), empty (max IoU < 0.1; at the image border or inside), with their mean score rank.
 R3 KITTI-13: the 12 highest-scored retained false positives drawn on their frames (pds_v15_frames/).

Usage:   python pds_v15_kitti.py     (needs pds_v3.py, pds_v8_cache/, MOT15)
Output:  pds_v15_summary.json, pds_v15_frames/*.jpg
"""
import os, json, pickle, glob
import numpy as np
import cv2

_src = open("pds_v3.py", encoding="utf-8").read()
exec(_src.split("# ============================================================ 실행")[0])

ROOT15, CACHE8 = os.path.join(os.environ.get("PDS_DATA_ROOT", r"C:\tqm\datasets"), "MOT15", "train"), "pds_v8_cache"
SEQS = ["KITTI-13", "KITTI-17", "PETS09-S2L1", "TUD-Campus", "TUD-Stadtmitte", "ADL-Rundle-8"]
FPS = {"KITTI-13": 10, "KITTI-17": 10, "PETS09-S2L1": 7, "TUD-Campus": 25, "TUD-Stadtmitte": 25, "ADL-Rundle-8": 30}
DETS = ("RT-DETR-L", "YOLO26-L")
OUT_DIR = "pds_v15_frames"; os.makedirs(OUT_DIR, exist_ok=True)

def load_gt15(path):
    tracks, frames = {}, {}
    for line in open(path):
        q = line.strip().split(",")
        if len(q) < 7 or float(q[6]) == 0: continue
        f, tid = int(q[0]), int(q[1]); x, y, w, h = map(float, q[2:6]); b = (x, y, x + w, y + h)
        tracks.setdefault(tid, {})[f] = b; frames.setdefault(f, []).append((tid, b))
    return tracks, frames, {}

def img_paths(seq):
    return {frame_num(p): p for p in sorted(glob.glob(os.path.join(ROOT15, seq, "img1", "*.jpg")))}

def rescore(P, how, fresh_scores, rng):
    lo = min(fresh_scores) if len(fresh_scores) else 0.25
    out = {}
    for f, v in P.items():
        w = []
        for p in v:
            if p[5] == 0: w.append(p); continue
            if how == "bottom": s = lo * 0.5 - 1e-6 * p[5]
            elif how == "top": s = 1.0 + 1e-6
            else: s = float(rng.choice(fresh_scores))
            w.append((s, *p[1:]))
        out[f] = w
    return out

S = {}
for det in DETS:
    for seq in SEQS:
        tracks, gtf, ign = load_gt15(os.path.join(ROOT15, seq, "gt", "gt.txt"))
        dets = pickle.load(open(os.path.join(CACHE8, f"{det}_{seq}.pkl"), "rb"))
        raw = {f: [(*x, 0) for x in v if x[0] >= CONF_OUT] for f, v in dets.items()}
        P = run_stream(PDS(3), dets, CONF_OUT)[0]
        a100 = max(1, int(round(0.1 * FPS[seq])))
        P100 = run_stream(PDS(a100), dets, CONF_OUT)[0]
        fresh = np.array([p[0] for v in P.values() for p in v if p[5] == 0])
        r = {"raw_ap": accuracy(raw, gtf)[0], "pds100_ap": accuracy(P100, gtf)[0], "a_max_100ms": a100}
        ef_raw, dr_raw = stability(tracks, detected_sets(gtf, raw, "card"))
        ef_p, dr_p = stability(tracks, detected_sets(gtf, P, "card"))
        r.update(ef_raw=ef_raw, ef_pds=ef_p)
        for how in ("inherited", "bottom", "fresh", "top"):
            Q = P if how == "inherited" else rescore(P, how, fresh, np.random.default_rng(0))
            r[f"ap_{how}"] = accuracy(Q, gtf)[0]
        # R2 classification of retained FPs (labels of the measured output)
        (_, _, _), fl = accuracy(P, gtf, return_tp=True)
        scores = np.array(sorted(p[0] for v in P.values() for p in v))
        img = img_paths(seq); H = W = None
        if img:
            im0 = cv2.imread(next(iter(img.values()))); H, W = im0.shape[:2]
        cls = {k: dict(n=0, pct=[]) for k in ("tp", "duplicate", "displaced", "empty_border", "empty_inside")}
        fps_list = []
        for f, v in P.items():
            G = [b for _, b in gtf.get(f, [])]
            for k, p in enumerate(v):
                if p[5] == 0: continue
                pct = 100.0 * np.searchsorted(scores, p[0]) / max(len(scores), 1)
                pct = 100.0 - pct  # 100 = lowest score, as in the paper
                if fl.get((f, k), 0): c = "tp"
                else:
                    m = iou_matrix_vec([p[1:5]], G)[0].max() if G else 0.0
                    if m >= 0.5: c = "duplicate"
                    elif m >= 0.1: c = "displaced"
                    else:
                        x1, y1, x2, y2 = p[1:5]
                        border = W is not None and (x1 <= 0.02 * W or x2 >= 0.98 * W or y1 <= 0.02 * H or y2 >= 0.98 * H)
                        c = "empty_border" if border else "empty_inside"
                    fps_list.append((p[0], f, p[1:5], c))
                cls[c]["n"] += 1; cls[c]["pct"].append(pct)
        r["retained_by_class"] = {c: dict(n=v["n"], mean_rank_pct=(float(np.mean(v["pct"])) if v["pct"] else None)) for c, v in cls.items()}
        # R3 draw top-12 retained FPs on KITTI-13
        if seq == "KITTI-13" and img:
            for i, (s, f, b, c) in enumerate(sorted(fps_list, key=lambda x: -x[0])[:12]):
                im = cv2.imread(img[f])
                for _, g in gtf.get(f, []): cv2.rectangle(im, tuple(map(int, g[:2])), tuple(map(int, g[2:])), (0, 200, 0), 2)
                cv2.rectangle(im, tuple(map(int, b[:2])), tuple(map(int, b[2:])), (0, 0, 255), 2)
                cv2.putText(im, f"{det} f{f} s={s:.2f} {c}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                cv2.imwrite(os.path.join(OUT_DIR, f"{det}_KITTI-13_{i:02d}_f{f}.jpg"), im)
        S[f"{det}|{seq}"] = r
        print(f"[{det} {seq}] AP raw {r['raw_ap']:.4f} | PDS inherited {r['ap_inherited']:.4f} bottom {r['ap_bottom']:.4f} "
              f"fresh {r['ap_fresh']:.4f} top {r['ap_top']:.4f} | 100ms {r['pds100_ap']:.4f} | E_F {ef_raw:.4f}->{ef_p:.4f}", flush=True)
        print("     retained:", {c: (v['n'], None if v['mean_rank_pct'] is None else round(v['mean_rank_pct'], 1)) for c, v in r['retained_by_class'].items()}, flush=True)

json.dump(S, open("pds_v15_summary.json", "w", encoding="utf-8"), indent=1)
print("done -> pds_v15_summary.json, images in", OUT_DIR)
