r"""
pds_v11_ap_rule_and_policies: AP matching rule, output policies, MOT15 failure analysis, and YOLO26-L head check.

 A  AP with the greedy rule of the paper (highest IoU among unmatched ground truth) and with the VOC rule
    (highest IoU among all ground truth), on the 11 main and 8 MOT15 sequences.
 B  One run of BoT-SORT (0.10) and ByteTrack (0.10) producing three outputs: no box for a missed track,
    the last observed box, or the Kalman-predicted box (up to 3 frames, score of the last detection).
 C  KITTI-13 vs. ADL-Rundle-8: retained boxes by age, score rank, duplicates, persistence after track end,
    AP at several IoU thresholds, and a budget of about 100 ms (round(0.1 x fps) frames).
 D  YOLO26-L: on every 25th frame of MOT17-04, MOT17-13, MOT20-03, the cached boxes compared with an explicit
    run of the one-to-one head and of the one-to-many head with NMS (GPU).

Usage:   python pds_v11_ap_rule_and_policies.py     (needs pds_v3.py, seq_nms.py, pds_v3_cache/, pds_v8_cache/, MOT15)
Output:  pds_v11_summary.json
"""
import os, json, time, glob, pickle, configparser
import numpy as np

_src = open("pds_v3.py", encoding="utf-8").read()
exec(_src.split("# ============================================================ 실행")[0])
from scipy.stats import wilcoxon
from ultralytics.trackers.basetrack import TrackState

PROG = "pds_v11_progress.json"
prog = json.load(open(PROG, encoding="utf-8")) if os.path.exists(PROG) else {}
def save(): json.dump(prog, open(PROG, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
T0 = time.time()
def log(*a): print(*a, f"(경과 {(time.time() - T0) / 60:.1f} min)", flush=True)
DETS = ("RT-DETR-L", "YOLO26-L")
seq_ids = [(ds, root, s) for ds, root, ss in DATASETS for s in ss]

ROOT15 = os.path.join(os.environ.get("PDS_DATA_ROOT", r"C:\tqm\datasets"), "MOT15", "train")
SEQS15 = ["ADL-Rundle-6", "ADL-Rundle-8", "KITTI-13", "KITTI-17", "PETS09-S2L1", "TUD-Campus", "TUD-Stadtmitte", "Venice-2"]
FPS15 = {"ADL-Rundle-6": 30, "ADL-Rundle-8": 30, "KITTI-13": 10, "KITTI-17": 10, "PETS09-S2L1": 7,
         "TUD-Campus": 25, "TUD-Stadtmitte": 25, "Venice-2": 30}
CACHE8 = "pds_v8_cache"

def frames_of(root, seq):
    d = os.path.join(root, seq); c = configparser.ConfigParser(); c.read(os.path.join(d, "seqinfo.ini"))
    S = c["Sequence"]
    return sorted(glob.glob(os.path.join(d, S["imDir"], f"*{S['imExt']}"))), (int(S["imHeight"]), int(S["imWidth"]))

def load_gt15(path):
    tracks, frames = {}, {}
    for line in open(path):
        q = line.strip().split(",")
        if len(q) < 7 or float(q[6]) == 0: continue
        f, tid = int(q[0]), int(q[1]); x, y, w, h = map(float, q[2:6]); b = (x, y, x + w, y + h)
        tracks.setdefault(tid, {})[f] = b; frames.setdefault(f, []).append((tid, b))
    return tracks, frames, {}

def frames15(seq):
    d = os.path.join(ROOT15, seq); paths = sorted(glob.glob(os.path.join(d, "img1", "*.jpg")))
    im = cv2.imread(paths[0]); return paths, im.shape[:2]

# ------------------------------------------------------------------ AP under the VOC rule
def accuracy_voc(pred, gtf):
    """VOC: each detection, by descending score, takes the ground truth of highest IoU among ALL boxes of its frame;
    if that box is already matched, or the IoU is below the threshold, the detection is a false positive."""
    gtb = {f: [b for _, b in v] for f, v in gtf.items()}
    allp = sorted(((p[0], f, k, p[1:5]) for f, P in pred.items() for k, p in enumerate(P)), key=lambda x: (-x[0], x[1], x[2]))
    G = sum(len(v) for v in gtb.values()); used = {f: np.zeros(len(b), bool) for f, b in gtb.items()}
    tp = np.zeros(len(allp))
    for i, (_, f, k, b) in enumerate(allp):
        g = gtb.get(f, [])
        if not g: continue
        m = iou_matrix_vec([b], g)[0]; q = int(np.argmax(m))
        if m[q] >= IOU_EVAL and not used[f][q]: tp[i] = 1; used[f][q] = True
    ct = np.cumsum(tp); cf = np.cumsum(1 - tp); rec = ct / max(G, 1); prec = ct / np.maximum(ct + cf, 1e-9)
    mr = np.concatenate(([0.], rec, [1.])); mp = np.concatenate(([0.], prec, [0.]))
    for i in range(len(mp) - 2, -1, -1): mp[i] = max(mp[i], mp[i + 1])
    idx = np.where(mr[1:] != mr[:-1])[0]
    return float(np.sum((mr[idx + 1] - mr[idx]) * mp[idx + 1])), float(tp.sum() / max(len(allp), 1)), float(tp.sum() / max(G, 1))

def ev2(tracks, gtf, ign, pred):
    P = remove_ignored(pred, gtf, ign)
    ef, dr = stability(tracks, detected_sets(gtf, P, "card"))
    a1, p1, r1 = accuracy(P, gtf); a2, p2, r2 = accuracy_voc(P, gtf)
    return dict(ef=ef, dr=dr, ap=a1, prec=p1, rec=r1, ap_voc=a2, prec_voc=p2, rec_voc=r2)

# minimal example: two adjacent ground truths, two overlapping detections
if "A_toy" not in prog:
    gt_toy = {1: [(1, (0, 0, 10, 10)), (2, (3, 0, 13, 10))]}       # second detection: IoU 0.818 with GT 1, 0.667 with GT 2
    det_toy = {1: [(0.9, 0, 0, 10, 10, 0), (0.8, 1, 0, 11, 10, 0)]}
    m = iou_matrix_vec([d[1:5] for d in det_toy[1]], [b for _, b in gt_toy[1]])
    prog["A_toy"] = dict(iou_second_det=[float(x) for x in m[1]], current_rule=accuracy(det_toy, gt_toy), voc_rule=accuracy_voc(det_toy, gt_toy))
    save()
print("최소 예제 (두 번째 검출의 IoU, 현재 규칙 (AP, P, R), VOC 규칙):", prog["A_toy"], flush=True)

# ------------------------------------------------------------------ trackers with three output policies
def xyxy_of(t):
    try: return [float(v) for v in t.xyxy]
    except Exception:
        x, y, w, h = t.tlwh; return [float(x), float(y), float(x + w), float(y + h)]

def run_tracker3(yaml, dets, paths, cin, shape, max_pred=3):
    """one tracker run; outputs: none (standard), last observed detection box, Kalman-predicted box"""
    tr = make_tracker(yaml); need_img = "botsort" in yaml
    outs = {"none": {}, "last": {}, "pred": {}}; last_box, ts = {}, []
    for p in paths:
        f = frame_num(p); D = [d for d in dets[f] if d[0] >= cin]
        data = np.array([[*d[1:5], d[0], PERSON] for d in D], dtype=np.float32).reshape(-1, 6)
        img = cv2.imread(p) if need_img else np.zeros((shape[0], shape[1], 3), np.uint8)
        t0 = time.perf_counter(); res = tr.update(Boxes(data, shape), img); ts.append((time.perf_counter() - t0) * 1000)
        base = [(float(r[5]), *map(float, r[:4]), 0) for r in res] if len(res) else []
        for r in res:
            j = int(r[7]) if len(r) > 7 else -1
            if 0 <= j < len(D): last_box[int(r[4])] = tuple(map(float, D[j][1:5]))
        lost = [t for t in tr.lost_stracks if t.state == TrackState.Lost and t.is_activated and 1 <= tr.frame_id - t.end_frame <= max_pred]
        outs["none"][f] = base
        outs["pred"][f] = base + [(float(t.score), *xyxy_of(t), int(tr.frame_id - t.end_frame)) for t in lost]
        outs["last"][f] = base + [(float(t.score), *last_box[t.track_id], int(tr.frame_id - t.end_frame)) for t in lost if t.track_id in last_box]
    return outs, float(np.median(ts))

# ------------------------------------------------------------------ A + B on MOT17/MOT20
for det in DETS:
    print(f"\n========== {det}: MOT17/MOT20 ==========", flush=True)
    for ds, root, seq in seq_ids:
        k = f"A|{det}|{seq}"
        if k in prog: continue
        paths, shape = frames_of(root, seq)
        tracks, gtf, ign = load_gt(os.path.join(root, seq, "gt", "gt.txt"))
        dets = pickle.load(open(os.path.join(CACHE, f"{det}_{seq}.pkl"), "rb"))
        R = {}
        R["Raw-0.25"] = ev2(tracks, gtf, ign, {f: [(*x, 0) for x in v if x[0] >= CONF_OUT] for f, v in dets.items()})
        R["Raw-0.10"] = ev2(tracks, gtf, ign, {f: [(*x, 0) for x in v if x[0] >= 0.10] for f, v in dets.items()})
        R["PDS-0.25"] = ev2(tracks, gtf, ign, run_stream(PDS(3), dets, CONF_OUT)[0])
        R["PDS-0.35"] = ev2(tracks, gtf, ign, run_stream(PDS(3), dets, 0.35)[0])
        R["Hysteresis"] = ev2(tracks, gtf, ign, run_stream(Hysteresis(), dets, 0.10)[0])
        for name, yaml in (("ByteTrack-0.10", "bytetrack.yaml"), ("BoT-SORT-0.10", "botsort.yaml")):
            outs, ms = run_tracker3(yaml, dets, paths, 0.10, shape)
            for pol, o in outs.items():
                R[f"{name}|{pol}"] = dict(ev2(tracks, gtf, ign, o), median_ms=ms)
        prog[k] = R; save()
        log(f"  {seq:<13} Raw AP {R['Raw-0.25']['ap']:.4f}/{R['Raw-0.25']['ap_voc']:.4f} PDS AP {R['PDS-0.25']['ap']:.4f}/{R['PDS-0.25']['ap_voc']:.4f} "
            f"| BoT none/last/pred E_F {R['BoT-SORT-0.10|none']['ef']:.4f}/{R['BoT-SORT-0.10|last']['ef']:.4f}/{R['BoT-SORT-0.10|pred']['ef']:.4f}")

# ------------------------------------------------------------------ A on MOT15 + C (failure analysis)
class PDSID(PDS):
    _n = 0
    def update(s, D):
        B = [tuple(d[1:5]) for d in D]; S = [d[0] for d in D]
        M = dict(s._pairs(iou_matrix_vec([t["b"] for t in s.T], B))) if s.T and D else {}
        new, out = [], []
        for i, t in enumerate(s.T):
            if i in M: t.update(b=B[M[i]], last=B[M[i]], s=S[M[i]], a=0)
            else: t["a"] += 1
            if t["a"] <= s.A: new.append(t); out.append((t["s"], *t["b"], t["a"], t["id"]))
        used = set(M.values())
        for j in range(len(D)):
            if j not in used:
                PDSID._n += 1; t = {"b": B[j], "last": B[j], "s": S[j], "a": 0, "v": None, "id": PDSID._n}
                new.append(t); out.append((S[j], *B[j], 0, t["id"]))
        s.T = new; return out

def coast_profile(out, gtf, tracks):
    """age-wise TP/FP of retained boxes (current AP rule), their score percentile in the ranking,
    duplicates (IoU>=0.5 with a fresh box of the same frame), and frames a retained box stays after a track ends"""
    _, flags = accuracy(out, gtf, return_tp=True)
    scores = np.array(sorted(p[0] for P in out.values() for p in P))
    prof = {a: dict(tp=0, fp=0) for a in (1, 2, 3)}; pct, dup, n = [], 0, 0
    for f, P in out.items():
        fresh = [p[1:5] for p in P if p[5] == 0]
        for k, p in enumerate(P):
            if p[5] == 0: continue
            n += 1; prof[int(p[5])]["tp" if flags.get((f, k), 0) else "fp"] += 1
            pct.append(100.0 * np.searchsorted(scores, p[0]) / max(len(scores), 1))
            if fresh and iou_matrix_vec([p[1:5]], fresh)[0].max() >= 0.5: dup += 1
    linger = []
    for tid, fb in tracks.items():
        end = max(fb); bx = fb[end]; c = 0
        for g in (1, 2, 3):
            P = [p for p in out.get(end + g, []) if p[5] > 0]
            if P and iou_matrix_vec([bx], [p[1:5] for p in P])[0].max() >= 0.5: c += 1
            else: break
        linger.append(c)
    return dict(n_coasted=n, by_age=prof, mean_score_percentile=float(np.mean(pct)) if pct else None,
                dup_share=dup / max(n, 1), mean_linger=float(np.mean(linger)) if linger else None)

for det in DETS:
    print(f"\n========== {det}: MOT15 ==========", flush=True)
    for seq in SEQS15:
        k = f"A15|{det}|{seq}"
        if k in prog: continue
        paths, shape = frames15(seq)
        tracks, gtf, ign = load_gt15(os.path.join(ROOT15, seq, "gt", "gt.txt"))
        dets = pickle.load(open(os.path.join(CACHE8, f"{det}_{seq}.pkl"), "rb"))
        raw = {f: [(*x, 0) for x in v if x[0] >= CONF_OUT] for f, v in dets.items()}
        PDSID._n = 0
        pds = run_stream(PDSID(3), dets, CONF_OUT)[0]
        pds6 = {f: [p[:6] for p in P] for f, P in pds.items()}
        R = {"Raw-0.25": ev2(tracks, gtf, ign, raw), "PDS-0.25": ev2(tracks, gtf, ign, pds6)}
        amax_ms = max(1, int(round(0.1 * FPS15[seq])))
        R["PDS-100ms"] = dict(ev2(tracks, gtf, ign, run_stream(PDS(amax_ms), dets, CONF_OUT)[0]), a_max=amax_ms)
        for name, yaml in (("ByteTrack-0.10", "bytetrack.yaml"), ("BoT-SORT-0.10", "botsort.yaml")):
            outs, ms = run_tracker3(yaml, dets, paths, 0.10, shape)
            R[f"{name}|none"] = dict(ev2(tracks, gtf, ign, outs["none"]), median_ms=ms)
            R[f"{name}|pred"] = dict(ev2(tracks, gtf, ign, outs["pred"]), median_ms=ms)
        R["coast_profile"] = coast_profile(pds6, gtf, tracks)
        iou_sweep = {}
        g0 = IOU_EVAL
        for thr in (0.3, 0.5, 0.7):
            globals()["IOU_EVAL"] = thr
            iou_sweep[str(thr)] = dict(raw=accuracy(raw, gtf)[0], pds=accuracy(pds6, gtf)[0])
        globals()["IOU_EVAL"] = g0
        R["ap_by_iou"] = iou_sweep
        prog[k] = R; save()
        log(f"  {seq:<15} Raw AP {R['Raw-0.25']['ap']:.4f}/{R['Raw-0.25']['ap_voc']:.4f}  PDS AP {R['PDS-0.25']['ap']:.4f}/{R['PDS-0.25']['ap_voc']:.4f}  "
            f"PDS-100ms(a_max={amax_ms}) AP {R['PDS-100ms']['ap']:.4f} E_F {R['PDS-100ms']['ef']:.4f}")

# ------------------------------------------------------------------ D: YOLO26-L execution mode
if "D" not in prog:
    from ultralytics.data.augment import LetterBox
    from ultralytics.utils import ops
    try: from ultralytics.utils.nms import non_max_suppression as NMS_FN
    except ImportError: NMS_FN = ops.non_max_suppression
    model = YOLO("yolo26l.pt").model.to(DEVICE).eval(); head = model.model[-1]
    @torch.no_grad()
    def manual(img, e2e):
        head.end2end = e2e
        im = LetterBox(new_shape=(IMG_SIZE, IMG_SIZE), auto=True, stride=32)(image=img)
        t = torch.from_numpy(np.ascontiguousarray(im[..., ::-1].transpose(2, 0, 1))).to(DEVICE).float()[None] / 255.0
        y = model(t); y = y[0] if isinstance(y, (list, tuple)) else y
        d = y[0][y[0][:, 4] >= CONF_LOW] if e2e else NMS_FN(y, conf_thres=CONF_LOW, iou_thres=0.7, max_det=300)[0]
        d = d.clone(); d[:, :4] = ops.scale_boxes(t.shape[2:], d[:, :4], img.shape)
        return [(float(r[4]), *map(float, r[:4])) for r in d.cpu() if int(r[5]) == PERSON]
    def compare(a, b):
        if not a or not b: return dict(n_a=len(a), n_b=len(b), matched=0, mean_iou=None, max_score_diff=None)
        m = iou_matrix_vec([x[1:5] for x in a], [x[1:5] for x in b]); pairs = match(m, 0.5, "card")
        return dict(n_a=len(a), n_b=len(b), matched=len(pairs),
                    mean_iou=float(np.mean([m[i, j] for i, j in pairs])) if pairs else None,
                    max_score_diff=float(max(abs(a[i][0] - b[j][0]) for i, j in pairs)) if pairs else None)
    D = {}
    for seq in ("MOT17-04-DPM", "MOT17-13-DPM", "MOT20-03"):
        root = [r for _, r, s in seq_ids if s == seq][0]
        paths, _ = frames_of(root, seq)
        cache = pickle.load(open(os.path.join(CACHE, f"YOLO26-L_{seq}.pkl"), "rb"))
        rows = []
        for p in paths[::25]:
            img = cv2.imread(p); c = cache[frame_num(p)]
            rows.append(dict(e2e=compare(c, manual(img, True)), nms=compare(c, manual(img, False))))
        def agg(key):
            na = sum(r[key]["n_a"] for r in rows); nb = sum(r[key]["n_b"] for r in rows); mt = sum(r[key]["matched"] for r in rows)
            ious = [r[key]["mean_iou"] for r in rows if r[key]["mean_iou"] is not None]
            sd = [r[key]["max_score_diff"] for r in rows if r[key]["max_score_diff"] is not None]
            return dict(frames=len(rows), cache_boxes=na, other_boxes=nb, matched=mt, mean_iou=float(np.mean(ious)) if ious else None,
                        max_score_diff=float(max(sd)) if sd else None)
        D[seq] = dict(cache_vs_one_to_one=agg("e2e"), cache_vs_one_to_many_nms=agg("nms"))
        log(f"  {seq}: 캐시 vs one-to-one {D[seq]['cache_vs_one_to_one']} | 캐시 vs one-to-many+NMS {D[seq]['cache_vs_one_to_many_nms']}")
    prog["D"] = D; save()

# ------------------------------------------------------------------ summary
seqs = [s for _, _, s in seq_ids]
def test(vals_a, vals_b, lower_better=False):
    d = np.array(vals_a) - np.array(vals_b)
    return dict(mean=float(d.mean()), better=int(((d < 0) if lower_better else (d > 0)).sum()), n=len(d),
                p=float(wilcoxon(d).pvalue) if np.any(d) else 1.0)
S = {"toy": prog["A_toy"], "D": prog.get("D"), "main": {}, "mot15": {}}
for det in DETS:
    R = [prog[f"A|{det}|{s}"] for s in seqs]; names = list(R[0])
    M = {n: {m: float(np.mean([r[n][m] for r in R])) for m in R[0][n] if m != "median_ms"} for n in names}
    for n in names:
        if "median_ms" in R[0][n]: M[n]["median_ms"] = float(np.median([r[n]["median_ms"] for r in R]))
    T = {}
    for rule in ("ap", "ap_voc"):
        T[f"PDS-Raw|{rule}"] = test([r["PDS-0.25"][rule] for r in R], [r["Raw-0.25"][rule] for r in R])
        for other in ("BoT-SORT-0.10|none", "BoT-SORT-0.10|pred", "ByteTrack-0.10|none", "Hysteresis"):
            T[f"PDS-{other}|{rule}"] = test([r["PDS-0.25"][rule] for r in R], [r[other][rule] for r in R])
    for trk in ("BoT-SORT-0.10", "ByteTrack-0.10"):
        for m, lb in (("ef", True), ("ap", False), ("prec", False)):
            T[f"{trk}|last-none|{m}"] = test([r[f"{trk}|last"][m] for r in R], [r[f"{trk}|none"][m] for r in R], lb)
            T[f"{trk}|pred-last|{m}"] = test([r[f"{trk}|pred"][m] for r in R], [r[f"{trk}|last"][m] for r in R], lb)
    rank = {rule: sorted(names, key=lambda n: -M[n][rule]) for rule in ("ap", "ap_voc")}
    S["main"][det] = dict(mean=M, tests=T, rank=rank, per_sequence={s: r for s, r in zip(seqs, R)})
    R15 = [prog[f"A15|{det}|{s}"] for s in SEQS15]
    S["mot15"][det] = dict(
        mean={n: {m: float(np.mean([r[n][m] for r in R15])) for m in ("ef", "ap", "ap_voc", "prec", "rec")}
              for n in ("Raw-0.25", "PDS-0.25", "PDS-100ms", "ByteTrack-0.10|none", "ByteTrack-0.10|pred", "BoT-SORT-0.10|none", "BoT-SORT-0.10|pred")},
        tests={f"PDS-Raw|{rule}": test([r["PDS-0.25"][rule] for r in R15], [r["Raw-0.25"][rule] for r in R15]) for rule in ("ap", "ap_voc")}
              | {f"PDS100ms-Raw|{m}": test([r["PDS-100ms"][m] for r in R15], [r["Raw-0.25"][m] for r in R15], m == "ef") for m in ("ef", "ap")},
        per_sequence={s: r for s, r in zip(SEQS15, R15)})
json.dump(S, open("pds_v11_summary.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)

print("\n요약", flush=True)
for det in DETS:
    M = S["main"][det]["mean"]; T = S["main"][det]["tests"]
    print(f"\n[{det}] MOT17/MOT20, AP 현재 규칙 / VOC 규칙")
    for n in M: print(f"  {n:<22} E_F {M[n]['ef']:.4f} AP {M[n]['ap']:.4f} / {M[n]['ap_voc']:.4f}  P {M[n]['prec']:.3f} / {M[n]['prec_voc']:.3f}")
    for k_, v in T.items(): print(f"  {k_:<40} {v['mean']:+.4f}  {v['better']}/{v['n']}  p={v['p']:.4f}")
    print("  순위(현재):", S["main"][det]["rank"]["ap"]); print("  순위(VOC) :", S["main"][det]["rank"]["ap_voc"])
    M15 = S["mot15"][det]["mean"]
    print(f"[{det}] MOT15")
    for n in M15: print(f"  {n:<22} E_F {M15[n]['ef']:.4f} AP {M15[n]['ap']:.4f} / {M15[n]['ap_voc']:.4f}")
    for k_, v in S["mot15"][det]["tests"].items(): print(f"  {k_:<22} {v['mean']:+.4f}  {v['better']}/{v['n']}  p={v['p']:.4f}")
    for s in ("KITTI-13", "ADL-Rundle-8"):
        r = S["mot15"][det]["per_sequence"][s]
        print(f"  {s}: coast {r['coast_profile']} | AP by IoU {r['ap_by_iou']}")
print(f"\nDone ({(time.time() - T0) / 60:.1f} min): pds_v11_summary.json")
