r"""
pds_v9_trackpred: Trackers that also emit predicted boxes for missed frames.

Conditions (both detectors, 11 sequences, same detection cache):
  Raw-0.25, PDS-0.25 (a_max = 3), PDS-0.10,
  BoT-SORT-0.10 (standard output: confirmed tracks matched in the current frame),
  BoT-SORT-0.10+pred3 / BoT-SORT-0.25+pred3 / ByteTrack-0.10+pred3: additionally, every confirmed track lost
  for 1 to 3 frames is emitted at its Kalman-predicted box with the score of its last detection.
BoT-SORT uses its default camera-motion compensation on the images. Timing covers the update call and the
extraction of predicted boxes.

Usage:   python pds_v9_trackpred.py     (needs pds_v3.py, seq_nms.py, pds_v3_cache/)
Output:  pds_v9_summary.json
"""
import os, json, time
import numpy as np

_src = open("pds_v3.py", encoding="utf-8").read()
exec(_src.split("# ============================================================ 실행")[0])
from ultralytics.trackers.basetrack import TrackState
from scipy.stats import wilcoxon

PROG = "pds_v9_progress.json"
prog = json.load(open(PROG, encoding="utf-8")) if os.path.exists(PROG) else {}
def save(): json.dump(prog, open(PROG, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
T0 = time.time()
def log(*a): print(*a, f"(경과 {(time.time() - T0) / 60:.1f} min)", flush=True)
KEEP = ("ef_card_ign", "det_card_ign", "ap_ign", "prec_ign", "rec_ign")
seq_ids = [(ds, root, s) for ds, root, ss in DATASETS for s in ss]

def frames_of(root, seq):
    d = os.path.join(root, seq); c = configparser.ConfigParser(); c.read(os.path.join(d, "seqinfo.ini"))
    S = c["Sequence"]
    return sorted(glob.glob(os.path.join(d, S["imDir"], f"*{S['imExt']}"))), (int(S["imHeight"]), int(S["imWidth"]))

def xyxy_of(t):
    try: return [float(v) for v in t.xyxy]
    except Exception:
        x, y, w, h = t.tlwh; return [float(x), float(y), float(x + w), float(y + h)]

def run_tracker_pred(yaml, dets, paths, cin, shape, max_pred):
    """표준 출력 + (max_pred>0 이면) 누락 1..max_pred 프레임째인 확인 트랙의 예측 박스. age 열 = 누락 프레임 수."""
    tr = make_tracker(yaml); out, ts, npred = {}, [], 0
    need_img = "botsort" in yaml
    for p in paths:
        f = frame_num(p); D = [d for d in dets[f] if d[0] >= cin]
        data = np.array([[*d[1:5], d[0], PERSON] for d in D], dtype=np.float32).reshape(-1, 6)
        img = cv2.imread(p) if need_img else None
        t0 = time.perf_counter()
        res = tr.update(Boxes(data, shape), img)
        o = [(float(r[5]), *map(float, r[:4]), 0) for r in res] if len(res) else []
        if max_pred > 0:
            for t in tr.lost_stracks:
                miss = tr.frame_id - t.end_frame
                if t.state == TrackState.Lost and t.is_activated and 1 <= miss <= max_pred:
                    o.append((float(t.score), *xyxy_of(t), int(miss))); npred += 1
        ts.append((time.perf_counter() - t0) * 1000)
        out[f] = o
    return out, float(np.median(ts)), npred

COND = [("Raw-0.25", None), ("PDS-0.25", None), ("PDS-0.10", None),
        ("BoT-SORT-0.10", ("botsort.yaml", 0.10, 0)), ("BoT-SORT-0.10+pred3", ("botsort.yaml", 0.10, 3)),
        ("BoT-SORT-0.25+pred3", ("botsort.yaml", 0.25, 3)), ("ByteTrack-0.10+pred3", ("bytetrack.yaml", 0.10, 3))]
DETS = ("RT-DETR-L", "YOLO26-L")

for det in DETS:
    print(f"\n========== {det} ==========", flush=True)
    for ds, root, seq in seq_ids:
        paths, shape = frames_of(root, seq)
        tracks, gtf, ign = load_gt(os.path.join(root, seq, "gt", "gt.txt"))
        dets = pickle.load(open(os.path.join(CACHE, f"{det}_{seq}.pkl"), "rb"))
        for name, spec in COND:
            k = f"{name}|{det}|{seq}"
            if k in prog: continue
            npred = 0
            if name == "Raw-0.25":
                out, ms = {f: [(*x, 0) for x in v if x[0] >= CONF_OUT] for f, v in dets.items()}, 0.0
            elif name.startswith("PDS"):
                out, ms = run_stream(PDS(3), dets, 0.25 if name.endswith("0.25") else 0.10)[:2]
            else:
                yaml, cin, mp = spec
                out, ms, npred = run_tracker_pred(yaml, dets, paths, cin, shape, mp)
            v = evaluate(tracks, gtf, ign, out)
            prog[k] = dict({m: float(v[m]) for m in KEEP}, median_ms=ms, n_pred=npred,
                           n_out=int(sum(len(x) for x in out.values())))
            save()
            r = prog[k]
            log(f"  {seq:<13} {name:<21} E_F {r['ef_card_ign']:.4f} DR {r['det_card_ign']:.3f} AP {r['ap_ign']:.4f} "
                f"P {r['prec_ign']:.3f} R {r['rec_ign']:.3f} {ms:.3f} ms  pred {npred}")

# ------------------------------------------------------------------ summary
seqs = [s for _, _, s in seq_ids]
summary = {"conditions": [c for c, _ in COND], "per_detector": {}}
PAIRS = [("PDS-0.25", "BoT-SORT-0.10+pred3"), ("PDS-0.10", "BoT-SORT-0.10+pred3"), ("PDS-0.25", "BoT-SORT-0.25+pred3"),
         ("PDS-0.10", "ByteTrack-0.10+pred3"), ("BoT-SORT-0.10+pred3", "BoT-SORT-0.10"), ("PDS-0.25", "BoT-SORT-0.10")]
for det in DETS:
    D = {"mean": {}, "median_ms": {}, "pairs": {}, "per_sequence": {}}
    for name, _ in COND:
        R = [prog[f"{name}|{det}|{s}"] for s in seqs]
        D["mean"][name] = {m: float(np.mean([r[m] for r in R])) for m in KEEP}
        D["median_ms"][name] = float(np.median([r["median_ms"] for r in R]))
        D["mean"][name]["n_pred_total"] = int(sum(r["n_pred"] for r in R))
        for s, r in zip(seqs, R): D["per_sequence"].setdefault(s, {})[name] = r
    for a, b in PAIRS:
        for m in KEEP:
            d = np.array([prog[f"{a}|{det}|{s}"][m] - prog[f"{b}|{det}|{s}"][m] for s in seqs])
            better = int(((d < 0) if m == "ef_card_ign" else (d > 0)).sum())
            D["pairs"][f"{a} - {b}|{m}"] = dict(mean=float(d.mean()), better_for_first=better, n=len(d),
                                                 p=float(wilcoxon(d).pvalue) if np.any(d) else 1.0)
    summary["per_detector"][det] = D
json.dump(summary, open("pds_v9_summary.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)

print("\n요약 (11개 시퀀스 평균)", flush=True)
for det in DETS:
    D = summary["per_detector"][det]
    print(f"\n[{det}]")
    for name, _ in COND:
        r = D["mean"][name]
        print(f"  {name:<21} E_F {r['ef_card_ign']:.4f} DR {r['det_card_ign']:.3f} AP {r['ap_ign']:.4f} "
              f"P {r['prec_ign']:.3f} R {r['rec_ign']:.3f}  {D['median_ms'][name]:.3f} ms")
    for a, b in PAIRS:
        for m in ("ef_card_ign", "ap_ign"):
            x = D["pairs"][f"{a} - {b}|{m}"]
            print(f"  {a} - {b} {m}: {x['mean']:+.4f}, 앞쪽이 나은 시퀀스 {x['better_for_first']}/11, p={x['p']:.4f}")
print(f"\nDone ({(time.time() - T0) / 60:.1f} min): pds_v9_summary.json")
