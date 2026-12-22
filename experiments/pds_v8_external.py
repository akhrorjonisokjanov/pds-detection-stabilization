r"""
pds_v8_external: External check on MOT15 with unchanged settings (tau = 0.3, a_max = 3, input 0.25).

Download MOT15 from https://motchallenge.net/data/MOT15.zip and unpack it to <PDS_DATA_ROOT>/MOT15/train.
Uses the MOT15 training sequences except the ETH sequences. For both detectors: raw (0.25), PDS,
ByteTrack and BoT-SORT (input 0.10); fragment error, detection rate, AP@0.5, precision, recall; per-sequence
Wilcoxon tests; and the SHA-256 of the weight files.

Usage:   python pds_v8_external.py     (needs pds_v3.py, seq_nms.py; GPU; resumable: pds_v8_cache/)
Output:  pds_v8_summary.json
"""
import os, json, pickle, time, glob, hashlib, configparser
import numpy as np

_src = open("pds_v3.py", encoding="utf-8").read()
exec(_src.split("# ============================================================ 실행")[0])
from scipy.stats import wilcoxon

ROOT15 = os.path.join(os.environ.get("PDS_DATA_ROOT", r"C:\tqm\datasets"), "MOT15", "train")
SEQS15 = ["ADL-Rundle-6", "ADL-Rundle-8", "KITTI-13", "KITTI-17", "PETS09-S2L1", "TUD-Campus", "TUD-Stadtmitte", "Venice-2"]
PROG, CACHE8 = "pds_v8_progress.json", "pds_v8_cache"
os.makedirs(CACHE8, exist_ok=True)
prog = json.load(open(PROG, encoding="utf-8")) if os.path.exists(PROG) else {}
def save(): json.dump(prog, open(PROG, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
T0 = time.time()
def log(*a): print(*a, f"(경과 {(time.time() - T0) / 60:.1f} min)", flush=True)
KEEP = ("ef_card_ign", "det_card_ign", "ap_ign", "prec_ign", "rec_ign")
missing = [s for s in SEQS15 if not os.path.isdir(os.path.join(ROOT15, s))]
if missing: raise SystemExit(f"Missing folders: {missing}\nUnpack the MOT15 training set under {ROOT15}.")

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()
if "weights" not in prog:
    prog["weights"] = {w: (sha256(w) if os.path.exists(w) else "not found in working folder") for _, w, _ in DETECTORS}
    prog["ultralytics"] = ultralytics.__version__; save()
print("가중치 SHA-256:", prog["weights"], flush=True)

def load_gt15(path):
    """MOT15 정답: 모든 행이 보행자(클래스 열 없음). 표시값 0 인 행만 제외. 방해 클래스 없음."""
    tracks, frames = {}, {}
    for line in open(path):
        q = line.strip().split(",")
        if len(q) < 7: continue
        if float(q[6]) == 0: continue
        f, tid = int(q[0]), int(q[1]); x, y, w, h = map(float, q[2:6]); b = (x, y, x + w, y + h)
        tracks.setdefault(tid, {})[f] = b; frames.setdefault(f, []).append((tid, b))
    return tracks, frames, {}

def seq_frames(seq):
    d = os.path.join(ROOT15, seq)
    paths = sorted(glob.glob(os.path.join(d, "img1", "*.jpg")))
    ini = os.path.join(d, "seqinfo.ini")
    if os.path.exists(ini):
        c = configparser.ConfigParser(); c.read(ini); S = c["Sequence"]; shape = (int(S["imHeight"]), int(S["imWidth"]))
    else:
        im = cv2.imread(paths[0]); shape = im.shape[:2]
    return paths, shape

for det, wpath, kind in DETECTORS:
    model = None
    for seq in SEQS15:
        cpath = os.path.join(CACHE8, f"{det}_{seq}.pkl")
        if not os.path.exists(cpath):
            if model is None:
                model = RTDETR(wpath) if kind == "rtdetr" else YOLO(wpath); model.to(DEVICE)
            paths, _ = seq_frames(seq); dets = {}
            log(f"  [{det}] 검출 {seq} ({len(paths)} frames)")
            for p in paths:
                r = model.predict(p, imgsz=IMG_SIZE, device=DEVICE, conf=CONF_LOW, verbose=False)[0]
                dets[frame_num(p)] = [(float(b.conf.item()), *b.xyxy[0].tolist()) for b in r.boxes if int(b.cls.item()) == PERSON]
            pickle.dump(dets, open(cpath, "wb"))
        k = f"{det}|{seq}"
        if k in prog: continue
        dets = pickle.load(open(cpath, "rb")); paths, shape = seq_frames(seq)
        tracks, gtf, ign = load_gt15(os.path.join(ROOT15, seq, "gt", "gt.txt"))
        def ev(out): v = evaluate(tracks, gtf, ign, out); return {m: float(v[m]) for m in KEEP}
        res = dict(n_frames=len(paths), n_tracks=len(tracks), n_gt_boxes=int(sum(len(v) for v in gtf.values())))
        res["Raw"] = ev({f: [(*x, 0) for x in v if x[0] >= CONF_OUT] for f, v in dets.items()})
        res["PDS-A3"] = ev(run_stream(PDS(3), dets, CONF_OUT)[0])
        for name, yaml in (("ByteTrack", "bytetrack.yaml"), ("BoT-SORT", "botsort.yaml")):
            out, ms = run_tracker(yaml, dets, paths, 0.10, shape)
            res[f"{name}-in0.10"] = dict(ev(out), median_ms=ms)
        prog[k] = res; save()
        r = res
        log(f"  {det:<10} {seq:<15} raw E_F {r['Raw']['ef_card_ign']:.4f} AP {r['Raw']['ap_ign']:.4f} | "
            f"PDS E_F {r['PDS-A3']['ef_card_ign']:.4f} AP {r['PDS-A3']['ap_ign']:.4f} | "
            f"BT E_F {r['ByteTrack-in0.10']['ef_card_ign']:.4f} AP {r['ByteTrack-in0.10']['ap_ign']:.4f} | "
            f"BoT E_F {r['BoT-SORT-in0.10']['ef_card_ign']:.4f} AP {r['BoT-SORT-in0.10']['ap_ign']:.4f}")
    if model is not None:
        del model
        if DEVICE != "cpu": torch.cuda.empty_cache()

summary = dict(weights=prog["weights"], ultralytics=prog["ultralytics"], sequences=SEQS15, per_detector={})
METHODS8 = ("Raw", "PDS-A3", "ByteTrack-in0.10", "BoT-SORT-in0.10")
for det, _, _ in DETECTORS:
    R = [prog[f"{det}|{s}"] for s in SEQS15]
    D = {"frames": int(sum(r["n_frames"] for r in R)), "tracks": int(sum(r["n_tracks"] for r in R)),
         "mean": {m: {k: float(np.mean([r[m][k] for r in R])) for k in KEEP} for m in METHODS8}}
    for other in ("Raw", "ByteTrack-in0.10", "BoT-SORT-in0.10"):
        for k, sign in (("ef_card_ign", -1), ("ap_ign", 1), ("det_card_ign", 1)):
            d = np.array([r["PDS-A3"][k] - r[other][k] for r in R])
            D[f"PDS_minus_{other}_{k}"] = dict(mean=float(d.mean()), better=int((sign * d > 0).sum()), n=len(d),
                                               p=float(wilcoxon(d).pvalue) if np.any(d) else 1.0)
    D["per_sequence"] = {s: {m: prog[f"{det}|{s}"][m] for m in METHODS8} for s in SEQS15}
    summary["per_detector"][det] = D
    M = D["mean"]
    print(f"\n[{det}] {D['frames']} frames, {D['tracks']} tracks")
    for m in METHODS8:
        print(f"  {m:<17} E_F {M[m]['ef_card_ign']:.4f} AP {M[m]['ap_ign']:.4f} P {M[m]['prec_ign']:.3f} R {M[m]['rec_ign']:.3f}")
    for k in ("ef_card_ign", "ap_ign"):
        x = D[f"PDS_minus_Raw_{k}"]; print(f"  PDS - Raw {k}: {x['mean']:+.4f}, {x['better']}/{x['n']} 개선, p={x['p']:.4f}")
json.dump(summary, open("pds_v8_summary.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print(f"\nDone ({(time.time() - T0) / 60:.1f} min): pds_v8_summary.json")
