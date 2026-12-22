r"""
pds_v10_operating: Operating points and identity of retained boxes.

 A  Mean fragment error, detection rate, AP, precision, recall, and added time per frame for:
    raw detector (threshold 0.10 to 0.50), PDS (a_max 1, 2, 3, 5 x input 0.15 to 0.50),
    hysteresis (upper 0.25 / 0.35 / 0.50, lower 0.10), ByteTrack and BoT-SORT with predicted boxes
    (input 0.10 / 0.25 / 0.40; BoT-SORT with and without camera-motion compensation).
 B  For every (pedestrian, frame) detected under PDS but missed by the raw detector: whether the matched PDS box
    is a retained box whose slot was last matched to the same pedestrian, to another pedestrian, to none,
    or a fresh box. Also fragment error at IoU 0.75.

Usage:   python pds_v10_operating.py     (needs pds_v3.py, seq_nms.py, pds_v3_cache/)
Output:  pds_v10_summary.json
"""
import os, json, time
import numpy as np

_src = open("pds_v3.py", encoding="utf-8").read()
exec(_src.split("# ============================================================ 실행")[0])
from ultralytics.trackers.basetrack import TrackState

PROG = "pds_v10_progress.json"
prog = json.load(open(PROG, encoding="utf-8")) if os.path.exists(PROG) else {}
def save(): json.dump(prog, open(PROG, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
T0 = time.time()
def log(*a): print(*a, f"(경과 {(time.time() - T0) / 60:.1f} min)", flush=True)
KEEP = ("ef_card_ign", "det_card_ign", "ap_ign", "prec_ign", "rec_ign")
seq_ids = [(ds, root, s) for ds, root, ss in DATASETS for s in ss]
DETS = ("RT-DETR-L", "YOLO26-L")

def frames_of(root, seq):
    d = os.path.join(root, seq); c = configparser.ConfigParser(); c.read(os.path.join(d, "seqinfo.ini"))
    S = c["Sequence"]
    return sorted(glob.glob(os.path.join(d, S["imDir"], f"*{S['imExt']}"))), (int(S["imHeight"]), int(S["imWidth"]))

def xyxy_of(t):
    try: return [float(v) for v in t.xyxy]
    except Exception:
        x, y, w, h = t.tlwh; return [float(x), float(y), float(x + w), float(y + h)]

def run_tracker_pred(kind, gmc, dets, paths, cin, shape, max_pred=3):
    cfg = IterableSimpleNamespace(**YAML.load(check_yaml("botsort.yaml" if kind == "botsort" else "bytetrack.yaml")))
    cfg.device = DEVICE
    if kind == "botsort" and not gmc: cfg.gmc_method = "none"
    tr = (BOTSORT if kind == "botsort" else BYTETracker)(args=cfg)
    need_img = kind == "botsort" and gmc
    out, ts = {}, []
    for p in paths:
        f = frame_num(p); D = [d for d in dets[f] if d[0] >= cin]
        data = np.array([[*d[1:5], d[0], PERSON] for d in D], dtype=np.float32).reshape(-1, 6)
        img = cv2.imread(p) if need_img else np.zeros((shape[0], shape[1], 3), np.uint8)
        t0 = time.perf_counter()
        res = tr.update(Boxes(data, shape), img)
        o = [(float(r[5]), *map(float, r[:4]), 0) for r in res] if len(res) else []
        for t in tr.lost_stracks:
            miss = tr.frame_id - t.end_frame
            if t.state == TrackState.Lost and t.is_activated and 1 <= miss <= max_pred:
                o.append((float(t.score), *xyxy_of(t), int(miss)))
        ts.append((time.perf_counter() - t0) * 1000)
        out[f] = o
    return out, float(np.median(ts))

# ------------------------------------------------------------------ A. configurations
CONFIGS = []
for c in (0.10, 0.15, 0.20, 0.25, 0.35, 0.50): CONFIGS.append((f"Raw|{c:.2f}", ("raw", c)))
for a in (1, 3, 5):
    for c in (0.15, 0.20, 0.25, 0.35, 0.50): CONFIGS.append((f"PDS-A{a}|{c:.2f}", ("pds", a, c)))
for h in (0.25, 0.35, 0.50): CONFIGS.append((f"Hyst|{h:.2f}/0.10", ("hyst", h)))
for c in (0.10, 0.25, 0.40): CONFIGS.append((f"ByteTrack+P|{c:.2f}", ("trk", "bytetrack", False, c)))
for c in (0.10, 0.25, 0.40): CONFIGS.append((f"BoT-SORT-noGMC+P|{c:.2f}", ("trk", "botsort", False, c)))
for c in (0.10, 0.25, 0.40): CONFIGS.append((f"BoT-SORT+P|{c:.2f}", ("trk", "botsort", True, c)))

def run_config(spec, dets, paths, shape):
    if spec[0] == "raw": return {f: [(*x, 0) for x in v if x[0] >= spec[1]] for f, v in dets.items()}, 0.0
    if spec[0] == "pds": return run_stream(PDS(spec[1]), dets, spec[2])[:2]
    if spec[0] == "hyst": return run_stream(Hysteresis(hi=spec[1], lo=0.10), dets, 0.10)[:2]
    _, kind, gmc, c = spec
    return run_tracker_pred(kind, gmc, dets, paths, c, shape)

def ev_lean(tracks, gtf, ign, pred):
    """evaluate() 의 ign/card 항목만 (같은 함수 사용, 계산량 1/3)"""
    P = remove_ignored(pred, gtf, ign)
    ef, dr = stability(tracks, detected_sets(gtf, P, "card")); ap, pr, rc = accuracy(P, gtf)
    return dict(ef_card_ign=ef, det_card_ign=dr, ap_ign=ap, prec_ign=pr, rec_ign=rc)

# ------------------------------------------------------------------ B. identity of gained detections
class PDSID(PDS):
    """PDS 와 같은 갱신 규칙에 슬롯 번호를 추가 출력 (s, box, age, slot)."""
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

def assign(gtf_f, P, thr):
    """GT id -> index of the matched output box (cardinality-first, as in the fragment error)"""
    if not P or not gtf_f: return {}
    m = iou_matrix_vec([b for _, b in gtf_f], [p[1:5] for p in P])
    return {gtf_f[i][0]: j for i, j in match(m, thr, "card")}

def ef_at(tracks, gtf, ign, pred, thr):
    P = remove_ignored(pred, gtf, ign)
    sets = {f: set(assign(gtf.get(f, []), P.get(f, []), thr)) for f in gtf}
    return stability(tracks, sets)

def identity_analysis(tracks, gtf, ign, raw, out):
    rawP = remove_ignored(raw, gtf, ign); P = remove_ignored(out, gtf, ign)
    last_gt = {}                    # slot -> GT id matched when the slot last had a fresh box
    cnt = dict(same=0, other=0, noref=0, fresh=0, gained=0, coast_tp_same=0, coast_tp_other=0, coast_tp_noref=0, coast_fp=0)
    for f in sorted(P):
        g = gtf.get(f, [])
        a_pds = assign(g, P[f], IOU_EVAL); a_raw = assign(g, rawP.get(f, []), IOU_EVAL)
        box_gt = {j: gid for gid, j in a_pds.items()}
        for j, p in enumerate(P[f]):              # every coasted box, matched or not
            age, slot = p[5], p[6]
            if age > 0:
                if j not in box_gt: cnt["coast_fp"] += 1
                elif slot not in last_gt: cnt["coast_tp_noref"] += 1
                elif last_gt[slot] == box_gt[j]: cnt["coast_tp_same"] += 1
                else: cnt["coast_tp_other"] += 1
        for gid, j in a_pds.items():               # gained detections
            if gid in a_raw: continue
            cnt["gained"] += 1; p = P[f][j]
            if p[5] == 0: cnt["fresh"] += 1
            elif p[6] not in last_gt: cnt["noref"] += 1
            elif last_gt[p[6]] == gid: cnt["same"] += 1
            else: cnt["other"] += 1
        for j, p in enumerate(P[f]):               # update the reference of slots with a fresh box
            if p[5] == 0:
                if j in box_gt: last_gt[p[6]] = box_gt[j]
                else: last_gt.pop(p[6], None)
    return cnt

# ------------------------------------------------------------------ run
for det in DETS:
    print(f"\n========== {det} ==========", flush=True)
    for ds, root, seq in seq_ids:
        need = [n for n, _ in CONFIGS if f"A|{n}|{det}|{seq}" not in prog] + ([] if f"B|{det}|{seq}" in prog else ["B"])
        if not need: continue
        paths, shape = frames_of(root, seq)
        tracks, gtf, ign = load_gt(os.path.join(root, seq, "gt", "gt.txt"))
        dets = pickle.load(open(os.path.join(CACHE, f"{det}_{seq}.pkl"), "rb"))
        for name, spec in CONFIGS:
            k = f"A|{name}|{det}|{seq}"
            if k in prog: continue
            out, ms = run_config(spec, dets, paths, shape)
            v = ev_lean(tracks, gtf, ign, out)
            prog[k] = dict({m: float(v[m]) for m in KEEP}, median_ms=ms); save()
            r = prog[k]
            log(f"  {seq:<13} {name:<22} E_F {r['ef_card_ign']:.4f} AP {r['ap_ign']:.4f} P {r['prec_ign']:.3f} "
                f"R {r['rec_ign']:.3f} {ms:.3f} ms")
        k = f"B|{det}|{seq}"
        if k not in prog:
            raw = {f: [(*x, 0) for x in v if x[0] >= CONF_OUT] for f, v in dets.items()}
            PDSID._n = 0
            out = run_stream(PDSID(3), dets, CONF_OUT)[0]
            r = identity_analysis(tracks, gtf, ign, raw, out)
            r["dataset"] = ds
            r["ef075_raw"], r["dr075_raw"] = ef_at(tracks, gtf, ign, raw, 0.75)
            r["ef075_pds"], r["dr075_pds"] = ef_at(tracks, gtf, ign, out, 0.75)
            r["ef050_raw"], _ = ef_at(tracks, gtf, ign, raw, 0.50)
            r["ef050_pds"], _ = ef_at(tracks, gtf, ign, out, 0.50)
            prog[k] = r; save()
            log(f"  {seq:<13} 얻은 검출 {r['gained']}: 같은 보행자 {r['same']}, 다른 보행자 {r['other']}, "
                f"기준 없음 {r['noref']}, 새 검출 {r['fresh']} | E_F@0.75 raw {r['ef075_raw']:.4f} PDS {r['ef075_pds']:.4f}")

# ------------------------------------------------------------------ summary
from scipy.stats import wilcoxon
seqs = [s for _, _, s in seq_ids]
summary = {"configs": {}, "identity": {}}
for det in DETS:
    C = {}
    for name, _ in CONFIGS:
        R = [prog[f"A|{name}|{det}|{s}"] for s in seqs]
        C[name] = dict({m: float(np.mean([r[m] for r in R])) for m in KEEP},
                       median_ms=float(np.median([r["median_ms"] for r in R])),
                       per_sequence={s: r for s, r in zip(seqs, R)})
    summary["configs"][det] = C
    I = {}
    for grp in ("MOT17", "MOT20", "all"):
        R = [prog[f"B|{det}|{s}"] for ds, _, s in seq_ids if grp in ("all", ds)]
        I[grp] = {k: int(sum(r[k] for r in R)) for k in ("same", "other", "noref", "fresh", "gained",
                                                         "coast_tp_same", "coast_tp_other", "coast_tp_noref", "coast_fp")}
    for m in ("ef075", "ef050"):
        d = np.array([prog[f"B|{det}|{s}"][f"{m}_pds"] - prog[f"B|{det}|{s}"][f"{m}_raw"] for s in seqs])
        I[m] = dict(raw=float(np.mean([prog[f"B|{det}|{s}"][f"{m}_raw"] for s in seqs])),
                    pds=float(np.mean([prog[f"B|{det}|{s}"][f"{m}_pds"] for s in seqs])),
                    better=int((d < 0).sum()), p=float(wilcoxon(d).pvalue) if np.any(d) else 1.0)
    I["per_sequence"] = {s: prog[f"B|{det}|{s}"] for s in seqs}
    summary["identity"][det] = I
json.dump(summary, open("pds_v10_summary.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)

print("\n요약 (11개 시퀀스 평균)", flush=True)
for det in DETS:
    print(f"\n[{det}]  설정 / E_F / AP / P / R / ms")
    for name, _ in CONFIGS:
        r = summary["configs"][det][name]
        print(f"  {name:<22} {r['ef_card_ign']:.4f} {r['ap_ign']:.4f} {r['prec_ign']:.3f} {r['rec_ign']:.3f} {r['median_ms']:.3f}")
    for grp in ("MOT17", "MOT20", "all"):
        x = summary["identity"][det][grp]; g = max(x["gained"], 1)
        print(f"  [{grp}] 얻은 검출 {x['gained']}: 같은 보행자 {x['same'] / g:.3f}, 다른 보행자 {x['other'] / g:.3f}, "
              f"기준 없음 {x['noref'] / g:.3f}, 새 검출 {x['fresh'] / g:.3f}")
    for m in ("ef075", "ef050"):
        x = summary["identity"][det][m]
        print(f"  {m}: raw {x['raw']:.4f} -> PDS {x['pds']:.4f}, 개선 {x['better']}/11, p={x['p']:.4f}")
print(f"\nDone ({(time.time() - T0) / 60:.1f} min): pds_v10_summary.json")
