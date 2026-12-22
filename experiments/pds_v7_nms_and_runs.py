r"""
pds_v7_nms_and_runs: YOLO26-L inference modes, coasting runs, and trackers at matched operating points.

 A  YOLO26-L with the one-to-many head and NMS on the same weights (new detections, GPU). Raw and PDS
    (a_max = 3) are evaluated for both modes, and the detector latency of both modes is measured
    (MOT17-02, 50 warm-up + 300 frames).
 B  Coasting runs of PDS (a_max = 3): run length, share ended by a new match, consecutive false positives,
    duplicates of fresh boxes, frames a box stays after its object's track ends, precision by dataset.
 C  ByteTrack and BoT-SORT (camera-motion compensation off): input threshold found by bisection to match the
    mean precision or mean recall of PDS; update time of BoT-SORT without compensation.

Usage:   python pds_v7_nms_and_runs.py     (needs pds_v3.py, seq_nms.py, pds_v3_cache/)
Output:  pds_v7_summary.json
"""
import os, json, pickle, time, configparser, glob
import numpy as np

_src = open("pds_v3.py", encoding="utf-8").read()
exec(_src.split("# ============================================================ 실행")[0])

PROG, CACHE7 = "pds_v7_progress.json", "pds_v7_cache"
os.makedirs(CACHE7, exist_ok=True)
prog = json.load(open(PROG, encoding="utf-8")) if os.path.exists(PROG) else {}
def save(): json.dump(prog, open(PROG, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
T0 = time.time()
def log(*a): print(*a, f"(경과 {(time.time() - T0) / 60:.1f} min)", flush=True)
seq_ids = [(ds, root, s) for ds, root, ss in DATASETS for s in ss]
KEEP = ("ef_card_ign", "det_card_ign", "ap_ign", "prec_ign", "rec_ign")
GT = {}
def gt(root, seq):
    if seq not in GT: GT[seq] = load_gt(os.path.join(root, seq, "gt", "gt.txt"))
    return GT[seq]
def frames_of(root, seq):
    d = os.path.join(root, seq); c = configparser.ConfigParser(); c.read(os.path.join(d, "seqinfo.ini"))
    S = c["Sequence"]
    return sorted(glob.glob(os.path.join(d, S["imDir"], f"*{S['imExt']}"))), (int(S["imHeight"]), int(S["imWidth"]))
def cached(det, seq):
    p = os.path.join(CACHE, f"{det}_{seq}.pkl") if det in ("RT-DETR-L", "YOLO26-L") else os.path.join(CACHE7, f"{det}_{seq}.pkl")
    return pickle.load(open(p, "rb"))
def ev(out, root, seq):
    tracks, gtf, ign = gt(root, seq); v = evaluate(tracks, gtf, ign, out)
    return {k: float(v[k]) for k in KEEP}
def raw_out(dets, c=CONF_OUT): return {f: [(*x, 0) for x in v if x[0] >= c] for f, v in dets.items()}

# =================================================================== A. NMS vs NMS-free
print("\n========== A. YOLO26-L: NMS-free vs one-to-many + NMS ==========", flush=True)
# predict() fuses the model, and fusing an end-to-end YOLO26 model drops its one-to-many head, so the
# NMS path is run by hand on an unfused copy: same letterbox as the predictor, head forward with
# end2end off, Ultralytics NMS (IoU 0.7, at most 300 boxes, the predictor defaults), boxes rescaled.
from ultralytics.data.augment import LetterBox
from ultralytics.utils import ops
try:
    from ultralytics.utils.nms import non_max_suppression as NMS_FN      # newer releases
except ImportError:
    NMS_FN = ops.non_max_suppression                                   # older releases
NMS_IOU, MAX_DET = 0.7, 300

def load_manual():
    m = YOLO("yolo26l.pt").model.to(DEVICE).eval()
    return m, m.model[-1]

def set_e2e(head, flag):
    """switch the head between one-to-one (flag=True) and one-to-many (flag=False)"""
    for name in ("end2end",):
        if hasattr(head, name):
            try: setattr(head, name, flag); return name
            except Exception as e: print(f"  {name} 설정 실패: {e}", flush=True)
    raise SystemExit("The head has no end2end attribute: "
                     + str([a for a in dir(head) if "2" in a or "end" in a]))

def letterbox(img):
    lb = LetterBox(new_shape=(IMG_SIZE, IMG_SIZE), auto=True, stride=32)
    im = lb(image=img)
    t = torch.from_numpy(np.ascontiguousarray(im[..., ::-1].transpose(2, 0, 1))).to(DEVICE).float() / 255.0
    return t[None]

@torch.no_grad()
def manual_dets(model, head, img, e2e, conf=CONF_LOW):
    set_e2e(head, e2e)
    t = letterbox(img)
    y = model(t)
    y = y[0] if isinstance(y, (list, tuple)) else y
    if e2e:                                   # (1, 300, 6): x1 y1 x2 y2 score cls in letterbox coordinates
        if y.ndim != 3 or y.shape[-1] != 6:
            raise SystemExit(f"one-to-one 출력 형태가 예상과 다릅니다: {tuple(y.shape)}")
        d = y[0]; d = d[d[:, 4] >= conf]
    else:                                     # (1, 4+nc, anchors) -> NMS
        if y.ndim != 3 or y.shape[1] < 5:
            raise SystemExit(f"one-to-many 출력 형태가 예상과 다릅니다: {tuple(y.shape)}")
        d = NMS_FN(y, conf_thres=conf, iou_thres=NMS_IOU, max_det=MAX_DET)[0]
    d = d.clone()
    d[:, :4] = ops.scale_boxes(t.shape[2:], d[:, :4], img.shape)
    return [(float(r[4]), *map(float, r[:4])) for r in d.cpu() if int(r[5]) == PERSON], tuple(y.shape)

model = head = None
if "A_mode2" not in prog:
    model, head = load_manual()
    paths, _ = frames_of(*[(r, s) for _, r, s in seq_ids if s == "MOT17-02-DPM"][0])
    img = cv2.imread(paths[0])
    yolo = YOLO("yolo26l.pt"); yolo.to(DEVICE)
    r = yolo.predict(paths[0], imgsz=IMG_SIZE, device=DEVICE, conf=CONF_LOW, verbose=False)[0]
    ref = [(float(b.conf.item()), *b.xyxy[0].tolist()) for b in r.boxes if int(b.cls.item()) == PERSON]
    del yolo
    e2e_d, e2e_shape = manual_dets(model, head, img, True)
    nms_d, nms_shape = manual_dets(model, head, img, False)
    # check: the hand-run one-to-one path must reproduce predict() (the cached detections)
    def agree(a, b):
        if not a or not b: return 0.0
        m = iou_matrix_vec([x[1:5] for x in a], [x[1:5] for x in b])
        return float(np.mean(m.max(axis=1)))
    chk = dict(predict_n=len(ref), manual_e2e_n=len(e2e_d), manual_e2e_vs_predict_mean_iou=agree(ref, e2e_d),
               manual_nms_n=len(nms_d), e2e_output_shape=e2e_shape, nms_output_shape=nms_shape,
               nms_differs_from_e2e=sorted(round(x[0], 4) for x in nms_d) != sorted(round(x[0], 4) for x in e2e_d),
               ultralytics=ultralytics.__version__, nms_iou=NMS_IOU, max_det=MAX_DET)
    for k, v in chk.items(): print(f"  {k}: {v}", flush=True)
    if abs(chk["manual_e2e_n"] - chk["predict_n"]) > 2 or chk["manual_e2e_vs_predict_mean_iou"] < 0.95:
        raise SystemExit("The explicit one-to-one run differs from predict().")
    if not chk["nms_differs_from_e2e"]:
        raise SystemExit("The one-to-many + NMS output is identical to the one-to-one output.")
    prog["A_mode2"] = chk; save()
print("  확인 결과:", prog["A_mode2"], flush=True)

for ds, root, seq in seq_ids:
    p = os.path.join(CACHE7, f"YOLO26-L-NMS_{seq}.pkl")
    if os.path.exists(p): continue
    if model is None: model, head = load_manual()
    paths, _ = frames_of(root, seq); dets = {}
    log(f"  NMS 검출 캐시 생성 {seq} ({len(paths)} frames)")
    for q in paths:
        dets[frame_num(q)] = manual_dets(model, head, cv2.imread(q), False)[0]
    pickle.dump(dets, open(p, "wb"))

if "A_latency2" not in prog:
    if model is None: model, head = load_manual()
    paths, _ = frames_of(*[(r, s) for _, r, s in seq_ids if s == "MOT17-02-DPM"][0])
    imgs = [cv2.imread(q) for q in paths[:350]]
    lat = {}
    for name, e2e in (("nms_free", True), ("nms", False)):
        for im in imgs[:50]: manual_dets(model, head, im, e2e, CONF_OUT)
        ts = []
        for im in imgs[50:350]:
            if DEVICE != "cpu": torch.cuda.synchronize()
            t = time.perf_counter(); manual_dets(model, head, im, e2e, CONF_OUT)
            if DEVICE != "cpu": torch.cuda.synchronize()
            ts.append((time.perf_counter() - t) * 1000)
        lat[name] = dict(mean_ms=float(np.mean(ts)), median_ms=float(np.median(ts)))
        log(f"  지연시간 {name} (전처리+모델+후처리, 같은 직접 실행 경로): 평균 {lat[name]['mean_ms']:.1f} ms, 중앙값 {lat[name]['median_ms']:.1f} ms")
    prog["A_latency2"] = lat; save()
if model is not None:
    del model, head
    if DEVICE != "cpu": torch.cuda.empty_cache()

for det in ("YOLO26-L", "YOLO26-L-NMS"):
    for ds, root, seq in seq_ids:
        k = f"A|{det}|{seq}"
        if k in prog: continue
        d = cached(det, seq)
        r = dict(raw=ev(raw_out(d), root, seq), pds=ev(run_stream(PDS(3), d, CONF_OUT)[0], root, seq),
                 n_boxes_005=int(sum(len(v) for v in d.values())), n_boxes_025=int(sum(sum(x[0] >= CONF_OUT for x in v) for v in d.values())))
        prog[k] = r; save()
        log(f"  {det:<13} {seq:<13} raw E_F {r['raw']['ef_card_ign']:.4f} AP {r['raw']['ap_ign']:.4f} | "
            f"PDS E_F {r['pds']['ef_card_ign']:.4f} AP {r['pds']['ap_ign']:.4f}")

# =================================================================== B. coasted-box analysis
print("\n========== B. 유지 박스 분석 (PDS, a_max=3) ==========", flush=True)
class PDSID(PDS):
    """PDS 와 동일한 갱신 규칙에 슬롯 번호만 추가 출력 (s, box, age, slot_id)."""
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

def coast_analysis(out, tracks, gtf, ign):
    out = remove_ignored(out, gtf, ign)
    _, flags = accuracy(out, gtf, return_tp=True)
    fs = sorted(out)
    rows = {}                                     # slot id -> list of (frame, age, tp)
    dup = n_coast = 0
    for f in fs:
        P = out[f]
        fresh = [p[1:5] for p in P if p[5] == 0]
        co = [(k, p) for k, p in enumerate(P) if p[5] > 0]
        if co and fresh:
            m = iou_matrix_vec([p[1:5] for _, p in co], fresh)
            dup += int((m.max(axis=1) >= IOU_EVAL).sum())
        n_coast += len(co)
        for k, p in enumerate(P): rows.setdefault(p[6], []).append((f, int(p[5]), int(flags[(f, k)])))
    runs = []                                     # (length, recovered, n_fp, longest_fp_streak, n_tp)
    for sid, R in rows.items():
        cur = []
        for i, (f, a, tp) in enumerate(R):
            if a > 0: cur.append(tp)
            if (a == 0 or i == len(R) - 1) and cur:
                recovered = a == 0
                streak = best = 0
                for t in cur:
                    streak = streak + 1 if t == 0 else 0; best = max(best, streak)
                runs.append((len(cur), recovered, cur.count(0), best, cur.count(1))); cur = []
    # GT objects that disappear before the sequence ends: frames a coasted box stays on the last GT box
    last_f = max(gtf) if gtf else 0; linger = []
    for tid, fb in tracks.items():
        fr = sorted(fb); end = fr[-1]
        if len(fr) < 3 or end + 3 > last_f: continue
        gb = fb[end]; n = 0
        for f in range(end + 1, end + 4):
            C = [p[1:5] for p in out.get(f, []) if p[5] > 0]
            if C and iou_matrix_vec([gb], C)[0].max() >= IOU_EVAL: n += 1
            else: break
        linger.append(n)
    return dict(n_coast=n_coast, n_dup_with_fresh=dup,
                runs=len(runs), runs_recovered=sum(r[1] for r in runs),
                run_len_hist={str(L): sum(r[0] == L for r in runs) for L in (1, 2, 3)},
                coast_fp=sum(r[2] for r in runs), coast_tp=sum(r[4] for r in runs),
                runs_with_fp=sum(r[2] > 0 for r in runs), runs_all_fp=sum(r[4] == 0 for r in runs),
                fp_streak_sum=sum(r[3] for r in runs if r[2] > 0),
                recovered_tp=sum(r[4] for r in runs if r[1]), recovered_n=sum(r[0] for r in runs if r[1]),
                expired_tp=sum(r[4] for r in runs if not r[1]), expired_n=sum(r[0] for r in runs if not r[1]),
                gt_ends=len(linger), linger_sum=int(sum(linger)), linger_hist={str(n): linger.count(n) for n in range(4)})

for det in ("RT-DETR-L", "YOLO26-L"):
    for ds, root, seq in seq_ids:
        k = f"B|{det}|{seq}"
        if k in prog: continue
        tracks, gtf, ign = gt(root, seq)
        out = run_stream(PDSID(3), cached(det, seq), CONF_OUT)[0]
        prog[k] = dict(dataset=ds, **coast_analysis(out, tracks, gtf, ign)); save()
        r = prog[k]
        log(f"  {det:<10} {seq:<13} 유지박스 {r['n_coast']}, 재검출로 끝난 구간 {r['runs_recovered']}/{r['runs']}, "
            f"중복 {r['n_dup_with_fresh']}, 사라진 객체 위 잔류 {r['linger_sum']}/{r['gt_ends']}")

# =================================================================== C. trackers at matched operating points
print("\n========== C. 추적기: PDS 와 같은 정밀도 / 재현율 ==========", flush=True)
TARGET = {"RT-DETR-L": {"prec": 0.646010805454683, "rec": 0.5770981441900288},
          "YOLO26-L": {"prec": 0.8243779439784128, "rec": 0.42607253550098606}}
def tracker_out(name, dets, cin, shape):
    cfg = IterableSimpleNamespace(**YAML.load(check_yaml("botsort.yaml" if name != "ByteTrack" else "bytetrack.yaml")))
    cfg.device = DEVICE
    if name == "BoT-SORT-noGMC": cfg.gmc_method = "none"
    tr = (BYTETracker if name == "ByteTrack" else BOTSORT)(args=cfg)
    dummy = np.zeros((shape[0], shape[1], 3), np.uint8); out, ts = {}, []
    for f in sorted(dets):
        D = [d for d in dets[f] if d[0] >= cin]
        data = np.array([[*d[1:5], d[0], PERSON] for d in D], dtype=np.float32).reshape(-1, 6)
        t0 = time.perf_counter(); res = tr.update(Boxes(data, shape), dummy); ts.append((time.perf_counter() - t0) * 1000)
        out[f] = [(float(r[5]), *map(float, r[:4]), 0) for r in res] if len(res) else []
    return out, float(np.median(ts))
def tracker_eval(name, det, cin):
    k = f"C|{name}|{det}|{cin:.6f}"
    if k in prog: return prog[k]
    rows, ms = [], []
    for ds, root, seq in seq_ids:
        _, shape = frames_of(root, seq)
        o, t = tracker_out(name, cached(det, seq), cin, shape)
        r = ev(o, root, seq); rows.append([r[m] for m in KEEP]); ms.append(t)
    r = dict(zip(KEEP, map(float, np.mean(rows, axis=0))), median_ms=float(np.median(ms)))
    prog[k] = r; save()
    log(f"    {name:<15} {det:<10} 입력 {cin:.4f}: P {r['prec_ign']:.4f} R {r['rec_ign']:.4f} "
        f"E_F {r['ef_card_ign']:.4f} AP {r['ap_ign']:.4f} {r['median_ms']:.2f} ms")
    return r
for det in TARGET:
    for cin in (0.25, 0.10): tracker_eval("BoT-SORT-noGMC", det, cin)
matched = {}
for name in ("ByteTrack", "BoT-SORT-noGMC"):
    for det in TARGET:
        for metric, col in (("prec", "prec_ign"), ("rec", "rec_ign")):
            lo, hi = 0.05, 0.60
            for _ in range(10):
                mid = (lo + hi) / 2
                v = tracker_eval(name, det, mid)[col]
                if (v < TARGET[det][metric]) == (metric == "prec"): lo = mid
                else: hi = mid
            c = (lo + hi) / 2; r = tracker_eval(name, det, c)
            matched[f"{name}|{det}|matched_{metric}"] = dict(input_threshold=c, target=TARGET[det][metric], **r)
            log(f"  [{name} {det}] 같은 {metric}: 입력 {c:.4f} -> P {r['prec_ign']:.4f} R {r['rec_ign']:.4f} "
                f"E_F {r['ef_card_ign']:.4f} AP {r['ap_ign']:.4f}")

# =================================================================== summary
from scipy.stats import wilcoxon
summary = dict(A_check=prog["A_mode2"], A_latency=prog.get("A_latency2"), A={}, B={}, C_matched=matched,
               C_botsort_noGMC={f"{det}|in{cin}": prog[f"C|BoT-SORT-noGMC|{det}|{cin:.6f}"] for det in TARGET for cin in (0.25, 0.10)})
seqs = [s for _, _, s in seq_ids]
for det in ("YOLO26-L", "YOLO26-L-NMS"):
    R = [prog[f"A|{det}|{s}"] for s in seqs]
    D = {"raw": {m: float(np.mean([r["raw"][m] for r in R])) for m in KEEP},
         "pds": {m: float(np.mean([r["pds"][m] for r in R])) for m in KEEP},
         "boxes_per_frame_ge025": float(np.mean([r["n_boxes_025"] for r in R]))}
    for m in ("ef_card_ign", "ap_ign"):
        d = np.array([r["pds"][m] - r["raw"][m] for r in R])
        D[f"pds_minus_raw_{m}"] = dict(mean=float(d.mean()), better=int(((d < 0) if m.startswith("ef") else (d > 0)).sum()),
                                       p=float(wilcoxon(d).pvalue) if np.any(d) else 1.0)
    summary["A"][det] = D
for m in ("ef_card_ign", "ap_ign"):                         # NMS vs NMS-free raw detector, and PDS effect across modes
    a = np.array([prog[f"A|YOLO26-L-NMS|{s}"]["raw"][m] - prog[f"A|YOLO26-L|{s}"]["raw"][m] for s in seqs])
    e = np.array([(prog[f"A|YOLO26-L-NMS|{s}"]["pds"][m] - prog[f"A|YOLO26-L-NMS|{s}"]["raw"][m])
                  - (prog[f"A|YOLO26-L|{s}"]["pds"][m] - prog[f"A|YOLO26-L|{s}"]["raw"][m]) for s in seqs])
    summary["A"][f"raw_nms_minus_nmsfree_{m}"] = dict(mean=float(a.mean()), p=float(wilcoxon(a).pvalue) if np.any(a) else 1.0)
    summary["A"][f"pds_effect_nms_minus_nmsfree_{m}"] = dict(mean=float(e.mean()), p=float(wilcoxon(e).pvalue) if np.any(e) else 1.0)
for det in ("RT-DETR-L", "YOLO26-L"):
    agg = {}
    for grp in ("MOT17", "MOT20", "all"):
        R = [prog[f"B|{det}|{s}"] for ds, _, s in seq_ids if grp in ("all", ds)]
        tot = {k: sum(r[k] for r in R) for k in R[0] if isinstance(R[0][k], (int, float))}
        tot["run_len_hist"] = {L: sum(r["run_len_hist"][L] for r in R) for L in ("1", "2", "3")}
        tot["linger_hist"] = {n: sum(r["linger_hist"][n] for r in R) for n in ("0", "1", "2", "3")}
        tot["coast_precision"] = tot["coast_tp"] / max(tot["coast_tp"] + tot["coast_fp"], 1)
        tot["recovered_share"] = tot["runs_recovered"] / max(tot["runs"], 1)
        tot["dup_share"] = tot["n_dup_with_fresh"] / max(tot["n_coast"], 1)
        tot["mean_fp_streak_in_runs_with_fp"] = tot["fp_streak_sum"] / max(tot["runs_with_fp"], 1)
        tot["recovered_run_precision"] = tot["recovered_tp"] / max(tot["recovered_n"], 1)
        tot["expired_run_precision"] = tot["expired_tp"] / max(tot["expired_n"], 1)
        tot["mean_linger_frames"] = tot["linger_sum"] / max(tot["gt_ends"], 1)
        agg[grp] = tot
    summary["B"][det] = agg
json.dump(summary, open("pds_v7_summary.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("\n요약:", flush=True)
for det in ("YOLO26-L", "YOLO26-L-NMS"):
    D = summary["A"][det]
    print(f"  {det:<13} raw E_F {D['raw']['ef_card_ign']:.4f} AP {D['raw']['ap_ign']:.4f} | PDS E_F {D['pds']['ef_card_ign']:.4f} AP {D['pds']['ap_ign']:.4f}")
for det in ("RT-DETR-L", "YOLO26-L"):
    a = summary["B"][det]["all"]
    print(f"  {det}: 유지 정밀도 {a['coast_precision']:.3f}, 재검출로 끝남 {a['recovered_share']:.3f}, 중복 {a['dup_share']:.3f}, "
          f"사라진 객체 위 평균 잔류 {a['mean_linger_frames']:.2f} 프레임")
print(f"\nDone ({(time.time() - T0) / 60:.1f} min): pds_v7_summary.json")
