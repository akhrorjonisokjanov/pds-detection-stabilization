r"""
pds_v3: Main experiment.

Runs RT-DETR-L and YOLO26-L once on the 11 MOT17/MOT20 training sequences and caches their person-class
detections (confidence >= 0.05) in pds_v3_cache/. On these cached detections it evaluates the raw detector,
PDS (a_max = 1, 2, 3, 5, 7, 10, 15), ByteTrack and BoT-SORT (input 0.25 and 0.10), offline and online Seq-NMS,
the mechanism variants (cardinality-first association, greedy association, constant-velocity coasting),
confidence hysteresis, and hysteresis followed by PDS.

Evaluation: predictions matched to distractor annotations (classes 2, 7, 8, 12) at IoU >= 0.5 are removed;
fragment error and detection rate use cardinality-first one-to-one matching at IoU 0.5; AP@0.5 with
all-point interpolation. The older variants (plain Hungarian, no distractor removal) are also recorded.
Also recorded: PDS slot counts per frame, update time of every post-processing call (perf_counter),
score-replacement counterfactual AP, the 2-fold check of the age-budget model, paired Wilcoxon tests with Holm
correction, and bootstrap 95% intervals (seed 0).

Usage:   python pds_v3.py          (resumable: pds_v3_cache/, pds_v3_progress.json)
Output:  pds_v3_summary.json, pds_v3_per_sequence.csv
"""
import os, glob, json, time, csv, platform, subprocess, pickle, configparser
import numpy as np
import torch, cv2
from scipy.stats import wilcoxon
from scipy.optimize import linear_sum_assignment
from ultralytics import YOLO, RTDETR
import ultralytics
from ultralytics.engine.results import Boxes
from ultralytics.utils import YAML, IterableSimpleNamespace
from ultralytics.utils.checks import check_yaml
from ultralytics.trackers.byte_tracker import BYTETracker
from ultralytics.trackers.bot_sort import BOTSORT
from seq_nms import seq_nms_offline, SeqNMSOnline, iou_matrix_vec

DATASETS = [
    ("MOT17", os.path.join(os.environ.get("PDS_DATA_ROOT", r"C:\tqm\datasets"), "MOT17", "MOT17", "train"),
     ["MOT17-02-DPM", "MOT17-04-DPM", "MOT17-05-DPM", "MOT17-09-DPM",
      "MOT17-10-DPM", "MOT17-11-DPM", "MOT17-13-DPM"]),
    ("MOT20", os.path.join(os.environ.get("PDS_DATA_ROOT", r"C:\tqm\datasets"), "MOT20", "train"),
     ["MOT20-01", "MOT20-02", "MOT20-03", "MOT20-05"]),
]
DETECTORS = [("RT-DETR-L", "rtdetr-l.pt", "rtdetr"), ("YOLO26-L", "yolo26l.pt", "yolo26")]
IMG_SIZE, DEVICE = 640, (0 if torch.cuda.is_available() else "cpu")
CONF_OUT, CONF_LOW, CONF_IN_LOW = 0.25, 0.05, 0.10
IOU_EVAL, PERSON, TAU, TOPK, SEQNMS_WINDOW = 0.5, 0, 0.3, 300, 300
DISTRACTOR = {2, 7, 8, 12}
AGES = [1, 2, 3, 5, 7, 10, 15]
CACHE, PROGRESS = "pds_v3_cache", "pds_v3_progress.json"
FOLD = {"MOT17-02-DPM": 0, "MOT17-05-DPM": 0, "MOT17-10-DPM": 0, "MOT17-13-DPM": 0, "MOT20-01": 0, "MOT20-03": 0,
        "MOT17-04-DPM": 1, "MOT17-09-DPM": 1, "MOT17-11-DPM": 1, "MOT20-02": 1, "MOT20-05": 1}
os.makedirs(CACHE, exist_ok=True)


# ============================================================ 매칭
def match(m, thr, mode):
    """m: IoU 행렬. mode='card' 유효 매칭 수 최대화 후 IoU 최대화 / 'sum' 기존 방식(IoU 합 최대화 후 거부)."""
    if m.size == 0: return []
    if mode == "sum":
        r, c = linear_sum_assignment(-m)
    else:
        big = 10.0 * (min(m.shape) + 1)
        r, c = linear_sum_assignment(np.where(m >= thr, 1.0 - m, big))
    return [(i, j) for i, j in zip(r, c) if m[i, j] >= thr]


# ============================================================ 정답
def frame_num(p): return int(os.path.splitext(os.path.basename(p))[0])

def load_gt(path):
    """평가 대상: flag 1 이고 class 1(보행자). 방해 클래스는 ignore 박스로 따로 보관."""
    tracks, frames, ign = {}, {}, {}
    for line in open(path):
        q = line.strip().split(",")
        if len(q) < 7: continue
        f, tid = int(q[0]), int(q[1]); x, y, w, h = map(float, q[2:6]); b = (x, y, x + w, y + h)
        cls = int(float(q[7])) if len(q) > 7 else 1
        if cls in DISTRACTOR: ign.setdefault(f, []).append(b); continue
        if float(q[6]) != 1 or cls != 1: continue
        tracks.setdefault(tid, {})[f] = b; frames.setdefault(f, []).append((tid, b))
    return tracks, frames, ign

def remove_ignored(pred, gtf, ign):
    """MOTChallenge devkit 방식: 정답(유효+방해) 전체와 매칭했을 때 방해 박스에 매칭된 예측을 제거."""
    out = {}
    for f, P in pred.items():
        I = ign.get(f, [])
        if not P or not I: out[f] = list(P); continue
        G = [b for _, b in gtf.get(f, [])] + I; nv = len(G) - len(I)
        drop = {j for i, j in match(iou_matrix_vec(G, [p[1:5] for p in P]), IOU_EVAL, "card") if i >= nv}
        out[f] = [p for j, p in enumerate(P) if j not in drop]
    return out


# ============================================================ 지표
def detected_sets(gtf, pred, mode):
    s = {}
    for f, items in gtf.items():
        P = pred.get(f, [])
        if not P: s[f] = set(); continue
        m = iou_matrix_vec([b for _, b in items], [p[1:5] for p in P])
        s[f] = {items[i][0] for i, _ in match(m, IOU_EVAL, mode)}
    return s

def stability(tracks, sets):
    ef, dr = [], []
    for tid, fb in tracks.items():
        fr = sorted(fb)
        if len(fr) < 3: continue
        st = [1 if tid in sets.get(f, ()) else 0 for f in fr]
        ef.append(sum(st[i] != st[i - 1] for i in range(1, len(st))) / (len(st) - 1)); dr.append(sum(st) / len(st))
    return float(np.mean(ef)), float(np.mean(dr))

def accuracy(pred, gtf, return_tp=False):
    """PASCAL VOC 탐욕 매칭 + all-point 보간 AP. 동점은 (점수 내림차순, 프레임, 프레임 내 순서) 로 고정."""
    gtb = {f: [b for _, b in v] for f, v in gtf.items()}
    allp = sorted(((p[0], f, k, p[1:5]) for f, P in pred.items() for k, p in enumerate(P)),
                  key=lambda x: (-x[0], x[1], x[2]))
    G = sum(len(v) for v in gtb.values()); used = {f: np.zeros(len(b), bool) for f, b in gtb.items()}
    tp = np.zeros(len(allp)); flags = {}
    for i, (_, f, k, b) in enumerate(allp):
        g = gtb.get(f, []); av = [j for j in range(len(g)) if not used[f][j]] if g else []
        if av:
            m = iou_matrix_vec([b], [g[j] for j in av])[0]; q = int(np.argmax(m))
            if m[q] >= IOU_EVAL: tp[i] = 1; used[f][av[q]] = True
        flags[(f, k)] = tp[i]
    ct = np.cumsum(tp); cf = np.cumsum(1 - tp); rec = ct / max(G, 1); prec = ct / np.maximum(ct + cf, 1e-9)
    mr = np.concatenate(([0.], rec, [1.])); mp = np.concatenate(([0.], prec, [0.]))
    for i in range(len(mp) - 2, -1, -1): mp[i] = max(mp[i], mp[i + 1])
    idx = np.where(mr[1:] != mr[:-1])[0]
    ap = float(np.sum((mr[idx + 1] - mr[idx]) * mp[idx + 1]))
    res = (ap, float(tp.sum() / max(len(allp), 1)), float(tp.sum() / max(G, 1)))
    return (res, flags) if return_tp else res

def evaluate(tracks, gtf, ign, pred):
    out = {}
    for tag, P in (("raw", pred), ("ign", remove_ignored(pred, gtf, ign))):
        for mode in ("card", "sum"):
            ef, dr = stability(tracks, detected_sets(gtf, P, mode)); out[f"ef_{mode}_{tag}"] = ef; out[f"det_{mode}_{tag}"] = dr
        out[f"ap_{tag}"], out[f"prec_{tag}"], out[f"rec_{tag}"] = accuracy(P, gtf)
    return out


# ============================================================ 후처리 방법 (출력: (score, x1, y1, x2, y2, age))
class PDS:
    """Algorithm 1. assoc='sum' 논문 방식 / 'card' 수정 매칭 / 'greedy' IoU 내림차순 탐욕 매칭. motion='cv' 등속 예측."""
    def __init__(s, max_age=3, tau=TAU, assoc="sum", motion=None):
        s.A, s.tau, s.assoc, s.motion, s.T = max_age, tau, assoc, motion, []
    def _pairs(s, m):
        if s.assoc in ("sum", "card"): return match(m, s.tau, s.assoc)
        pairs, ur, uc = [], set(), set()
        for i, j in sorted(zip(*np.where(m >= s.tau)), key=lambda x: -m[x]):
            if i not in ur and j not in uc: pairs.append((i, j)); ur.add(i); uc.add(j)
        return pairs
    def update(s, D):
        B = [tuple(d[1:5]) for d in D]; S = [d[0] for d in D]
        M = dict(s._pairs(iou_matrix_vec([t["b"] for t in s.T], B))) if s.T and D else {}
        new, out = [], []
        for i, t in enumerate(s.T):
            if i in M:
                nb = B[M[i]]
                t["v"] = tuple(np.subtract(nb, t["last"]) / (t["a"] + 1)) if s.motion == "cv" else None
                t.update(b=nb, last=nb, s=S[M[i]], a=0)
            else:
                t["a"] += 1
                if s.motion == "cv" and t.get("v") is not None: t["b"] = tuple(np.add(t["b"], t["v"]))
            if t["a"] <= s.A: new.append(t); out.append((t["s"], *t["b"], t["a"]))
        used = set(M.values())
        for j in range(len(D)):
            if j not in used: new.append({"b": B[j], "last": B[j], "s": S[j], "a": 0, "v": None}); out.append((S[j], *B[j], 0))
        s.T = new; return out
    @property
    def n_slots(s): return len(s.T)

class Hysteresis:
    """신뢰도 히스테리시스: 0.25 이상이면 출력, 0.10~0.25 는 직전 프레임 출력 박스와 IoU>=tau 로 이어질 때만 출력."""
    def __init__(s, hi=CONF_OUT, lo=CONF_IN_LOW, tau=TAU): s.hi, s.lo, s.tau, s.prev = hi, lo, tau, []
    def update(s, D):
        D = [d for d in D if d[0] >= s.lo]; hi = [d for d in D if d[0] >= s.hi]; low = [d for d in D if d[0] < s.hi]
        keep = list(hi)
        if s.prev and low:
            m = iou_matrix_vec([p[1:5] for p in s.prev], [d[1:5] for d in low])
            keep += [low[j] for _, j in match(m, s.tau, "card")]
        s.prev = keep; return [(*d[:5], 0) for d in keep]

class HystPDS:
    """히스테리시스로 거른 뒤 PDS 로 유지 (두 메커니즘 결합)."""
    def __init__(s, max_age=3): s.h, s.p = Hysteresis(), PDS(max_age=max_age)
    def update(s, D): return s.p.update([d[:5] for d in s.h.update(D)])
    @property
    def n_slots(s): return s.p.n_slots

def make_tracker(yaml):
    cfg = IterableSimpleNamespace(**YAML.load(check_yaml(yaml))); cfg.device = DEVICE
    return (BOTSORT if cfg.tracker_type == "botsort" else BYTETracker)(args=cfg)

def run_tracker(yaml, dets, paths, cin, shape):
    """Ultralytics 추적기 클래스를 직접 호출. 입력: 사람 검출 중 점수>=cin. 시간은 update 호출만 측정."""
    tr = make_tracker(yaml); out, ts = {}, []
    need_img = "botsort" in yaml
    for p in paths:
        f = frame_num(p); D = [d for d in dets[f] if d[0] >= cin]
        data = np.array([[*d[1:5], d[0], PERSON] for d in D], dtype=np.float32).reshape(-1, 6)
        img = cv2.imread(p) if need_img else None
        t0 = time.perf_counter(); res = tr.update(Boxes(data, shape), img); ts.append((time.perf_counter() - t0) * 1000)
        out[f] = [(float(r[5]), *map(float, r[:4]), 0) for r in res] if len(res) else []
    return out, float(np.median(ts))

def run_stream(obj, dets, cin):
    out, ts, slots = {}, [], []
    for f in sorted(dets):
        D = [d for d in dets[f] if d[0] >= cin]
        t0 = time.perf_counter(); out[f] = obj.update(D); ts.append((time.perf_counter() - t0) * 1000)
        if hasattr(obj, "n_slots"): slots.append(obj.n_slots)
    return out, float(np.median(ts)), (max(slots) if slots else None), (float(np.mean(slots)) if slots else None)

def run_seqnms_online(dets, sup):
    sn = SeqNMSOnline(link_thres=0.5, suppress_thres=sup, rescore="avg"); sn.reset(); out, ts = {}, []
    for f in sorted(dets):
        P = sorted(dets[f], key=lambda d: -d[0])[:TOPK]
        t0 = time.perf_counter(); r = sn.update(P); ts.append((time.perf_counter() - t0) * 1000)
        out[f] = [(*d[:5], 0) for d in r if d[0] >= CONF_OUT]
    return out, float(np.median(ts))

def run_seqnms_offline(dets, sup):
    fs = sorted(dets); P = [sorted(dets[f], key=lambda d: -d[0])[:TOPK] for f in fs]; res = []
    t0 = time.perf_counter()
    for s in range(0, len(fs), SEQNMS_WINDOW):
        res += seq_nms_offline(P[s:s + SEQNMS_WINDOW], link_thres=0.5, suppress_thres=sup, rescore="avg", max_iters=None)
    ms = (time.perf_counter() - t0) * 1000 / max(len(fs), 1)
    return {f: [(*d[:5], 0) for d in res[i] if d[0] >= CONF_OUT] for i, f in enumerate(fs)}, ms


# ============================================================ #6 반사실 (실제 AP)
def counterfactual(out, gtf, ign, rng):
    """coast(age>0) 박스 점수만 바꿔 실제 보간 AP 재계산 (ignore 처리 후). fresh: fresh 점수 분포에서 복원추출 / top: 최고점."""
    out = remove_ignored(out, gtf, ign)
    fresh = np.array([d[0] for v in out.values() for d in v if d[5] == 0])
    res = {"ap_cf_measured": accuracy(out, gtf)[0]}
    for name in ("fresh", "top"):
        P = {}
        for f, v in out.items():
            P[f] = [((float(rng.choice(fresh)) if name == "fresh" else 1.0 + 1e-6), *d[1:]) if d[5] > 0 else d for d in v]
        res[f"ap_cf_{name}"] = accuracy(P, gtf)[0]
    return res

def age_stats(out, gtf, ign):
    """나이별 coast 박스 수와 정밀도 (ignore 처리 후 AP 탐욕 매칭 기준). #7 모델 적합용."""
    out = remove_ignored(out, gtf, ign)
    _, flags = accuracy(out, gtf, return_tp=True); N, T = {}, {}
    for f, v in out.items():
        for k, d in enumerate(v):
            a = int(d[5])
            if a > 0: N[a] = N.get(a, 0) + 1; T[a] = T.get(a, 0) + int(flags[(f, k)])
    return {str(a): [N[a], T[a]] for a in sorted(N)}


# ============================================================ 실행
def cpu_name():
    try:
        if platform.system() == "Windows":
            return subprocess.check_output("wmic cpu get name", shell=True).decode(errors="ignore").split("\n")[1].strip()
    except Exception: pass
    return platform.processor()

prog = json.load(open(PROGRESS, encoding="utf-8")) if os.path.exists(PROGRESS) else {}
def save(): json.dump(prog, open(PROGRESS, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
key = lambda d, s, m: f"{d}|{s}|{m}"
prog["_env"] = dict(cpu=cpu_name(), cpu_count=os.cpu_count(), gpu=torch.cuda.get_device_name(0) if DEVICE != "cpu" else "-",
                    torch=torch.__version__, ultralytics=ultralytics.__version__, python=platform.python_version(),
                    os=platform.platform()); save()
print("환경:", prog["_env"])

METHODS = (["Raw", "Raw@0.10"] + [f"PDS-A{a}" for a in AGES] + ["PDS-card-A3", "Greedy-A3", "CV-A3", "Hysteresis", "HystPDS-A3"]
           + [f"{t}-in{c:.2f}" for t in ("ByteTrack", "BoT-SORT") for c in (0.25, 0.10)]
           + [f"SN{m}-s{s}" for m in ("on", "off") for s in (0.3, 0.5)])
seq_ids = [(ds, root, s) for ds, root, ss in DATASETS for s in ss]
T0 = time.time()

for det, wpath, kind in DETECTORS:
    model = None
    for ds, root, seq in seq_ids:
        if all(key(det, seq, m) in prog for m in METHODS) and key(det, seq, "_extra") in prog:
            print(f"[{det}/{seq}] 완료 - 건너뜀"); continue
        d = os.path.join(root, seq); c = configparser.ConfigParser(); c.read(os.path.join(d, "seqinfo.ini"))
        S = c["Sequence"]; paths = sorted(glob.glob(os.path.join(d, S["imDir"], f"*{S['imExt']}")))
        shape = (int(S["imHeight"]), int(S["imWidth"]))
        tracks, gtf, ign = load_gt(os.path.join(d, "gt", "gt.txt"))
        print(f"\n[{det}/{seq}] {len(paths)} frames (경과 {(time.time() - T0) / 60:.1f} min)")

        cpath = os.path.join(CACHE, f"{det}_{seq}.pkl")
        if os.path.exists(cpath): dets = pickle.load(open(cpath, "rb"))
        else:
            if model is None:
                model = RTDETR(wpath) if kind == "rtdetr" else YOLO(wpath); model.to(DEVICE)
                for p in paths[:20]: model.predict(p, imgsz=IMG_SIZE, device=DEVICE, verbose=False)
            dets = {}
            for p in paths:
                r = model.predict(p, imgsz=IMG_SIZE, device=DEVICE, conf=CONF_LOW, verbose=False)[0]
                dets[frame_num(p)] = [(float(b.conf.item()), *b.xyxy[0].tolist()) for b in r.boxes if int(b.cls.item()) == PERSON]
            pickle.dump(dets, open(cpath, "wb"))

        def record(m, out, ms, extra=None):
            if key(det, seq, m) in prog: return
            v = dict(evaluate(tracks, gtf, ign, out), overhead_ms=ms, **(extra or {}))
            prog[key(det, seq, m)] = v; save()
            print(f"  {m:<16} EF(card,ign)={v['ef_card_ign']:.4f} det={v['det_card_ign']:.3f} AP(ign)={v['ap_ign']:.4f} "
                  f"AP(raw)={v['ap_raw']:.4f} P={v['prec_ign']:.3f} R={v['rec_ign']:.3f} {ms:.3f}ms")

        record("Raw", {f: [(*x, 0) for x in v if x[0] >= CONF_OUT] for f, v in dets.items()}, 0.0)
        record("Raw@0.10", {f: [(*x, 0) for x in v if x[0] >= CONF_IN_LOW] for f, v in dets.items()}, 0.0)
        for a in AGES:
            if key(det, seq, f"PDS-A{a}") in prog: continue
            out, ms, mx, mn = run_stream(PDS(max_age=a), dets, CONF_OUT)
            extra = dict(max_slots=mx, mean_slots=mn)
            if a == 3:
                extra.update(counterfactual(out, gtf, ign, np.random.default_rng(0)))
            if a == max(AGES): extra["age_stats"] = age_stats(out, gtf, ign)
            record(f"PDS-A{a}", out, ms, extra)
        for m, obj in (("PDS-card-A3", lambda: PDS(3, assoc="card")), ("Greedy-A3", lambda: PDS(3, assoc="greedy")),
                       ("CV-A3", lambda: PDS(3, motion="cv"))):
            if key(det, seq, m) not in prog:
                out, ms, mx, mn = run_stream(obj(), dets, CONF_OUT); record(m, out, ms, dict(max_slots=mx, mean_slots=mn))
        if key(det, seq, "Hysteresis") not in prog:
            out, ms, _, _ = run_stream(Hysteresis(), dets, CONF_IN_LOW); record("Hysteresis", out, ms)
        if key(det, seq, "HystPDS-A3") not in prog:
            out, ms, mx, mn = run_stream(HystPDS(3), dets, CONF_IN_LOW); record("HystPDS-A3", out, ms, dict(max_slots=mx, mean_slots=mn))
        for name, yaml in (("ByteTrack", "bytetrack.yaml"), ("BoT-SORT", "botsort.yaml")):
            for cin in (0.25, 0.10):
                m = f"{name}-in{cin:.2f}"
                if key(det, seq, m) not in prog: record(m, *run_tracker(yaml, dets, paths, cin, shape))
        for sup in (0.3, 0.5):
            if key(det, seq, f"SNon-s{sup}") not in prog: record(f"SNon-s{sup}", *run_seqnms_online(dets, sup))
            if key(det, seq, f"SNoff-s{sup}") not in prog: record(f"SNoff-s{sup}", *run_seqnms_offline(dets, sup))
        prog[key(det, seq, "_extra")] = dict(n_frames=len(paths), n_ignore_boxes=sum(len(v) for v in ign.values())); save()
    if model is not None: del model
    if DEVICE != "cpu": torch.cuda.empty_cache()


# ============================================================ 통계
def holm(ps):
    o = np.argsort(ps); adj = np.empty(len(ps)); run = 0.0
    for r, i in enumerate(o): run = max(run, min(1.0, (len(ps) - r) * ps[i])); adj[i] = run
    return adj.tolist()

def wil(x):
    x = np.asarray(x)
    return 1.0 if np.allclose(x, 0) else float(wilcoxon(x, alternative="two-sided", zero_method="wilcox").pvalue)

def boot_ci(x, n=10000, seed=0):
    x = np.asarray(x); rng = np.random.default_rng(seed)
    bs = rng.choice(x, size=(n, len(x)), replace=True).mean(1)
    return [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]

def fit_model(curve, stats):
    """dAP(A) ~ C*S1(A) - C*lam*S2(A), S1=sum N(a)p(a), S2=sum N(a)(1-p(a)) (측정 p(a) 직접 사용). 반환 C, lam, R2, 예측 최적 A."""
    A = np.array(AGES); S1, S2 = [], []
    for a_max in A:
        n = [stats.get(str(a), [0, 0]) for a in range(1, a_max + 1)]
        S1.append(sum(t for _, t in n)); S2.append(sum(c - t for c, t in n))
    X = np.c_[S1, S2]; y = np.asarray(curve)
    coef, *_ = np.linalg.lstsq(X, y, rcond=None); C = coef[0]; lam = -coef[1] / C if C != 0 else float("nan")
    pred = X @ coef; r2 = 1 - np.sum((y - pred) ** 2) / max(np.sum((y - y.mean()) ** 2), 1e-12)
    return dict(C=float(C), lam=float(lam), r2=float(r2), a_opt_pred=int(A[int(np.argmax(pred))]))

BASELINES8 = [f"{t}-in{c:.2f}" for t in ("ByteTrack", "BoT-SORT") for c in (0.25, 0.10)] + \
             [f"SN{m}-s{s}" for m in ("on", "off") for s in (0.3, 0.5)]
MECHANISM = ["PDS-card-A3", "Greedy-A3", "CV-A3", "Hysteresis", "HystPDS-A3", "Raw@0.10"]
summary = {"env": prog["_env"], "metric_note": "ef/det: card=cardinality-first matching, sum=old; ign=MOT ignore handling, raw=no ignore"}
rows = []
for det, _, _ in DETECTORS:
    seqs = [s for _, _, s in seq_ids]
    get = lambda m, k: np.array([prog[key(det, s, m)][k] for s in seqs])
    D = {"mean": {m: {k: float(get(m, k).mean()) for k in ("ef_card_ign", "det_card_ign", "ap_ign", "prec_ign", "rec_ign",
                                                            "ef_sum_raw", "ap_raw", "overhead_ms")} for m in METHODS}}
    for s in seqs:
        for m in METHODS: rows.append(dict(detector=det, sequence=s, method=m, **{k: v for k, v in prog[key(det, s, m)].items()
                                                                                 if not isinstance(v, dict)}))
    for metric, better in (("ef_card_ign", -1), ("ap_ign", 1), ("det_card_ign", 1)):
        for fam_name, fam in (("baselines8", BASELINES8), ("mechanism", MECHANISM)):   # Holm 은 묶음별로
            diffs = {m: get("PDS-A3", metric) - get(m, metric) for m in fam}
            p = [wil(diffs[m]) for m in fam]; ph = holm(p)
            D[f"PDS_vs_{fam_name}_{metric}"] = {m: dict(mean_diff=float(diffs[m].mean()), ci95=boot_ci(diffs[m]),
                                             wins=int((better * diffs[m] > 0).sum()), p=p[i], p_holm=ph[i]) for i, m in enumerate(fam)}
        rd = get("PDS-A3", metric) - get("Raw", metric)
        D[f"PDS_vs_Raw_{metric}"] = dict(mean_diff=float(rd.mean()), ci95=boot_ci(rd), wins=int((better * rd > 0).sum()), p=wil(rd))
    # 기준선 vs Raw (서론 주장 확인용)
    D["baselines_vs_Raw_ap_ign"] = {}
    bl = [m for m in METHODS if m.split("-in")[0] in ("ByteTrack", "BoT-SORT") or m.startswith("SN")]
    pv = [wil(get(m, "ap_ign") - get("Raw", "ap_ign")) for m in bl]; ph = holm(pv)
    for i, m in enumerate(bl):
        dd = get(m, "ap_ign") - get("Raw", "ap_ign")
        D["baselines_vs_Raw_ap_ign"][m] = dict(mean_diff=float(dd.mean()), worse=int((dd < 0).sum()), p=pv[i], p_holm=ph[i])
    # 반사실, 슬롯 수
    D["counterfactual_ap_ign_mean"] = {k: float(np.mean([prog[key(det, s, "PDS-A3")][k] for s in seqs]))
                                       for k in ("ap_cf_measured", "ap_cf_fresh", "ap_cf_top")}
    D["max_slots"] = {m: int(max(prog[key(det, s, m)]["max_slots"] for s in seqs)) for m in [f"PDS-A{a}" for a in AGES]}
    # #7 2-fold 모델 검증
    raw_ap = {s: prog[key(det, s, "Raw")]["ap_ign"] for s in seqs}
    folds = {}
    for k in (0, 1):
        tr = [s for s in seqs if FOLD[s] == k]; te = [s for s in seqs if FOLD[s] != k]
        def curve(ss): return [float(np.mean([prog[key(det, s, f"PDS-A{a}")]["ap_ign"] - raw_ap[s] for s in ss])) for a in AGES]
        st = {}
        for s in tr:
            for a, (n, t) in prog[key(det, s, f"PDS-A{max(AGES)}")]["age_stats"].items():
                st.setdefault(a, [0, 0]); st[a][0] += n; st[a][1] += t
        fit = fit_model(curve(tr), st); ct = curve(te)
        folds[f"fit_on_fold{k}"] = dict(train=tr, test=te, **fit, test_curve=ct, a_opt_observed_test=int(AGES[int(np.argmax(ct))]))
    D["model_2fold"] = folds
    summary[det] = D

json.dump(summary, open("pds_v3_summary.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=float)
with open("pds_v3_per_sequence.csv", "w", newline="", encoding="utf-8") as fh:
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("detector", "sequence", "method"), k))
    w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(rows)
for det, _, _ in DETECTORS:
    D = summary[det]
    print(f"\n[{det}] 반사실 AP:", D["counterfactual_ap_ign_mean"])
    print(f"[{det}] 최대 슬롯 수:", D["max_slots"])
    for k, v in D["model_2fold"].items():
        print(f"[{det}] {k}: C={v['C']:.4g} lam={v['lam']:.3f} R2={v['r2']:.3f} 예측 최적={v['a_opt_pred']} 실제(test)={v['a_opt_observed_test']}")
print("\nDone: pds_v3_summary.json, pds_v3_per_sequence.csv")
