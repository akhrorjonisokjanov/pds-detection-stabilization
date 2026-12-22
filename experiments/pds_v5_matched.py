r"""
pds_v5_matched: Raw detector at the same operating point as PDS.

Finds, by bisection, the confidence threshold at which the raw detector reaches the mean precision (or mean
recall) of PDS (a_max = 3, threshold 0.25) over the 11 sequences, and evaluates precision, recall, fragment error,
and AP@0.5 at that threshold with the evaluation of pds_v3.py.

Usage:   python pds_v5_matched.py     (needs pds_v3.py and pds_v3_cache/)
Output:  pds_v5_summary.json
"""
import os, json, pickle, time
import numpy as np

_src = open("pds_v3.py", encoding="utf-8").read()
exec(_src.split("# ============================================================ 실행")[0])

# PDS-A3 의 11개 시퀀스 평균 (pds_v3_summary.json 에서 가져온 값)
TARGET = {"RT-DETR-L": {"prec": 0.646010805454683, "rec": 0.5770981441900288},
          "YOLO26-L": {"prec": 0.8243779439784128, "rec": 0.42607253550098606}}
LO, HI, ITERS = 0.05, 0.60, 14
PROG = "pds_v5_progress.json"
T0 = time.time()
print('시작합니다. 단계마다 진행 상황이 출력됩니다.', flush=True)
prog = json.load(open(PROG, encoding="utf-8")) if os.path.exists(PROG) else {}
def save(): json.dump(prog, open(PROG, "w", encoding="utf-8"), indent=1)

seq_ids = [(ds, root, s) for ds, root, ss in DATASETS for s in ss]
DATA = {}
def data(det):
    if det not in DATA:
        L = []
        print(f"[{det}] 정답과 캐시 불러오는 중...", flush=True)
        for ds, root, seq in seq_ids:
            print(f"  {seq}", flush=True)
            tracks, gtf, ign = load_gt(os.path.join(root, seq, "gt", "gt.txt"))
            dets = pickle.load(open(os.path.join(CACHE, f"{det}_{seq}.pkl"), "rb"))
            L.append((seq, tracks, gtf, ign, dets))
        DATA[det] = L
    return DATA[det]

def eval_at(det, c):
    """임계값 c 의 원래 검출기: 시퀀스별 지표의 평균 (논문의 평균 방식과 동일)."""
    k = f"{det}|{c:.6f}"
    if k in prog: return prog[k]
    rows = []
    for seq, tracks, gtf, ign, dets in data(det):
        out = remove_ignored({f: [(*x, 0) for x in v if x[0] >= c] for f, v in dets.items()}, gtf, ign)
        ef, dr = stability(tracks, detected_sets(gtf, out, "card"))
        ap, pr, rc = accuracy(out, gtf)
        rows.append((ef, dr, ap, pr, rc))
    r = dict(zip(("ef", "det", "ap", "prec", "rec"), map(float, np.mean(rows, axis=0))))
    print(f"    임계값 {c:.4f}: P {r['prec']:.4f} R {r['rec']:.4f} E_F {r['ef']:.4f} AP {r['ap']:.4f}"
          f"  (경과 {(time.time() - T0) / 60:.1f} min)", flush=True)
    prog[k] = r; save(); return r

summary = {}
for det in TARGET:
    summary[det] = {}
    for metric in ("prec", "rec"):
        target = TARGET[det][metric]
        lo, hi = LO, HI            # 정밀도는 임계값과 함께 오르고, 재현율은 내려간다
        for _ in range(ITERS):
            mid = (lo + hi) / 2
            v = eval_at(det, mid)[metric]
            if (v < target) == (metric == "prec"): lo = mid
            else: hi = mid
        c = (lo + hi) / 2
        r = eval_at(det, c)
        summary[det][f"matched_{metric}"] = dict(threshold=c, **r, target=target)
        print(f"[{det}] 같은 {metric}: 임계값 {c:.4f} -> P {r['prec']:.4f} R {r['rec']:.4f} "
              f"E_F {r['ef']:.4f} AP {r['ap']:.4f} (목표 {target:.4f}, 경과 {(time.time() - T0) / 60:.1f} min)")
json.dump(summary, open("pds_v5_summary.json", "w", encoding="utf-8"), indent=1)
print("\nDone: pds_v5_summary.json")
