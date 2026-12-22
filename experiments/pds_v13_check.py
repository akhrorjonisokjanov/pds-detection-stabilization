r"""
pds_v13_check: Two short checks.

 C1 YOLO26-L, every 25th frame of MOT17-04, MOT17-13, MOT20-03: person boxes that cross the 0.25 threshold
    between the cache and an explicit run of the one-to-one head.
 C2 MOT15: transitions between consecutive annotated frames of a trajectory that are more than one frame apart
    (trajectories with at least 3 annotated frames).

Usage:   python pds_v13_check.py     (needs pds_v3.py, pds_v3_cache/, yolo26l.pt, MOT15)
Output:  pds_v13_summary.json
"""
import os, json, glob, pickle, configparser
import numpy as np

_src = open("pds_v3.py", encoding="utf-8").read()
exec(_src.split("# ============================================================ 실행")[0])
from ultralytics.data.augment import LetterBox
from ultralytics.utils import ops

S = {}
# ------------------------------------------------------------------ C1
model = YOLO("yolo26l.pt").model.to(DEVICE).eval(); head = model.model[-1]
roots = {s: r for _, r, ss in DATASETS for s in ss}

@torch.no_grad()
def one_to_one(img):
    head.end2end = True
    im = LetterBox(new_shape=(640, 640), auto=True, stride=32)(image=img)
    t = torch.from_numpy(np.ascontiguousarray(im[..., ::-1].transpose(2, 0, 1))).to(DEVICE).float()[None] / 255.0
    y = model(t); y = y[0] if isinstance(y, (list, tuple)) else y
    d = y[0][y[0][:, 4] >= CONF_LOW].clone(); d[:, :4] = ops.scale_boxes(t.shape[2:], d[:, :4], img.shape)
    return [(float(r[4]), *map(float, r[:4])) for r in d.cpu() if int(r[5]) == PERSON]

C1 = {}
for seq in ("MOT17-04-DPM", "MOT17-13-DPM", "MOT20-03"):
    d = os.path.join(roots[seq], seq); c = configparser.ConfigParser(); c.read(os.path.join(d, "seqinfo.ini")); I = c["Sequence"]
    paths = sorted(glob.glob(os.path.join(d, I["imDir"], f"*{I['imExt']}")))[::25]
    cache = pickle.load(open(os.path.join(CACHE, f"YOLO26-L_{seq}.pkl"), "rb"))
    r = dict(frames=0, cache_ge025=0, o2o_ge025=0, matched=0, matched_cross=0, unmatched_cache_ge025=0, unmatched_o2o_ge025=0, max_abs_score_diff=0.0)
    for p in paths:
        a = cache[frame_num(p)]; b = one_to_one(cv2.imread(p)); r["frames"] += 1
        r["cache_ge025"] += sum(x[0] >= 0.25 for x in a); r["o2o_ge025"] += sum(x[0] >= 0.25 for x in b)
        pairs = match(iou_matrix_vec([x[1:5] for x in a], [x[1:5] for x in b]), 0.5, "card") if a and b else []
        r["matched"] += len(pairs)
        for i, j in pairs:
            r["matched_cross"] += int((a[i][0] >= 0.25) != (b[j][0] >= 0.25))
            r["max_abs_score_diff"] = max(r["max_abs_score_diff"], abs(a[i][0] - b[j][0]))
        ui = set(range(len(a))) - {i for i, _ in pairs}; uj = set(range(len(b))) - {j for _, j in pairs}
        r["unmatched_cache_ge025"] += sum(a[i][0] >= 0.25 for i in ui); r["unmatched_o2o_ge025"] += sum(b[j][0] >= 0.25 for j in uj)
    C1[seq] = r; print("C1", seq, r, flush=True)
S["C1"] = C1

# ------------------------------------------------------------------ C2
ROOT15 = os.path.join(os.environ.get("PDS_DATA_ROOT", r"C:\tqm\datasets"), "MOT15", "train")
SEQS15 = ["ADL-Rundle-6", "ADL-Rundle-8", "KITTI-13", "KITTI-17", "PETS09-S2L1", "TUD-Campus", "TUD-Stadtmitte", "Venice-2"]
C2 = {}
for seq in SEQS15:
    tr = {}
    for line in open(os.path.join(ROOT15, seq, "gt", "gt.txt")):
        q = line.strip().split(",")
        if len(q) < 7 or float(q[6]) == 0: continue
        tr.setdefault(int(q[1]), set()).add(int(q[0]))
    n_all = n_gap = 0; tr_gap = 0
    for fr in tr.values():
        fr = sorted(fr)
        if len(fr) < 3: continue
        g = sum(1 for a, b in zip(fr[:-1], fr[1:]) if b - a > 1)
        n_all += len(fr) - 1; n_gap += g; tr_gap += int(g > 0)
    C2[seq] = dict(transitions=n_all, across_gaps=n_gap, trajectories_with_gap=tr_gap)
    print("C2", seq, C2[seq], flush=True)
S["C2"] = C2
json.dump(S, open("pds_v13_summary.json", "w", encoding="utf-8"), indent=1)
print("done -> pds_v13_summary.json")
