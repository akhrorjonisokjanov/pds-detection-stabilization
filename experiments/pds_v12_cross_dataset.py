r"""
pds_v12_cross_dataset: Settings chosen on one dataset and evaluated on the other, and three further checks.

 E1 Raw threshold, PDS (a_max = 3), hysteresis (lower 0.10), and BoT-SORT without compensation + predicted
    boxes. On the selection dataset each method takes the setting whose mean precision is closest to that of
    the raw detector at 0.25; it is then evaluated on the other dataset (MOT17 -> MOT20 and MOT20 -> MOT17).
    Median and 95th percentile of the update time.
 E2 Score replacement: AP re-matched vs. AP with the TP labels of the measured output held fixed, and the
    number of boxes whose TP status changes.
 E3 Transitions across annotation gaps, and fragment error from adjacent video frames only.
 E4 Every k-th frame (k = 1, 2, 3): raw 0.25, PDS a_max = 3, and PDS with about 100 ms
    (a_max = max(1, round(0.1 * fps / k))).

Usage:   python pds_v12_cross_dataset.py     (needs pds_v3.py, pds_v3_cache/)
Output:  pds_v12_summary.json
"""
import os, json, time, glob, pickle, configparser
import numpy as np

_src = open("pds_v3.py", encoding="utf-8").read()
exec(_src.split("# ============================================================ 실행")[0])
from scipy.stats import wilcoxon
from ultralytics.trackers.basetrack import TrackState

PROG = "pds_v12_progress.json"
prog = json.load(open(PROG, encoding="utf-8")) if os.path.exists(PROG) else {}
def save(): json.dump(prog, open(PROG, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
T0 = time.time()
def log(*a): print(*a, f"({(time.time() - T0) / 60:.1f} min)", flush=True)
DETS = ("RT-DETR-L", "YOLO26-L")
seq_ids = [(ds, root, s) for ds, root, ss in DATASETS for s in ss]
MOT17 = [s for _, _, s in seq_ids if s.startswith("MOT17")]
MOT20 = [s for _, _, s in seq_ids if s.startswith("MOT20")]
ROOT = {s: r for _, r, s in seq_ids}

def seqinfo(root, seq):
    c = configparser.ConfigParser(); c.read(os.path.join(root, seq, "seqinfo.ini")); S = c["Sequence"]
    paths = sorted(glob.glob(os.path.join(root, seq, S["imDir"], f"*{S['imExt']}")))
    return paths, (int(S["imHeight"]), int(S["imWidth"])), float(S["frameRate"])

def lean(tracks, gtf, ign, pred):
    P = remove_ignored(pred, gtf, ign)
    ef, dr = stability(tracks, detected_sets(gtf, P, "card")); ap, pr, rc = accuracy(P, gtf)
    return dict(ef=ef, dr=dr, ap=ap, prec=pr, rec=rc)

def timed_stream(obj, dets, cin):
    out, ts = {}, []
    for f in sorted(dets):
        D = [d for d in dets[f] if d[0] >= cin]
        t0 = time.perf_counter(); out[f] = obj.update(D); ts.append((time.perf_counter() - t0) * 1000)
    return out, ts

def xyxy_of(t):
    try: return [float(v) for v in t.xyxy]
    except Exception:
        x, y, w, h = t.tlwh; return [float(x), float(y), float(x + w), float(y + h)]

def botsort_nocmc_pred(dets, paths, cin, shape, max_pred=3):
    cfg = IterableSimpleNamespace(**YAML.load(check_yaml("botsort.yaml"))); cfg.device = DEVICE; cfg.gmc_method = "none"
    tr = BOTSORT(args=cfg); img = np.zeros((shape[0], shape[1], 3), np.uint8); out, ts = {}, []
    for p in paths:
        f = frame_num(p); D = [d for d in dets[f] if d[0] >= cin]
        data = np.array([[*d[1:5], d[0], PERSON] for d in D], dtype=np.float32).reshape(-1, 6)
        t0 = time.perf_counter(); res = tr.update(Boxes(data, shape), img)
        o = [(float(r[5]), *map(float, r[:4]), 0) for r in res] if len(res) else []
        for t in tr.lost_stracks:
            miss = tr.frame_id - t.end_frame
            if t.state == TrackState.Lost and t.is_activated and 1 <= miss <= max_pred:
                o.append((float(t.score), *xyxy_of(t), int(miss)))
        ts.append((time.perf_counter() - t0) * 1000); out[f] = o
    return out, ts

GRID = {"Raw": [round(x, 2) for x in np.arange(0.10, 0.651, 0.05)],
        "PDS": [round(x, 2) for x in np.arange(0.15, 0.651, 0.05)],
        "Hyst": [round(x, 2) for x in np.arange(0.20, 0.651, 0.05)],
        "BoT-noCMC+P": [round(x, 2) for x in np.arange(0.10, 0.551, 0.05)]}

def run_method(m, c, dets, paths, shape):
    if m == "Raw": return {f: [(*x, 0) for x in v if x[0] >= c] for f, v in dets.items()}, [0.0]
    if m == "PDS": return timed_stream(PDS(3), dets, c)
    if m == "Hyst": return timed_stream(Hysteresis(hi=c, lo=0.10), dets, 0.10)
    return botsort_nocmc_pred(dets, paths, c, shape)

# ------------------------------------------------------------------ E1 grid on all 11 sequences
for det in DETS:
    print(f"\n========== E1 grid: {det} ==========", flush=True)
    for seq in MOT17 + MOT20:
        k = f"E1|{det}|{seq}"
        if k in prog: continue
        paths, shape, fps = seqinfo(ROOT[seq], seq)
        tracks, gtf, ign = load_gt(os.path.join(ROOT[seq], seq, "gt", "gt.txt"))
        dets = pickle.load(open(os.path.join(CACHE, f"{det}_{seq}.pkl"), "rb"))
        R = {}
        for m, cs in GRID.items():
            for c in cs:
                out, ts = run_method(m, c, dets, paths, shape)
                R[f"{m}|{c:.2f}"] = dict(lean(tracks, gtf, ign, out), med_ms=float(np.median(ts)), p95_ms=float(np.percentile(ts, 95)))
        prog[k] = R; save(); log(f"  {seq}")

def mean_over(det, seqs, key):
    return {m: float(np.mean([prog[f"E1|{det}|{s}"][key][m] for s in seqs])) for m in ("ef", "dr", "ap", "prec", "rec", "med_ms", "p95_ms")}

S = {"E1": {}, "E2": {}, "E3": {}, "E4": {}}
for det in DETS:
    E = {}; held = {}
    for fold, (sel, ev) in {"MOT17->MOT20": (MOT17, MOT20), "MOT20->MOT17": (MOT20, MOT17)}.items():
        target = mean_over(det, sel, "Raw|0.25")["prec"]
        chosen = {}
        for m, cs in GRID.items():
            best = min(cs, key=lambda c: abs(mean_over(det, sel, f"{m}|{c:.2f}")["prec"] - target))
            chosen[m] = f"{m}|{best:.2f}"
            for s in ev: held.setdefault(m, {})[s] = prog[f"E1|{det}|{s}"][chosen[m]]
        E[fold] = dict(target_precision=target, chosen=chosen,
                       held_out_mean={m: mean_over(det, ev, chosen[m]) for m in GRID})
    seqs = MOT17 + MOT20
    pooled = {m: {q: float(np.mean([held[m][s][q] for s in seqs])) for q in ("ef", "dr", "ap", "prec", "rec", "med_ms", "p95_ms")} for m in GRID}
    tests = {}
    for other in ("Raw", "Hyst", "BoT-noCMC+P"):
        for q in ("ef", "ap", "prec", "rec"):
            d = np.array([held["PDS"][s][q] - held[other][s][q] for s in seqs])
            p = 1.0 if np.allclose(d, 0) else float(wilcoxon(d).pvalue)
            rng = np.random.default_rng(0); bs = rng.choice(d, (10000, len(d))).mean(1)
            tests[f"PDS-{other}|{q}"] = dict(mean=float(d.mean()), ci95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                                             pds_better=int((d < 0).sum() if q == "ef" else (d > 0).sum()), p=p)
    E["pooled_held_out_11"] = pooled; E["tests_uncorrected"] = tests
    S["E1"][det] = E
    print(f"\n[E1 {det}] chosen settings:", {f: E[f]["chosen"] for f in ("MOT17->MOT20", "MOT20->MOT17")}, flush=True)
    for m, v in pooled.items():
        print(f"   {m:<12} P {v['prec']:.3f} R {v['rec']:.3f} AP {v['ap']:.4f} E_F {v['ef']:.4f} ms med {v['med_ms']:.3f} p95 {v['p95_ms']:.3f}", flush=True)
    for k_, v in tests.items(): print(f"   {k_:<22} mean {v['mean']:+.4f} CI [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}] better {v['pds_better']}/11 p={v['p']:.3f}", flush=True)

# ------------------------------------------------------------------ E2 TP status under score replacement
def ap_from_items(items, G):
    tp = np.array([t for _, t in items], float)
    ct = np.cumsum(tp); cf = np.cumsum(1 - tp); rec = ct / max(G, 1); prec = ct / np.maximum(ct + cf, 1e-9)
    mr = np.concatenate(([0.], rec, [1.])); mp = np.concatenate(([0.], prec, [0.]))
    for i in range(len(mp) - 2, -1, -1): mp[i] = max(mp[i], mp[i + 1])
    idx = np.where(mr[1:] != mr[:-1])[0]
    return float(np.sum((mr[idx + 1] - mr[idx]) * mp[idx + 1]))

for det in DETS:
    rows = []
    for seq in MOT17 + MOT20:
        k = f"E2|{det}|{seq}"
        if k not in prog:
            tracks, gtf, ign = load_gt(os.path.join(ROOT[seq], seq, "gt", "gt.txt"))
            dets = pickle.load(open(os.path.join(CACHE, f"{det}_{seq}.pkl"), "rb"))
            P = remove_ignored(run_stream(PDS(3), dets, CONF_OUT)[0], gtf, ign)
            raw = remove_ignored({f: [(*x, 0) for x in v if x[0] >= CONF_OUT] for f, v in dets.items()}, gtf, ign)
            G = sum(len(v) for v in gtf.values())
            (ap_m, _, _), fl = accuracy(P, gtf, return_tp=True)
            fresh = np.array([p[0] for v in P.values() for p in v if p[5] == 0]); rng = np.random.default_rng(0)
            r = {}
            for name, newscore in (("fresh", lambda: float(rng.choice(fresh))), ("top", lambda: 1.0 + 1e-6)):
                Q = {f: [((newscore() if p[5] > 0 else p[0]), *p[1:]) for p in v] for f, v in P.items()}
                (ap_re, _, _), fl2 = accuracy(Q, gtf, return_tp=True)
                items = sorted(((-Q[f][j][0], f, j, int(fl[(f, j)])) for f in Q for j in range(len(Q[f]))))
                ap_fixed = ap_from_items([(None, t) for *_, t in items], G)
                changed = sum(int(fl[key] != fl2[key]) for key in fl)
                ch_coast = sum(int(fl[(f, j)] != fl2[(f, j)]) for f in P for j in range(len(P[f])) if P[f][j][5] > 0)
                r[name] = dict(ap_rematched=ap_re, ap_fixed_labels=ap_fixed, changed=changed, changed_coasted=ch_coast)
            # raw TPs that become FP in the PDS output (same box, fresh)
            (_, _, _), flr = accuracy(raw, gtf, return_tp=True)
            fresh_idx = {}
            for f, v in P.items():
                for j, p in enumerate(v):
                    if p[5] == 0: fresh_idx[(f, tuple(round(x, 3) for x in p[1:5]))] = j
            lost = 0
            for f, v in raw.items():
                for j, p in enumerate(v):
                    if flr[(f, j)]:
                        jj = fresh_idx.get((f, tuple(round(x, 3) for x in p[1:5])))
                        if jj is not None and not fl[(f, jj)]: lost += 1
            prog[k] = dict(ap_measured=ap_m, n_boxes=len(fl), n_coasted=sum(1 for v in P.values() for p in v if p[5] > 0),
                           coasted_tp=int(sum(fl[(f, j)] for f in P for j in range(len(P[f])) if P[f][j][5] > 0)),
                           raw_tp_turned_fp=lost, **r)
            save()
        rows.append(prog[k])
    agg = {"ap_measured": float(np.mean([r["ap_measured"] for r in rows]))}
    for name in ("fresh", "top"):
        agg[name] = {q: float(np.mean([r[name][q] for r in rows])) for q in ("ap_rematched", "ap_fixed_labels")}
        agg[name]["changed_total"] = int(sum(r[name]["changed"] for r in rows))
        agg[name]["changed_coasted_total"] = int(sum(r[name]["changed_coasted"] for r in rows))
    agg["n_boxes"] = int(sum(r["n_boxes"] for r in rows)); agg["n_coasted"] = int(sum(r["n_coasted"] for r in rows))
    agg["coasted_tp"] = int(sum(r["coasted_tp"] for r in rows)); agg["raw_tp_turned_fp"] = int(sum(r["raw_tp_turned_fp"] for r in rows))
    S["E2"][det] = agg; print(f"\n[E2 {det}]", json.dumps(agg), flush=True)

# ------------------------------------------------------------------ E3 annotation gaps in E_F
def stability_adjacent(tracks, sets):
    ef = []; n_all = n_gap = 0
    for tid, fb in tracks.items():
        fr = sorted(fb)
        if len(fr) < 3: continue
        st = {f: (tid in sets.get(f, ())) for f in fr}
        pairs = list(zip(fr[:-1], fr[1:])); n_all += len(pairs)
        adj = [(a, b) for a, b in pairs if b - a == 1]; n_gap += len(pairs) - len(adj)
        if adj: ef.append(sum(st[a] != st[b] for a, b in adj) / len(adj))
    return float(np.mean(ef)), n_all, n_gap

for det in DETS:
    res = {}
    for seq in MOT17 + MOT20:
        k = f"E3|{det}|{seq}"
        if k not in prog:
            tracks, gtf, ign = load_gt(os.path.join(ROOT[seq], seq, "gt", "gt.txt"))
            dets = pickle.load(open(os.path.join(CACHE, f"{det}_{seq}.pkl"), "rb"))
            r = {}
            for name, out in (("Raw", {f: [(*x, 0) for x in v if x[0] >= CONF_OUT] for f, v in dets.items()}),
                              ("PDS", run_stream(PDS(3), dets, CONF_OUT)[0])):
                Pp = remove_ignored(out, gtf, ign); sets = detected_sets(gtf, Pp, "card")
                ef_all, _ = stability(tracks, sets); ef_adj, n_all, n_gap = stability_adjacent(tracks, sets)
                r[name] = dict(ef=ef_all, ef_adjacent_only=ef_adj, transitions=n_all, across_gaps=n_gap)
            prog[k] = r; save()
        res[seq] = prog[k]
    seqs = MOT17 + MOT20
    out = {}
    for name in ("Raw", "PDS"):
        out[name] = dict(ef=float(np.mean([res[s][name]["ef"] for s in seqs])),
                         ef_adjacent_only=float(np.mean([res[s][name]["ef_adjacent_only"] for s in seqs])),
                         share_across_gaps=float(sum(res[s][name]["across_gaps"] for s in seqs) / sum(res[s][name]["transitions"] for s in seqs)))
    d = np.array([res[s]["PDS"]["ef_adjacent_only"] - res[s]["Raw"]["ef_adjacent_only"] for s in seqs])
    out["PDS-Raw_adjacent"] = dict(mean=float(d.mean()), better=int((d < 0).sum()), p=float(wilcoxon(d).pvalue))
    S["E3"][det] = out; print(f"\n[E3 {det}]", json.dumps(out), flush=True)

# ------------------------------------------------------------------ E4 frame-rate control by subsampling
for det in DETS:
    print(f"\n========== E4: {det} ==========", flush=True)
    for seq in MOT17 + MOT20:
        k = f"E4|{det}|{seq}"
        if k in prog: continue
        paths, shape, fps = seqinfo(ROOT[seq], seq)
        tracks, gtf, ign = load_gt(os.path.join(ROOT[seq], seq, "gt", "gt.txt"))
        dets = pickle.load(open(os.path.join(CACHE, f"{det}_{seq}.pkl"), "rb"))
        R = {}
        for step in (1, 2, 3):
            keep = sorted(dets)[::step]
            dk = {f: dets[f] for f in keep}
            gk = {f: gtf[f] for f in keep if f in gtf}; ik = {f: ign[f] for f in keep if f in ign}
            tk = {tid: {f: b for f, b in fb.items() if f in dk} for tid, fb in tracks.items()}
            a_time = max(1, int(round(0.1 * fps / step)))
            R[str(step)] = dict(fps=fps / step, a_max_100ms=a_time,
                                Raw=lean(tk, gk, ik, {f: [(*x, 0) for x in v if x[0] >= CONF_OUT] for f, v in dk.items()}),
                                PDS3=lean(tk, gk, ik, run_stream(PDS(3), dk, CONF_OUT)[0]),
                                PDS100ms=lean(tk, gk, ik, run_stream(PDS(a_time), dk, CONF_OUT)[0]))
        prog[k] = R; save(); log(f"  {seq}")
    seqs = MOT17 + MOT20; out = {}
    for step in ("1", "2", "3"):
        o = {}
        for m in ("Raw", "PDS3", "PDS100ms"):
            o[m] = {q: float(np.mean([prog[f"E4|{det}|{s}"][step][m][q] for s in seqs])) for q in ("ef", "dr", "ap", "prec", "rec")}
        for m in ("PDS3", "PDS100ms"):
            for q in ("ef", "ap"):
                d = np.array([prog[f"E4|{det}|{s}"][step][m][q] - prog[f"E4|{det}|{s}"][step]["Raw"][q] for s in seqs])
                o[f"{m}-Raw|{q}"] = dict(mean=float(d.mean()), better=int((d < 0).sum() if q == "ef" else (d > 0).sum()),
                                         p=1.0 if np.allclose(d, 0) else float(wilcoxon(d).pvalue))
        out[step] = o
        print(f"[E4 {det}] every {step} frame(s): " + " | ".join(f"{m} AP {o[m]['ap']:.4f} E_F {o[m]['ef']:.4f}" for m in ("Raw", "PDS3", "PDS100ms")), flush=True)
    S["E4"][det] = out

json.dump(S, open("pds_v12_summary.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
log("done -> pds_v12_summary.json")
