r"""
pds_v4_extra: Additional analyses on the cached detections of pds_v3.py.

 1  Raw detector at confidence thresholds 0.35, 0.25, 0.20, 0.15, 0.10
 2  Hyperparameter grid: confidence {0.15, 0.25, 0.35} x a_max {1, 2, 3, 5}
 3  Fresh vs. coasted boxes (a_max = 3): counts and precision by score bin, TP/FP and score by age,
    percentile rank, rank proxy
 4  N(a), p(a) for the age-budget model (ages 1 to 15, from the a_max = 15 run)
 5  Score-replacement counterfactual AP: fresh-score draws with seeds 0 to 19, and top score
 6  (--latency) detector latency on MOT17-02: 50 warm-up frames, 300 frames x 3 repetitions

Usage:   python pds_v4_extra.py [--latency]     (needs pds_v3.py and pds_v3_cache/ in the same folder)
Output:  pds_v4_summary.json
"""
import sys, os, json, pickle, time, configparser, glob
import numpy as np

# pds_v3.py 의 함수와 설정을 그대로 가져온다 (실행부는 제외)
_src = open("pds_v3.py", encoding="utf-8").read()
exec(_src.split("# ============================================================ 실행")[0])

def cpu_name():
    """Windows 11 에는 wmic 가 없을 수 있어 PowerShell 로 CPU 이름을 읽는다."""
    import platform, subprocess
    if platform.system() == "Windows":
        for cmd in ('powershell -NoProfile -Command "(Get-CimInstance Win32_Processor).Name"', "wmic cpu get name"):
            try:
                o = subprocess.check_output(cmd, shell=True, stderr=subprocess.DEVNULL).decode(errors="ignore")
                o = [x.strip() for x in o.splitlines() if x.strip() and x.strip().lower() != "name"]
                if o: return o[0]
            except Exception: pass
    return platform.processor()

PROG4 = "pds_v4_progress.json"
prog4 = json.load(open(PROG4, encoding="utf-8")) if os.path.exists(PROG4) else {}
def save4(): json.dump(prog4, open(PROG4, "w", encoding="utf-8"), indent=1, ensure_ascii=False)

CONFS = [0.35, 0.25, 0.20, 0.15, 0.10]
GRID_C, GRID_A = [0.15, 0.25, 0.35], [1, 2, 3, 5]
BINS = [0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0 + 1e-9]
N_SEEDS = 20
KEEP = ("ef_card_ign", "det_card_ign", "ap_ign", "prec_ign", "rec_ign")

def ev(tracks, gtf, ign, out):
    v = evaluate(tracks, gtf, ign, out); return {k: v[k] for k in KEEP}

def ranked(P, flags, score=None):
    """accuracy() 와 같은 순서 규칙 (점수 내림차순, 프레임, 프레임 내 순서). score: (f,k)->점수 덮어쓰기."""
    items = []
    for f, L in P.items():
        for k, p in enumerate(L):
            s = score.get((f, k), p[0]) if score else p[0]
            items.append((-s, f, k, int(p[5]) > 0, int(flags[(f, k)])))
    items.sort()
    return items

def proxy_damage(items):
    """각 coast FP 아래에 있는 TP 수의 합 (분자) 과 coast FP 수 x 전체 TP 수 (분모)."""
    tp = np.array([it[4] for it in items]); cz = np.array([it[3] for it in items])
    below = tp.sum() - np.cumsum(tp)               # 자기 자신 아래(뒤) 의 TP 수
    m = cz & (tp == 0)
    return float(below[m].sum()), float(m.sum() * tp.sum())

def coast_analysis(out, gtf, ign):
    P = remove_ignored(out, gtf, ign)
    _, flags = accuracy(P, gtf, return_tp=True)
    items = ranked(P, flags)
    n = len(items)
    pct = {"coast": [], "fresh": []}
    for r, it in enumerate(items):
        pct["coast" if it[3] else "fresh"].append(100.0 * (r + 0.5) / n)   # 0=최고점, 100=최저점
    bins = {}
    ages = {}
    sc = {"coast": [], "fresh": []}
    for f, L in P.items():
        for k, p in enumerate(L):
            c = "coast" if int(p[5]) > 0 else "fresh"; t = int(flags[(f, k)]); s = p[0]
            b = int(np.searchsorted(BINS, s, side="right") - 1)
            e = bins.setdefault(f"{c}|{b}", [0, 0]); e[0] += 1; e[1] += t
            sc[c].append(s)
            if c == "coast":
                a = ages.setdefault(str(int(p[5])), [0, 0, 0.0]); a[0] += 1; a[1] += t; a[2] += s
    num_m, den = proxy_damage(items)
    # 반사실 proxy: fresh 분포 재추출 (seed 0) / 최고점. TP 판정은 고정 (Remark 의 가정과 동일)
    fresh = np.array(sc["fresh"]); rng = np.random.default_rng(0)
    rs = {(f, k): float(rng.choice(fresh)) for f, L in P.items() for k, p in enumerate(L) if int(p[5]) > 0}
    num_f, _ = proxy_damage(ranked(P, flags, rs))
    top = {key_: 1.0 + 1e-6 for key_ in rs}
    num_t, _ = proxy_damage(ranked(P, flags, top))
    return dict(bins=bins, ages=ages, mean_score={c: float(np.mean(v)) if v else None for c, v in sc.items()},
                n={c: len(v) for c, v in sc.items()}, pct_sum={c: float(np.sum(v)) for c, v in pct.items()},
                proxy=dict(num_measured=num_m, num_fresh=num_f, num_top=num_t, den=den))

def cf_repeat(out, gtf, ign):
    P = remove_ignored(out, gtf, ign)
    fresh = np.array([d[0] for v in P.values() for d in v if d[5] == 0])
    res = {"measured": accuracy(P, gtf)[0], "fresh": []}
    for sd in range(N_SEEDS):
        rng = np.random.default_rng(sd)
        Q = {f: [((float(rng.choice(fresh)),) + tuple(d[1:])) if d[5] > 0 else d for d in v] for f, v in P.items()}
        res["fresh"].append(accuracy(Q, gtf)[0])
    Q = {f: [((1.0 + 1e-6,) + tuple(d[1:])) if d[5] > 0 else d for d in v] for f, v in P.items()}
    res["top"] = accuracy(Q, gtf)[0]
    return res

seq_ids = [(ds, root, s) for ds, root, ss in DATASETS for s in ss]
T0 = time.time()
for det, _, _ in DETECTORS:
    for ds, root, seq in seq_ids:
        k0 = f"{det}|{seq}"
        if k0 in prog4: print(f"[{k0}] 완료 - 건너뜀"); continue
        d = os.path.join(root, seq)
        tracks, gtf, ign = load_gt(os.path.join(d, "gt", "gt.txt"))
        cpath = os.path.join(CACHE, f"{det}_{seq}.pkl")
        if not os.path.exists(cpath): sys.exit(f"캐시 없음: {cpath} (pds_v3.py 를 먼저 실행)")
        dets = pickle.load(open(cpath, "rb"))
        print(f"\n[{k0}] (경과 {(time.time() - T0) / 60:.1f} min)")
        R = {}
        for c in CONFS:                                             # 1
            R[f"Raw@{c}"] = ev(tracks, gtf, ign, {f: [(*x, 0) for x in v if x[0] >= c] for f, v in dets.items()})
            print(f"  Raw@{c:<5} EF={R[f'Raw@{c}']['ef_card_ign']:.4f} AP={R[f'Raw@{c}']['ap_ign']:.4f}")
        for c in GRID_C:                                            # 2
            for a in GRID_A:
                out = run_stream(PDS(max_age=a), dets, c)[0]
                R[f"PDS@{c}-A{a}"] = ev(tracks, gtf, ign, out)
                if c == CONF_OUT and a == 3:
                    R["coast"] = coast_analysis(out, gtf, ign)      # 3
                    R["cf"] = cf_repeat(out, gtf, ign)              # 5
            print(f"  grid conf {c} 완료")
        out15 = run_stream(PDS(max_age=15), dets, CONF_OUT)[0]
        R["age15"] = age_stats(out15, gtf, ign)                     # 4
        prog4[k0] = R; save4()

# ------------------------------------------------------------ 6 지연시간 (선택)
if "--latency" in sys.argv and "latency" not in prog4:
    ds, root, seq = seq_ids[0]
    d = os.path.join(root, seq); c = configparser.ConfigParser(); c.read(os.path.join(d, "seqinfo.ini"))
    S = c["Sequence"]; paths = sorted(glob.glob(os.path.join(d, S["imDir"], f"*{S['imExt']}")))
    lat = {}
    for det, wpath, kind in DETECTORS:
        model = RTDETR(wpath) if kind == "rtdetr" else YOLO(wpath); model.to(DEVICE)
        reps = []
        for rep in range(3):
            for p in paths[:50]: model.predict(p, imgsz=IMG_SIZE, device=DEVICE, conf=CONF_OUT, verbose=False)
            ts = []
            for p in paths[50:350]:
                if DEVICE != "cpu": torch.cuda.synchronize()
                t0 = time.perf_counter(); model.predict(p, imgsz=IMG_SIZE, device=DEVICE, conf=CONF_OUT, verbose=False)
                if DEVICE != "cpu": torch.cuda.synchronize()
                ts.append((time.perf_counter() - t0) * 1000)
            reps.append(ts)
        allt = np.concatenate(reps)
        lat[det] = dict(per_rep_mean=[float(np.mean(r)) for r in reps], per_rep_var=[float(np.var(r)) for r in reps],
                        pooled_mean=float(allt.mean()), pooled_var=float(allt.var()), n=int(allt.size))
        print(f"  {det}: 평균 {allt.mean():.2f} ms, 분산 {allt.var():.2f} ms^2 (900 프레임)")
        del model
        if DEVICE != "cpu": torch.cuda.empty_cache()
    prog4["latency"] = lat; save4()

# ------------------------------------------------------------ 요약
summary = {"env": dict(cpu=cpu_name(), scipy=__import__("scipy").__version__), "n_seeds_cf": N_SEEDS}
for det, _, _ in DETECTORS:
    seqs = [s for _, _, s in seq_ids]
    G = {s: prog4[f"{det}|{s}"] for s in seqs}
    D = {"raw_conf": {str(c): {k: float(np.mean([G[s][f"Raw@{c}"][k] for s in seqs])) for k in KEEP} for c in CONFS}}
    grid = {}
    for c in GRID_C:
        for a in GRID_A:
            ef_r = np.array([G[s][f"Raw@{c}"]["ef_card_ign"] for s in seqs]); ef_p = np.array([G[s][f"PDS@{c}-A{a}"]["ef_card_ign"] for s in seqs])
            ap_r = np.array([G[s][f"Raw@{c}"]["ap_ign"] for s in seqs]); ap_p = np.array([G[s][f"PDS@{c}-A{a}"]["ap_ign"] for s in seqs])
            grid[f"{c}-A{a}"] = dict(ef_rel_change_pct=float((ef_p.mean() - ef_r.mean()) / ef_r.mean() * 100),
                                     ef_wins=int((ef_p < ef_r).sum()), ap_diff=float(ap_p.mean() - ap_r.mean()),
                                     ap_wins=int((ap_p > ap_r).sum()), ef=float(ef_p.mean()), ap=float(ap_p.mean()))
    D["grid"] = grid
    # coast analysis 합산
    bins, ages, n, pct, msc, px = {}, {}, {"coast": 0, "fresh": 0}, {"coast": 0.0, "fresh": 0.0}, {"coast": 0.0, "fresh": 0.0}, [0.0] * 4
    for s in seqs:
        C = G[s]["coast"]
        for k, (a, b) in C["bins"].items(): e = bins.setdefault(k, [0, 0]); e[0] += a; e[1] += b
        for k, (a, b, sc) in C["ages"].items(): e = ages.setdefault(k, [0, 0, 0.0]); e[0] += a; e[1] += b; e[2] += sc
        for c in n:
            n[c] += C["n"][c]; pct[c] += C["pct_sum"][c]; msc[c] += (C["mean_score"][c] or 0) * C["n"][c]
        p = C["proxy"]; px = [px[0] + p["num_measured"], px[1] + p["num_fresh"], px[2] + p["num_top"], px[3] + p["den"]]
    lo = [f"{BINS[i]:.2f}-{min(BINS[i + 1], 1.0):.2f}" for i in range(len(BINS) - 1)]
    D["coast_bins"] = {lo[i]: {c: dict(n=bins.get(f"{c}|{i}", [0, 0])[0],
                                      prec=(bins[f"{c}|{i}"][1] / bins[f"{c}|{i}"][0]) if bins.get(f"{c}|{i}", [0])[0] else None)
                               for c in ("coast", "fresh")} for i in range(len(lo))}
    D["coast_all"] = {c: dict(n=n[c], prec=sum(v[1] for k, v in bins.items() if k.startswith(c)) / max(n[c], 1),
                              mean_score=msc[c] / max(n[c], 1), mean_rank_pct=pct[c] / max(n[c], 1)) for c in n}
    D["coast_ages_A3"] = {a: dict(tp=v[1], fp=v[0] - v[1], prec=v[1] / v[0], mean_score=v[2] / v[0]) for a, v in sorted(ages.items(), key=lambda x: int(x[0]))}
    D["coast_TP_total_A3"] = int(sum(v[1] for v in ages.values()))
    D["proxy_damage_pct"] = dict(measured=100 * px[0] / px[3], fresh=100 * px[1] / px[3], top=100 * px[2] / px[3])
    # 나이 1~15 적합
    A15 = {}
    for s in seqs:
        for a, (cnt, tp) in G[s]["age15"].items(): e = A15.setdefault(int(a), [0, 0]); e[0] += cnt; e[1] += tp
    ag = np.array(sorted(A15)); Na = np.array([A15[a][0] for a in ag]); pa = np.array([A15[a][1] / A15[a][0] for a in ag])
    fits = {}
    for hi in (3, 5, 15):
        m = ag <= hi
        s_, p0 = np.polyfit(ag[m], pa[m], 1); pr = p0 + s_ * ag[m]
        r2p = 1 - np.sum((pa[m] - pr) ** 2) / max(np.sum((pa[m] - pa[m].mean()) ** 2), 1e-12)
        lr, ln1 = np.polyfit(ag[m] - 1, np.log(Na[m]), 1)
        fits[f"1-{hi}"] = dict(p0=float(p0), s=float(s_), r2_p=float(r2p), r=float(np.exp(lr)), N1=float(np.exp(ln1)),
                               p_zero_age=float(-p0 / s_) if s_ < 0 else None)
    D["age_curve_A15"] = {int(a): dict(n=int(A15[a][0]), prec=float(A15[a][1] / A15[a][0])) for a in ag}
    D["age_fits"] = fits
    cf_m = [G[s]["cf"]["measured"] for s in seqs]; cf_f = np.array([G[s]["cf"]["fresh"] for s in seqs])   # seqs x seeds
    per_seed = cf_f.mean(0)
    D["counterfactual"] = dict(measured=float(np.mean(cf_m)), fresh_mean=float(per_seed.mean()), fresh_sd=float(per_seed.std(ddof=1)),
                               fresh_min=float(per_seed.min()), fresh_max=float(per_seed.max()),
                               top=float(np.mean([G[s]["cf"]["top"] for s in seqs])), n_seeds=N_SEEDS)
    summary[det] = D
if "latency" in prog4: summary["latency"] = prog4["latency"]
json.dump(summary, open("pds_v4_summary.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
for det, _, _ in DETECTORS:
    D = summary[det]
    print(f"\n[{det}] 임계값:", {c: (round(v['ef_card_ign'], 4), round(v['ap_ign'], 4)) for c, v in D["raw_conf"].items()})
    print(f"[{det}] coast 전체:", D["coast_all"])
    print(f"[{det}] proxy 손상(%):", D["proxy_damage_pct"])
    print(f"[{det}] 반사실 AP:", D["counterfactual"])
    print(f"[{det}] 나이 적합:", D["age_fits"])
print("\nDone: pds_v4_summary.json")
