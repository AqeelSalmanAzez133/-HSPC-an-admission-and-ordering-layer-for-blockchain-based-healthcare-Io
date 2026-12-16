# %% [markdown]
# ## 6. Experiments
#
# **Design.** 8 scenarios × 13 protocols × `REPS` independent replications. Inside one replication all protocols see *identical* arrivals, detection draws and
# network delays (common random numbers), so every comparison is **paired by replication**. The unit of analysis is the **replication** (one 70-s ward run), never the individual transaction.
#
# | Protocol | Ordering | Trust & admission control | Purpose |
# |---|---|---|---|
# | `FIFO` | single FIFO queue (PoA/PoS-style) | – | the baseline of the manuscript (PoA ≡ PoS: they differ in *who* proposes, not in the order) |
# | `FIFO+Trust` | FIFO | rate monitor + Markov trust | strongest non-priority baseline |
# | `SPQ` | strict priority on tier | – | simplest priority baseline; **identical to a Tendermint priority mempool whose application assigns the registered tier as priority** (highest priority first, ties by arrival, lowest priority evicted first) |
# | `WFQ` | weighted fair queuing 0.5/0.3/0.2 | – | priority-aware baseline with a guaranteed share |
# | `FeePQ` | priority mempool ordered by the sender's **bid** (mechanism of Tendermint's priority mempool with a fee-based priority; Geth/Ethereum tip ordering) | – | published priority-aware blockchain mechanism, fee-based (Reviewer 2) |
# | `EIP1559` | as `FeePQ` + **base fee** that rises/falls 12.5 % per block with fullness (target 50 %); tx whose max fee is below the base fee are not includable | – | published dynamic fee market (Reviewer 2) |
# | `HSPC-v1` | **original BPC** of the submitted manuscript | trust | shows the flaw pointed out by Reviewer 2 |
# | `HSPC-noTrust` / `-noAging` / `-noReserve` | BPC-v2 with one component removed | | ablation |
# | **`HSPC`** | **BPC-v2 + reserved Bronze share** | trust + tier cap + Gold quota | proposed, decoupled |
# | `HSPC-coupled` | as HSPC, execution inside consensus | | ablation of the *decoupling* claim |
# | `HSPC-safe` | as HSPC, ICU devices are never fully isolated | | false-positive mitigation |

# %%
MODES = {"smoke": dict(reps=6, sens=5, game=3), "quick": dict(reps=20, sens=8, game=6), "full": dict(reps=100, sens=30, game=20)}
M = MODES[RUN_MODE]; REPS = M["reps"]
ALL_P = [p.name for p in PROTOCOLS]
t0 = time.time()
print(f"mode={RUN_MODE}: {len(SCENARIOS)} scenarios x {len(ALL_P)} protocols x {REPS} replications = {len(SCENARIOS)*len(ALL_P)*REPS} runs, {N_JOBS} workers")
df_main, ts_main = run_grid(CFG, [s.name for s in SCENARIOS], ALL_P, REPS, keep_ts_reps=(0,), tag="main")
df_main.to_csv(f"{OUT}/main_runs.csv", index=False)
print(f"main experiment done in {time.time()-t0:.0f}s -> {OUT}/main_runs.csv")

# %% [markdown]
# ## 7. Statistical analysis (Reviewer 2: *"use an appropriate statistical analysis"*)
#
# * **Unit of analysis = replication.** Latencies of transactions inside one run are autocorrelated (they share one queue), so a Welch t-test on 10⁵–10⁶ transactions — as in the submitted manuscript — would be pseudo-replication and makes any difference "significant". Here every run contributes **one number per metric**.
# * **Paired design.** HSPC and each baseline are run on identical random inputs, so the right test is **paired**: Wilcoxon signed-rank (no normality assumption).
# * **Effect sizes, not only p-values.** Median paired difference with a 95 % bootstrap CI (percentile, 5 000 resamples over replications), matched-pairs rank-biserial correlation `r` (±1 = one protocol wins in every replication) and Cohen's `d_z`.
# * **Multiplicity.** Holm correction across the baselines compared with HSPC inside each (scenario, metric) family.
# * Per-protocol summaries are `mean ± 95 % t-interval` over replications.

# %%
def holm(p):
    p = np.asarray(p, float); n = len(p); o = np.argsort(p); adj = np.empty(n); run = 0.0
    for rank, i in enumerate(o):
        run = max(run, (n - rank) * p[i]); adj[i] = min(1.0, run)
    return adj

def paired_stats(df, metrics, ref="HSPC", baselines=None, n_boot=5000, seed=1):
    rng = np.random.default_rng(seed); rows = []
    baselines = baselines or [p for p in df.protocol.unique() if p != ref]
    for scen, g in df.groupby("scenario"):
        for m in metrics:
            if m not in g or g[m].isna().all(): continue
            P = g.pivot(index="rep", columns="protocol", values=m); fam = []
            for b in baselines:
                x, y = P[ref].values, P[b].values; ok = ~np.isnan(x) & ~np.isnan(y); d = (x - y)[ok]; n = len(d)
                if n < 5: continue
                nz = d[d != 0]
                if len(nz) == 0: p, r_rb = 1.0, 0.0
                else:
                    p = float(stats.wilcoxon(nz).pvalue) if len(nz) > 0 else 1.0
                    rk = stats.rankdata(np.abs(nz)); wp, wm = rk[nz > 0].sum(), rk[nz < 0].sum(); r_rb = float((wp - wm) / (wp + wm))
                bs = np.median(d[rng.integers(0, n, (n_boot, n))], axis=1)
                rows.append(dict(scenario=scen, metric=m, ref=ref, baseline=b, n_reps=n, median_ref=float(np.median(x[ok])), median_base=float(np.median(y[ok])),
                                 median_diff=float(np.median(d)), ci_lo=float(np.percentile(bs, 2.5)), ci_hi=float(np.percentile(bs, 97.5)),
                                 rank_biserial=r_rb, cohen_dz=float(d.mean() / d.std(ddof=1)) if d.std(ddof=1) > 0 else np.nan, p_wilcoxon=p))
                fam.append(len(rows) - 1)
            if fam:
                adj = holm([rows[i]["p_wilcoxon"] for i in fam])
                for i, a in zip(fam, adj): rows[i]["p_holm"] = float(a)
    return pd.DataFrame(rows)

def mean_ci(df, metrics):
    out = []
    for (scen, prot), g in df.groupby(["scenario", "protocol"]):
        for m in metrics:
            v = g[m].dropna().values; n = len(v)
            if n < 2: continue
            h = stats.t.ppf(0.975, n - 1) * v.std(ddof=1) / math.sqrt(n)
            out.append(dict(scenario=scen, protocol=prot, metric=m, n_reps=n, mean=v.mean(), ci_lo=v.mean() - h, ci_hi=v.mean() + h, sd=v.std(ddof=1)))
    return pd.DataFrame(out)

KEY_METRICS = ["gold_mean", "gold_p99", "gold_sla", "gold_deliv", "gold_jitter", "silver_p99", "silver_deliv", "bronze_deliv", "bronze_p99",
               "fairness_dev", "goodput_honest", "malicious_share", "energy_block_mJ", "atk_utility_per_s", "sg_bronze_deliv", "sg_bronze_p99", "honest_false_iso_frac"]
KEY_METRICS = [m for m in KEY_METRICS if m in df_main.columns]
st_main = paired_stats(df_main, KEY_METRICS, ref="HSPC")
ci_main = mean_ci(df_main, KEY_METRICS)
st_main.to_csv(f"{OUT}/stats_paired_HSPC_vs_baselines.csv", index=False); ci_main.to_csv(f"{OUT}/summary_mean_CI.csv", index=False)
print(f"{len(st_main)} paired comparisons written; smallest Holm-adjusted p = {st_main.p_holm.min():.2e}")

# %% [markdown]
# ## 8. Sensitivity and ablation (one parameter at a time, 30 replications per point in `full` mode)
#
# Every constant of Section 1 that is an *assumption* is swept here, together with the **scale** and **load** axes the manuscript lacked (offered load, validators, block capacity, mempool size, link delay, view-change rate, smart-contract cost).
# The same random numbers are used at every parameter value, so curves are smooth and paired.

# %%
def _bset(**kw):
    def f(cfg, v):
        d = {k: (v if a is None else a(v)) for k, a in kw.items()}
        return replace(cfg, **d)
    return f

SENS = [  # label, builder(cfg, value)->cfg, values, scenarios, protocols
    ("rho_h",        _bset(rho_h=None),                [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1], ["S0_normal"], ["FIFO", "HSPC", "HSPC-coupled"]),
    ("kappa",        _bset(kappa=None),                [1, 2, 4, 6, 8, 12, 24],                      ["S3_flood25"], ["FIFO", "FIFO+Trust", "SPQ", "HSPC"]),
    ("p_detect",     _bset(p_detect=None),             [0.5, 0.7, 0.8, 0.9, 0.95, 0.99],             ["S4_spoof25"], ["SPQ", "HSPC-noTrust", "HSPC"]),
    ("alpha",        _bset(alpha=None),                [0.01, 0.02, 0.05, 0.1, 0.2, 0.4],            ["S3_flood25", "S7_faults"], ["HSPC", "HSPC-safe"]),
    ("beta",         _bset(beta=None),                 [0.005, 0.01, 0.02, 0.05, 0.1],               ["S7_faults"], ["HSPC", "HSPC-safe"]),
    ("quarantine_s", _bset(quarantine_s=None),         [5, 15, 30, 60],                              ["S7_faults", "S3_flood25"], ["HSPC", "HSPC-safe"]),
    ("budget_mult",  _bset(budget_mult=None),          [1.5, 2, 3, 5, 8],                            ["S0_normal", "S3_flood25"], ["HSPC"]),
    ("gold_quota",   _bset(gold_quota=None),           [2, 4, 6, 10, 20],                            ["S0_normal", "S4_spoof25"], ["HSPC"]),
    ("K",            _bset(K=None),                    [250, 500, 1000, 2000, 4000],                 ["S3_flood25", "S6_surge"], ["FIFO", "HSPC"]),
    ("B",            _bset(B=None),                    [25, 50, 100],                                ["S3_flood25"], ["FIFO", "HSPC"]),
    ("V",            _bset(V=None),                    [4, 7, 10, 13],                               ["S0_normal", "S3_flood25"], ["FIFO", "HSPC"]),
    ("link_med_ms",  _bset(link_med_ms=None),          [2, 4, 8, 16, 32],                            ["S0_normal", "S3_flood25"], ["FIFO", "HSPC"]),
    ("p_viewchange", _bset(p_viewchange=None),         [0.0, 0.002, 0.01, 0.05],                     ["S3_flood25"], ["FIFO", "FIFO+Trust", "HSPC"]),
    ("c_sc_ms",      _bset(c_sc_ms=None),              [0.25, 0.5, 1, 2, 4],                         ["S3_flood25"], ["HSPC", "HSPC-coupled"]),
    ("bpc_lambda",   _bset(bpc_lambda=None),           [0.25, 0.5, 1, 2, 4, 8, 16],                  ["S6_surge"], ["HSPC-noReserve", "HSPC"]),
    ("reserve_r",    _bset(reserve=None, bronze_buf=lambda r: max(1, int(round(r * 5.0 / CFG.delta)))), [1, 2, 5, 10, 20], ["S6_surge"], ["HSPC"]),
    ("sla_gold_s",   _bset(sla=lambda g: (g, 1.0, 5.0)), [0.1, 0.15, 0.25, 0.5, 1.0],                 ["S3_flood25"], ["FIFO+Trust", "SPQ", "HSPC"]),
    ("bf_target",    _bset(bf_target=None),            [0.3, 0.5, 0.7, 0.9],                         ["S0_normal", "S6_surge"], ["EIP1559", "HSPC"]),       # EIP-1559 target fullness (Ethereum uses 0.5)
    ("fee_atk_mult", _bset(fee_atk_mult=None),         [0.01, 0.1, 0.5, 1.0, 2.0, 5.0],              ["S3_flood25"], ["SPQ", "FeePQ", "EIP1559", "HSPC"]),   # attacker bid as a multiple of the honest Gold bid
    ("fee_atk_afford", _bset(fee_atk_afford=None),     [0.0, 0.1, 0.25, 0.5, 0.7, 0.8, 0.9, 1.0],    ["S3_flood25"], ["SPQ", "FeePQ", "EIP1559", "HSPC"]),   # attacker BUDGET: share of its transactions it can pay the (2x Gold) bid for
    ("fee_noise",    _bset(fee_noise=None),            [0.0, 0.3, 0.6, 1.0, 1.5],                    ["S3_flood25"], ["FeePQ", "EIP1559"]),                   # heterogeneity of honest bids (a wide spread lets some honest Gold bids exceed the attacker's)
]

def run_sensitivity(reps):
    frames = []; t0 = time.time()
    for label, build, vals, scens, protos in SENS:
        for v in vals:
            cfg = build(CFG, v)
            d, _ = run_grid(cfg, scens, protos, reps, tag=label, progress=False); d["param"] = label; d["value"] = v; frames.append(d)
    out = pd.concat(frames, ignore_index=True); print(f"sensitivity: {len(out)} runs in {time.time()-t0:.0f}s"); return out

df_sens = run_sensitivity(M["sens"]); df_sens.to_csv(f"{OUT}/sensitivity_runs.csv", index=False)

# attack-size axis (fraction of compromised devices)
fracs = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40]
df_frac = pd.concat([run_grid(CFG, [Scenario(f"flood_{f:.2f}", "flood" if f > 0 else "none", f)], ["FIFO", "FIFO+Trust", "SPQ", "HSPC"], M["sens"], tag="frac", progress=False)[0].assign(attack_frac=f) for f in fracs], ignore_index=True)
df_frac.to_csv(f"{OUT}/attack_fraction_runs.csv", index=False)
print("sensitivity + attack-size sweeps written")

# %% [markdown]
# ### 8b. Why does HSPC deliver fewer Silver transactions than strict priority in the emergency surge?
#
# In the surge (S6) HSPC delivers fewer Silver transactions than `SPQ`. Three components of HSPC could cause it, so each is removed in turn (all protocols saw identical random inputs, `REPS` replications):
# * the **trust layer** (could quarantine honest surge devices) → `HSPC-noTrust` keeps the reserve and aging but has no trust;
# * **aging** (an aged Bronze tx can outrank a *fresh* Silver tx after ln(10)/λ s) → `HSPC-noAging`;
# * the **reserved Bronze share** (r of the B block slots go to the oldest Bronze tx, so Gold/Silver see B − r slots) → `HSPC-noReserve`, and a sweep of `r` (30 replications per point).
#
# The table reports delivery ratios of honest transactions (mean ± 95 % t-interval), the share of honest devices that were quarantined at least once, and the paired difference in Silver delivery HSPC − protocol.

# %%
def _mh(v):
    v = np.asarray(v, float); v = v[~np.isnan(v)]; n = len(v)
    return float(v.mean()), float(stats.t.ppf(0.975, n - 1) * v.std(ddof=1) / math.sqrt(n)) if n > 1 else 0.0

S6 = df_main[df_main.scenario == "S6_surge"]
abl_rows = []
for p in ["SPQ", "HSPC-noReserve", "HSPC-noAging", "HSPC-noTrust", "HSPC"]:
    v = S6[S6.protocol == p]; ms, hs = _mh(v.silver_deliv); mb, hb = _mh(v.bronze_deliv)
    pr = st_main[(st_main.scenario == "S6_surge") & (st_main.metric == "silver_deliv") & (st_main.baseline == p)]
    abl_rows.append(dict(protocol=p, silver_delivery=f"{ms:.4f} ± {hs:.4f}", silver_delivery_in_surge=f"{_mh(v.sg_silver_deliv)[0]:.4f}", bronze_delivery=f"{mb:.4f} ± {hb:.4f}",
                         honest_devices_quarantined=f"{v.honest_false_iso_frac.mean():.3f}",
                         paired_silver_HSPC_minus_protocol=("—" if p == "HSPC" or pr.empty else f"{pr.iloc[0].median_diff:+.4f} (CI {pr.iloc[0].ci_lo:+.4f} to {pr.iloc[0].ci_hi:+.4f}; Holm p = {pr.iloc[0].p_holm:.1e})")))
silver_abl = pd.DataFrame(abl_rows); silver_abl.to_csv(f"{OUT}/silver_cost_ablation_S6.csv", index=False)
print(f"S6 surge, {len(S6[S6.protocol == 'HSPC'])} replications per protocol"); print(silver_abl.to_string(index=False))

rs = df_sens[(df_sens.param == "reserve_r") & (df_sens.scenario == "S6_surge") & (df_sens.protocol == "HSPC")]
reserve_tab = rs.groupby("value").agg(silver_delivery=("silver_deliv", "mean"), bronze_delivery=("bronze_deliv", "mean"), gold_sla=("gold_sla", "mean"), reps=("rep", "nunique")).reset_index().rename(columns={"value": "reserved_slots_r"})
reserve_tab.to_csv(f"{OUT}/reserve_tradeoff_S6.csv", index=False)
print("\nReserve sweep (S6; r of B = %d slots per block reserved for the oldest Bronze):" % CFG.B); print(reserve_tab.round(4).to_string(index=False))
