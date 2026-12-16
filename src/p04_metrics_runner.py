# %% [markdown]
# ## 4. Metrics (with an explicit outcome for every transaction)
#
# * **Honest transactions only** enter latency / delivery / SLA metrics. A transaction is *delivered* if it is finalised; it is a **failure** if it was dropped, rejected,
#   or **still pending when the run ends** (so unserved transactions can never hide from the statistics).
# * **Delivery ratio** = finalised / arrived. **SLA success** = finalised within the tier's budget / arrived (denominator = *all* arrivals).
# * **Latency** = finality time − arrival time (queueing + wait for the block + consensus).
# * **Fairness** = Jain's index over the per-device *delivery ratio* of honest devices (1 = every honest device is served equally well).
# * **Attacker utility** follows the game of Section 9: `+R` per injected packet that passes verification, `−P` per detected violation (only where a trust/slashing module exists), `−Ce·E_tx` per packet sent.
# * **Fee spend** (fee-market baselines only) = sum of the bids of the finalised transactions per second, for all attackers together and for all honest traffic together.
# * **Energy** = validator CPU energy by the CMOS dynamic-power model `E = C_eff V² f t` with the *explicit* per-item CPU costs of `Cfg` (no hard-coded multiplier).

# %%
def jain(x):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    return float((x.sum() ** 2) / (len(x) * (x ** 2).sum())) if len(x) and (x ** 2).sum() > 0 else float("nan")

def _q(v, p):  return float(np.percentile(v, p) * 1e3) if len(v) else float("nan")

def summarize(cfg, proto, scen, tr, out):
    t, kind, tier0, dev, D = tr["t"], tr["kind"], tr["tier"], tr["dev"], tr["D"]
    st, ct = out["status"], out["commit_t"]; lat = ct - t
    win = (t >= cfg.warmup) & (t < cfg.T_sim - cfg.grace); dur = cfg.T_sim - cfg.grace - cfg.warmup
    H = win & (kind == 0)
    r = dict(protocol=proto.name, scenario=scen.name)
    for j, nm in enumerate(TIERS):
        m = H & (tier0 == j); arr = int(m.sum()); com = m & (st == 1); L = lat[com]
        r[f"{nm}_arr"] = arr
        r[f"{nm}_deliv"] = com.sum() / arr if arr else np.nan
        r[f"{nm}_mean"] = float(L.mean() * 1e3) if len(L) else np.nan
        r[f"{nm}_p50"], r[f"{nm}_p95"], r[f"{nm}_p99"] = _q(L, 50), _q(L, 95), _q(L, 99)
        r[f"{nm}_max"] = float(L.max() * 1e3) if len(L) else np.nan
        r[f"{nm}_sla"] = float((com & (lat <= cfg.sla[j])).sum() / arr) if arr else np.nan
        r[f"{nm}_pending"] = int((m & (st == 0)).sum())
        r[f"{nm}_dropped"] = int((m & ((st == 2) | (st == 5))).sum())
    Lg = lat[H & (tier0 == 0) & (st == 1)]
    r["gold_jitter"] = float(Lg.std() * 1e3) if len(Lg) > 1 else np.nan
    mb = H & (tier0 == 2) & (st == 1)
    r["bronze_wait_blocks_max"] = float(out["wait_blk"][mb].max()) if mb.any() else np.nan     # waiting time in BLOCKS (independent of view-change timing)
    pend_b = H & (tier0 == 2) & (st == 0)
    r["bronze_oldest_pending_s"] = float((cfg.T_sim - t[pend_b]).max()) if pend_b.any() else 0.0
    com_all = win & (st == 1)
    r["tps_total"] = com_all.sum() / dur
    r["goodput_honest"] = (H & (st == 1)).sum() / dur
    r["malicious_share"] = float((com_all & (kind != 0)).sum() / max(1, com_all.sum()))
    # ---- fairness over honest devices
    hon = ~tr["is_atk"]
    off = np.bincount(dev[H], minlength=D)[hon].astype(float); dl = np.bincount(dev[H & (st == 1)], minlength=D)[hon].astype(float)
    ok = off > 0; ratio = dl[ok] / off[ok]
    r["fairness_dev"] = jain(ratio); r["min_dev_delivery"] = float(ratio.min()) if len(ratio) else np.nan
    # ---- surge phase (starvation stress)
    if scen.surge:
        sg = H & (t >= cfg.surge_t0) & (t < cfg.surge_t1)
        for j, nm in enumerate(TIERS):
            m = sg & (tier0 == j); com = m & (st == 1)
            r[f"sg_{nm}_deliv"] = com.sum() / m.sum() if m.sum() else np.nan
            r[f"sg_{nm}_p99"] = _q(lat[com], 99)
    # ---- attackers
    A = (kind == 1) | (kind == 3)
    if A.any():
        sa = st[A]; trust = proto.trust; ncap_ = int(tr["is_atk"].sum())
        passed = np.isin(sa, (0, 1, 2)); detected = (sa == 4) | (sa == 5)
        u = cfg.R * passed - (cfg.P * detected if trust else 0.0) - cfg.Ce * cfg.E_tx_mJ
        if proto.order in ("FEE", "EIP1559"):                 # fee units paid per second by ALL attackers together (first-price: a transaction pays its bid when included)
            r["atk_fee_total_per_s"] = float(tr["bid"][A][sa == 1].sum() / (cfg.T_sim - cfg.t_attack_on))
        r["atk_tx"] = int(A.sum()); r["atk_passed"] = int(passed.sum()); r["atk_detected"] = int(detected.sum()); r["atk_rejected_iso"] = int((sa == 3).sum())
        da = tr["is_atk"]; ncap = int(da.sum())
        r["atk_utility_per_s"] = float(u.sum() / ncap / (cfg.T_sim - cfg.t_attack_on))
        fi = out["first_iso"][da]
        r["atk_isolated_frac"] = float(np.mean(~np.isnan(fi)))
        r["atk_time_to_iso_s"] = float(np.nanmean(fi) - cfg.t_attack_on) if np.any(~np.isnan(fi)) else np.nan
        r["atk_iso_episodes"] = float(out["n_iso"][da].mean())
        # utility accumulated before the first isolation of each attacker identity (one identity life), minus identity cost
        ad = dev[A]; tt = t[A]; fi_tx = out["first_iso"][ad]
        pre = np.isnan(fi_tx) | (tt < fi_tx)
        r["atk_life_utility"] = float(u[pre].sum() / ncap) - cfg.c_id
        r["atk_life_tx"] = float(pre.sum() / ncap)
        r["atk_life_passed"] = float(passed[pre].sum() / ncap); r["atk_life_detected"] = float(detected[pre].sum() / ncap)
    if proto.order in ("FEE", "EIP1559"):                     # fee units paid per second by all honest traffic together (finalised tx, measurement window)
        r["hon_fee_total_per_s"] = float(tr["bid"][H & (st == 1)].sum() / dur)
    r["honest_false_iso_frac"] = float(np.mean(~np.isnan(out["first_iso"][hon]))) if proto.trust else 0.0
    r["energy_block_mJ"] = out["energy_mJ"] / max(1, out["n_blocks"])
    r["energy_per_tx_mJ"] = out["energy_mJ"] / max(1, int((st == 1).sum()))
    r["blocks"] = out["n_blocks"]; r["pool_end"] = out["pend"]
    if proto.order == "EIP1559": r["basefee_mean"], r["basefee_max"] = out["bf_mean"], out["bf_max"]
    return r

def run_cell(args):
    """One (scenario, replication) cell: generate the shared random inputs ONCE, run every requested protocol on them."""
    cfg, scen_name, rep, proto_names, keep_ts, tag = args
    scen = SCEN[scen_name] if scen_name in SCEN else scen_name
    sid = SCEN_ID.get(getattr(scen, "name", scen_name), 99)
    s_tr, s_det, s_net, s_bid = np.random.SeedSequence([MASTER_SEED, sid, rep]).spawn(4)   # children 0-2 are the same as with spawn(3): earlier results are unchanged
    tr = gen_traffic(cfg, scen, np.random.default_rng(s_tr))
    tr["bid"] = gen_bids(cfg, tr, np.random.default_rng(s_bid))
    u_det = np.random.default_rng(s_det).random(len(tr["t"]))
    net = gen_net(cfg, np.random.default_rng(s_net))
    rows, tss = [], {}
    for pn in proto_names:
        out = run_sim(cfg, PROTO[pn], scen, tr, net, u_det, keep_ts=keep_ts)
        row = summarize(cfg, PROTO[pn], scen, tr, out); row["rep"] = rep; row["tag"] = tag
        rows.append(row)
        if keep_ts:
            t, st, ct = tr["t"], out["status"], out["commit_t"]
            win = (t >= cfg.warmup) & (t < cfg.T_sim - cfg.grace) & (tr["kind"] == 0)
            g = win & (tr["tier"] == 0) & (st == 1)
            b = win & (tr["tier"] == 2)
            A = (tr["kind"] == 1) | (tr["kind"] == 3)
            ts = dict(out["ts"]); ts["gold_t"] = t[g]; ts["gold_lat"] = (ct - t)[g]
            ts["bronze_t"] = t[b]; ts["bronze_ok"] = (st[b] == 1); ts["bronze_lat"] = (ct - t)[b]
            # cumulative attacker utility per attacker (per second bins)
            if A.any():
                trust = PROTO[pn].trust; sa = st[A]
                u = cfg.R * np.isin(sa, (0, 1, 2)) - (cfg.P * ((sa == 4) | (sa == 5)) if trust else 0.0) - cfg.Ce * cfg.E_tx_mJ
                bins = np.floor(t[A]).astype(int)
                per_s = np.bincount(bins, weights=u, minlength=int(cfg.T_sim) + 1) / max(1, int(tr["is_atk"].sum()))
                ts["atk_cum_util"] = np.cumsum(per_s)
            tss[pn] = ts
    return rows, tss

def _register_for_pickle(*objs):
    """Make notebook-defined functions/classes importable by name in forked workers (works in Colab, Jupyter and plain scripts)."""
    import types
    mod = sys.modules.get("hspc_worker") or types.ModuleType("hspc_worker"); sys.modules["hspc_worker"] = mod
    for o in objs: setattr(mod, o.__name__, o); o.__module__ = "hspc_worker"

def run_grid(cfg, scenarios, protos, reps, keep_ts_reps=(), tag="main", n_jobs=None, progress=True):
    """Run the full factorial grid in parallel; returns (DataFrame of per-run metrics, dict of time-series)."""
    jobs = [(cfg, s, r, protos, (r in keep_ts_reps), tag) for s in scenarios for r in range(reps)]
    n_jobs = n_jobs or N_JOBS; t0 = time.time(); rows, tss = [], {}
    if n_jobs > 1:
        import multiprocessing as mp
        _register_for_pickle(run_cell, Cfg, Scenario, Protocol)
        with mp.get_context("fork").Pool(n_jobs) as pool_:
            for i, (rw, ts) in enumerate(pool_.imap_unordered(run_cell, jobs, chunksize=1)):
                rows += rw
                for pn, v in ts.items(): tss[(rw[0]["scenario"], rw[0]["rep"], pn)] = v
                if progress and (i + 1) % max(1, len(jobs) // 5) == 0: print(f"  {tag}: {i+1}/{len(jobs)} cells, {time.time()-t0:.0f}s", flush=True)
    else:
        for i, j in enumerate(jobs):
            rw, ts = run_cell(j); rows += rw
            for pn, v in ts.items(): tss[(rw[0]["scenario"], rw[0]["rep"], pn)] = v
    df = pd.DataFrame(rows).sort_values(["scenario", "rep", "protocol"]).reset_index(drop=True)
    if progress: print(f"  {tag}: {len(df)} runs in {time.time()-t0:.0f}s")
    return df, tss
