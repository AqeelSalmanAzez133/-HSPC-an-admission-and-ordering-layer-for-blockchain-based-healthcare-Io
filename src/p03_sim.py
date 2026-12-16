# %% [markdown]
# ## 3. The simulator (decoupled logic layer + consensus layer)
#
# One call of `run_sim` simulates one ward for `T_sim` seconds under one protocol. Per block:
#
# 1. **Logic layer (admission, off the consensus critical path).** For every arriving transaction: *(i)* reject if its device is **Isolated**;
#    *(ii)* **rate monitor** — transactions beyond the device's per-epoch budget are dropped and counted as violations;
#    *(iii)* **content verification** — forged/spoofed packets are detected with probability `p_detect`;
#    *(iv)* **tier authorisation** — devices on probation (trust < 0.8) are capped at Silver, and each device has a per-epoch Gold quota (excess demoted to Silver);
#    *(v)* insertion into the finite mempool (FIFO: tail-drop; priority policies: evict the lowest-ranked entry).
# 2. **Epoch update (every `tau` s).** Markov trust: `T <- T·exp(-alpha·m)` if the device had `m>0` violations, else `T <- min(1, T+beta)`;
#    `T<0.8` Compromised, `T<0.3` Isolated (quarantine, then re-admission on probation). Both detected-invalid packets *and* rate-budget violations count in `m`.
# 3. **Consensus layer.** The proposer takes the top-`B` transactions under the ordering policy, runs three BFT phases (log-normal link delays; the `(2f+1)`-th fastest reply
#    ends a phase), and the block is *finalised*. The next block starts after `max(delta, t_consensus)`. In the **coupled (monolithic)** variant the smart-contract execution
#    time `B·c_sc` is added to the consensus critical path; in the decoupled HSPC it is not. Sorting cost `alpha·N·log2 N` is charged on the critical path for every priority policy (conservative).
#
# **Common random numbers.** Traffic, detection draws and per-block network delays are generated *once per (scenario, replication)* and shared by all protocols,
# so protocol differences are paired and not caused by sampling noise. Replications use independent `SeedSequence` streams.

# %%
def run_sim(cfg, proto, scen, tr, net, u_det, keep_ts=False):
    t, dev, kind, n, D = tr["t"], tr["dev"], tr["kind"], len(tr["t"]), tr["D"]
    tier = tr["tier"].copy()                              # effective tier (may be demoted by the logic layer)
    status = np.zeros(n, np.int8)                         # 0 pending | 1 committed | 2 dropped (mempool) | 3 rejected (isolated) | 4 detected invalid | 5 rate-limited
    commit_t = np.full(n, np.nan)
    is_atk = tr["is_atk"]
    use_trust = proto.trust
    logic = proto.order in ("SPQ", "WFQ", "BPC1", "BPC2")  # tier-aware logic layer present (the fee-market baselines have none)
    sorts = proto.order != "FIFO"                         # any priority policy pays the sort cost
    fee = proto.order in ("FEE", "EIP1559")
    bid = tr["bid"] if fee else None
    bf, bf_sum, bf_max, bf_n = cfg.bf_init, 0.0, 0.0, 0   # EIP-1559 base fee
    adm_ctl = use_trust and logic                         # tier cap + Gold quota
    T = np.ones(D); isolated = np.zeros(D, bool); iso_until = np.zeros(D)
    m_ep = np.zeros(D); cnt_ep = np.zeros(D, np.int64); gold_used = np.zeros(D, np.int64)
    first_iso = np.full(D, np.nan); n_iso = np.zeros(D, np.int64)
    budget = int(round(cfg.budget_mult * tr["lam_dev"] * cfg.tau))
    dur_iso = np.where(is_atk & scen.sybil, cfg.sybil_delay_s, cfg.quarantine_s)
    PRI = np.array(cfg.bpc_P); CC = np.array(cfg.bpc_C) if proto.aging else np.zeros(3)
    pool = np.empty(0, np.int64)
    ts = dict(ep_t=[], T_atk=[], T_hon=[], iso_atk=[], iso_hon=[], pool=[]) if keep_ts else None

    def prio_key(idx, now):                               # lower key = served first
        tr_ = tier[idx]
        if proto.order in ("SPQ", "WFQ"):
            return tr_.astype(np.float64) * 1e9 + idx
        if fee:                                           # highest bid first, ties by arrival
            return -bid[idx] + idx * 1e-12
        age = now - t[idx]
        if proto.order == "BPC2":
            sc = PRI[tr_] + CC[tr_] * (1.0 - np.exp(-cfg.bpc_lambda * age))
        else:                                             # BPC1: original manuscript formula
            Tn = T[dev[idx]] if use_trust else 1.0
            sc = cfg.v1_w1 * PRI[tr_] + cfg.v1_w2 * (1.0 - np.exp(-cfg.v1_lambda * age)) * np.log1p(Tn)
        return -sc + idx * 1e-12

    def admit(c, now):
        nonlocal pool
        if len(c) == 0: return
        d = dev[c]
        if use_trust:
            rej = isolated[d]
            if rej.any(): status[c[rej]] = 3
            c = c[~rej]; d = d[~rej]
            if len(c) == 0: return
            over = (cumcount(d) + cnt_ep[d]) >= budget
            np.add.at(cnt_ep, d, 1)
            if over.any():
                status[c[over]] = 5; np.add.at(m_ep, d[over], 1)
                c = c[~over]; d = d[~over]
        bad = (kind[c] == 1) | (kind[c] == 2)
        det = bad & (u_det[c] < cfg.p_detect)
        if det.any():
            status[c[det]] = 4
            if use_trust: np.add.at(m_ep, d[det], 1)
            c = c[~det]; d = d[~det]
        if len(c) == 0: return
        if adm_ctl:
            capm = T[d] < cfg.thr_honest
            if capm.any():
                ci = c[capm]; tier[ci] = np.maximum(tier[ci], 1)
            g = tier[c] == 0
            if g.any():
                cg, dg = c[g], d[g]
                over = (cumcount(dg) + gold_used[dg]) >= cfg.gold_quota
                tier[cg[over]] = 1
                np.add.at(gold_used, dg[~over], 1)
        pool = np.concatenate((pool, c))
        if proto.reserve:                                       # per-tier buffer cap for Bronze (bounded waiting time: K_b / r blocks)
            bi = np.flatnonzero(tier[pool] == 2)
            if len(bi) > cfg.bronze_buf:
                status[pool[bi[cfg.bronze_buf:]]] = 2
                keepb = np.ones(len(pool), bool); keepb[bi[cfg.bronze_buf:]] = False; pool = pool[keepb]
        if len(pool) > cfg.K:
            if proto.order == "FIFO":
                status[pool[cfg.K:]] = 2; pool = pool[:cfg.K]
            else:
                key = prio_key(pool, now)
                keep = np.zeros(len(pool), bool); keep[np.argpartition(key, cfg.K - 1)[:cfg.K]] = True
                status[pool[~keep]] = 2; pool = pool[keep]

    def epoch_update(e):
        if use_trust:
            back = isolated & (iso_until <= e)
            if back.any():
                isolated[back] = False; T[back] = cfg.T_prob
            act = ~isolated
            dec = act & (m_ep > 0)
            T[dec] *= np.exp(-cfg.alpha * m_ep[dec])
            rec = act & (m_ep == 0)
            T[rec] = np.minimum(1.0, T[rec] + cfg.beta)
            new = act & (T < cfg.thr_iso)
            if proto.crit_exempt:                             # ICU devices stay Compromised (restricted mode) instead of Isolated
                ex = new & (tr["cls"] == 0); T[ex] = cfg.thr_iso; new = new & ~ex
            if new.any():
                isolated[new] = True; iso_until[new] = e + dur_iso[new]; n_iso[new] += 1
                fnew = new & np.isnan(first_iso); first_iso[fnew] = e
            m_ep[:] = 0; cnt_ep[:] = 0; gold_used[:] = 0
        if keep_ts:
            ts["ep_t"].append(e); ts["pool"].append(len(pool))
            a, h = is_atk, ~is_atk
            ts["T_atk"].append(T[a].mean() if a.any() else np.nan); ts["T_hon"].append(T[h].mean())
            ts["iso_atk"].append(int(isolated[a].sum())); ts["iso_hon"].append(int(isolated[h].sum()))

    def wfq_pos():
        tr_ = tier[pool]
        q = np.floor(np.array(cfg.wfq_w) * cfg.B).astype(int); q[0] += cfg.B - q.sum()
        by = [np.flatnonzero(tr_ == j) for j in range(3)]
        take = [by[j][:q[j]] for j in range(3)]
        left = cfg.B - sum(len(x) for x in take)
        rest = np.concatenate([by[j][len(take[j]):] for j in range(3)])
        return np.concatenate(take + [rest[:left]])

    s, k, ptr, next_epoch = 0.0, 0, 0, cfg.tau
    energy_mJ, n_blocks, n_arr_blk = 0.0, 0, 0
    nbmax = len(net["t_cons"]); Pdyn = cfg.P_dyn_W
    blk_s = np.empty(nbmax); wait_blk = np.full(len(t), -1, np.int32)     # block start times; for Bronze tx: #blocks between arrival and inclusion
    while s < cfg.T_sim and k < nbmax:
        lo, hi = ptr, int(np.searchsorted(t, s, side="right"))
        while next_epoch <= s:
            mid = int(np.searchsorted(t, next_epoch, side="right"))
            admit(np.arange(lo, mid), next_epoch); n_arr_blk += mid - lo; lo = mid
            epoch_update(next_epoch); next_epoch += cfg.tau
        admit(np.arange(lo, hi), s); n_arr_blk += hi - lo; ptr = hi
        N = len(pool)
        if proto.order == "EIP1559":                      # only transactions whose maximum fee covers the current base fee are includable
            elig = np.flatnonzero(bid[pool] >= bf)
        else:
            elig = None
        if N == 0 or (elig is not None and len(elig) == 0):
            if proto.order == "EIP1559":                  # an empty block lowers the base fee by the maximum step
                bf = max(cfg.bf_min, bf * (1.0 - cfg.bf_step)); bf_sum += bf; bf_max = max(bf_max, bf); bf_n += 1
            s += cfg.delta; continue
        if elig is not None:
            if len(elig) <= cfg.B: pos = elig
            else:
                key = prio_key(pool[elig], s); pos = elig[np.argpartition(key, cfg.B - 1)[:cfg.B]]
        elif N <= cfg.B:   pos = np.arange(N)
        elif proto.order == "FIFO": pos = np.arange(cfg.B)
        elif proto.order == "WFQ":  pos = wfq_pos()
        else:
            key = prio_key(pool, s)
            if proto.reserve:                                 # Gold stays absolute; r slots go to the oldest Bronze tx
                tr_ = tier[pool]; rr = min(cfg.reserve, max(0, cfg.B - int((tr_ == 0).sum())))
                key[np.flatnonzero(tr_ == 2)[:rr]] = -1e18
            pos = np.argpartition(key, cfg.B - 1)[:cfg.B]
        sel = pool[pos]; nsel = len(sel)
        blk_s[k] = s; bsel = sel[tier[sel] == 2]
        if len(bsel): wait_blk[bsel] = k - np.searchsorted(blk_s[:k + 1], t[bsel], side="left")
        t_sort = cfg.alpha_sort_ns * 1e-9 * N * math.log2(N) if (sorts and N > 1) else 0.0
        t_cons = net["t_cons"][k] + nsel * cfg.c_ver_ms * 1e-3 + t_sort + (nsel * cfg.c_sc_ms * 1e-3 if proto.coupled else 0.0)
        vc = cfg.t_viewchange_s if net["vc"][k] else 0.0
        status[sel] = 1; commit_t[sel] = s + t_cons + vc
        keepm = np.ones(N, bool); keepm[pos] = False; pool = pool[keepm]
        cpu_ms = nsel * (cfg.c_ver_ms + cfg.c_sc_ms) + 3 * cfg.V * cfg.c_msg_ms
        if logic or use_trust: cpu_ms += n_arr_blk * cfg.c_logic_ms
        cpu_ms += t_sort * 1e3
        if proto.order == "EIP1559":                      # base-fee update after the block: +/- bf_step at a completely full / empty block
            g_star = cfg.bf_target * cfg.B
            bf = max(cfg.bf_min, bf * (1.0 + cfg.bf_step * (nsel - g_star) / g_star)); bf_sum += bf; bf_max = max(bf_max, bf); bf_n += 1
        energy_mJ += Pdyn * cpu_ms; n_blocks += 1; n_arr_blk = 0
        s += max(cfg.delta, t_cons) + vc; k += 1
    return dict(status=status, commit_t=commit_t, energy_mJ=energy_mJ, n_blocks=n_blocks, first_iso=first_iso, n_iso=n_iso,
                pend=len(pool), ts=ts, T=T, wait_blk=wait_blk, bf_mean=(bf_sum / bf_n if bf_n else float("nan")), bf_max=(bf_max if bf_n else float("nan")))
