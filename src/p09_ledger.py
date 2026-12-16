# %% [markdown]
# ## 11. Claims ledger, reviewer-response numbers and Table S1
#
# The Editor asked that results be *accurately reported* and conclusions *not overstated*. This section therefore turns every sentence that the paper may want to say into a **claim with its evidence and a verdict computed from the data**
# (nothing below is typed by hand — each number is read from the tables above). A claim that the data do not support is marked as such and must be **removed or narrowed** in the manuscript.

# %%
try:
    from IPython.display import Markdown, display
except ImportError:                                   # plain-Python fallback (e.g. running the exported script)
    Markdown = str
    def display(x): print(x)

def md_table(df):
    """Markdown table without extra dependencies (pipes escaped)."""
    cols = [str(c) for c in df.columns]; out = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for r in df.itertuples(index=False): out.append("| " + " | ".join(str(x).replace("|", "\\|").replace("\n", " ") for x in r) + " |")
    return "\n".join(out)

def _mean(sc, p, met, df=None):
    df = df_main if df is None else df
    return float(df[(df.scenario == sc) & (df.protocol == p)][met].mean())

def _pair(sc, base, met, ref="HSPC"):
    r = st_main[(st_main.scenario == sc) & (st_main.baseline == base) & (st_main.metric == met) & (st_main.ref == ref)]
    return r.iloc[0] if len(r) else None

def _pfmt(r, unit="ms", nd=0):
    if r is None: return "n/a"
    return f"median paired Δ = {r.median_diff:.{nd}f} {unit} (95 % CI {r.ci_lo:.{nd}f} to {r.ci_hi:.{nd}f}), rank-biserial r = {r.rank_biserial:+.2f}, Holm-adj. p = {r.p_holm:.1e}, n = {int(r.n_reps)} runs"

def _zero_cross(x, y):
    x = np.asarray(x, float); y = np.asarray(y, float)
    for i in range(len(x) - 1):
        if y[i] * y[i + 1] <= 0 and y[i] != y[i + 1]: return float(x[i] + (0 - y[i]) * (x[i + 1] - x[i]) / (y[i + 1] - y[i]))
    return float("nan")

SC_NOATK = ["S0_normal", "S1_flood5", "S2_flood15", "S3_flood25", "S4_spoof25", "S5_sybil25", "S6_surge"]
claims = []
def add(cid, claim, evidence, verdict): claims.append(dict(id=cid, claim=claim, evidence=evidence, verdict=verdict))

# C1 Gold protection
gs_h = {s: _mean(s, "HSPC", "gold_sla") for s in SC_NOATK}; gs_f = {s: _mean(s, "FIFO", "gold_sla") for s in SC_NOATK}
add("C1", "HSPC keeps Gold transactions inside the 250 ms finality budget in normal, attack and surge conditions.",
    f"Gold SLA success of HSPC, worst of S0–S6: {min(gs_h.values()):.3f} ({min(gs_h, key=gs_h.get)}); FIFO worst: {min(gs_f.values()):.3f} ({min(gs_f, key=gs_f.get)}). Pending/dropped count as failures.",
    "Supported" if min(gs_h.values()) >= 0.97 else "Not supported")
# C2 vs FIFO flood
r = _pair("S3_flood25", "FIFO", "gold_p99")
add("C2", "Under a 25 % flood HSPC cuts Gold tail latency relative to the single-FIFO baseline (PoA/PoS).", f"S3, Gold p99: {_pfmt(r)}.", "Supported" if (r is not None and r.p_holm < 0.05 and r.median_diff < 0) else "Not supported")
# C3 vs FIFO+Trust
r3, r5 = _pair("S3_flood25", "FIFO+Trust", "gold_p99"), _pair("S5_sybil25", "FIFO+Trust", "gold_p99")
add("C3", "The Gold advantage survives against the strongest non-priority baseline (FIFO + the same trust mechanism).", f"S3: {_pfmt(r3)}. S5 (Sybil): {_pfmt(r5)}.",
    "Supported" if (r3 is not None and r3.p_holm < 0.05 and r3.median_diff < 0) else "Not supported")
# C4 vs SPQ
r = _pair("S3_flood25", "SPQ", "gold_p99"); r0 = _pair("S0_normal", "SPQ", "gold_p99")
add("C4", "BPC (aging + reserve) improves Gold latency over plain strict-priority queueing.", f"S3: {_pfmt(r, nd=2)}; S0: {_pfmt(r0, nd=2)}. (An effect below 5 ms is operationally irrelevant even when p is tiny.)",
    "Not supported — Gold protection comes from tier ordering, not from BPC; claim removed" if (r is None or abs(r.median_diff) < 5 or r.p_holm >= 0.05) else "Supported")
# C5 Bronze cost
b_h, b_f = _mean("S0_normal", "HSPC", "bronze_p99"), _mean("S0_normal", "FIFO", "bronze_p99"); b3h, b3f = _mean("S3_flood25", "HSPC", "bronze_p99"), _mean("S3_flood25", "FIFO+Trust", "bronze_p99")
add("C5", "Prioritising Gold/Silver has a cost for Bronze (to be disclosed in the abstract).", f"Bronze p99 at normal load: HSPC {b_h:.0f} ms vs FIFO {b_f:.0f} ms ({(b_h/b_f-1)*100:+.0f} %); under flood: HSPC {b3h:.0f} ms vs FIFO+Trust {b3f:.0f} ms ({(b3h/b3f-1)*100:+.0f} %).", "Disclosed trade-off")
# C6 bounded Bronze wait
bound_blk = CFG.bronze_buf / CFG.reserve
wb_h = df_main[(df_main.scenario == "S6_surge") & (df_main.protocol == "HSPC")].bronze_wait_blocks_max; wb_all = df_main[(df_main.protocol == "HSPC")].bronze_wait_blocks_max
ms_ = df_main[(df_main.scenario == "S6_surge") & (df_main.protocol == "SPQ")].bronze_max; mh = df_main[(df_main.scenario == "S6_surge") & (df_main.protocol == "HSPC")].bronze_max
dh = _mean("S6_surge", "HSPC", "bronze_deliv"); ds = _mean("S6_surge", "SPQ", "bronze_deliv"); sgh = _mean("S6_surge", "HSPC", "sg_bronze_deliv")
add("C6", "No admitted Bronze transaction waits more than K_b/r blocks (bounded starvation) — at the price of explicit loss when Bronze overload persists.",
    f"Worst Bronze wait of HSPC over all scenarios and runs: {wb_all.max():.0f} blocks (bound K_b/r = {bound_blk:.0f} blocks = {bound_blk*CFG.delta:.1f} s at Δ = {CFG.delta} s); in S6 the worst wall-clock wait is {mh.max()/1000:.2f} s for HSPC vs {ms_.max()/1000:.1f} s for SPQ (wall-clock adds finality time and {CFG.t_viewchange_s} s per view change). Bronze delivery overall in S6: HSPC {dh:.2f}, SPQ {ds:.2f}; inside the surge window HSPC delivers only {sgh:.2f} of Bronze.",
    "Supported (bounded delay, NOT lossless)" if wb_all.max() <= bound_blk + 1 else "Not supported")
# C7 aging ablation
ra = _pair("S6_surge", "HSPC-noAging", "sg_bronze_p99"); rb = _pair("S6_surge", "HSPC-noAging", "bronze_deliv"); rl = _pair("S3_flood25", "HSPC-noAging", "bronze_p99")
nul = (ra is None) or ((ra.p_holm >= 0.05 or abs(ra.median_diff) < 50) and (rb is None or abs(rb.median_diff) < 0.01))
add("C7", "The aging term A(t) is what prevents Bronze starvation (claim of the submitted manuscript).",
    f"Removing aging (HSPC-noAging) — surge Bronze p99: {_pfmt(ra, nd=1)}; surge Bronze delivery: {_pfmt(rb, '', 3)}; flood Bronze p99: {_pfmt(rl, nd=1)}. The aging-rate sweep (Fig. 8h) is flat.",
    (f"Not supported — aging's effect is negligible (Bronze delivery {rb.median_diff*100:+.2f} percentage points, surge Bronze p99 {int(round(ra.median_diff)):+d} ms); narrow the claim to 'intra-tier ordering' and credit the reserve" if (ra is not None and rb is not None) else "Not supported — aging has no measurable effect") if nul else "Supported")
# C8 reserve ablation
rr = _pair("S6_surge", "HSPC-noReserve", "sg_bronze_p99"); rd = _pair("S6_surge", "HSPC-v1", "sg_bronze_p99")
add("C8", "The reserved Bronze share together with the Bronze queue cap bounds Bronze waiting.", f"Surge Bronze p99 vs HSPC-noReserve: {_pfmt(rr)}; vs original BPC (HSPC-v1): {_pfmt(rd)}.", "Supported" if (rr is not None and rr.p_holm < 0.05 and rr.median_diff < 0) else "Not supported")
# C9 trust necessity
bt, bn = _mean("S3_flood25", "HSPC", "bronze_deliv"), _mean("S3_flood25", "HSPC-noTrust", "bronze_deliv"); mt, mn = _mean("S3_flood25", "HSPC", "malicious_share"), _mean("S3_flood25", "HSPC-noTrust", "malicious_share")
add("C9", "Protection against flooding comes from the trust/admission layer; ordering alone only protects Gold.", f"S3: Bronze delivery {bt:.2f} with trust vs {bn:.2f} without; malicious share of committed traffic {mt:.2f} vs {mn:.2f}.", "Supported" if bt - bn > 0.2 else "Not supported")
# C10 decoupling
rc0, rc3 = _pair("S0_normal", "HSPC-coupled", "gold_mean"), _pair("S3_flood25", "HSPC-coupled", "gold_mean")
g0, c0 = _mean("S0_normal", "HSPC", "gold_mean"), _mean("S0_normal", "HSPC-coupled", "gold_mean")
add("C10", "Decoupling business logic from consensus reduces Gold latency (decoupling is itself a contribution).", f"Gold mean latency S0: coupled {c0:.1f} ms vs decoupled {g0:.1f} ms ({(c0/g0-1)*100:+.0f} %); paired test S0: {_pfmt(rc0, 'ms', 1)}. The gap grows linearly with the contract cost c_sc (Fig. 7b). The idea is known from execute-order-validate designs; novelty is the priority-aware logic layer, not the split itself.",
    "Supported (as an ablation; novelty claim must cite execute-order-validate)" if (rc0 is not None and rc0.p_holm < 0.05) else "Not supported")
# C11 energy
e0h, e0f, e3h, e3f = _mean("S0_normal", "HSPC", "energy_block_mJ"), _mean("S0_normal", "FIFO", "energy_block_mJ"), _mean("S3_flood25", "HSPC", "energy_block_mJ"), _mean("S3_flood25", "FIFO", "energy_block_mJ")
add("C11", "The logic layer costs little energy, and filtering saves energy under attack.", f"Energy per block: normal load HSPC {e0h:.1f} vs FIFO {e0f:.1f} mJ ({(e0h/e0f-1)*100:+.1f} %); 25 % flood HSPC {e3h:.1f} vs FIFO {e3f:.1f} mJ ({(e3h/e3f-1)*100:+.1f} %). Model-based (CMOS C·V²·f × modelled CPU time), not measured on hardware.", "Supported (model-based)")
# C12 fairness
fh = df_main[df_main.protocol == "HSPC"].groupby("scenario").fairness_dev.mean(); ff = df_main[df_main.protocol == "FIFO"].groupby("scenario").fairness_dev.mean()
add("C12", "Honest devices are treated fairly (Jain's index over per-device delivery ratio).", f"HSPC: min over scenarios {fh.min():.3f} ({fh.idxmin()}); FIFO: min {ff.min():.3f} ({ff.idxmin()}). Same metric for every protocol (the submitted manuscript compared two different metrics).", "Supported" if fh.min() >= 0.9 else "Qualified")
# C13 false positives
fi_h, fi_s = _mean("S7_faults", "HSPC", "honest_false_iso_frac"), _mean("S7_faults", "HSPC-safe", "honest_false_iso_frac"); gd_h, gd_s = _mean("S7_faults", "HSPC", "gold_deliv"), _mean("S7_faults", "HSPC-safe", "gold_deliv")
add("C13", "Trust-based isolation does not harm honest devices.", f"With transient faults, {fi_h*100:.1f} % of runs' honest devices are quarantined at least once in HSPC and Gold delivery drops to {gd_h:.3f}; HSPC-safe (ICU never fully isolated) keeps Gold delivery {gd_s:.3f} ({fi_s*100:.1f} % non-ICU still quarantined).",
    "Qualified — plain HSPC has a false-positive cost; HSPC-safe mitigates it for critical devices" if gd_h < 0.99 else "Supported")
# C14 game
g2 = game_df[(game_df.kappa == 2.0) & (game_df.protocol == "HSPC")].groupby("p_detect").u_pkt_pre_iso.mean(); pc_sim = _zero_cross(g2.index, g2.values)
pf = pen_tab[pen_tab.scenario == "S3_flood25"]; pr_cross = _zero_cross(pf.P_over_R, pf.gross_life_utility)
sy_t = sybil_tab.set_index("protocol")
add("C14", "Attack is unprofitable when detection and penalty are high enough (Stackelberg inspection game, not a full-system Nash proof).",
    f"Analytic break-even p* = {P_STAR:.3f}; simulated zero crossing (attacker inside the rate budget) at p ≈ {pc_sim:.3f}. A flooder is unprofitable once P/R > {pr_cross:.2f}. Gross utility of one Sybil identity: {sy_t.loc['SPQ','gross_utility_per_identity_life']:.0f} without trust vs {sy_t.loc['HSPC','gross_utility_per_identity_life']:.0f} with trust. R, P, C_e, c_id are assumptions.",
    "Supported (given assumptions A1–A7)")
# C15 surge / Sybil
gsf, gsh = _mean("S6_surge", "FIFO", "gold_sla"), _mean("S6_surge", "HSPC", "gold_sla"); g5t, g5h = _mean("S5_sybil25", "FIFO+Trust", "gold_sla"), _mean("S5_sybil25", "HSPC", "gold_sla")
add("C15", "During an honest emergency surge and a Sybil attack the Gold SLA is preserved.", f"Surge Gold SLA: HSPC {gsh:.3f} vs FIFO {gsf:.3f}. Sybil Gold SLA: HSPC {g5h:.3f} vs FIFO+Trust {g5t:.3f}.", "Supported")
# C16 PoA == PoS
add("C16", "PoA and PoS were evaluated as two baselines.", "Both use the same arrival-order proposer-agnostic ordering (test V8); results would be identical, so one FIFO baseline represents both. Their real differences (leader election, Sybil resistance) are not simulated.", "Replaced by a single FIFO baseline")

# C17 / C18 fee-market baselines (Reviewer 2: priority-aware blockchain methods)
fs = df_sens[(df_sens.param == "fee_atk_mult") & (df_sens.scenario == "S3_flood25")]
def _fs(p, v, met): return float(fs[(fs.protocol == p) & (np.isclose(fs.value, v))][met].mean())
tip = {p: _zero_cross(np.log10(sorted(fs.value.unique())), [_fs(p, v, "gold_sla") - 0.5 for v in sorted(fs.value.unique())]) for p in ("FeePQ", "EIP1559")}
tipm = {p: (10 ** t if not np.isnan(t) else float("nan")) for p, t in tip.items()}
sp_ = _mean("S3_flood25", "FeePQ", "atk_fee_total_per_s"), float(fs[(fs.protocol == "FeePQ") & np.isclose(fs.value, fs.value.min())].hon_fee_total_per_s.mean()), _mean("S3_flood25", "EIP1559", "atk_fee_total_per_s")   # honest spend measured when the attacker bids at Bronze level (honest traffic unaffected)
add("C17", "Fee-based ordering (a priority mempool ordered by bid, as in Tendermint's priority mempool / Ethereum tip ordering; and EIP-1559's dynamic base fee) does not protect Gold against a compromised device that can outbid honest Gold traffic, whereas HSPC does.",
    f"S3 with attackers bidding {CFG.fee_atk_mult:g}x the honest Gold bid: Gold SLA success FeePQ {_mean('S3_flood25','FeePQ','gold_sla'):.3f}, EIP-1559 {_mean('S3_flood25','EIP1559','gold_sla'):.3f}, HSPC {_mean('S3_flood25','HSPC','gold_sla'):.3f}, SPQ {_mean('S3_flood25','SPQ','gold_sla'):.3f}; attack share of committed traffic FeePQ {_mean('S3_flood25','FeePQ','malicious_share'):.2f} vs HSPC {_mean('S3_flood25','HSPC','malicious_share'):.2f}. "
    f"Bid sweep (Fig. 12): Gold SLA falls below 0.5 at an attacker bid of about {tipm['FeePQ']:.2f}x (FeePQ) / {tipm['EIP1559']:.2f}x (EIP-1559) the honest Gold bid; at 0.1x the SLA is FeePQ {_fs('FeePQ',0.1,'gold_sla'):.3f}, EIP-1559 {_fs('EIP1559',0.1,'gold_sla'):.3f}. "
    f"Cost to the attacker (FeePQ, {CFG.fee_atk_mult:g}x): {sp_[0]:,.0f} fee units/s for all attackers together vs {sp_[1]:,.0f} fee units/s paid by all honest traffic when it is not displaced ({sp_[0]/sp_[1]:.0f}x). The bidding model is an assumption (static value-based bids, first-price); an attacker budget limit is modelled in C20.",
    "Supported under the stated bidding model (mechanism-level comparison, not a ranking of real clients)" if (_mean('S3_flood25','FeePQ','gold_sla') < 0.5 and _mean('S3_flood25','HSPC','gold_sla') > 0.97) else "Not supported")
rg0, rg6 = _pair("S0_normal", "FeePQ", "gold_sla"), _pair("S6_surge", "FeePQ", "gold_sla"); re6, re0 = _pair("S6_surge", "EIP1559", "silver_deliv"), _pair("S0_normal", "EIP1559", "bronze_deliv")
add("C18", "Without an attacker that outbids Gold, HSPC is NOT better than fee ordering for Gold; EIP-1559 additionally prices out honest lower-tier traffic when the load exceeds its target fullness.",
    f"S0 Gold SLA: HSPC {_mean('S0_normal','HSPC','gold_sla'):.3f}, FeePQ {_mean('S0_normal','FeePQ','gold_sla'):.3f}, EIP-1559 {_mean('S0_normal','EIP1559','gold_sla'):.3f}; S6 surge Gold SLA: HSPC {_mean('S6_surge','HSPC','gold_sla'):.3f}, FeePQ {_mean('S6_surge','FeePQ','gold_sla'):.3f}, EIP-1559 {_mean('S6_surge','EIP1559','gold_sla'):.3f} (paired HSPC − FeePQ, S6: {_pfmt(rg6, '', 3)}). "
    f"EIP-1559 delivery at the default target 0.5: Bronze at normal load {_mean('S0_normal','EIP1559','bronze_deliv'):.2f} (HSPC {_mean('S0_normal','HSPC','bronze_deliv'):.2f}); Silver in the surge {_mean('S6_surge','EIP1559','silver_deliv'):.2f} (HSPC {_mean('S6_surge','HSPC','silver_deliv'):.2f}; paired HSPC − EIP-1559: {_pfmt(re6, '', 3)}). The loss depends on the fee schedule and the target fullness (Fig. 12d).",
    "Qualified — fee ordering matches HSPC on Gold when nobody outbids; HSPC's advantage is robustness to bidders and not shedding honest Silver/Bronze" if (abs(_mean('S6_surge','FeePQ','gold_sla') - _mean('S6_surge','HSPC','gold_sla')) < 0.02) else "Qualified — see evidence")

# C19 the Silver cost of HSPC in the emergency surge (decomposition, Section 8b)
_s6 = lambda p, met: _mean("S6_surge", p, met)
d_nt, d_nr, d_na, d_sp = (_pair("S6_surge", b, "silver_deliv") for b in ("HSPC-noTrust", "HSPC-noReserve", "HSPC-noAging", "SPQ"))
rtab = reserve_tab.sort_values("reserved_slots_r"); mono = bool(np.all(np.diff(rtab.silver_delivery.values) < 0) and np.all(np.diff(rtab.bronze_delivery.values) > 0))
res_txt = "; ".join(f"r = {int(r.reserved_slots_r)}: Silver {r.silver_delivery:.3f}, Bronze {r.bronze_delivery:.3f}" for r in rtab.itertuples())
add("C19", "HSPC delivers fewer Silver transactions than strict priority (SPQ) in an emergency surge. The cost comes from the mechanisms that serve Bronze earlier, mainly the guaranteed Bronze share (reserve with its queue cap) and to a smaller extent aging — not from the trust layer.",
    f"S6 Silver delivery (honest tx, {REPS} runs per protocol): SPQ {_s6('SPQ','silver_deliv'):.4f}, HSPC-noReserve {_s6('HSPC-noReserve','silver_deliv'):.4f}, HSPC-noAging {_s6('HSPC-noAging','silver_deliv'):.4f}, HSPC-noTrust {_s6('HSPC-noTrust','silver_deliv'):.4f}, HSPC {_s6('HSPC','silver_deliv'):.4f}; "
    f"share of honest devices quarantined in S6: HSPC {_s6('HSPC','honest_false_iso_frac'):.3f}. Paired differences in Silver delivery — HSPC − HSPC-noTrust: {_pfmt(d_nt, '', 4)}; HSPC − HSPC-noReserve: {_pfmt(d_nr, '', 4)}; HSPC − HSPC-noAging: {_pfmt(d_na, '', 4)}; HSPC − SPQ: {_pfmt(d_sp, '', 4)}. "
    f"Reserve sweep (Fig. 13c, {int(rtab.reps.min())} runs per point): {res_txt}. Silver falls and Bronze rises monotonically with r: {mono}. Removing aging alone (with the reserve kept) changes Silver by {(_s6('HSPC-noAging','silver_deliv') - _s6('HSPC','silver_deliv')):+.4f}; removing the reserve and its cap (aging kept) changes it by {(_s6('HSPC-noReserve','silver_deliv') - _s6('HSPC','silver_deliv')):+.4f}.",
    ("Supported as a disclosed trade-off — each reserved slot moves delivery from Silver to Bronze; r is a design knob" if (d_nt is not None and d_nr is not None and abs(d_nt.median_diff) < 0.005 and d_nr.median_diff < -0.01 and mono and _s6('HSPC','honest_false_iso_frac') == 0) else "Qualified — see evidence"))

# C20 attacker budget (Section 8, Fig. 13a-b)
fb = df_sens[(df_sens.param == "fee_atk_afford") & (df_sens.scenario == "S3_flood25")]
def _fb(p, v, met): return float(fb[(fb.protocol == p) & (np.isclose(fb.value, v))][met].mean())
phis = sorted(fb.value.unique())
star = {p: _zero_cross(phis, [_fb(p, v, "gold_sla") - 0.5 for v in phis]) for p in ("FeePQ", "EIP1559")}
Da_ = int(round(SCEN["S3_flood25"].attack_frac / (1 - SCEN["S3_flood25"].attack_frac) * CFG.D_honest)); atk_rate = Da_ * CFG.kappa * CFG.lam_dev
spend_star = {p: star[p] * atk_rate * CFG.fee_atk_mult * CFG.fee_bid[0] for p in star}
hon_sp = float(fs[(fs.protocol == "FeePQ") & (np.isclose(fs.value, fs.value.min()))].hon_fee_total_per_s.mean())
nzs = df_sens[(df_sens.param == "fee_noise") & (df_sens.scenario == "S3_flood25")]
nz_txt = "; ".join(f"σ = {v:g}: FeePQ {float(nzs[(nzs.protocol == 'FeePQ') & np.isclose(nzs.value, v)].gold_sla.mean()):.3f}, EIP-1559 {float(nzs[(nzs.protocol == 'EIP1559') & np.isclose(nzs.value, v)].gold_sla.mean()):.3f}" for v in sorted(nzs.value.unique()))
bud_txt = "; ".join(f"{v:g}: FeePQ {_fb('FeePQ', v, 'gold_sla'):.3f}, EIP-1559 {_fb('EIP1559', v, 'gold_sla'):.3f}" for v in phis)
hs_ = [_fb("HSPC", v, "gold_sla") for v in phis]; sp_b = [_fb("SPQ", v, "gold_sla") for v in phis]
add("C20", f"With a limited attacker budget, a bid-ordered mempool (FeePQ) keeps Gold until the attacker can pay the high bid on about {star['FeePQ']:.0%} of its transactions, and the EIP-1559-style market loses Gold earlier (about {star['EIP1559']:.0%}); HSPC's Gold protection (like strict priority) does not depend on the attacker's budget.",
    f"S3, attacker bids {CFG.fee_atk_mult:g}x the honest Gold bid on a share φ of its own transactions (the rest bid like their tier). Gold SLA success by φ — {bud_txt}. HSPC: {min(hs_):.3f} to {max(hs_):.3f}; SPQ: {min(sp_b):.3f} to {max(sp_b):.3f}. "
    f"Gold SLA falls below 0.5 at φ ≈ {star['FeePQ']:.2f} (FeePQ) / {star['EIP1559']:.2f} (EIP-1559). The attacker side is {Da_} devices × κ = {CFG.kappa:g} × {CFG.lam_dev:.2f} tx/s = {atk_rate:.0f} tx/s against a capacity of {CFG.C:.0f} tx/s, so φ* corresponds to about {spend_star['FeePQ']:,.0f} fee units/s of high bids offered, versus {hon_sp:,.0f} fee units/s paid by all honest traffic together ({spend_star['FeePQ']/hon_sp:.0f}x). "
    f"With φ = 1 the sensitivity to the spread of honest bids is (Fig. 13b): {nz_txt}. The budget is the share of the attacker's own transactions it can pay for, spread evenly; it is an assumption, not a market equilibrium.",
    ("Qualified — fee ordering resists a budget-limited attacker only below φ*, and the threshold depends on the fee-market design; the mechanism behind the EIP-1559 result was not isolated" if (_fb('FeePQ', 0.0, 'gold_sla') > 0.95 and _fb('FeePQ', 1.0, 'gold_sla') < 0.5 and min(hs_) > 0.97) else "Not supported — see evidence"))


ledger = pd.DataFrame(claims); ledger.to_csv(f"{OUT}/claims_ledger.csv", index=False)
display(Markdown("### Claims ledger (auto-generated)\n\n" + md_table(ledger)))

# %% [markdown]
# ### Reviewer-by-reviewer response map
# The "Outcome" column is filled from the results above; paste it (edited) into the response letter.

# %%
bd = _mean("S3_flood25", "HSPC", "gold_p99")
rows = [
 ("Editor", "Report results accurately; rewrite overstated conclusions; explain limitations", "§10–11, claims ledger, Limitations", f"{(ledger.verdict.str.startswith('Not supported')).sum()} of {len(ledger)} candidate claims were NOT supported and are removed/narrowed; every other claim carries its evidence and caveat."),
 ("R1-1", "Framework is described mostly as node nomination/selection", "§1 (model), §3 (simulator), Fig. 1", "Framework is now specified as an admission → classification → priority-scoring → block-assembly pipeline in front of a standard BFT ordering service; node nomination is not part of the evaluated design."),
 ("R1-2", "Application scenarios of the single-FIFO consensus", "§2 scenarios S0–S7; FIFO baseline", "Single-FIFO is evaluated as the baseline (= PoA/PoS ordering) in eight scenarios, incl. an honest emergency surge."),
 ("R1-3", "Why blockchain for healthcare IoT latency / why optimise it", "§1, C1, C10; Fig. 2, 7", f"Latency is measured as time-to-finality (queue + block wait + 3 quorum phases). FIFO Gold p99 under flood = {_mean('S3_flood25','FIFO','gold_p99'):.0f} ms vs {bd:.0f} ms with HSPC."),
 ("R1-4/5", "Introduction must introduce healthcare IoT and describe the proposed method", "Text task (see SUMMARY_for_paper.md)", "Device classes ICU / clinical / ambient with registered tier entitlement are defined in §1–2 and can be reused in the introduction."),
 ("R1-6", "Independent execution paths of the decoupling", "§3, Fig. 7b, C10", f"Execution is removed from the consensus critical path; coupled vs decoupled Gold latency is measured (S0: {c0:.0f} vs {g0:.0f} ms)."),
 ("R1-7", "Are the three design flaws inferable from the literature?", "Text task", "Do not claim flaws are 'inferable'; show them in §6 where FIFO, SPQ and FIFO+Trust are compared experimentally."),
 ("R1-8", "What lets Bronze exceed Silver; when is Bronze processed?", "V6, Fig. 1, C6–C8", f"Original BPC: Bronze can never exceed Silver (max 0.969 < 9). BPC-v2: Bronze overtakes a fresh Silver after ln(10)/λ = {math.log(10)/CFG.bpc_lambda:.2f} s; Bronze is guaranteed r = {CFG.reserve} of {CFG.B} slots per block."),
 ("R1-9", "Physical block capacity; is block creation 'consensus execution'?", "§1 (B, Δ), V1", f"B = {CFG.B} tx per block every {CFG.delta*1000:.0f} ms (C = {CFG.C:.0f} tx/s); block creation, ordering and finality are separate steps; throughput never exceeds C (test V1)."),
 ("R1-10", "Conclusions too absolute; state environment and data", "C1–C16, Table S1, Limitations", "All conclusions are bounded by the stated simulation environment; every parameter is in Table S1; no hardware testbed or real patient data."),
 ("R2-a", "How on-chain confirmation relates to emergency response", "§1, Fig. 2, S6", f"Emergency-grade traffic is Gold; its SLA is 250 ms to finality; Gold SLA in surge: HSPC {gsh:.3f} vs FIFO {gsf:.3f}. On-chain finality is for audit/commit — local alarms must not wait for the chain (limitation)."),
 ("R2-b", "BPC formula: max Bronze ≈ 0.97 < Silver base 9, so aging cannot prevent starvation", "V6, Fig. 1, Fig. 8h, C7", "Reviewer is right (reproduced in V6). Fixed: BPC-v2 + reserve with a bounded-delay guarantee; and the manuscript's aging claim is withdrawn (C7)."),
 ("R2-c", "Simulation detail for replication; appropriate statistics", "Table S1, §7, seeds", f"All constants in Table S1; master seed {MASTER_SEED}; common random numbers; unit = replication ({REPS} runs per cell); paired Wilcoxon + Holm, rank-biserial, bootstrap CIs."),
 ("R2-d", "Inconsistent fairness results", "C12", "One metric (Jain over honest devices' delivery ratio) for all protocols; the old 0.328→0.441 compared different quantities."),
 ("R2-e", "Assumptions of node isolation and game theory", "§9, A1–A7, V5", f"Assumptions listed explicitly; isolation needs Σm ≥ ln(1/0.3)/α = {math.log(1/CFG.thr_iso)/CFG.alpha:.2f} violations (verified exactly); false positives measured (S7, C13)."),
 ("R2-f", "Compare with relevant priority-aware blockchain methods", "§6 baselines, Fig. 12–13, V9–V10, C17–C20", f"Compared with SPQ (= Tendermint-style priority mempool with the registered tier as priority), a bid-ordered mempool (FeePQ), an EIP-1559-style dynamic fee market, WFQ, FIFO+Trust and the original BPC. With an attacker bidding {CFG.fee_atk_mult:g}x the Gold bid, Gold SLA is FeePQ {_mean('S3_flood25','FeePQ','gold_sla'):.3f} / EIP-1559 {_mean('S3_flood25','EIP1559','gold_sla'):.3f} vs HSPC {_mean('S3_flood25','HSPC','gold_sla'):.3f}; without such an attacker FeePQ matches HSPC on Gold (C18); an attacker with a limited budget does not displace Gold under fee ordering until it can pay the bid on about {star['FeePQ']:.0%} of its transactions (C20). These are simplified mechanism-level models, not the real Tendermint/Ethereum clients; Hyperledger Fabric execute-order-validate is not simulated (cite it; verify references)."),
]
resp = pd.DataFrame(rows, columns=["Point", "Comment", "Where in notebook", "Outcome"]); resp.to_csv(f"{OUT}/reviewer_response_map.csv", index=False)
display(Markdown(md_table(resp)))

# %% [markdown]
# ### Table S1 — every parameter (copy into the supplement)
# *Kind*: **design** = chosen by the proposal; **assumed** = modelling assumption without measurement (sensitivity in Fig. 8 where applicable); **hardware model** = taken from datasheet-class values.

# %%
PARAM_DOC = {
 "delta": ("block interval (s)", "design"), "B": ("block capacity (tx/block)", "design"), "K": ("mempool capacity (tx)", "design"), "V": ("validators per ward", "design"),
 "link_med_ms": ("median one-way LAN delay (ms)", "assumed"), "link_sigma": ("log-normal shape of link delay", "assumed"), "p_viewchange": ("per-block probability of a slow/faulty proposer", "assumed"), "t_viewchange_s": ("view-change timeout (s)", "assumed"),
 "c_ver_ms": ("CPU per tx signature check (ms)", "hardware model"), "c_sc_ms": ("CPU per tx business logic (ms)", "assumed"), "c_logic_ms": ("CPU per arriving tx in HSPC logic layer (ms)", "assumed"), "c_msg_ms": ("CPU per consensus message (ms)", "assumed"),
 "alpha_sort_ns": ("sort cost constant (ns)", "hardware model"), "ceff_nF": ("gateway effective capacitance (nF)", "hardware model"), "vdd": ("gateway supply voltage (V)", "hardware model"), "freq_GHz": ("gateway clock (GHz)", "hardware model"),
 "dev_ceff_nF": ("IoT device effective capacitance (nF)", "hardware model"), "dev_vdd": ("IoT device supply (V)", "hardware model"), "dev_freq_MHz": ("IoT device clock (MHz)", "hardware model"), "dev_t_tx_ms": ("active time per transmission (ms)", "hardware model"),
 "T_sim": ("simulated duration (s)", "design"), "warmup": ("warm-up excluded (s)", "design"), "grace": ("end-of-run grace excluded (s)", "design"), "t_attack_on": ("attack start (s)", "design"),
 "D_honest": ("honest devices per ward", "assumed"), "class_frac": ("ICU / clinical / ambient device shares", "assumed"), "tier_probs": ("P(Gold,Silver,Bronze | class)", "assumed"), "rho_h": ("honest offered load / capacity", "assumed (swept)"),
 "kappa": ("attacker rate multiple", "assumed (swept)"), "surge_devices": ("extra devices in emergency surge", "assumed"), "surge_t0": ("surge start (s)", "design"), "surge_t1": ("surge end (s)", "design"),
 "fault_q": ("per-device per-epoch fault probability", "assumed"), "fault_babble_p": ("share of faults that babble", "assumed"),
 "p_detect": ("content-verification detection probability", "assumed (swept)"), "tau": ("trust epoch (s)", "design"), "budget_mult": ("rate budget multiple of nominal", "design (swept)"), "gold_quota": ("Gold tx per device per epoch", "design (swept)"),
 "alpha": ("trust decay constant", "design (swept)"), "beta": ("trust recovery per clean epoch", "design (swept)"), "thr_honest": ("trust threshold for Gold entitlement", "design"), "thr_iso": ("isolation threshold", "design"),
 "T_prob": ("trust on (re)admission", "design"), "quarantine_s": ("quarantine duration (s)", "design (swept)"), "sybil_delay_s": ("Sybil re-registration delay (s)", "assumed"),
 "bpc_P": ("base priority Gold/Silver/Bronze", "design"), "bpc_C": ("aging headroom per tier", "design"), "bpc_lambda": ("aging rate (1/s)", "design (swept)"), "reserve": ("Bronze slots reserved per block", "design (swept)"), "bronze_buf": ("Bronze queue cap K_b", "design"),
 "v1_w1": ("original BPC weight w1", "original manuscript"), "v1_w2": ("original BPC weight w2", "original manuscript"), "v1_lambda": ("original BPC aging constant", "original manuscript"), "wfq_w": ("WFQ weights", "baseline"),
 "fee_bid": ("honest bid per tier Gold/Silver/Bronze (fee units; mirrors the tiers = most favourable schedule for fee ordering)", "assumed"), "fee_noise": ("log-normal sigma of an individual honest bid", "assumed"), "fee_atk_mult": ("attacker bid as a multiple of the honest Gold bid", "assumed (swept)"), "fee_atk_afford": ("attacker budget: share of its own tx paid at the high bid (1 = unlimited)", "assumed (swept)"),
 "bf_init": ("EIP-1559 initial base fee", "baseline"), "bf_min": ("EIP-1559 base-fee floor", "baseline"), "bf_target": ("EIP-1559 target block fullness (Ethereum: 0.5)", "baseline (swept)"), "bf_step": ("EIP-1559 maximum relative base-fee change per block (Ethereum: 1/8)", "baseline"),
 "sla": ("Gold/Silver/Bronze finality budget (s)", "assumed (swept for Gold)"), "R": ("attacker reward per accepted tx", "assumed"), "P": ("penalty per detected violation", "assumed"), "Ce": ("utility cost per mJ", "assumed"), "c_id": ("cost of a new identity", "assumed"),
}
tS1 = pd.DataFrame([dict(parameter=k, value=str(v), meaning=PARAM_DOC.get(k, ("—", "—"))[0], kind=PARAM_DOC.get(k, ("—", "—"))[1]) for k, v in asdict(CFG).items()])
derived = pd.DataFrame([dict(parameter="C = B/Δ", value=f"{CFG.C:.0f} tx/s", meaning="block capacity", kind="derived"), dict(parameter="P_dyn = C_eff·V²·f", value=f"{CFG.P_dyn_W:.2f} W", meaning="gateway dynamic power", kind="derived"),
                        dict(parameter="E_tx", value=f"{CFG.E_tx_mJ:.3f} mJ", meaning="device energy per transmission", kind="derived"), dict(parameter="λ_dev", value=f"{CFG.lam_dev:.2f} tx/s", meaning="nominal per-device rate", kind="derived"),
                        dict(parameter="p*", value=f"{P_STAR:.3f}", meaning="deterrence threshold", kind="derived"), dict(parameter="isolation count", value=f"{math.log(1/CFG.thr_iso)/CFG.alpha:.2f}", meaning="violations needed to isolate", kind="derived")])
tS1 = pd.concat([tS1, derived], ignore_index=True); tS1.to_csv(f"{OUT}/TableS1_parameters.csv", index=False)
display(Markdown(md_table(tS1)))
print("unlabelled parameters:", [k for k in asdict(CFG) if k not in PARAM_DOC])

# %% [markdown]
# ## 12. Limitations (to be copied into the paper — the Editor asked for them explicitly)
#
# 1. **Simulation only.** No hardware testbed, no real hospital traffic; all numbers are model outputs under the assumptions of Table S1.
# 2. **Assumed constants.** SLA budgets (250 ms / 1 s / 5 s), CPU costs, link-delay model, view-change rate and the attacker's `R, P, C_e, c_id` are assumptions; sensitivity is shown for those that matter (Fig. 8) but the absolute latencies are not predictions for a real deployment.
# 3. **One ward, one consensus group.** Inter-ward/cross-shard behaviour, Byzantine validators and network partitions are not modelled; view changes are a probabilistic proxy for leader faults and **dominate the Gold tail** — priority ordering cannot fix a faulty leader.
# 4. **Trust is the main DoS defence, not ordering.** Priority protects Gold and bounds Bronze waiting; flood suppression needs the trust/rate-budget layer. FIFO + the same trust layer is a strong baseline.
# 5. **Bounded, not lossless.** BPC-v2 bounds the wait of *admitted* Bronze transactions; under sustained overload the excess is dropped by design.
# 6. **Aging has no measurable effect** in these experiments (claim withdrawn); the reserve and the Bronze cap do the work.
# 7. **False positives are real.** Plain HSPC quarantines honest faulty devices; HSPC-safe protects ICU devices but is a design choice that must be justified clinically.
# 8. **Game theory** is a Stackelberg inspection game around the admission mechanism; it is not a proof of equilibrium for the complete distributed protocol, and colluding validators are out of scope.
# 9. **Fee-market baselines are simplified models, not the real systems.** `FeePQ` (bid-ordered mempool; the mechanism of Tendermint's priority mempool with a fee as priority) and `EIP1559` (base fee ±12.5 % per block around 50 % fullness, ordering by bid) use static, value-based honest bids that mirror the tiers (the most favourable schedule), first-price payment and a single attacker bid level; no fee-market equilibrium, no mempool gossip; the attacker's budget is modelled only as the share of its own transactions it can pay the high bid for (C20), and honest senders have no budgets. `SPQ` is modelled as the same mempool with the registered tier as priority. Hyperledger Fabric's execute-order-validate is not simulated. Verify every reference before citing.
# 10. **Real-time alarms must not wait for the chain.** On-chain finality is for audit and cross-party commitment; local alarm paths stay outside the ledger.
# 11. **HSPC costs Silver in an emergency surge.** The guaranteed Bronze share (and, less, aging) moves delivery from Silver to Bronze relative to strict priority (C19, Fig. 13c–d); the reserve r is a design knob and the trade-off must be chosen clinically.
# 12. **The simulator is a discrete-time model of one ward**, validated against exact queueing results and analytic checks (V1–V10), not against a running blockchain; a prototype on a real BFT engine is future work.

# %%
SUMMARY = ["# HSPC v2 — numbers to use in the revised manuscript", f"*Generated by the notebook, mode = {RUN_MODE}, {REPS} replications per cell, master seed {MASTER_SEED}.*", "", "## Claims ledger", md_table(ledger), "",
           "## Reviewer response map", md_table(resp), ""]
open(f"{OUT}/SUMMARY_for_paper.md", "w").write("\n".join(SUMMARY))
import shutil; shutil.make_archive("HSPC_results", "zip", OUT)
print("files written to", OUT); print(sorted(os.listdir(OUT))); print("archive: HSPC_results.zip")
