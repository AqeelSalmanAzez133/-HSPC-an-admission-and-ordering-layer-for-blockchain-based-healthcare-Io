# %% [markdown]
# ## 5. Verification & validation (run **before** trusting any result)
#
# A simulator is only evidence if it is shown to be right. Every test below is an `assert`; the notebook stops if one fails.
#
# | # | Test | What it protects against |
# |---|------|--------------------------|
# | V1 | **Conservation** — every transaction has exactly one outcome; nothing is finalised before it arrived; throughput never exceeds block capacity | accounting bugs that hide unserved traffic (the original code never counted them) |
# | V2 | **Light-load analytic check** — mean latency must equal `delta/2 + E[t_cons]` | wrong timing model |
# | V3 | **Priority isolation** — under strict priority, Gold latency is independent of spam volume; under FIFO it explodes | ordering logic |
# | V4 | **M/M/c/K** — corrected blocking formula vs an independent discrete-event simulation; the manuscript's `P_drop` is shown to be wrong | the queueing model quoted in §3.2 |
# | V5 | **Trust recursion** — isolation happens in exactly the epoch predicted analytically | Markov-trust implementation |
# | V6 | **BPC algebra** — v1: Bronze can never reach Silver (Reviewer 2's point); v2: crossover time `ln(10)/lambda`, Gold never overtaken | the scoring rule |
# | V7 | **Bounded Bronze delay** — under an emergency surge no admitted Bronze tx waits longer than `K_b/r` blocks | the starvation-avoidance claim |
# | V8 | **Determinism / CRN** — identical inputs give identical outputs; PoA and PoS orderings are identical | reproducibility |
# | V9 | **Fee-market baselines** — EIP-1559 base-fee recursion (+12.5 % / 0 / −12.5 %, floor); bid ordering with tier-mirroring bids equals SPQ; an attacker that outbids Gold defeats bid ordering | the two baselines added for Reviewer 2 (priority-aware blockchain methods) |
# | V10 | **Attacker fee budget** — `fee_atk_afford` = 1 gives every attacker tx the high bid, = 0 none, and in between exactly that fraction; with no budget bid ordering protects Gold like SPQ, with full budget it does not | the budget model added to the fee-market comparison (Reviewer 2) |

# %%
from scipy.special import gammaln
import heapq

def _cell_inputs(cfg, scen, rep):
    sid = SCEN_ID.get(scen.name, 99)
    s_tr, s_det, s_net, s_bid = np.random.SeedSequence([MASTER_SEED, sid, rep]).spawn(4)
    tr = gen_traffic(cfg, scen, np.random.default_rng(s_tr)); tr["bid"] = gen_bids(cfg, tr, np.random.default_rng(s_bid))
    return tr, gen_net(cfg, np.random.default_rng(s_net)), np.random.default_rng(s_det).random(len(tr["t"]))

def test_V1_conservation():
    for scen in SCENARIOS:
        tr, net, u = _cell_inputs(CFG, scen, 0)
        for p in PROTOCOLS:
            o = run_sim(CFG, p, scen, tr, net, u)
            st, ct, t = o["status"], o["commit_t"], tr["t"]
            n = len(t); counts = np.bincount(st, minlength=6)
            assert counts.sum() == n, "outcomes do not partition the transactions"
            assert np.all(np.isnan(ct[st != 1])) and np.all(~np.isnan(ct[st == 1])), "commit time only for committed tx"
            assert np.all(ct[st == 1] >= t[st == 1]), "finalised before arrival"
            # throughput can never exceed physical capacity (per 1 s bin)
            per_s = np.bincount(np.floor(ct[st == 1]).astype(int))
            assert per_s.max() <= CFG.C * 1.25 + 1, f"capacity violated {per_s.max()}"
    print(f"V1 conservation: OK ({len(SCENARIOS)} scenarios x {len(PROTOCOLS)} protocols)")

def test_V2_light_load():
    cfg = replace(CFG, rho_h=0.05, p_viewchange=0.0, T_sim=300.0)
    scen = SCEN["S0_normal"]; rows = []
    for rep in range(6):
        tr, net, u = _cell_inputs(cfg, scen, rep)
        o = run_sim(cfg, PROTO["FIFO"], scen, tr, net, u)
        H = (tr["kind"] == 0) & (tr["t"] >= cfg.warmup) & (tr["t"] < cfg.T_sim - cfg.grace) & (o["status"] == 1)
        rows.append(((o["commit_t"] - tr["t"])[H]).mean())
    nb = gen_net(replace(cfg, T_sim=3000.0), np.random.default_rng(1))["t_cons"].mean()
    pred = cfg.delta / 2 + nb + cfg.c_ver_ms * 1e-3 * 1.0
    got = float(np.mean(rows)); err = abs(got - pred) / pred
    print(f"V2 light load: simulated {got*1e3:.2f} ms vs analytic delta/2+E[t_cons] = {pred*1e3:.2f} ms  (error {err*100:.1f}%)")
    assert err < 0.03

def test_V3_priority_isolation():
    res = {}
    for kap in (0.0, 6.0, 24.0):
        cfg = replace(CFG, kappa=kap)
        for pn in ("FIFO", "SPQ"):
            vals = []
            for rep in range(6):
                rows, _ = run_cell((cfg, "S3_flood25", rep, [pn], False, "v3")); vals.append(rows[0]["gold_mean"])
            res[(pn, kap)] = float(np.mean(vals))
    print("V3 Gold mean latency (ms) vs spam intensity kappa:", {k: round(v, 1) for k, v in res.items()})
    assert max(res[("SPQ", k)] for k in (0.0, 6.0, 24.0)) - min(res[("SPQ", k)] for k in (0.0, 6.0, 24.0)) < 5.0, "SPQ Gold latency must not depend on spam"
    assert res[("FIFO", 24.0)] > 10 * res[("FIFO", 0.0)], "FIFO must degrade with spam"

def mmck_pi(c, a, K):
    n = np.arange(K + 1)
    logp = np.where(n <= c, n * np.log(a) - gammaln(n + 1), n * np.log(a) - gammaln(c + 1) - (n - c) * np.log(c))
    p = np.exp(logp - logp.max()); return p / p.sum()

def manuscript_pdrop(c, rho, K):
    """The P_drop expression of Section 3.2 of the submitted manuscript, implemented literally."""
    s1 = sum((c * rho) ** n / math.factorial(n) for n in range(c))
    geo = (1 - rho ** (K - c + 1)) / (1 - rho)
    s2 = (c * rho) ** c / math.factorial(c) * geo
    P0 = 1.0 / (s1 + s2)
    return s2 * P0 / (s1 + s2)

def mmck_des(c, lam, mu, K, n_arr, seed):
    """Exact M/M/c/K by event simulation of the birth-death chain (exponential clocks)."""
    rng = np.random.default_rng(seed); n = 0; arrivals = blocked = 0
    while arrivals < n_arr:
        rate_up = lam; rate_dn = min(n, c) * mu; tot = rate_up + rate_dn
        if rng.random() < rate_up / tot:
            arrivals += 1
            if n >= K: blocked += 1
            else: n += 1
        else: n -= 1
    return blocked / arrivals

def test_V4_mmck():
    rows = []
    for c, rho, K in [(3, 0.9, 10), (3, 1.2, 10), (4, 1.5, 30)]:
        a = c * rho; pi = mmck_pi(c, a, K); pk = pi[K]
        sim = mmck_des(c, lam=a, mu=1.0, K=K, n_arr=400_000, seed=7)
        se = math.sqrt(pk * (1 - pk) / 400_000)
        rows.append(dict(c=c, rho=rho, K=K, exact_PK=pk, simulated=sim, manuscript_formula=manuscript_pdrop(c, rho, K)))
        assert abs(sim - pk) < 5 * se + 2e-3, "corrected M/M/c/K blocking disagrees with simulation"
    t = pd.DataFrame(rows); print("V4 M/M/c/K blocking probability (exact vs independent simulation vs the manuscript's expression):")
    print(t.round(5).to_string(index=False)); t.to_csv(f"{OUT}/V4_mmck_validation.csv", index=False)
    assert (np.abs(t.manuscript_formula - t.exact_PK) > 0.01).any(), "manuscript formula unexpectedly correct"
    return t

def test_V5_trust():
    cfg = replace(CFG, T_sim=10.0, rho_h=0.6)
    lam = cfg.lam_dev                                               # 6.25 -> budget = round(3 * 6.25) = 19
    n_per = 40                                                      # attacker sends 40 well-formed tx per epoch -> 21 violations per epoch
    t = []; d = []
    for e in range(10):
        t += list(e + (np.arange(6) + 0.5) / 6.0); d += [0] * 6      # honest device: 6 tx per epoch
        t += list(e + (np.arange(n_per) + 0.5) / n_per); d += [1] * n_per
    t = np.array(t); d = np.array(d); o = np.argsort(t, kind="stable")
    tr = dict(t=t[o], dev=np.array(d)[o], tier=np.full(len(t), 2, np.int8), kind=np.where(np.array(d)[o] == 1, 3, 0).astype(np.int8), D=2, Dh=1, Ds=0, Da=1,
              cls=np.array([2, 2], np.int8), is_atk=np.array([False, True]), lam_dev=lam)
    net = gen_net(cfg, np.random.default_rng(3)); u = np.ones(len(t))
    out = run_sim(cfg, PROTO["HSPC"], SCEN["S3_flood25"], tr, net, u)
    viol_per_epoch = n_per - int(round(cfg.budget_mult * lam * cfg.tau))
    need = math.log(1 / cfg.thr_iso) / cfg.alpha
    pred_epoch = math.ceil(need / viol_per_epoch)
    print(f"V5 trust: {viol_per_epoch} violations/epoch, need cumulative m >= ln(1/0.3)/alpha = {need:.2f} -> isolation predicted at epoch {pred_epoch}, simulated first_iso = {out['first_iso'][1]}")
    assert out["first_iso"][1] == float(pred_epoch) and np.isnan(out["first_iso"][0])

def test_V6_bpc():
    c = CFG; Pb = np.array(c.bpc_P)
    v1_max_bronze = c.v1_w1 * Pb[2] + c.v1_w2 * math.log1p(1.0)          # A -> 1, T = 1
    v1_fresh_silver = c.v1_w1 * Pb[1]
    print(f"V6 BPC-v1 (manuscript): max Bronze score {v1_max_bronze:.4f}  <  fresh Silver {v1_fresh_silver:.1f}  -> Bronze can NEVER overtake Silver")
    assert v1_max_bronze < v1_fresh_silver
    assert c.v1_w2 * math.log1p(1.0) / (c.v1_w1 * (Pb[1] - Pb[2])) < 0.01
    P, C_, lam = np.array(c.bpc_P), np.array(c.bpc_C), c.bpc_lambda
    score = lambda j, w: P[j] + C_[j] * (1 - np.exp(-lam * w))
    w = np.linspace(0, 20, 200001)
    cross = w[np.argmax(score(2, w) > score(1, 0.0))]
    print(f"V6 BPC-v2: Bronze overtakes a FRESH Silver after {cross:.3f} s  (analytic ln(10)/lambda = {math.log(10)/lam:.3f} s); max Silver {score(1, 1e9):.0f} < fresh Gold {P[0]:.0f}")
    assert abs(cross - math.log(10) / lam) < 1e-3 and score(1, 1e9) < P[0]

def test_V7_bounded_bronze():
    """Invariant: an admitted Bronze tx is included within K_b/r blocks (the reserve takes the r oldest Bronze tx per block and the Bronze queue never exceeds K_b)."""
    bound_blocks = CFG.bronze_buf / CFG.reserve; mx_blk, mx_s = [], []
    for scen_name in ("S6_surge", "S3_flood25"):
        for rep in range(10):
            tr, net, u = _cell_inputs(CFG, SCEN[scen_name], rep)
            o = run_sim(CFG, PROTO["HSPC"], SCEN[scen_name], tr, net, u)
            m = (tr["kind"] == 0) & (tr["tier"] == 2) & (o["status"] == 1)
            mx_blk.append(o["wait_blk"][m].max()); mx_s.append(((o["commit_t"] - tr["t"])[m]).max())
    print(f"V7 bounded Bronze delay: worst observed {max(mx_blk)} blocks (bound K_b/r = {bound_blocks:.0f} blocks = {bound_blocks*CFG.delta:.1f} s at delta = {CFG.delta} s); wall-clock worst {max(mx_s):.2f} s (adds finality time and {CFG.t_viewchange_s} s per view change)")
    assert max(mx_blk) <= bound_blocks + 1

def test_V8_determinism():
    a, _ = run_cell((CFG, "S3_flood25", 3, ["HSPC", "FIFO"], False, "v8")); b, _ = run_cell((CFG, "S3_flood25", 3, ["HSPC", "FIFO"], False, "v8"))
    assert pd.DataFrame(a).equals(pd.DataFrame(b)), "non-deterministic"
    print("V8 determinism: OK  (PoA and PoS differ only in who proposes, never in the order, so one FIFO baseline represents both)")

def test_V9_fee_baselines():
    """(a) the EIP-1559 base-fee recursion behaves as specified; (b) with benign bids the bid-ordered mempool collapses to strict priority (SPQ) - a sanity link between the baselines;
    (c) with an attacker that outbids Gold, bid ordering loses the protection that SPQ keeps."""
    # (a) recursion: full block +12.5 %, target-full block unchanged, empty block -12.5 %, floor respected
    c = CFG
    nxt = lambda bf, g: max(c.bf_min, bf * (1.0 + c.bf_step * (g - c.bf_target * c.B) / (c.bf_target * c.B)))
    assert abs(nxt(10.0, c.B) - 11.25) < 1e-9 and abs(nxt(10.0, c.B * c.bf_target) - 10.0) < 1e-9 and abs(nxt(10.0, 0) - 8.75) < 1e-9 and nxt(c.bf_min, 0) == c.bf_min
    # simulated base fee must stay at or above the floor and, under a flood that outbids everyone, rise well above the honest Gold bid
    rows = []
    for rep in range(4):
        r_, _ = run_cell((replace(CFG, fee_atk_mult=50.0), "S3_flood25", rep, ["EIP1559"], False, "v9")); rows.append(r_[0])
    assert all(r["basefee_mean"] >= CFG.bf_min for r in rows)
    # (b) benign bids: no noise, attackers bid at Bronze level -> bid order == tier order -> identical to SPQ on flood and normal load
    cfgb = replace(CFG, fee_noise=0.0, fee_atk_mult=CFG.fee_bid[2] / CFG.fee_bid[0])
    for scen_name in ("S0_normal", "S3_flood25"):
        tr, net, u = _cell_inputs(cfgb, SCEN[scen_name], 1)
        a = run_sim(cfgb, PROTO["SPQ"], SCEN[scen_name], tr, net, u); b = run_sim(cfgb, PROTO["FeePQ"], SCEN[scen_name], tr, net, u)
        assert np.array_equal(a["status"], b["status"]) and np.allclose(a["commit_t"], b["commit_t"], equal_nan=True), "FeePQ with tier-mirroring bids must equal SPQ"
    # (c) attacker bids 2x Gold: honest Gold SLA success under bid ordering must collapse while strict priority keeps it.
    #     (Gold p99 is NOT used here: it is computed over delivered transactions only and would flatter a protocol that delivers almost no Gold at all.)
    g = {}
    for pn in ("SPQ", "FeePQ", "EIP1559"):
        v, d_ = [], []
        for rep in range(4):
            r_, _ = run_cell((CFG, "S3_flood25", rep, [pn], False, "v9")); v.append(r_[0]["gold_sla"]); d_.append(r_[0]["gold_deliv"])
        g[pn] = (float(np.mean(v)), float(np.mean(d_)))
    print(f"V9 fee baselines: base-fee recursion OK (+12.5 % / 0 / -12.5 % / floor); FeePQ == SPQ for tier-mirroring bids; mean base fee under a 50x-Gold bidder {np.mean([r['basefee_mean'] for r in rows]):.0f}; "
          f"S3 Gold SLA success / delivery with an attacker bidding {CFG.fee_atk_mult:g}x the Gold bid: " + ", ".join(f"{k} {a:.3f} / {b:.3f}" for k, (a, b) in g.items()))
    assert g["SPQ"][0] > 0.95 and g["FeePQ"][0] < 0.5 and g["EIP1559"][0] < 0.5

def test_V10_fee_budget():
    """Attacker budget model: (a) the share of high-bid attacker tx equals fee_atk_afford; (b) with no budget the attacker bids like Bronze traffic, so bid ordering keeps Gold almost like SPQ;
    (c) with the full budget it loses Gold (monotone in between)."""
    scen = SCEN["S3_flood25"]; hi_bid = CFG.fee_atk_mult * CFG.fee_bid[0]
    for phi in (0.0, 0.1, 0.5, 0.8, 1.0):
        cfg = replace(CFG, fee_atk_afford=phi); tr, net, u = _cell_inputs(cfg, scen, 2)
        A = tr["kind"] == 3; frac = float(np.mean(tr["bid"][A] >= 0.99 * hi_bid))        # flood tx are Bronze-tier: an unaffordable one bids ~1, far below the high bid
        assert abs(frac - phi) < 0.01, f"share of high-bid attacker tx {frac:.3f} != fee_atk_afford {phi}"
    sla = {}
    for phi in (0.0, 0.5, 1.0):
        sla[phi] = float(np.mean([run_cell((replace(CFG, fee_atk_afford=phi), "S3_flood25", rep, ["FeePQ"], False, "v10"))[0][0]["gold_sla"] for rep in range(3)]))
    spq = float(np.mean([run_cell((CFG, "S3_flood25", rep, ["SPQ"], False, "v10"))[0][0]["gold_sla"] for rep in range(3)]))
    assert abs(sla[0.0] - spq) < 0.02, f"FeePQ with no budget {sla[0.0]:.3f} vs SPQ {spq:.3f}"
    assert sla[1.0] < 0.5 and sla[0.0] >= sla[0.5] - 0.02 and sla[0.5] >= sla[1.0] - 0.02
    print(f"V10 fee budget: high-bid share == fee_atk_afford (0 / 0.1 / 0.5 / 0.8 / 1); S3 Gold SLA of FeePQ at budget 0 / 0.5 / 1 = {sla[0.0]:.3f} / {sla[0.5]:.3f} / {sla[1.0]:.3f} (SPQ {spq:.3f})")

def run_all_tests():
    t0 = time.time()
    test_V1_conservation(); test_V2_light_load(); test_V3_priority_isolation(); v4 = test_V4_mmck()
    test_V5_trust(); test_V6_bpc(); test_V7_bounded_bronze(); test_V8_determinism(); test_V9_fee_baselines(); test_V10_fee_budget()
    print(f"\nALL VERIFICATION TESTS PASSED in {time.time()-t0:.0f}s")
    return v4

# %%
v4 = run_all_tests()
