# %% [markdown]
# ## 10. Figures
# One consistent, colour-blind-safe style (Okabe–Ito palette); error bars/bands are 95 % t-intervals over replications unless stated; every figure is saved at 300 dpi to `HSPC_results/figures/`.

# %%
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

FIG = f"{OUT}/figures"; os.makedirs(FIG, exist_ok=True)
mpl.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.7, "lines.linewidth": 1.4, "figure.dpi": 130,
                     "savefig.dpi": 300, "savefig.bbox": "tight", "font.family": "DejaVu Sans", "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.5})
PCOL = {"FIFO": "#8c8c8c", "FIFO+Trust": "#CC79A7", "SPQ": "#E69F00", "WFQ": "#B5A300", "HSPC-v1": "#D55E00", "HSPC-noTrust": "#7a5195",
        "HSPC-noAging": "#8c6bb1", "HSPC-noReserve": "#999933", "HSPC": "#0072B2", "HSPC-coupled": "#56B4E9", "HSPC-safe": "#009E73",
        "FeePQ": "#882255", "EIP1559": "#332288"}
PLAB = {"FIFO": "FIFO (PoA/PoS)", "HSPC": "HSPC (proposed)", "HSPC-v1": "HSPC with original BPC", "FeePQ": "FeePQ (bid priority)", "EIP1559": "EIP-1559 fee market"}
SHORT = {"S0_normal": "S0 normal", "S1_flood5": "S1 flood 5%", "S2_flood15": "S2 flood 15%", "S3_flood25": "S3 flood 25%", "S4_spoof25": "S4 spoof 25%",
         "S5_sybil25": "S5 Sybil 25%", "S6_surge": "S6 surge", "S7_faults": "S7 faults"}
lab = lambda p: PLAB.get(p, p)

def _panel(ax, s, y=1.06): ax.text(-0.14, y, s, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")
def _clean_log(ax, which="xy"):
    """readable tick labels on log axes (no overlapping minor labels)"""
    fm = mpl.ticker.FuncFormatter(lambda v, _: f"{v:g}")
    for w in which:
        a_ = ax.xaxis if w == "x" else ax.yaxis; a_.set_major_locator(mpl.ticker.LogLocator(base=10, subs=(1, 2, 5))); a_.set_major_formatter(fm); a_.set_minor_formatter(mpl.ticker.NullFormatter())
def _save(fig, name):
    path = f"{FIG}/{name}.png"; fig.savefig(path); plt.show(); plt.close(fig); print("saved", path)

def _ci(v):
    v = np.asarray(v, float); v = v[~np.isnan(v)]; n = len(v)
    if n < 2: return (v.mean() if n else np.nan), 0.0
    return v.mean(), stats.t.ppf(0.975, n - 1) * v.std(ddof=1) / math.sqrt(n)

# ---------------------------------------------------------------- Fig 1  BPC analytic
# Methods: 1. v1 = manuscript formula 0.9*P_tier + 0.1*A(t)*ln(1+T) with A=1-exp(-0.005 t), T=1 (best case for Bronze); 2. v2 = P_tier + C_tier*(1-exp(-lambda*wait)) with the notebook parameters;
# 3. both curves are exact closed forms (no simulation), so there is no uncertainty band.
def fig1_bpc(cfg=CFG):
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9))
    t = np.linspace(0, 2000, 400); A = 1 - np.exp(-cfg.v1_lambda * t); P = cfg.bpc_P
    for j, (nm, c) in enumerate(zip(["Gold", "Silver", "Bronze"], ["#E69F00", "#0072B2", "#D55E00"])):
        ax[0].plot(t, cfg.v1_w1 * P[j] + cfg.v1_w2 * A * math.log1p(1.0), color=c, label=nm)
    ax[0].set_yscale("log"); ax[0].set_xlabel("time in queue (s)"); ax[0].set_ylabel("BPC score (original formula)"); ax[0].set_title("Original BPC: tiers never mix")
    ax[0].annotate("max Bronze = 0.97\nfresh Silver = 9.0\n→ no crossing, ever", xy=(1100, 0.97), xytext=(500, 2.6), arrowprops=dict(arrowstyle="-", color="0.4"), fontsize=7)
    ax[0].legend(frameon=False, loc="center right"); _panel(ax[0], "a")
    w = np.linspace(0, 3, 400); lam = cfg.bpc_lambda; C = cfg.bpc_C
    for j, (nm, c) in enumerate(zip(["Gold", "Silver", "Bronze"], ["#E69F00", "#0072B2", "#D55E00"])):
        ax[1].plot(w, P[j] + C[j] * (1 - np.exp(-lam * w)), color=c, label=nm)
    ax[1].axhline(P[1], color="0.5", ls=":", lw=0.9); ax[1].text(2.95, P[1] + 2, "fresh Silver", ha="right", fontsize=7, color="0.35")
    tc = math.log(10) / lam; ax[1].axvline(tc, color="0.3", ls="--", lw=0.8); ax[1].plot([tc], [P[1]], "ko", ms=3.5)
    ax[1].text(tc + 0.08, 19, f"Bronze overtakes a fresh\nSilver after ln(10)/λ = {tc:.2f} s", fontsize=7)
    ax[1].set_yscale("log"); ax[1].set_xlabel("time in queue (s)"); ax[1].set_ylabel("BPC-v2 score"); ax[1].set_title("BPC-v2: bounded, tier-preserving aging")
    ax[1].text(2.95, 135, "Gold is never overtaken (Silver max 60 < 100)", ha="right", fontsize=7, color="0.35"); ax[1].set_ylim(0.8, 250); _panel(ax[1], "b")
    fig.tight_layout(); _save(fig, "Fig01_BPC_scoring")

# ---------------------------------------------------------------- Fig 2  Gold latency & SLA
# Methods: 1. per replication: p99 of Gold finality latency over honest Gold tx arriving after warm-up; 2. SLA success = committed within 250 ms divided by ALL Gold arrivals (pending/dropped count as failure);
# 3. bars = mean over replications, whiskers = 95 % t-interval.
def fig2_gold(ci):
    sc = ["S0_normal", "S1_flood5", "S3_flood25", "S4_spoof25", "S5_sybil25", "S6_surge"]; pr = ["FIFO", "FIFO+Trust", "SPQ", "FeePQ", "EIP1559", "HSPC", "HSPC-coupled"]
    fig, ax = plt.subplots(2, 1, figsize=(7.2, 5.1), sharex=True); n = len(pr); wd = 0.115
    for a, (met, yl) in zip(ax, [("gold_p99", "Gold p99 latency (ms)\n(delivered Gold tx only)"), ("gold_sla", "Gold SLA success\n(≤ 250 ms, all arrivals)")]):
        for k, p in enumerate(pr):
            m, lo, hi = [], [], []
            for s in sc:
                r = ci[(ci.scenario == s) & (ci.protocol == p) & (ci.metric == met)].iloc[0]; m.append(r["mean"]); lo.append(r["mean"] - r.ci_lo); hi.append(r.ci_hi - r["mean"])
            xk = np.arange(len(sc)) + (k - (n - 1) / 2) * wd
            a.bar(xk, m, wd * 0.92, yerr=[lo, hi], color=PCOL[p], error_kw=dict(lw=0.6, capsize=1.0), label=lab(p))
            if met == "gold_p99":                                    # p99 is computed over delivered transactions: flag bars where most Gold is NOT delivered
                for xi, mi, s in zip(xk, m, sc):
                    dv = ci[(ci.scenario == s) & (ci.protocol == p) & (ci.metric == "gold_deliv")].iloc[0]["mean"]
                    if dv < 0.95: a.text(xi, mi * 1.12, "†", ha="center", va="bottom", fontsize=8, color=PCOL[p])
        a.set_ylabel(yl)
    ax[0].set_yscale("log"); ax[0].axhline(CFG.sla[0] * 1000, color="k", ls="--", lw=0.8, label="SLA 250 ms")
    ax[1].set_ylim(0, 1.05); ax[1].set_xticks(range(len(sc))); ax[1].set_xticklabels([SHORT[s] for s in sc], rotation=0)
    ax[0].legend(ncol=4, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.40)); _panel(ax[0], "a"); _panel(ax[1], "b")
    fig.text(0.01, -0.012, "† fewer than 95 % of the Gold transactions were delivered: the p99 then describes only the few that got through (see panel b).", fontsize=6.5, color="0.3")
    fig.tight_layout(); _save(fig, "Fig02_Gold_latency_SLA")

# ---------------------------------------------------------------- Fig 3  heatmap
# Methods: 1. mean over replications of Gold SLA success (a), Silver delivery ratio (b) and Bronze delivery ratio (c) for every protocol x scenario;
# 2. delivery ratio = committed within the run + grace window / all honest arrivals of that tier; 3. no smoothing.
def fig3_heat(df):
    pr = ["FIFO", "FIFO+Trust", "SPQ", "WFQ", "FeePQ", "EIP1559", "HSPC-v1", "HSPC", "HSPC-safe"]; sc = list(SHORT)
    fig, ax = plt.subplots(1, 3, figsize=(7.6, 3.6), sharey=True)
    for a, (met, ttl) in zip(ax, [("gold_sla", "Gold SLA success"), ("silver_deliv", "Silver delivery"), ("bronze_deliv", "Bronze delivery")]):
        M_ = df.groupby(["protocol", "scenario"])[met].mean().unstack().loc[pr, sc]
        im = a.imshow(M_.values, vmin=0, vmax=1, cmap="viridis", aspect="auto"); a.grid(False)
        a.set_xticks(range(len(sc))); a.set_xticklabels([s.split("_")[0] for s in sc], rotation=90); a.set_title(ttl)
        for i in range(len(pr)):
            for j in range(len(sc)):
                v = M_.values[i, j]; a.text(j, i, f"{v:.2f}".replace("1.00", "1"), ha="center", va="center", fontsize=5.8, color="white" if v < 0.6 else "black")
    ax[0].set_yticks(range(len(pr))); ax[0].set_yticklabels([lab(p) for p in pr]); fig.tight_layout(); _save(fig, "Fig03_heatmap_SLA_delivery")

# ---------------------------------------------------------------- Fig 4  surge / starvation
# Methods: 1. one replication (rep 0, identical arrivals for every protocol); 2. honest Bronze tx arriving during the emergency surge window; 3. curve = share of those tx finalised within x seconds
#          (so the plateau is the delivery ratio and the remainder is explicit loss/pending); 4. right panel = mean over all replications +/- 95 % t-interval.
def fig4_surge(ts, df):
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw=dict(width_ratios=[1.35, 1]))
    for p in ["FIFO", "SPQ", "WFQ", "HSPC-noReserve", "HSPC"]:
        d = ts[("S6_surge", 0, p)]; m = (d["bronze_t"] >= CFG.surge_t0) & (d["bronze_t"] < CFG.surge_t1); lat = d["bronze_lat"][m]; ok = d["bronze_ok"][m].astype(bool) & ~np.isnan(lat)
        x = np.sort(lat[ok]); y = np.arange(1, len(x) + 1) / m.sum()
        ax[0].step(np.r_[0, x], np.r_[0, y], where="post", color=PCOL[p], lw=1.8 if p == "HSPC" else 1.2, label=lab(p))
    ax[0].axvline(CFG.sla[2], color="k", ls="--", lw=0.8); ax[0].text(CFG.sla[2] * 1.06, 0.46, "Bronze SLA 5 s", fontsize=7); ax[0].set_xscale("log"); ax[0].set_xlim(0.05, 40)
    ax[0].set_xlabel("Bronze finality latency during the surge (s)"); ax[0].set_ylabel("share of Bronze tx finalised"); ax[0].legend(frameon=False, loc="upper left"); _panel(ax[0], "a")
    pr = ["FIFO", "SPQ", "WFQ", "HSPC-noReserve", "HSPC"]; xs = np.arange(len(pr))
    mp = [_ci(df[(df.scenario == "S6_surge") & (df.protocol == p)].sg_bronze_p99.dropna() / 1000) for p in pr]
    ax[1].bar(xs, [m for m, _ in mp], yerr=[h for _, h in mp], color=[PCOL[p] for p in pr], error_kw=dict(lw=0.7, capsize=2)); ax[1].set_xticks(xs); ax[1].set_xticklabels([lab(p).replace(" (proposed)", "").replace("HSPC-", "HSPC\n-") for p in pr], fontsize=6.5)
    ax[1].set_ylabel("Bronze p99 wait in surge (s)"); ax[1].axhline(CFG.sla[2], color="k", ls="--", lw=0.8); _panel(ax[1], "b")
    fig.tight_layout(); _save(fig, "Fig04_surge_Bronze_bounded_wait")

# ---------------------------------------------------------------- Fig 5  trust dynamics
# Methods: 1. rep 0 of each scenario; 2. per 1-s epoch, mean trust of attacker devices and of honest devices, and the share of devices currently quarantined; 3. S7 compares false isolation of honest devices with and without the ICU protection.
def fig5_trust(ts):
    fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.6))
    for a, sc, ttl in [(ax[0], "S3_flood25", "Flood 25 %"), (ax[1], "S5_sybil25", "Sybil flood 25 %")]:
        d = ts[(sc, 0, "HSPC")]; t = np.array(d["ep_t"], float)
        a.plot(t, d["T_hon"], color="#0072B2", label="honest trust"); a.plot(t, d["T_atk"], color="#D55E00", label="attacker trust")
        fr = SCEN[sc].attack_frac; Da = max(1, int(round(fr * CFG.D_honest / (1 - fr))))
        a.plot(t, np.array(d["iso_atk"], float) / Da, color="#D55E00", ls=":", label="share of attackers quarantined"); a.axhline(CFG.thr_honest, color="0.6", lw=0.6); a.axhline(CFG.thr_iso, color="0.6", lw=0.6)
        a.set_ylim(-0.03, 1.05); a.set_xlabel("time (s)"); a.set_title(ttl)
    ax[0].set_ylabel("trust / share"); ax[0].legend(frameon=False, fontsize=6.3, loc="center right"); _panel(ax[0], "a"); _panel(ax[1], "b")
    for p in ["HSPC", "HSPC-safe"]:
        d = ts[("S7_faults", 0, p)]; ax[2].plot(np.array(d["ep_t"], float), d["iso_hon"], color=PCOL[p], label=lab(p))
    ax[2].set_xlabel("time (s)"); ax[2].set_title("Honest faults (S7)"); ax[2].set_ylabel("honest devices quarantined (count)"); ax[2].legend(frameon=False); _panel(ax[2], "c")
    fig.tight_layout(); _save(fig, "Fig05_trust_dynamics")

# ---------------------------------------------------------------- Fig 6  game theory
# Methods: 1. a: forged-Gold attacker staying inside the rate budget (kappa=2), p_detect swept; points = simulated pre-isolation utility per packet (mean +/- 95 % CI), line = closed form R(1-p)-P p-Ce*E_tx;
#          2. b: the same simulated attacker behaviour re-priced for different penalty-to-reward ratios P/R; 3. c: attacker utility per second as its sending rate multiple kappa grows.
def fig6_game(game, pen, dfs):
    fig, ax = plt.subplots(1, 3, figsize=(7.5, 2.7))
    g = game[(game.kappa == 2.0)]
    for p, c, lbl in [("HSPC", "#0072B2", "with trust + penalty"), ("SPQ", "#E69F00", "ordering only (no penalty)")]:
        s = g[g.protocol == p].groupby("p_detect").u_pkt_pre_iso.apply(lambda v: _ci(v)); xs = np.array(list(s.index)); mu = np.array([a for a, b in s]); h = np.array([b for a, b in s])
        ax[0].errorbar(xs, mu, h, fmt="o", ms=3, color=c, lw=0.7, capsize=1.5)
        an = g[g.protocol == p].groupby("p_detect").u_pkt_analytic.mean(); ax[0].plot(an.index, an.values, color=c, lw=0.9, alpha=0.7)
    ax[0].axhline(0, color="k", lw=0.7); ax[0].axvline(P_STAR, color="0.4", ls="--", lw=0.8); ax[0].text(P_STAR + 0.02, -45, f"p* = {P_STAR:.2f}", fontsize=7, color="0.3")
    ax[0].text(0.50, 8.2, "ordering only\n(no penalty)", color="#B87800", fontsize=6.8); ax[0].text(0.46, -13, "with trust\n+ penalty", color="#0072B2", fontsize=6.8)
    ax[0].set_xlabel("detection probability p"); ax[0].set_ylabel("attacker utility per packet"); _panel(ax[0], "a")
    for sc, c, ls in [("S3_flood25", "#0072B2", "-"), ("S5_sybil25", "#009E73", "--")]:
        q = pen[pen.scenario == sc]; ax[1].plot(q.P_over_R, q.gross_life_utility, color=c, ls=ls, marker="o", ms=3, label=SHORT[sc])
    ax[1].axhline(0, color="k", lw=0.7); ax[1].axvline(1, color="0.5", ls=":", lw=0.8); ax[1].set_xscale("symlog", linthresh=0.1); ax[1].set_xticks([0, 0.1, 0.5, 1, 2, 5, 10]); ax[1].set_xticklabels(["0", "0.1", "0.5", "1", "2", "5", "10"]); ax[1].set_xlabel("penalty / reward  (P / R)"); ax[1].set_ylabel("lifetime utility of one identity")
    ax[1].set_yscale("symlog", linthresh=100); ax[1].legend(frameon=False, fontsize=6.5); _panel(ax[1], "b")
    s = dfs[(dfs.param == "kappa") & (dfs.scenario == "S3_flood25")]
    for p, c_, lb_ in [("SPQ", "#E69F00", "ordering only (FIFO, SPQ)"), ("HSPC", "#0072B2", "with trust (FIFO+Trust, HSPC)")]:
        q = s[s.protocol == p].groupby("value").atk_utility_per_s.apply(lambda v: _ci(v)); ax[2].errorbar(q.index, [a for a, b in q], [b for a, b in q], color=c_, marker="o", ms=3, lw=1.1, capsize=1.2, label=lb_)
    ax[2].axhline(0, color="k", lw=0.7); ax[2].axvline(CFG.budget_mult, color="0.5", ls=":", lw=0.8); ax[2].text(CFG.budget_mult * 1.05, ax[2].get_ylim()[1] * 0.6, "rate\nbudget", fontsize=6.5, color="0.4")
    ax[2].set_yscale("symlog", linthresh=50); ax[2].set_xlabel("attacker rate multiple κ"); ax[2].set_ylabel("attacker utility per s per device"); ax[2].text(7.5, 110, "ordering only (FIFO, SPQ)", color="#B87800", fontsize=6.5); ax[2].text(6.5, 18, "with trust (FIFO+Trust, HSPC)", color="#0072B2", fontsize=6.5); _panel(ax[2], "c")
    fig.tight_layout(); _save(fig, "Fig06_game_theory")

# ---------------------------------------------------------------- Fig 7  energy & decoupling
# Methods: 1. a: energy per block (CMOS model, P_dyn = C_eff V^2 f times modelled CPU time per item) averaged over replications, bars +/- 95 % CI; 2. b: Gold mean latency as the smart-contract execution cost c_sc grows, decoupled vs execution inside consensus.
def fig7_energy(ci, dfs):
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7)); sc = ["S0_normal", "S3_flood25", "S4_spoof25", "S6_surge"]; wd = 0.26
    for k, p in enumerate(["FIFO", "FIFO+Trust", "HSPC"]):
        r = [ci[(ci.scenario == s) & (ci.protocol == p) & (ci.metric == "energy_block_mJ")].iloc[0] for s in sc]
        ax[0].bar(np.arange(len(sc)) + (k - 1) * wd, [x["mean"] for x in r], wd * 0.92, yerr=[x.ci_hi - x["mean"] for x in r], color=PCOL[p], error_kw=dict(lw=0.6, capsize=1.2), label=lab(p))
    ax[0].set_xticks(range(len(sc))); ax[0].set_xticklabels([SHORT[s] for s in sc], fontsize=6.8); ax[0].set_ylabel("energy per block (mJ)"); ax[0].set_ylim(0, 185); ax[0].legend(frameon=False, fontsize=6.5, ncol=3, loc="upper center"); _panel(ax[0], "a")
    s = dfs[(dfs.param == "c_sc_ms") & (dfs.scenario == "S3_flood25")]
    for p, c in [("HSPC", PCOL["HSPC"]), ("HSPC-coupled", "#D55E00")]:
        q = s[s.protocol == p].groupby("value").gold_mean.apply(lambda v: _ci(v)); ax[1].errorbar(q.index, [a for a, b in q], [b for a, b in q], color=c, marker="o", ms=3, capsize=1.2, label="decoupled (HSPC)" if p == "HSPC" else "execution inside consensus")
    ax[1].set_xscale("log"); _clean_log(ax[1], "x"); ax[1].set_xlabel("smart-contract cost per tx  c_sc (ms)"); ax[1].set_ylabel("Gold mean latency (ms)"); ax[1].legend(frameon=False, fontsize=6.5); _panel(ax[1], "b")
    fig.tight_layout(); _save(fig, "Fig07_energy_and_decoupling")

# ---------------------------------------------------------------- Fig 8  sensitivity
# Methods: 1. every panel varies ONE parameter and keeps the rest at Table S1 values; 2. all values of the parameter use identical random numbers; 3. lines = mean over replications, bands = 95 % t-interval.
def sens_panel(ax, dfs, param, scen, met, protos, xlabel, ylabel, logx=False, logy=False, title=None, scale=1.0, nobands=()):
    s = dfs[(dfs.param == param) & (dfs.scenario == scen)]
    for p in protos:
        q = s[s.protocol == p].groupby("value")[met].apply(lambda v: _ci(v)); x = np.array(q.index, float); m = np.array([a for a, b in q]) * scale; h = np.array([b for a, b in q]) * scale
        ax.plot(x, m, color=PCOL[p], marker="o", ms=2.5, label=lab(p)); 
        if p not in nobands: ax.fill_between(x, m - h, m + h, color=PCOL[p], alpha=0.14, lw=0)
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel); ax.set_title(title or SHORT[scen], fontsize=7.5)
    if logx: ax.set_xscale("log"); _clean_log(ax, "x")
    if logy: ax.set_yscale("log"); _clean_log(ax, "y")

def fig8_sens(dfs):
    fig, ax = plt.subplots(3, 3, figsize=(7.5, 7.0)); a = ax.ravel()
    sens_panel(a[0], dfs, "rho_h", "S0_normal", "gold_p99", ["FIFO", "HSPC", "HSPC-coupled"], "honest load ρ_h", "Gold p99 (ms)", logy=True)
    sens_panel(a[1], dfs, "kappa", "S3_flood25", "gold_p99", ["FIFO", "FIFO+Trust", "SPQ", "HSPC"], "attacker rate multiple κ", "Gold p99 (ms)", logy=True, nobands=("SPQ",))
    sens_panel(a[2], dfs, "V", "S0_normal", "gold_mean", ["FIFO", "HSPC"], "validators V", "Gold mean (ms)")
    sens_panel(a[3], dfs, "link_med_ms", "S0_normal", "gold_mean", ["FIFO", "HSPC"], "median link delay (ms)", "Gold mean (ms)", logx=True)
    sens_panel(a[4], dfs, "p_viewchange", "S3_flood25", "gold_p99", ["FIFO", "FIFO+Trust", "HSPC"], "view-change probability", "Gold p99 (ms)")
    sens_panel(a[5], dfs, "K", "S6_surge", "gold_deliv", ["FIFO", "HSPC"], "mempool size K", "Gold delivery ratio", logx=True)
    sens_panel(a[6], dfs, "alpha", "S7_faults", "gold_deliv", ["HSPC", "HSPC-safe"], "trust decay α", "Gold delivery ratio", logx=True)
    sens_panel(a[7], dfs, "bpc_lambda", "S6_surge", "sg_bronze_p99", ["HSPC-noReserve", "HSPC"], "BPC aging rate λ (1/s)", "Bronze p99 in surge (ms)", logx=True, logy=True)
    sens_panel(a[8], dfs, "reserve_r", "S6_surge", "sg_bronze_p99", ["HSPC"], "reserved slots per block r", "Bronze p99 in surge (ms)", logy=True)
    for i, ax_ in enumerate(a): _panel(ax_, "abcdefghi"[i])
    h = [Line2D([0], [0], color=PCOL[p], marker="o", ms=3, label=lab(p)) for p in ["FIFO", "FIFO+Trust", "SPQ", "HSPC", "HSPC-coupled", "HSPC-safe", "HSPC-noReserve"]]
    fig.legend(handles=h, ncol=7, frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.01), fontsize=6.5); fig.tight_layout(rect=(0, 0.03, 1, 1)); _save(fig, "Fig08_sensitivity")

# ---------------------------------------------------------------- Fig 9  ablation
# Methods: 1. each bar removes ONE component of HSPC (trust, aging, reserve, decoupling) or adds the ICU protection; 2. three scenarios, the metric each component is meant to protect; 3. mean over replications +/- 95 % t-interval.
def fig9_ablation(df):
    pr = ["HSPC-v1", "HSPC-noTrust", "HSPC-noAging", "HSPC-noReserve", "HSPC", "HSPC-coupled", "HSPC-safe"]
    spec = [("S3_flood25", "bronze_deliv", "Flood 25 %: Bronze delivery", False), ("S6_surge", "sg_bronze_p99", "Surge: Bronze p99 wait (s)", True), ("S7_faults", "gold_deliv", "Faults: Gold delivery", False), ("S3_flood25", "gold_mean", "Flood 25 %: Gold mean (ms)", False)]
    ABL = {p: "#bdbdbd" for p in pr}; ABL.update({"HSPC": PCOL["HSPC"], "HSPC-v1": PCOL["HSPC-v1"], "HSPC-coupled": PCOL["HSPC-coupled"], "HSPC-safe": PCOL["HSPC-safe"]})
    fig, ax = plt.subplots(1, 4, figsize=(7.6, 2.8), sharey=True); xs = np.arange(len(pr))
    for a, (sc, met, ttl, lg) in zip(ax, spec):
        mp = [_ci(df[(df.scenario == sc) & (df.protocol == p)][met]) for p in pr]
        sc_ = 1e-3 if lg else 1.0
        a.barh(xs, [m * sc_ for m, _ in mp], xerr=[h * sc_ for _, h in mp], color=[ABL[p] for p in pr], error_kw=dict(lw=0.6, capsize=1.5)); a.set_title(ttl, fontsize=7, pad=11); a.invert_yaxis()
    ax[2].set_xlim(0.9, 1.005)
    ax[0].set_yticks(xs); ax[0].set_yticklabels(pr)
    for i, a in enumerate(ax): _panel(a, "abcd"[i], y=1.14); a.xaxis.set_major_locator(mpl.ticker.MaxNLocator(3))
    fig.tight_layout(); _save(fig, "Fig09_ablation")

# ---------------------------------------------------------------- Fig 10  paired effect sizes
# Methods: 1. per scenario the paired (same random inputs) difference HSPC - baseline in Gold p99 (delivered Gold tx; the fee-market baselines are in Fig. 12 because their p99 is survivor-biased) is formed for each replication; 2. dots = median difference, bars = 95 % bootstrap interval over replications;
#          3. filled = Holm-adjusted Wilcoxon signed-rank p < 0.05 within the family of baselines; negative = HSPC faster.
def fig10_forest(st):
    sc = ["S0_normal", "S3_flood25", "S4_spoof25", "S5_sybil25", "S6_surge"]; bl = ["FIFO", "FIFO+Trust", "SPQ", "WFQ", "HSPC-v1"]
    d = st[(st.metric == "gold_p99") & st.scenario.isin(sc) & st.baseline.isin(bl)]
    fig, ax = plt.subplots(figsize=(7.0, 3.6)); y = 0; yt = []; yl = []
    for s in sc:
        for b in bl:
            r = d[(d.scenario == s) & (d.baseline == b)]
            if r.empty: continue
            r = r.iloc[0]; sig = r.p_holm < 0.05
            ax.plot([r.ci_lo, r.ci_hi], [y, y], color=PCOL[b], lw=1.3); ax.plot([r.median_diff], [y], "o", ms=4.5, color=PCOL[b], mfc=PCOL[b] if sig else "white")
            yt.append(y); yl.append(f"{SHORT[s].split(' ', 1)[0]} vs {lab(b)}"); y += 1
        y += 0.6
    ax.axvline(0, color="k", lw=0.8); ax.set_yticks(yt); ax.set_yticklabels(yl, fontsize=6.3); ax.invert_yaxis(); ax.set_xscale("symlog", linthresh=10)
    ax.set_xlabel("paired difference in Gold p99 latency, HSPC − baseline (ms; symlog)"); fig.tight_layout(); _save(fig, "Fig10_paired_effects_Gold_p99")

# ---------------------------------------------------------------- Fig 11  validation
# Methods: 1. a: blocking probability of M/M/c/K from the exact birth-death solution, an independent event simulation and the expression printed in the manuscript;
#          2. b: Gold mean latency vs attacker intensity for FIFO and strict priority (priority-isolation test).
def fig11_validation(v4, dfs):
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7)); x = np.arange(len(v4)); wd = 0.26
    ax[0].bar(x - wd, v4.exact_PK, wd * 0.92, color="#0072B2", label="exact"); ax[0].bar(x, v4.simulated, wd * 0.92, color="#56B4E9", label="simulation"); ax[0].bar(x + wd, v4.manuscript_formula.clip(lower=1e-4), wd * 0.92, color="#D55E00", label="manuscript formula")
    for xi, v_ in zip(x, v4.manuscript_formula):
        if v_ < 1e-4: ax[0].text(xi + wd, 1.4e-4, "≈0", ha="center", fontsize=6.5, color="#D55E00")
    ax[0].set_xticks(x); ax[0].set_xticklabels([f"c={r.c}, ρ={r.rho}, K={r.K}" for r in v4.itertuples()], fontsize=6.5); ax[0].set_ylabel("blocking probability P_K"); ax[0].set_yscale("log"); ax[0].legend(frameon=False, fontsize=6.5); _panel(ax[0], "a")
    sens_panel(ax[1], dfs, "kappa", "S3_flood25", "gold_mean", ["FIFO", "SPQ", "HSPC"], "attacker rate multiple κ", "Gold mean latency (ms)", logy=True, title="priority isolation"); _panel(ax[1], "b")
    ax[1].legend(frameon=False, fontsize=6.5); fig.tight_layout(); _save(fig, "Fig11_validation")

# ---------------------------------------------------------------- Fig 12  fee-market baselines
# Methods: 1. S3 (25 % flood): the attacker's bid is swept as a multiple of the honest Gold bid (1 = Gold level); every other random number is identical across the sweep;
#          2. a, b: Gold SLA success (finalised within 250 ms / all Gold arrivals) and attack share of committed traffic, mean +/- 95 % t-interval over replications;
#          3. c: fee units paid per second by all attackers together (a transaction pays its bid when finalised, first-price) against all honest traffic at the lowest attacker bid;
#          4. d: EIP-1559 target block fullness swept (Ethereum uses 0.5) with honest bids fixed: Bronze delivery at normal load and Silver delivery in the emergency surge, dashed = HSPC.
def fig12_fee(dfs):
    fig, ax = plt.subplots(2, 2, figsize=(7.2, 5.3)); a = ax.ravel(); P4 = ["SPQ", "FeePQ", "EIP1559", "HSPC"]
    sens_panel(a[0], dfs, "fee_atk_mult", "S3_flood25", "gold_sla", P4, "attacker bid / honest Gold bid", "Gold SLA success", logx=True, title="25 % flood: Gold", nobands=("SPQ", "HSPC"))
    sens_panel(a[1], dfs, "fee_atk_mult", "S3_flood25", "malicious_share", P4, "attacker bid / honest Gold bid", "attack share of committed tx", logx=True, title="25 % flood: attack traffic", nobands=("SPQ", "HSPC"))
    for ax_ in a[:2]: ax_.axvline(1.0, color="0.5", ls=":", lw=0.8)
    s = dfs[(dfs.param == "fee_atk_mult") & (dfs.scenario == "S3_flood25")]
    for p in ["FeePQ", "EIP1559"]:
        q = s[s.protocol == p].groupby("value").atk_fee_total_per_s.apply(lambda v: _ci(v)); a[2].errorbar(q.index, [m for m, h in q], [h for m, h in q], color=PCOL[p], marker="o", ms=3, capsize=1.2, label=lab(p))
    hon = float(s[(s.protocol == "FeePQ") & (s.value == s.value.min())].hon_fee_total_per_s.mean()); a[2].axhline(hon, color="0.35", ls="--", lw=0.9); a[2].text(0.3, hon * 0.5, "all honest traffic together\n(attacker bid at Bronze level)", fontsize=6.3, color="0.35", va="top")
    a[2].set_xscale("log"); _clean_log(a[2], "x"); a[2].set_yscale("log"); a[2].set_xlabel("attacker bid / honest Gold bid"); a[2].set_ylabel("fee units paid per s (all attackers)"); a[2].set_title("what the attacker pays", fontsize=7.5); a[2].legend(frameon=False, fontsize=6.5)
    for scen, met, c, lbl in [("S0_normal", "bronze_deliv", "#332288", "Bronze, normal load"), ("S6_surge", "silver_deliv", "#882255", "Silver, emergency surge")]:
        q = dfs[(dfs.param == "bf_target") & (dfs.scenario == scen) & (dfs.protocol == "EIP1559")].groupby("value")[met].apply(lambda v: _ci(v))
        a[3].errorbar(q.index, [m for m, h in q], [h for m, h in q], color=c, marker="o", ms=3, capsize=1.2, label=lbl + " (EIP-1559)")
        ref = dfs[(dfs.param == "bf_target") & (dfs.scenario == scen) & (dfs.protocol == "HSPC")][met].mean(); a[3].axhline(ref, color=c, ls="--", lw=0.8)
    a[3].set_xlabel("EIP-1559 target block fullness"); a[3].set_ylabel("delivery ratio of honest tx"); a[3].set_ylim(0, 1.05); a[3].set_title("fee market sheds low-value honest traffic", fontsize=7.5); a[3].legend(frameon=False, fontsize=6.3, loc="lower right")
    h = [Line2D([0], [0], color=PCOL[p], marker="o", ms=3, label=lab(p)) for p in P4]
    fig.legend(handles=h, ncol=4, frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.01), fontsize=6.5)
    for i, ax_ in enumerate(a): _panel(ax_, "abcd"[i])
    fig.tight_layout(rect=(0, 0.04, 1, 1)); _save(fig, "Fig12_fee_market_baselines")

# ---------------------------------------------------------------- Fig 13  attacker budget, bid spread, price of the Bronze guarantee
# Methods: 1. a: S3 (25 % flood), the attacker bids 2x the honest Gold bid on a fraction of its own transactions (its budget; the others bid like honest traffic of their tier); every other random number is identical across the sweep;
#          2. b: honest bids are log-normal around their tier value; the spread (sigma) is swept while the attacker has an unlimited budget; 3. a, b: Gold SLA success = finalised within 250 ms / all Gold arrivals, mean +/- 95 % t-interval over replications;
#          4. c: emergency surge (S6), r slots of the B = 50 slots of every block reserved for the oldest Bronze tx; delivery ratio of honest Silver and Bronze tx, dashed = strict priority (SPQ), dotted = the default r;
#          5. d: Silver delivery in the surge when one component of HSPC is removed (all protocols saw identical random inputs; mean +/- 95 % t-interval over replications).
def fig13_budget_silver(dfs, df):
    fig, ax = plt.subplots(2, 2, figsize=(7.2, 5.3)); a = ax.ravel(); P4 = ["SPQ", "FeePQ", "EIP1559", "HSPC"]
    sens_panel(a[0], dfs, "fee_atk_afford", "S3_flood25", "gold_sla", P4, "attacker budget: share of its tx paid at 2x the Gold bid", "Gold SLA success", title="25 % flood: Gold vs attacker budget", nobands=("SPQ", "HSPC"))
    sens_panel(a[1], dfs, "fee_noise", "S3_flood25", "gold_sla", ["FeePQ", "EIP1559"], "spread of honest bids (log-normal σ)", "Gold SLA success", title="25 % flood, unlimited attacker budget")
    rs = dfs[(dfs.param == "reserve_r") & (dfs.scenario == "S6_surge") & (dfs.protocol == "HSPC")]
    for met, c, lbl in [("silver_deliv", "#882255", "Silver"), ("bronze_deliv", "#E69F00", "Bronze")]:
        q = rs.groupby("value")[met].apply(lambda v: _ci(v)); a[2].errorbar(q.index, [m for m, h in q], [h for m, h in q], color=c, marker="o", ms=3, capsize=1.2, label=lbl + " (HSPC)")
        a[2].axhline(df[(df.scenario == "S6_surge") & (df.protocol == "SPQ")][met].mean(), color=c, ls="--", lw=0.8)
    a[2].axvline(CFG.reserve, color="0.5", ls=":", lw=0.8); a[2].set_xscale("log"); _clean_log(a[2], "x"); a[2].set_xlabel(f"reserved slots per block r (of {CFG.B})"); a[2].set_ylabel("delivery ratio of honest tx"); a[2].set_ylim(0, 1.05)
    a[2].set_title("surge: price of the guaranteed Bronze share", fontsize=7.5); a[2].legend(frameon=False, fontsize=6.5, loc="center right"); a[2].text(1.05, 0.05, "dashed: strict priority (SPQ)", fontsize=6.3, color="0.35")
    pr = ["SPQ", "HSPC-noReserve", "HSPC-noAging", "HSPC-noTrust", "HSPC"]; S6 = df[df.scenario == "S6_surge"]; mp = [_ci(S6[S6.protocol == p].silver_deliv) for p in pr]
    a[3].barh(np.arange(len(pr)), [m for m, _ in mp], xerr=[h for _, h in mp], color=[PCOL[p] for p in pr], error_kw=dict(lw=0.6, capsize=1.5)); a[3].set_yticks(np.arange(len(pr))); a[3].set_yticklabels([lab(p) for p in pr], fontsize=6.8)
    a[3].invert_yaxis(); a[3].set_xlim(0.9, 1.0); a[3].set_xlabel("Silver delivery ratio in the surge"); a[3].set_title("which component costs Silver?", fontsize=7.5)
    h = [Line2D([0], [0], color=PCOL[p], marker="o", ms=3, label=lab(p)) for p in P4]
    fig.legend(handles=h, ncol=4, frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.01), fontsize=6.5)
    for i, ax_ in enumerate(a): _panel(ax_, "abcd"[i])
    fig.tight_layout(rect=(0, 0.04, 1, 1)); _save(fig, "Fig13_budget_and_Silver_cost")

# %%
fig1_bpc(); fig2_gold(ci_main); fig3_heat(df_main)

# %%
fig4_surge(ts_main, df_main); fig5_trust(ts_main)

# %%
fig6_game(game_df, pen_tab, df_sens); fig7_energy(ci_main, df_sens)

# %%
fig8_sens(df_sens); fig9_ablation(df_main); fig10_forest(st_main); fig11_validation(v4, df_sens); fig12_fee(df_sens); fig13_budget_silver(df_sens, df_main)
