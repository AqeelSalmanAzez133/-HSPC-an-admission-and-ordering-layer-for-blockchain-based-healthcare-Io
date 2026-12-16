# %% [markdown]
# ## 9. Game-theoretic analysis — assumptions made explicit (Reviewer 2)
#
# The manuscript called its analysis a "Nash equilibrium", but only one rational player (the attacker) was modelled and the honest devices had no payoff.
# We therefore **reformulate it honestly as a Stackelberg security (inspection) game**: the *defender commits first* to a public mechanism (rate budget, content verification with detection probability `p`, trust recursion, quarantine), the *attacker observes it and best-responds*. This is the standard model for mechanisms that are published in a protocol specification.
#
# **Assumptions (stated so that they can be criticised):**
#
# | # | Assumption | Where it matters |
# |---|-----------|------------------|
# | A1 | A compromised device is **authenticated** (valid key), so it cannot be excluded by cryptography; only its *behaviour* is observable. | all attacks |
# | A2 | The attacker is rational and risk-neutral; payoff per accepted packet `R`, penalty `P` per detected violation, energy cost `C_e·E_tx` per packet (`E_tx` computed from the CMOS model), cost `c_id` per new identity. `R,P,C_e,c_id` are **modelling parameters** (Table S1), not measurements. | utility numbers |
# | A3 | Content verification detects a forged tier claim with probability `p` (independent per packet); well-formed flooding is detected **only** by the rate budget (`3×` nominal per epoch). | spoof vs flood |
# | A4 | The penalty `P` exists only when the trust/slashing mechanism exists; ordering alone (SPQ, BPC) creates **no** deterrence. | key result |
# | A5 | Honest devices never deviate; transient faults are modelled separately (S7) so that the **false-positive cost** of isolation is measured, not ignored. | S7 |
# | A6 | A Sybil attacker may obtain a fresh identity after `5 s` at cost `c_id`, entering on probation `T=0.5`. | S5 |
# | A7 | One attacker does not coordinate timing with others (no collusion on view changes); collusion above `f` validators is out of scope (BFT bound). | limitations |
#
# **Proposition 1 (deterrence threshold).** Per packet, `E[u] = R(1−p) − P·p − C_e·E_tx`. The attack is unprofitable iff
# `p > p* = (R − C_e·E_tx)/(R + P)`. With `R=10, P=50, C_e=0.5` this is `p* ≈ 0.16`.
#
# **Proposition 2 (isolation count).** Since each batch of `m` violations multiplies trust by `e^{−αm}`, isolation (`T<0.3`) needs `Σm ≥ ln(1/0.3)/α = 24.08` violations at `α=0.05` (verified exactly in test V5).
#
# **Proposition 3 (best response under a rate budget).** If the attacker stays under the budget it is *not* detected, but its load is bounded by `budget_mult×` the honest per-device rate; if it exceeds it, every excess packet is a violation. So the best response with trust is to **comply**, which caps the damage — this is what the κ-sweep below shows.
#
# **What this is not:** a proof of equilibrium for the full distributed system. It is a one-shot/ repeated inspection game around the *admission mechanism*, validated by simulation.

# %%
def game_tables(cfg=CFG, reps=None):
    """p_detect sweep for a forged-Gold attacker. kappa=6 exceeds the rate budget (3x) -> two detectors act; kappa=2 stays inside the budget -> ONLY content verification can catch it."""
    reps = reps or M["game"]
    pgrid = [0.02, 0.05, 0.10, 0.16, 0.25, 0.40, 0.60, 0.80, 0.90, 0.99]
    frames = []
    for kap in (6.0, 2.0):
        for pd_ in pgrid:
            d, _ = run_grid(replace(cfg, p_detect=pd_, kappa=kap), ["S4_spoof25"], ["SPQ", "HSPC"], reps, tag="game", progress=False)
            d["p_detect"] = pd_; d["kappa"] = kap; frames.append(d)
    g = pd.concat(frames, ignore_index=True)
    g["u_pkt_pre_iso"] = (g.atk_life_utility + cfg.c_id) / g.atk_life_tx                 # gross utility per packet before the first isolation
    g["d_eff"] = g.atk_life_detected / (g.atk_life_passed + g.atk_life_detected)        # realised detection frequency before isolation
    pen = np.where(g.protocol == "SPQ", 0.0, cfg.P)                                       # no trust/slashing in SPQ -> no penalty
    g["u_pkt_analytic"] = cfg.R * (1 - g.p_detect) - pen * g.p_detect - cfg.Ce * cfg.E_tx_mJ
    p_star = (cfg.R - cfg.Ce * cfg.E_tx_mJ) / (cfg.R + cfg.P)
    return g, p_star

def penalty_breakeven(cfg=CFG, reps=None):
    """Re-price the SAME simulated attacker behaviour under different (R, P): R and P are assumptions, so show where the sign of the attacker's lifetime utility flips."""
    reps = reps or M["game"]
    d, _ = run_grid(cfg, ["S5_sybil25", "S3_flood25"], ["HSPC"], reps, tag="game", progress=False)
    rows = []
    for sc, g in d.groupby("scenario"):
        for P_ in [0, 1, 2, 5, 10, 20, 50, 100]:
            u = cfg.R * g.atk_life_passed - P_ * g.atk_life_detected - cfg.Ce * cfg.E_tx_mJ * g.atk_life_tx
            rows.append(dict(scenario=sc, R=cfg.R, P=P_, P_over_R=P_ / cfg.R, gross_life_utility=u.mean(), net_of_identity_cost=u.mean() - cfg.c_id))
    return pd.DataFrame(rows)

def sybil_identity_table(df_main, cfg=CFG):
    """Gross utility of one identity 'life' (before isolation) and the identity cost that would make Sybil re-registration unprofitable."""
    rows = []
    for pn in ["SPQ", "HSPC-noTrust", "FIFO+Trust", "HSPC", "HSPC-safe"]:
        d = df_main[(df_main.scenario == "S5_sybil25") & (df_main.protocol == pn)]
        gross = (d.atk_life_utility + cfg.c_id).mean()
        rows.append(dict(protocol=pn, gross_utility_per_identity_life=gross, c_id_needed_to_deter=max(0.0, gross), net_at_c_id=gross - cfg.c_id,
                         isolation_episodes=d.atk_iso_episodes.mean(), time_to_isolation_s=d.atk_time_to_iso_s.mean()))
    return pd.DataFrame(rows)

game_df, P_STAR = game_tables()
game_df.to_csv(f"{OUT}/game_pdetect_sweep.csv", index=False)
sybil_tab = sybil_identity_table(df_main); sybil_tab.to_csv(f"{OUT}/game_sybil_identity_cost.csv", index=False)
pen_tab = penalty_breakeven(); pen_tab.to_csv(f"{OUT}/game_penalty_breakeven.csv", index=False)
print(f"analytic break-even detection probability p* = {P_STAR:.3f}")
print(pen_tab.round(1).to_string(index=False))
print(sybil_tab.round(2).to_string(index=False))
