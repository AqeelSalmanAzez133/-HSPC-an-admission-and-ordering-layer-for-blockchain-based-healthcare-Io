# %% [markdown]
# # HSPC — Hierarchical Semantic-Priority and Trust-aware Admission and Ordering Layer for Healthcare IoT
# ### Reproducible evaluation notebook, revision 2 (written to answer the Editor and Reviewers 1–2)
#
# **What this notebook is.** A self-contained, seeded, assert-checked simulation study of a priority- and trust-aware admission layer placed in front of a BFT ordering service in a hospital ward. It replaces the evaluation of the submitted manuscript, whose notebook had defects that the reviewers' comments partly exposed (see §0.2).
#
# **How to run.** `Runtime → Run all` in Google Colab (or Jupyter). Only `numpy`, `pandas`, `scipy`, `matplotlib` are needed. Everything is written to `HSPC_results/` (CSV tables, `figures/`, `SUMMARY_for_paper.md`) and zipped to `HSPC_results.zip`.
#
# | `HSPC_MODE` environment variable | replications per cell | approx. time on 2 CPU cores |
# |---|---|---|
# | `smoke` | 6 | ≈ 1 min — sanity check only, **do not report** |
# | `quick` | 20 | ≈ 3 min |
# | `full` (default) | 100 (sensitivity 30) | ≈ 11–12 min — **use for the paper** |
#
# This file was saved after a complete run in `full` mode (master seed 20260101), so the outputs you see are exactly what `Run all` reproduces.
#
# To change the mode, run `import os; os.environ["HSPC_MODE"] = "quick"` in a cell **before** Section 1.
#
# ---
# ## 0.1 Reviewer comment → where it is answered
#
# | Comment | Where |
# |---|---|
# | **Editor** — report results accurately, avoid overstated conclusions, state limitations | §5 tests, §11 *claims ledger* (verdict computed per claim), §12 limitations |
# | **R1-1/R1-6** — framework description, independent execution paths of the decoupling | §1 model, §3 simulator, Fig. 7b (coupled vs decoupled ablation) |
# | **R1-2** — application scenarios | §2: eight scenarios S0–S7 (normal, three flood levels, tier spoofing, Sybil, honest emergency surge, honest faults) |
# | **R1-3/R1-5** — why blockchain/optimise, what the proposal is | latency is *time-to-finality*; Fig. 2, Fig. 7 |
# | **R1-8** — why can Bronze exceed Silver, when is it served | §5 test V6, Fig. 1, Fig. 4, Fig. 8h–i |
# | **R1-9** — physical block capacity; is block creation "consensus execution"? | §1 (`B`, `delta`), test V1 |
# | **R1-10** — conclusions too absolute | §11–12 |
# | **R2** — relation of on-chain confirmation to emergency response | §1 and Fig. 2 (SLA = time-to-finality of Gold) |
# | **R2** — BPC cannot avoid starvation (max Bronze score ≈ 0.97 < Silver 9) | test V6 **confirms the reviewer**; BPC-v2 + reserve, ablation C7–C8 |
# | **R2** — replication detail, statistics | Table S1, §7 (unit = replication, paired tests, Holm, bootstrap CIs) |
# | **R2** — inconsistent fairness | one metric for every protocol (claim C12) |
# | **R2** — assumptions of isolation and game theory | §9 assumptions A1–A7, test V5, S7 false positives |
# | **R2** — comparison with priority-aware methods | §6: SPQ (≡ a Tendermint priority mempool with the registered tier as priority), **FeePQ** (bid-ordered mempool) and **EIP1559** (dynamic base fee), WFQ, FIFO+Trust, original BPC; Fig. 12–13 (attacker budget, price of the Bronze guarantee), tests V9–V10, claims C17–C20 |
#
# ## 0.2 What was wrong with the previous evaluation (all verifiable here)
#
# 1. **The original BPC cannot raise Bronze above Silver** (max Bronze score 0.969 < fresh Silver 9). Its aging term is inert, so it is strict priority queueing — Reviewer 2 was right (test V6).
# 2. **The M/M/c/K blocking formula in §3.2 of the manuscript is wrong** (e.g. for `c=3, ρ=0.9, K=10` it gives 0.028 instead of 0.060; test V4).
# 3. **Offered honest load was above capacity even without any attack** (24.5 tx/s offered to 20 tx/s ⇒ ρ ≈ 1.2), so FIFO's "latency under attack" was a baseline-overload artefact. Here the honest load is `ρ_h = 0.6` and every figure shows the load axis (Fig. 8a).
# 4. **Fairness was computed with different metrics in different places**, **PoA and PoS shared one code path**, **Welch tests were run on non-independent transactions**, and **pending transactions were never counted** (right-censoring). All four are corrected by design (§4, §7).
# 5. **"Nash equilibrium"** was a one-player decision against nature. It is replaced by an explicit Stackelberg inspection game with stated assumptions and false-positive analysis (§9).
#
# ## 0.3 Design of HSPC as evaluated here (answers R1-1)
#
# ```
# IoT device ──► [1 admission: isolation check, rate budget, content verification]
#            ──► [2 semantic classification: tier = registered device class entitlement; Gold quota; trust-based tier cap]
#            ──► [3 priority scoring: BPC-v2 = P_tier + C_tier·(1 − e^{−λ·wait}) , r slots/block reserved for the oldest Bronze, Bronze queue cap K_b]
#            ──► [4 block assembly (≤ B tx per Δ)] ──► BFT ordering (3 quorum phases, view changes) ──► finality
#            └─► business-logic execution happens AFTER finality (decoupled), not inside consensus
# ```
# Node nomination/election of the base protocol is **not** part of the evaluated contribution.
#
# > **Reading guide for the numbers.** All latencies are *time-to-finality* in a simulated ward under the assumptions of Table S1. They are model outputs, not hardware measurements.
