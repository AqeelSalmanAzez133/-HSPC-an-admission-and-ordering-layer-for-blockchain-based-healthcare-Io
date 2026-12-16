# HSPC: an admission and ordering layer for blockchain-based healthcare IoT

Simulation code, raw results and figures for the paper

> **HSPC: A Hierarchical Semantic-Priority and Trust-Aware Admission and Ordering Layer for Blockchain-Based Healthcare IoT**
> [Author name(s)], [Journal name], [year]

Repository: GitHub (link)  ·  Paper: (link)

HSPC is a logic layer placed **in front of an unchanged BFT ordering service**. It (i) admits transactions under per-device rate budgets, (ii) assigns each a semantic tier (Gold, Silver, Bronze) from the device's registered class and the message type, (iii) orders them with a priority score (BPC-v2) that reserves a share of every block for the oldest Bronze transactions, and (iv) adapts device trust with a three-state Markov chain. It does not select validators and it does not change the consensus protocol.

**The evidence in this repository is simulation-only.** There is no hardware testbed, no recorded hospital traffic and no patient data. All numbers are outputs of a discrete-event model of one hospital ward under the assumptions in `HSPC_results/TableS1_parameters.csv` (73 parameters and derived quantities).

## What is here

```
HSPC_Framework_v2.ipynb      executed notebook (full mode, 100 replications): simulator, validation tests, all experiments,
                             statistics, figures, claims ledger and the table of reviewer comments -> where answered
src/                         the nine source parts of the notebook (percent format) and build_nb.py, which rebuilds the notebook
HSPC_results/                every table and figure that the full run writes
    main_runs.csv                10,400 runs x 69 metrics (8 scenarios x 13 protocols x 100 replications)
    sensitivity_runs.csv         10,290 runs (one-at-a-time sensitivity, 30 replications)
    attack_fraction_runs.csv     attacker-share experiment
    stats_paired_HSPC_vs_baselines.csv   1,424 paired comparisons (Wilcoxon, Holm, bootstrap CI, effect sizes)
    summary_mean_CI.csv          means with 95% t-intervals
    claims_ledger.csv            20 claims with the verdict that the data give
    TableS1_parameters.csv       every constant of the study (value, meaning, kind: design / assumed / hardware)
    V4_mmck_validation.csv       exact M/M/c/K blocking probability against simulation
    silver_cost_ablation_S6.csv, reserve_tradeoff_S6.csv     cost of the reserved Bronze share to Silver
    game_*.csv                   inspection-game results (detection threshold, penalty break-even, Sybil identity cost)
    reviewer_response_map.csv    reviewer comment -> where it is answered in the notebook
    SUMMARY_for_paper.md         the numbers used in the paper
    figures/                     Fig01 ... Fig13 (PNG)
docs/                        Fig_architecture.png and the script that draws it
```

Figure numbers in the notebook (`Fig01` ... `Fig13`) differ from the figure numbers in the paper:

| Paper | File |
|---|---|
| Figure 1 (architecture) | `docs/Fig_architecture.png` |
| Figure 2 (BPC scores) | `HSPC_results/figures/Fig01_BPC_scoring.png` |
| Figure 3 (admission game) | `Fig06_game_theory.png` |
| Figure 4 (Gold p99 and SLA) | `Fig02_Gold_latency_SLA.png` |
| Figure 5 (SLA and delivery heat map) | `Fig03_heatmap_SLA_delivery.png` |
| Figure 6 (paired effects) | `Fig10_paired_effects_Gold_p99.png` |
| Figure 7 (emergency surge) | `Fig04_surge_Bronze_bounded_wait.png` |
| Figure 8 (trust dynamics) | `Fig05_trust_dynamics.png` |
| Figure 9 (fee-ordered mempools) | `Fig12_fee_market_baselines.png` |
| Figure 10 (attacker budget; cost to Silver) | `Fig13_budget_and_Silver_cost.png` |
| Figure 11 (energy; decoupling) | `Fig07_energy_and_decoupling.png` |
| Figure 12 (ablation) | `Fig09_ablation.png` |
| Figure A1 (sensitivity) | `Fig08_sensitivity.png` |

(`Fig11_validation.png` is written by the notebook but is not used in the paper; the validation results are in Table 5 of the paper and in the notebook output.)

## Quick start

Requirements: Python 3 with `numpy`, `pandas`, `scipy` and `matplotlib` (see `requirements.txt`). The runner uses `fork`-based multiprocessing, so use Linux, macOS or Google Colab (on Windows use WSL).

1. Open `HSPC_Framework_v2.ipynb` in Jupyter or Google Colab and choose **Run all**. Results are written to `HSPC_results/` and zipped to `HSPC_results.zip`.
2. Choose the size of the run with the environment variable `HSPC_MODE`, set **before** Section 1 (for example `import os; os.environ["HSPC_MODE"] = "quick"`):

| `HSPC_MODE` | replications per cell | time on 2 CPU cores |
|---|---|---|
| `smoke` | 6 | 1 to 2 minutes; sanity check only, do not report |
| `quick` | 20 | about 3 minutes |
| `full` (default) | 100 (sensitivity: 30) | about 12 minutes; used for the paper |

To rebuild the notebook (executing every cell and embedding the outputs) from the source parts: `HSPC_MODE=smoke python src/build_nb.py my_notebook.ipynb`, run from the folder in which `HSPC_results/` should be written (this route was tested in `smoke` mode: it ran to completion in about two minutes on 2 CPU cores).

## Reproducibility

* All randomness is seeded from one master seed (20260101). Each (scenario, replication) pair draws its traffic from its own generator, so protocols are compared on exactly the same inputs (common random numbers).
* The full run was repeated from scratch in a fresh kernel (about 700 s on 2 CPU cores). Every results table was identical to the first run (maximum absolute numeric difference 0; text identical).
* The notebook asserts ten validation tests (V1 to V10), among them the exact M/M/c/K blocking probability, the mean time to finality against the analytic value, the epoch of first isolation, the delay bound of the reserved Bronze share and determinism under the seed. If a test fails, the run stops.
* The reported run used Python 3.13, numpy 2.5.3, pandas 3.0.5, scipy 1.18.1 and matplotlib 3.11.2. **The notebook has not yet been tested on Google Colab itself**; if a Colab runtime behaves differently, please open an issue.

## What the study does and does not show

The notebook ends with a claims ledger (`HSPC_results/claims_ledger.csv`, Table 10 of the paper): 20 candidate claims, each with the evidence behind it and the verdict that the data give. In short:

* Under overload (a 25% flood, or an honest emergency surge) a single FIFO queue lets the share of Gold transactions that are final within 250 ms fall to 0.4% and 18.6%; HSPC keeps it between 98.9% and 99.2%.
* **Most of that protection comes from tier ordering, which a strict-priority queue provides equally.** The extra effects of HSPC are trust-based admission, a bound of 50 blocks (5 s) on the queueing time of an admitted Bronze transaction, and robustness against attackers that outbid honest traffic in fee-ordered mempools.
* Two claims of the first version of the work are **not supported and are withdrawn**: that the BPC score improves Gold latency over strict priority, and that its aging term prevents starvation.
* Costs: Bronze p99 latency is 13% higher at normal load; Silver delivery in a surge falls from 99.6% (strict priority) to 95.3%; honest devices that fail are quarantined (Gold delivery 97.4% under transient faults; the variant HSPC-safe avoids most of this).
* Limits: one ward and one consensus group; assumed finality budgets and attacker parameters; simplified fee-market baselines; the leader is assumed to apply the ordering policy; no prototype on a real BFT engine. The full list of 14 limitations is in Section 7.2 of the paper.

## Citation

```
[Author name(s)]. HSPC: A Hierarchical Semantic-Priority and Trust-Aware Admission and Ordering Layer
for Blockchain-Based Healthcare IoT. [Journal name], [year]. Code: GitHub (link)
```

## License

MIT (see `LICENSE`). Replace the copyright holder before publishing.
