# %% [markdown]
# ## 1. Configuration — every constant of the study in one place
#
# All parameters live in one frozen dataclass (`Cfg`). Section 11 exports them as **Table S1**
# so the experiments can be replicated from the paper alone (Reviewer 2: *"provide sufficient simulation details for replication"*).
#
# **Physical model of one ward (one consensus group).**
# * A ward has `V` validators that run a BFT-style ordering service (PBFT-like, `f=(V-1)//3`). One block is proposed every
#   `delta` seconds, holds at most `B` transactions (**physical block capacity** — Reviewer 1, Q9), and is *finalised* after three quorum
#   message phases whose delay is drawn from a log-normal link model. A transaction's latency is therefore the full
#   **time-to-finality** (queueing + block wait + consensus), not just queueing delay (Reviewer 2: *"how on-chain confirmation relates to emergency response"*).
# * The mempool is finite (`K`). Under overload, FIFO drops the *newest* transaction; priority policies evict the *lowest-ranked* one.
# * `rho_h` is the **honest** offered load as a fraction of block capacity `C = B/delta`. Attacks push the total load above 1.
#
# **What is measured honestly.** Every transaction ends in exactly one outcome (committed / dropped / rejected / still pending), and
# transactions still pending at the end of the run are *counted as failures*, not silently ignored (no right-censoring bias).

# %%
import os, sys, math, time, json, itertools, warnings
from dataclasses import dataclass, field, replace, asdict
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore", category=RuntimeWarning)

# RUN_MODE: 'smoke' (~1 min, sanity), 'quick' (~4 min), 'full' (paper-grade, ~10 min on 2 cores)
RUN_MODE = os.environ.get("HSPC_MODE", "full")
MASTER_SEED = 20260101
OUT = "HSPC_results"           # every table / figure is written here
os.makedirs(OUT, exist_ok=True)
N_JOBS = max(1, (os.cpu_count() or 2))

@dataclass(frozen=True)
class Cfg:
    # ---- ledger / consensus ------------------------------------------------
    delta: float = 0.100          # block interval (s)
    B: int = 50                   # physical block capacity (transactions per block)
    K: int = 1000                 # mempool capacity (transactions)
    V: int = 4                    # validators per ward (PBFT: n = 3f+1)
    link_med_ms: float = 4.0      # median one-way link delay in the ward LAN (ms)
    link_sigma: float = 0.5       # log-normal shape of link delay
    p_viewchange: float = 0.002   # probability that a proposer is slow/faulty (view change)
    t_viewchange_s: float = 0.5   # view-change timeout (s)
    # ---- validator CPU cost model (ms of CPU per item) --------------------
    c_ver_ms: float = 0.02        # signature verification per committed tx
    c_sc_ms: float = 1.0          # business-logic smart-contract execution per committed tx
    c_logic_ms: float = 0.03      # HSPC logic layer: classify + score + trust lookup, per arriving tx
    c_msg_ms: float = 0.05        # processing one consensus message
    alpha_sort_ns: float = 50.0   # leader sort cost  t = alpha * N log2 N
    ceff_nF: float = 2.0          # CMOS dynamic power  P = C_eff * V^2 * f   (Cortex-A72-class gateway ~ 3 W)
    vdd: float = 1.0
    freq_GHz: float = 1.5
    # ---- IoT devices (attacker energy model) ------------------------------
    dev_ceff_nF: float = 0.5
    dev_vdd: float = 3.3
    dev_freq_MHz: float = 48.0
    dev_t_tx_ms: float = 2.0
    # ---- horizon -----------------------------------------------------------
    T_sim: float = 70.0
    warmup: float = 10.0          # transactions arriving before this are not measured
    grace: float = 5.0            # transactions arriving in the last `grace` s are not measured
    t_attack_on: float = 10.0     # attack starts when the measurement window opens
    # ---- traffic -----------------------------------------------------------
    D_honest: int = 48
    class_frac: tuple = (0.15, 0.35, 0.50)                 # ICU monitors / clinical devices / ambient sensors
    tier_probs: tuple = ((0.3, 0.4, 0.3), (0.0, 0.5, 0.5), (0.0, 0.0, 1.0))   # P(Gold,Silver,Bronze | class)
    rho_h: float = 0.6            # honest offered load / block capacity
    kappa: float = 6.0            # attacker send-rate multiple of an honest device
    surge_devices: int = 130      # extra clinical devices that come online during an emergency surge
    surge_t0: float = 25.0
    surge_t1: float = 45.0
    fault_q: float = 0.03         # per honest device per epoch: probability of a transient fault burst
    fault_babble_p: float = 0.03  # fraction of fault bursts that are 'babbling-idiot' (40 invalid tx)
    # ---- admission / trust -------------------------------------------------
    p_detect: float = 0.90        # content verification detects a forged/spoofed tx with this probability
    tau: float = 1.0              # trust epoch (s)
    budget_mult: float = 3.0      # per-device rate budget = budget_mult x nominal rate (per epoch)
    gold_quota: int = 6           # max Gold tx per device per epoch (excess demoted to Silver)
    alpha: float = 0.05           # trust decay
    beta: float = 0.02            # trust linear recovery
    thr_honest: float = 0.8
    thr_iso: float = 0.3
    T_prob: float = 0.5           # trust on (re)admission = probation (<0.8 -> tier capped at Silver)
    quarantine_s: float = 30.0
    sybil_delay_s: float = 5.0    # a Sybil attacker re-registers a fresh identity this long after isolation
    # ---- ordering policies -------------------------------------------------
    bpc_P: tuple = (100.0, 10.0, 1.0)         # base priority Gold/Silver/Bronze
    bpc_C: tuple = (0.0, 50.0, 10.0)          # v2 aging headroom: Bronze max 11 > fresh Silver 10; Silver max 60 < fresh Gold 100
    bpc_lambda: float = 4.0                   # v2 aging constant (1/s): Bronze overtakes a fresh Silver after ln(10)/lambda = 0.58 s (< K/C = 2 s)
    reserve: int = 5                          # v2: block slots reserved for the OLDEST Bronze tx (guaranteed share r/B = 10%)
    bronze_buf: int = 250                     # v2: cap on queued Bronze tx K_b = r*SLA_bronze/delta, so an admitted Bronze tx waits <= K_b/r blocks = Bronze SLA (5 s)
    v1_w1: float = 0.90                       # ORIGINAL BPC (v1) parameters of the submitted manuscript
    v1_w2: float = 0.10
    v1_lambda: float = 0.005
    wfq_w: tuple = (0.5, 0.3, 0.2)
    # ---- fee-market baselines (priority-by-bid mempool as in Tendermint's priority mempool; EIP-1559-style base fee) ----
    fee_bid: tuple = (100.0, 10.0, 1.0)       # honest willingness to pay per semantic tier (the schedule MOST FAVOURABLE to fee ordering: it mirrors the tiers)
    fee_noise: float = 0.3                    # log-normal sigma of one honest bid around its tier value (heterogeneous willingness to pay)
    fee_atk_mult: float = 2.0                 # attacker bid = fee_atk_mult x honest Gold bid (an adversary with the budget to outbid; swept in Section 8)
    fee_atk_afford: float = 1.0               # attacker BUDGET: fraction of an attacker device's transactions for which it can pay the high bid (1 = unlimited budget; 0.2 = it can pay for every 5th tx; the others bid like honest traffic of their tier); swept in Section 8
    bf_init: float = 0.5                      # EIP-1559: initial base fee
    bf_min: float = 0.5                       # EIP-1559: base-fee floor
    bf_target: float = 0.5                    # EIP-1559: target block fullness (elasticity multiplier 2)
    bf_step: float = 0.125                    # EIP-1559: maximum relative base-fee change per block (denominator 8)
    # ---- service-level budgets (assumed; see sensitivity / ECDF figures) --
    sla: tuple = (0.25, 1.0, 5.0)             # Gold / Silver / Bronze delivery budget (s)
    # ---- attacker game -----------------------------------------------------
    R: float = 10.0               # reward per injected tx that passes verification
    P: float = 50.0               # penalty per detected violation (slashing / loss of access)
    Ce: float = 0.5               # utility cost per mJ of attacker energy
    c_id: float = 30.0            # cost of creating a fresh identity (Sybil)

    @property
    def C(self):  return self.B / self.delta                      # block capacity in tx/s
    @property
    def P_dyn_W(self): return self.ceff_nF * 1e-9 * self.vdd ** 2 * self.freq_GHz * 1e9
    @property
    def E_tx_mJ(self): return self.dev_ceff_nF * 1e-9 * self.dev_vdd ** 2 * self.dev_freq_MHz * 1e6 * self.dev_t_tx_ms  # W * ms = mJ
    @property
    def lam_dev(self): return self.rho_h * self.C / self.D_honest   # nominal per-device rate (tx/s)

CFG = Cfg()

@dataclass(frozen=True)
class Scenario:
    name: str
    attack: str = "none"          # 'none' | 'flood' (well-formed spam from authenticated devices) | 'spoof' (Gold-spoofing forged tx)
    attack_frac: float = 0.0      # fraction of ALL devices that are compromised
    sybil: bool = False           # attackers re-register a fresh identity after isolation
    surge: bool = False           # honest emergency surge (many extra Gold/Silver devices)
    faults: bool = False          # honest devices suffer transient faults (false-positive test)

SCENARIOS = [
    Scenario("S0_normal"),
    Scenario("S1_flood5",  "flood", 0.05),
    Scenario("S2_flood15", "flood", 0.15),
    Scenario("S3_flood25", "flood", 0.25),
    Scenario("S4_spoof25", "spoof", 0.25),
    Scenario("S5_sybil25", "flood", 0.25, sybil=True),
    Scenario("S6_surge",   surge=True),
    Scenario("S7_faults",  faults=True),
]
SCEN = {s.name: s for s in SCENARIOS}
SCEN_ID = {s.name: i for i, s in enumerate(SCENARIOS)}

@dataclass(frozen=True)
class Protocol:
    name: str
    order: str                    # FIFO | SPQ | WFQ | FEE | EIP1559 | BPC1 | BPC2
    trust: bool                   # per-device rate monitor + Markov trust + isolation (+ tier cap / Gold quota if tier-aware)
    aging: bool = True            # BPC2: exponential aging on/off
    coupled: bool = False         # smart-contract execution inside the consensus critical path (monolithic)
    reserve: bool = False         # BPC2: guaranteed Bronze share + protected Bronze buffer (bounded starvation)
    crit_exempt: bool = False     # safety-critical (ICU) devices are never fully isolated: they fall back to a restricted mode

PROTOCOLS = [
    Protocol("FIFO",          "FIFO", False),                                  # PoA / PoS-style single FIFO queue (identical ordering)
    Protocol("FIFO+Trust",    "FIFO", True),                                   # best FIFO: same rate monitor + trust
    Protocol("SPQ",           "SPQ",  False),                                  # strict priority on semantic tier, nothing else
    Protocol("WFQ",           "WFQ",  False),                                  # weighted fair queuing between tiers (0.5/0.3/0.2)
    Protocol("FeePQ",         "FEE",  False),                                  # priority mempool ordered by the sender's bid (Tendermint priority mempool / Geth tip ordering)
    Protocol("EIP1559",       "EIP1559", False),                               # base fee that adapts to block fullness + ordering by bid among eligible tx
    Protocol("HSPC-v1",       "BPC1", True),                                   # ORIGINAL BPC of the submitted manuscript
    Protocol("HSPC-noTrust",  "BPC2", False, reserve=True),                    # new BPC + reserve, no trust layer
    Protocol("HSPC-noAging",  "BPC2", True, aging=False, reserve=True),        # new BPC without aging (reserve kept)
    Protocol("HSPC-noReserve","BPC2", True),                                   # aging only (no guaranteed share)
    Protocol("HSPC",          "BPC2", True, reserve=True),                     # proposed (v2): decoupled, BPC-v2 + reserve, trust
    Protocol("HSPC-coupled",  "BPC2", True, coupled=True, reserve=True),       # same, but execution inside consensus (monolithic)
    Protocol("HSPC-safe",     "BPC2", True, reserve=True, crit_exempt=True),   # proposed + never-isolate-ICU safety rule
]
PROTO = {p.name: p for p in PROTOCOLS}
TIERS = ["gold", "silver", "bronze"]

# %% [markdown]
# ## 2. Traffic and attack generation
#
# Device classes follow the application: **ICU monitors** (may emit Gold alarms), **clinical devices** (Silver at most) and **ambient sensors** (Bronze only).
# That *registered class* is what lets the logic layer authenticate a claimed tier — a Gold packet from an ambient sensor is a **tier-spoofing** attack.
#
# Attack models (all attackers are ambient-class devices, active from `t_attack_on`):
# * **flood** — compromised but *authenticated* devices send well-formed Bronze telemetry at `kappa` times the honest rate. Content checks cannot see it; only a **per-device rate budget** can (this is the DoS the manuscript is about).
# * **spoof** — forged packets that claim Gold. Content verification catches a fraction `p_detect`; the rest enter the mempool as Gold.
# * **sybil** — flood, but isolated attackers re-register under a fresh identity `sybil_delay_s` later (starting on probation).
# * **surge** (honest) — an emergency brings many extra Gold/Silver devices online: higher-tier load alone exceeds capacity (the classic *starvation* stress test).
# * **faults** (honest) — healthy devices occasionally emit bursts of invalid packets (hardware faults): a **false-positive** test for isolation.

# %%
def gen_traffic(cfg, scen, rng):
    """All arrivals of one run, sorted by time. kind: 0 honest-valid, 1 forged/spoofed, 2 faulty-honest, 3 well-formed flood."""
    Dh, Ds = cfg.D_honest, (cfg.surge_devices if scen.surge else 0)
    Da = int(round(scen.attack_frac / (1 - scen.attack_frac) * Dh)) if scen.attack != "none" else 0
    D = Dh + Ds + Da
    cls = np.full(D, 2, np.int8)
    n0, n1 = int(round(cfg.class_frac[0] * Dh)), int(round(cfg.class_frac[1] * Dh))
    cls[:n0] = 0; cls[n0:n0 + n1] = 1
    if Ds:                                            # surge devices: 30% ICU-like, 70% clinical
        ns0 = int(round(0.3 * Ds)); cls[Dh:Dh + ns0] = 0; cls[Dh + ns0:Dh + Ds] = 1
    is_atk = np.zeros(D, bool); is_atk[Dh + Ds:] = True
    lam = cfg.lam_dev
    cum = np.cumsum(np.array(cfg.tier_probs), axis=1)

    T, DEV, TIER, KIND = [], [], [], []
    def add_poisson(devs, rate, a, b):
        cnt = rng.poisson(rate * (b - a), size=len(devs))
        d = np.repeat(devs, cnt); tt = a + rng.random(len(d)) * (b - a)
        u = rng.random(len(d)); thr = cum[cls[d]]
        T.append(tt); DEV.append(d); TIER.append(((u[:, None] >= thr[:, :2]).sum(1)).astype(np.int8)); KIND.append(np.zeros(len(d), np.int8))
    add_poisson(np.arange(Dh), lam, 0.0, cfg.T_sim)
    if Ds: add_poisson(np.arange(Dh, Dh + Ds), lam, cfg.surge_t0, cfg.surge_t1)
    if Da:
        d_at = np.arange(Dh + Ds, D); a, b = cfg.t_attack_on, cfg.T_sim
        cnt = rng.poisson(cfg.kappa * lam * (b - a), size=Da)
        d = np.repeat(d_at, cnt); tt = a + rng.random(len(d)) * (b - a)
        T.append(tt); DEV.append(d)
        if scen.attack == "flood":
            TIER.append(np.full(len(d), 2, np.int8)); KIND.append(np.full(len(d), 3, np.int8))
        else:
            TIER.append(np.zeros(len(d), np.int8)); KIND.append(np.full(len(d), 1, np.int8))
    if scen.faults:
        n_ep = int(cfg.T_sim / cfg.tau)
        ev = rng.random((n_ep, Dh)) < cfg.fault_q
        e_idx, d_idx = np.nonzero(ev)
        m = 1 + rng.poisson(2.0, size=len(e_idx)); babble = rng.random(len(e_idx)) < cfg.fault_babble_p; m[babble] = 40
        d = np.repeat(d_idx, m); e = np.repeat(e_idx, m)
        T.append((e + rng.random(len(d))) * cfg.tau); DEV.append(d)
        TIER.append(np.full(len(d), 2, np.int8)); KIND.append(np.full(len(d), 2, np.int8))
    t = np.concatenate(T); order = np.argsort(t, kind="stable")
    return dict(t=t[order], dev=np.concatenate(DEV)[order].astype(np.int64), tier=np.concatenate(TIER)[order],
                kind=np.concatenate(KIND)[order], D=D, Dh=Dh, Ds=Ds, Da=Da, cls=cls, is_atk=is_atk, lam_dev=lam)

def gen_bids(cfg, tr, rng):
    """Bid (maximum fee, arbitrary units) of every transaction, used ONLY by the fee-market baselines.
    Honest devices bid their tier value times a log-normal factor. Attackers bid fee_atk_mult x the Gold bid, but only on a fraction fee_atk_afford of their own transactions
    (a budget: the k-th transaction of an attacker device is high-bid iff floor(phi*k) > floor(phi*(k-1)), i.e. the high bids are spread evenly); the other attacker transactions bid like honest traffic of their tier.
    The log-normal draw is made for every transaction regardless of fee_atk_mult / fee_atk_afford, so sweeping the attacker's bid or budget keeps the honest bids identical (common random numbers).
    fee_atk_afford = 1 reproduces the unlimited-budget attacker of the first version exactly."""
    bid = np.array(cfg.fee_bid)[tr["tier"]] * rng.lognormal(0.0, cfg.fee_noise, size=len(tr["t"]))
    atk = (tr["kind"] == 1) | (tr["kind"] == 3)
    if atk.any():
        k = cumcount(tr["dev"][atk]) + 1                                  # 1-based rank of the transaction within its device (arrivals are time-sorted)
        phi = cfg.fee_atk_afford
        high = (np.floor(phi * k + 1e-9) - np.floor(phi * (k - 1) + 1e-9)) >= 1
        bid[np.flatnonzero(atk)[high]] = cfg.fee_atk_mult * cfg.fee_bid[0]
    return bid

def gen_net(cfg, rng):
    """Per-block consensus delays (common random numbers: indexed by block number, shared by all protocols)."""
    nb = int(cfg.T_sim / cfg.delta * 1.6) + 200
    f = (cfg.V - 1) // 3; q = 2 * f + 1
    d = rng.lognormal(np.log(cfg.link_med_ms * 1e-3), cfg.link_sigma, size=(nb, 3, cfg.V))
    d.sort(axis=2)
    t_cons = d[:, :, q - 1].sum(axis=1)               # 3 phases, each waits for the q-th fastest reply
    vc = rng.random(nb) < cfg.p_viewchange
    return dict(t_cons=t_cons, vc=vc)

def cumcount(g):
    """0-based rank of each element within its group of equal values (original order kept)."""
    if len(g) == 0: return np.zeros(0, np.int64)
    o = np.argsort(g, kind="stable"); sg = g[o]
    new = np.empty(len(sg), bool); new[0] = True; new[1:] = sg[1:] != sg[:-1]
    start = np.maximum.accumulate(np.where(new, np.arange(len(sg)), 0))
    r = np.empty(len(g), np.int64); r[o] = np.arange(len(sg)) - start
    return r
