# Methods:
# 1. Schematic drawn with matplotlib patches (no data); boxes are the modules of the evaluated HSPC pipeline in one ward.
# 2. Circled numbers mark the four independent execution paths described in Section 3.1.
# 3. Colours: Okabe-Ito palette; dashed arrow = path that never touches the ledger.
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle

C = dict(blue="#0072B2", orange="#E69F00", green="#009E73", verm="#D55E00", sky="#56B4E9", grey="#6b6b6b", purple="#CC79A7")
fig, ax = plt.subplots(figsize=(11.2, 6.1), dpi=300)
ax.set_xlim(0, 112); ax.set_ylim(0, 61); ax.axis("off")

def box(x, y, w, h, text, fc="#ffffff", ec="#333333", fs=8.6, bold=False, lw=1.0):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=1.2", fc=fc, ec=ec, lw=lw)
    ax.add_patch(p); ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal", linespacing=1.25)
def arrow(x0, y0, x1, y1, color="#333333", ls="-", lw=1.4, rad=0.0):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=11, color=color, lw=lw, linestyle=ls, connectionstyle=f"arc3,rad={rad}"))
def tag(x, y, n, color):
    ax.add_patch(Circle((x, y), 1.9, fc=color, ec="white", lw=1.0, zorder=5)); ax.text(x, y, str(n), ha="center", va="center", color="white", fontsize=9.5, fontweight="bold", zorder=6)

# regions
ax.add_patch(FancyBboxPatch((1, 3), 15, 51, boxstyle="round,pad=0.3,rounding_size=1.5", fc="#f4f6f8", ec="#bbbbbb", lw=0.8))
ax.text(8.5, 56.2, "Ward devices", ha="center", fontsize=9.5, fontweight="bold")
ax.add_patch(FancyBboxPatch((20, 3), 41, 51, boxstyle="round,pad=0.3,rounding_size=1.5", fc="#eaf3fb", ec=C["blue"], lw=1.1))
ax.text(40.5, 56.2, "Logic layer on the ward gateway (HSPC)", ha="center", fontsize=9.5, fontweight="bold", color=C["blue"])
ax.add_patch(FancyBboxPatch((65, 3), 25, 51, boxstyle="round,pad=0.3,rounding_size=1.5", fc="#fdf3e3", ec=C["orange"], lw=1.1))
ax.text(77.5, 56.2, "Ordering service (BFT)", ha="center", fontsize=9.5, fontweight="bold", color="#9a6a00")
ax.add_patch(FancyBboxPatch((94, 3), 17, 51, boxstyle="round,pad=0.3,rounding_size=1.5", fc="#eaf6f1", ec=C["green"], lw=1.1))
ax.text(102.5, 56.2, "Execution, ledger", ha="center", fontsize=9.5, fontweight="bold", color="#00634a")

# devices
box(2.5, 40, 12, 9, "ICU monitors,\nventilators\n(Gold / Silver)", fc="#ffffff", ec=C["verm"])
box(2.5, 26, 12, 9, "Clinical devices,\ninfusion pumps\n(Silver / Bronze)", fc="#ffffff", ec=C["blue"])
box(2.5, 12, 12, 9, "Ambient sensors\n(Bronze)", fc="#ffffff", ec=C["grey"])
box(2.5, 4.5, 12, 4.8, "Compromised or\nfaulty devices", fc="#fbe9e1", ec=C["verm"], fs=7.8)

# logic layer modules
box(22, 40, 17, 10, "Admission\nsignature, rate budget,\ncontent check", fs=8.2)
box(42, 40, 17, 10, "Semantic classifier\ntier from registered\nclass + message type", fs=8.2)
box(22, 24, 17, 10, "Trust manager\n3-state Markov chain\n(decay, recovery, isolate)", fs=8.2)
box(42, 22, 17, 14, "BPC-v2 queues\nGold > Silver > Bronze\n+ r reserved Bronze slots\n+ Bronze queue cap K$_b$", fs=8.2, fc="#ffffff", ec=C["blue"], lw=1.4)
box(22, 8, 37, 9.5, "Block assembly (every Δ = 0.1 s, B = 50 tx):\nreserve slots → Gold → Silver → Bronze by score", fs=8.4, fc="#ffffff", ec=C["blue"], lw=1.4)

# ordering
box(67, 33, 21, 14, "Leader proposes block\n(round-robin)\nV = 4 validators", fs=8.4)
box(67, 14, 21, 14, "3 quorum phases\n(pre-prepare, prepare, commit)\n+ view change if leader slow\n→ FINALITY", fs=8.2, fc="#fff8e8", ec=C["orange"], lw=1.4)

# execution
box(95.5, 33, 14, 14, "Deterministic\nexecution of\nordered tx\n(smart contracts)", fs=8.0)
box(95.5, 14, 14, 14, "Ledger / state\nand audit trail", fs=8.2)

# arrows
ax.plot([15.2, 18.6], [44.5, 44.5], color=C["grey"], lw=1.4); ax.plot([15.2, 18.6], [30.5, 30.5], color=C["grey"], lw=1.4)
ax.plot([15.2, 18.6], [16.5, 16.5], color=C["grey"], lw=1.4); ax.plot([15.2, 18.6], [6.9, 6.9], color=C["grey"], lw=1.4)
ax.plot([18.6, 18.6], [6.9, 44.5], color=C["grey"], lw=1.4)
arrow(18.6, 44.5, 21.6, 44.5, color=C["grey"])
arrow(39.3, 45, 41.7, 45, color=C["blue"])                 # admission -> classifier
arrow(50.5, 39.7, 50.5, 36.3, color=C["blue"])             # classifier -> queues
arrow(30.5, 33.7, 30.5, 39.7, color=C["blue"], ls="--")    # trust -> admission (quarantine / rate decisions)
arrow(39.3, 29, 41.7, 29, color=C["blue"], ls="--")        # trust -> queues (tier cap)
arrow(50.5, 21.7, 50.5, 17.9, color=C["blue"])             # queues -> block assembly
arrow(59.3, 12.7, 66.6, 38, color="#333333", rad=-0.18)    # block -> leader
arrow(77.5, 32.7, 77.5, 28.3)
arrow(88.3, 21, 95.1, 40, color=C["green"], rad=0.1); arrow(88.3, 17, 95.1, 19.5, color=C["green"])
arrow(102.5, 32.7, 102.5, 28.3, color=C["green"])
ax.text(34.5, 36.4, "violations,\nrate", fontsize=6.8, color=C["blue"], ha="left")

# path tags
tag(21.0, 51.8, 2, C["blue"]); tag(66.5, 51.8, 3, "#9a6a00"); tag(95.0, 51.8, 4, C["green"])

# local alarm path
ax.text(7.0, 1.0, "Local alarm path: device → ward alarm station / nurse call; it never waits for the ledger", ha="left", va="center", fontsize=8.6, color=C["verm"], fontweight="bold")
tag(3.8, 1.2, 1, C["verm"])
ax.text(1, 59.4, "Paths:  1 local alarm   |   2 admission and classification   |   3 ordering to finality (measured as time-to-finality)   |   4 execution, off the critical path",
        ha="left", fontsize=7.6, color="#333333")
fig.savefig("Fig_architecture.png", dpi=300, bbox_inches="tight", facecolor="white")
plt.close(fig)
print("saved")
