# Build the notebook from the percent-format parts, EXECUTE every code cell and embed outputs (stdout, markdown tables, figures).
# Usage (from the folder in which HSPC_results/ should be written):  python src/build_nb.py [output.ipynb]
#   HSPC_MODE=smoke|quick|full  (default full)
import json, io, contextlib, base64, re, sys, types, time, traceback, os

_HERE = os.path.dirname(os.path.abspath(__file__))
PARTS = [os.path.join(_HERE, f"{n}.py") for n in ["p01_intro", "p02_config_traffic", "p03_sim", "p04_metrics_runner", "p05_validation", "p06_experiments", "p07_game", "p08_figures", "p09_ledger"]]

def parse_cells(paths):
    raw = []
    for p in paths:
        cur = None
        for line in open(p, encoding="utf-8").read().split("\n"):
            if line.startswith("# %%"):
                if cur: raw.append(cur)
                cur = {"type": "markdown" if "[markdown]" in line else "code", "lines": []}
            elif cur is not None: cur["lines"].append(line)
        if cur: raw.append(cur)
    out = []
    for c in raw:
        L = c["lines"]
        while L and not L[-1].strip(): L.pop()
        while L and not L[0].strip(): L.pop(0)
        if c["type"] == "markdown": L = [l[2:] if l.startswith("# ") else (l[1:] if l.startswith("#") else l) for l in L]
        if L: out.append({"type": c["type"], "source": "\n".join(L)})
    return out

# -- minimal IPython.display shim so that Markdown tables are captured as rich outputs
class _MD:
    def __init__(self, data): self.data = data
_DISP = []
_shim = types.ModuleType("IPython.display"); _shim.Markdown = _MD; _shim.display = lambda x: _DISP.append(x)
_ipy = types.ModuleType("IPython"); _ipy.display = _shim; _ipy.get_ipython = lambda: None
def _install_shim(): sys.modules["IPython"] = _ipy; sys.modules["IPython.display"] = _shim
def _remove_shim(): sys.modules.pop("IPython", None); sys.modules.pop("IPython.display", None)   # only present while a cell imports IPython.display (matplotlib must not see the fake package)

def _lines(s): return s.splitlines(keepends=True)

def build(g, out_path, execute=True):
    cells = parse_cells(PARTS); nb_cells = []; n_exec = 0; t_start = time.time(); timing = []
    for i, c in enumerate(cells):
        if c["type"] == "markdown":
            nb_cells.append({"cell_type": "markdown", "metadata": {}, "source": _lines(c["source"])}); continue
        outs = []; n_exec += 1
        if execute:
            buf = io.StringIO(); _DISP.clear(); t0 = time.time(); use_shim = "IPython.display" in c["source"]
            if use_shim: _install_shim()
            try:
                with contextlib.redirect_stdout(buf):
                    exec(compile(c["source"], f"<cell {i}>", "exec"), g)
            except Exception:
                _remove_shim(); print(buf.getvalue()[-3000:]); print(f"FAILED in cell {i}:\n{c['source'][:600]}"); raise
            if use_shim: _remove_shim()
            timing.append((i, round(time.time() - t0, 1)))
            txt = buf.getvalue()
            if txt: outs.append({"output_type": "stream", "name": "stdout", "text": _lines(txt)})
            for d in _DISP:
                if isinstance(d, _MD): outs.append({"output_type": "display_data", "metadata": {}, "data": {"text/markdown": _lines(d.data), "text/plain": ["<rendered markdown>"]}})
                else: outs.append({"output_type": "stream", "name": "stdout", "text": _lines(str(d) + "\n")})
            for pth in re.findall(r"^saved (\S+\.png)$", txt, flags=re.M):
                outs.append({"output_type": "display_data", "metadata": {}, "data": {"image/png": base64.b64encode(open(pth, "rb").read()).decode(), "text/plain": [f"<figure {os.path.basename(pth)}>"]}})
        nb_cells.append({"cell_type": "code", "metadata": {}, "execution_count": n_exec if execute else None, "outputs": outs, "source": _lines(c["source"])})
    nb = {"cells": nb_cells, "nbformat": 4, "nbformat_minor": 5,
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python", "version": "3.11"}, "colab": {"provenance": []}}}
    json.dump(nb, open(out_path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"notebook written: {out_path}  ({len(nb_cells)} cells, {n_exec} code cells, {time.time()-t_start:.0f}s total)"); return timing


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "HSPC_Framework_v2.ipynb"
    build({"__name__": "__hspc__"}, out, execute=True)
