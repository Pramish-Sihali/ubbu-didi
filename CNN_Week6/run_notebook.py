"""Runs every code cell of CNN_Week6.ipynb in order, outside Jupyter, and writes figures/ and results/ into ./run.
Usage: python run_notebook.py   (the notebook file itself is not modified)"""
import json, os, sys, time, multiprocessing
import matplotlib
matplotlib.use("Agg")                      # no display needed; figures are saved to files
multiprocessing.set_start_method("fork")   # lets the data-loader workers start when code is run with exec()

here = os.path.dirname(os.path.abspath(__file__))
nb = json.load(open(os.path.join(here, "CNN_Week6.ipynb")))
os.chdir(os.path.join(here, "run"))
ns = {"__name__": "__main__"}
start = time.time()
for i, cell in enumerate(nb["cells"]):
    if cell["cell_type"] != "code":
        continue
    print(f"\n===== cell {i} =====", flush=True)
    exec(compile("".join(cell["source"]), f"cell{i}", "exec"), ns)
    sys.stdout.flush()
print(f"\nALL CELLS FINISHED in {(time.time() - start) / 60:.1f} minutes", flush=True)
