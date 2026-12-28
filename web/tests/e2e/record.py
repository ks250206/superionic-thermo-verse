"""Record a short run for the smoke test; each line on stdin adds one experiment."""

import sys

from superionic_thermo_verse.lab import Lab
from superionic_thermo_verse.store import RunConfig, Store

store = Store(sys.argv[1])
run = store.create_run(RunConfig("anchored", 1, 6, agent="smoke", failure_rate=0.0))
lab = Lab(store, run.id)
lab.synthesize("Li6PS5Cl", 800, "first")
lab.synthesize("Li7P3S11", 540, "second", "milling")
print(run.id, flush=True)
for line in sys.stdin:
    lab.synthesize(line.strip(), 850, "live")
    print("ok", flush=True)
