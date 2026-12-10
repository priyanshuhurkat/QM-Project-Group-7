# Group 7 · Route Control Tower

Interactive decision-support app for the single-depot **Capacitated Vehicle Routing Problem (CVRP)**.
Upload a standard TSPLIB-style `.vrp` file (EUC_2D) and get a validated routing plan within 30 seconds.

## Method (own implementation, no external solvers)
- Distances: `floor(sqrt(dx² + dy²) + 0.5)` per edge, summed including both depot legs.
- Start solution: parallel Clarke–Wright savings (sweep and nearest neighbour are computed for comparison).
- Improvement: granular local search (K = 30 nearest neighbours): or-opt (1–3), relocate, swap, 2-opt, 2-opt*.
- Escape: iterated ruin-and-recreate (string removal / route dissolution + cheapest insertion) with
  simulated-annealing acceptance; the best feasible solution is always kept.
- Every result is checked by an independent validator (coverage, IDs, depot, loads, recomputed distance).

Only `numpy` and the Python standard library are used by the engine (`cvrp/`).

## Default benchmark mode
Original capacity, unlimited homogeneous fleet, integer distance, no extra constraints, 30 s limit, seed 42.
The timer (`time.perf_counter`) starts before distance-matrix construction.

## Run locally
```bash
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m streamlit run app.py
```

Command line (same solver and defaults as the app):
```bash
.venv\Scripts\python.exe -m cvrp.solve path\to\file.vrp --time 30 --seed 42 --json results\out.json
```

Tests (no instance files needed):
```bash
.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Instance files are not included in this repository; upload your own `.vrp` file in the app.
