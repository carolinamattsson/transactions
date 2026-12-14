"""Simulations of the model for comparison with the analytical expressions for P(m) and P(w).

These are the simulations in Fig. 1 of the paper and in Figs. 3 to 5 of its supplementary
material (SM); numerical/paper_figures.ipynb draws the figures.

Every simulation has N = 10,000 nodes and M = 10,000,000 random walkers (RWs), and uses the
model in src/. With xi = inf a node sends a Binomial number of its RWs, with probability s;
with finite xi the number is Beta-Binomial, with mean fraction s and precision xi.

In ten scenarios all nodes have the same activity and attractivity, a = b = 1, and the
spending propensity s of each node is drawn with density proportional to s^sigma between
s_max / N and s_max:

    scenario   sigma  s_max  xi     figures
    xi1        0      1      1      Fig. 1
    xi3        0      1      3      Fig. 1
    xi10       0      1      10     Fig. 1
    xi30       0      1      30     Fig. 1
    xiinf      0      1      inf    Fig. 1, SM Figs. 3, 5
    smax0.5    0      0.5    inf    SM Figs. 3, 5
    smax0.1    0      0.1    inf    SM Figs. 3, 4, 5
    sigma2     2      0.1    inf    SM Fig. 4
    sigma-2   -2      0.1    inf    SM Fig. 4
    sigma-4   -4      0.1    inf    SM Fig. 4

In six more scenarios one of a, b and s is uniform between 1 / N and 1, and the other two
are the same for all nodes (a = 1, b = 1, s = 0.5). They are for the mean number of RWs
that a node holds, K0 b / (a s) (see Realizations), which the notebook compares with these
simulations:

    scenario        uniform  xi
    uniform_a       a        inf
    uniform_b       b        inf
    uniform_s       s        inf
    uniform_a_xi1   a        1
    uniform_b_xi1   b        1
    uniform_s_xi1   s        1

Initial condition. A single RW is found on node i with stationary probability proportional
to b_i / (a_i s_i). The M RWs are placed independently with these probabilities.

Measurement. The first 100,000 activations are discarded. P(w) is over the next 1,000,000
activations, those that move no RW included, and P(m) is over the nodes after the last of
them. An activation in which a node draws itself as the recipient produces no transaction;
it is one of the 1,000,000 but does not enter P(w) (about 100 per realization). Every 10,000
activations the script also records two Shannon entropies: that of the shares of the RWs
held by the nodes, and that of the shares of the RWs moved by each activation since the
previous record. In the six scenarios for the mean, what is measured instead of P(m) and
P(w) is the number of RWs that each node holds, averaged over the 100 records after the
discarded activations.

Realizations. The analytical expressions depend on the nodes through
K0 = M / sum_j [b_j / (a_j s_j)]: a node is expected to hold K0 b / (a s) RWs. The curves in
the figures use K0 with the sum replaced by its expectation, N <1/s>. With sigma = 0 the sum
is dominated by the few nodes with the smallest s, and the K0 of 10,000 nodes differs from
that value by tens of percent in some realizations. Each scenario is therefore simulated
ten times, with master seeds 42 to 51, and the figures show the realization whose K0 is
closest to the value of the curves. From a master seed the model code derives, for each
of the 16 scenarios, a setup seed (the nodes and the initial condition) and a run seed (the
dynamics).

Output, in numerical/outputs/:

    runs.csv            one row per realization: parameters, seeds, counts, code revision,
                        and the K0 of its nodes (K0_realized)
    Pm_counts.parquet   scenario, seed, m, nodes: how many nodes hold m RWs
    Pw_counts.parquet   scenario, seed, w, activations: how many activations move w RWs
    means.parquet       scenario, seed, value, nodes, mean_m: how many nodes have their a,
                        b or s (the one that is uniform) within 0.01 of value = 0.1, ..., 0.9,
                        and the mean number of RWs that they hold
    entropy.parquet     scenario, seed, activations, occupancy_entropy (RWs held),
                        jump_entropy (RWs moved)

One file per realization is first written to numerical/outputs/runs/. Realizations that are
already there are skipped, so an interrupted job can be restarted with the same command.

Run from the repo root:
    python numerical/generate_outputs.py --jobs 40
    python numerical/generate_outputs.py --smoke --output-dir tmp/smoke     # tiny runs, to check the setup
"""
import argparse
import glob
import json
import multiprocessing
import os
import subprocess
import sys
import time

import numpy as np
import pandas as pd
from scipy.stats import entropy

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
NODES, WALKERS = 10_000, 10_000_000
DISCARDED, MEASURED, RECORD_EVERY = 100_000, 1_000_000, 10_000
SEEDS = tuple(range(42, 52))
VALUES, HALF_WIDTH = np.round(np.arange(1, 10) * 0.1, 1), 0.01

# name: (sigma, s_max, xi)
SCENARIOS = {
    "xi1": (0.0, 1.0, 1.0),
    "xi3": (0.0, 1.0, 3.0),
    "xi10": (0.0, 1.0, 10.0),
    "xi30": (0.0, 1.0, 30.0),
    "xiinf": (0.0, 1.0, np.inf),
    "smax0.5": (0.0, 0.5, np.inf),
    "smax0.1": (0.0, 0.1, np.inf),
    "sigma2": (2.0, 0.1, np.inf),
    "sigma-2": (-2.0, 0.1, np.inf),
    "sigma-4": (-4.0, 0.1, np.inf),
}
# name: (which of a, b, s is uniform, xi)
UNIFORM = {
    "uniform_a": ("a", np.inf),
    "uniform_b": ("b", np.inf),
    "uniform_s": ("s", np.inf),
    "uniform_a_xi1": ("a", 1.0),
    "uniform_b_xi1": ("b", 1.0),
    "uniform_s_xi1": ("s", 1.0),
}


def code_revision():
    """Version of the code in src/ with the commit of the checkout, and whether src/ has uncommitted changes."""
    sys.path.insert(0, REPO)
    import src
    def git(*args):
        return subprocess.run(["git", "-C", REPO, *args], capture_output=True, text=True)
    commit = git("rev-parse", "--short", "HEAD")
    if commit.returncode != 0:
        return {"code_revision": src.__version__, "src_modified": None}
    modified = ", modified" if git("status", "--porcelain", "--untracked-files=no").stdout.strip() else ""
    return {"code_revision": f"{src.__version__} ({commit.stdout.strip()}{modified})",
            "src_modified": bool(git("status", "--porcelain", "--", "src").stdout.strip())}


def spending_propensities(sigma, s_min, s_max, uniform):
    """Values of s with density proportional to s^sigma on [s_min, s_max], from uniform numbers in (0, 1)."""
    exponent = sigma + 1.0
    if np.isclose(exponent, 0.0):
        return s_min * (s_max / s_min) ** uniform
    low, high = s_min ** exponent, s_max ** exponent
    return (uniform * (high - low) + low) ** (1.0 / exponent)


def draw_nodes(name, nodes, setup_rng):
    """Activity, attractivity and spending propensity of the nodes of a scenario."""
    a, b, s = np.ones(nodes), np.ones(nodes), np.full(nodes, 0.5)
    if name in SCENARIOS:
        sigma, s_max, _ = SCENARIOS[name]
        return a, b, spending_propensities(sigma, s_max / nodes, s_max, setup_rng.random(nodes))
    uniform = 1 / nodes + (1 - 1 / nodes) * setup_rng.random(nodes)
    which = UNIFORM[name][0]
    return (uniform if which == "a" else a), (uniform if which == "b" else b), (uniform if which == "s" else s)


def value_counts(values):
    values, counts = np.unique(np.asarray(values, dtype=np.int64), return_counts=True)
    return values, counts.astype(np.int64)


def simulate(a, b, s, xi, setup_rng, run_rng, walkers, discarded, measured, record_every):
    """One realization. Returns its tables and its row of runs.csv."""
    sys.path.insert(0, REPO)
    import src.model as model
    nodes = len(s)

    population = model.create_nodes(nodes, activity=a, attractivity=b, spending=s)
    # Recipients are drawn among all nodes, as in the analytical expressions. matrix_n_threshold=0
    # selects the sampler that does not store an N x N matrix.
    sampler = model.build_target_sampler(population, sample_self=True, matrix_n_threshold=0)
    activations = model.initialize_activations(population, rng=run_rng)
    stationary = b / (a * s)
    initial = setup_rng.multinomial(walkers, stationary / stationary.sum())
    balances = model.initialize_balances(population, balances=initial, decimals=0)

    def held():
        return np.fromiter((int(balance) for balance in balances.values()), dtype=np.int64, count=nodes)

    moved, since_record, records = [], [], []
    recorded = moving_nothing = 0
    held_sum = np.zeros(nodes)
    for activation in range(discarded + measured):
        transaction = model.transact(population, activations, sampler, balances,
                                     xi=None if np.isinf(xi) else xi, rng=run_rng)
        if transaction is not None:
            amount = int(transaction["amount"])
            since_record.append(amount)
            if activation >= discarded:
                recorded += 1
                if amount == 0:
                    moving_nothing += 1
                else:
                    moved.append(amount)
        if (activation + 1) % record_every == 0:
            now = held()
            records.append((activation + 1, float(entropy(now)),
                            float(entropy(np.asarray(since_record))) if since_record else float("nan")))
            since_record = []
            if activation >= discarded:
                held_sum += now

    final = held()
    m, m_count = value_counts(final)
    w, w_count = value_counts(moved)
    tables = {"m": m, "m_count": m_count,
              "w": np.concatenate([[0], w]), "w_count": np.concatenate([[moving_nothing], w_count]),
              "entropy": np.asarray(records, dtype=float),
              "mean_held": held_sum / (measured // record_every)}
    assert tables["w_count"].sum() == recorded
    row = dict(nodes=nodes, walkers=walkers, K0_realized=float(walkers / stationary.sum()),
               activations_discarded=discarded, activations_run=measured, activations_recorded=recorded,
               activations_moving_nothing=moving_nothing, nodes_with_nothing=int((final == 0).sum()))
    return tables, row


def run(job):
    name, master, runs_dir, smoke = job
    sys.path.insert(0, REPO)
    import src.execution as execution
    names = [*SCENARIOS, *UNIFORM]
    seeds = execution.create_parameter_grid({"scenario": names}, seed=master)[names.index(name)]
    nodes, *sizes = (1_000, 1_000_000, 2_000, 20_000, 1_000) if smoke else (NODES, WALKERS, DISCARDED, MEASURED, RECORD_EVERY)
    start = time.time()
    setup_rng, run_rng = np.random.default_rng(int(seeds["seed_setup"])), np.random.default_rng(int(seeds["seed_run"]))
    a, b, s = draw_nodes(name, nodes, setup_rng)
    if name in SCENARIOS:
        sigma, s_max, xi = SCENARIOS[name]
        parameters = dict(sigma=sigma, s_max=s_max, s_min=s_max / nodes, xi=xi, uniform=None)
    else:
        which, xi = UNIFORM[name]
        parameters = dict(sigma=None, s_max=None, s_min=None, xi=xi, uniform=which)
    tables, row = simulate(a, b, s, xi, setup_rng, run_rng, *sizes)
    mean_held = tables.pop("mean_held")
    if name in UNIFORM:
        near = [np.abs({"a": a, "b": b, "s": s}[which] - value) < HALF_WIDTH for value in VALUES]
        tables = {"entropy": tables["entropy"],
                  "means": np.asarray([(value, chosen.sum(), mean_held[chosen].mean()) for value, chosen in zip(VALUES, near)])}
    metadata = dict(scenario=name, seed=master, **parameters, **row,
                    seed_setup=int(seeds["seed_setup"]), seed_run=int(seeds["seed_run"]),
                    seconds=round(time.time() - start, 1), **code_revision())
    np.savez_compressed(os.path.join(runs_dir, f"{name}_seed{master}.npz"), metadata=json.dumps(metadata), **tables)
    return name, master, metadata["seconds"]


def collect(runs_dir, output_dir):
    """Gather the files of the realizations into the tables described at the top."""
    runs, pm, pw, means, entropies = [], [], [], [], []
    for path in sorted(glob.glob(os.path.join(runs_dir, "*.npz"))):
        with np.load(path) as saved:
            metadata = json.loads(str(saved["metadata"]))
            key = {"scenario": metadata["scenario"], "seed": metadata["seed"]}
            runs.append(metadata)
            if "means" in saved:
                means.append(pd.DataFrame(saved["means"], columns=["value", "nodes", "mean_m"])
                             .assign(**key).astype({"nodes": int}))
            else:
                pm.append(pd.DataFrame({**key, "m": saved["m"], "nodes": saved["m_count"]}))
                pw.append(pd.DataFrame({**key, "w": saved["w"], "activations": saved["w_count"]}))
            entropies.append(pd.DataFrame(saved["entropy"], columns=["activations", "occupancy_entropy",
                                                                     "jump_entropy"]).assign(**key))
    order = {name: position for position, name in enumerate([*SCENARIOS, *UNIFORM])}
    runs = pd.DataFrame(runs).sort_values(["scenario", "seed"], key=lambda c: c.map(order) if c.name == "scenario" else c)
    runs.to_csv(os.path.join(output_dir, "runs.csv"), index=False)
    for name, tables in (("Pm_counts", pm), ("Pw_counts", pw), ("means", means), ("entropy", entropies)):
        if not tables:
            continue
        table = pd.concat(tables, ignore_index=True)
        first = ["scenario", "seed"]
        table[first + [c for c in table.columns if c not in first]].to_parquet(
            os.path.join(output_dir, name + ".parquet"), index=False)
    return runs


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--jobs", type=int, default=1, help="Realizations to run at the same time.")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--only", nargs="+", choices=[*SCENARIOS, *UNIFORM], default=[*SCENARIOS, *UNIFORM])
    parser.add_argument("--output-dir", default=os.path.join(REPO, "numerical", "outputs"))
    parser.add_argument("--smoke", action="store_true", help="Tiny runs, to check the setup.")
    args = parser.parse_args()
    runs_dir = os.path.join(args.output_dir, "runs")
    os.makedirs(runs_dir, exist_ok=True)
    jobs = [(name, seed, runs_dir, args.smoke) for seed in args.seeds for name in args.only
            if not os.path.exists(os.path.join(runs_dir, f"{name}_seed{seed}.npz"))]
    print(f"{len(jobs)} realizations to do -> {runs_dir}  ({code_revision()})", flush=True)
    if jobs:
        with multiprocessing.get_context("spawn").Pool(min(args.jobs, len(jobs))) as pool:
            for done, (name, seed, seconds) in enumerate(pool.imap_unordered(run, jobs), 1):
                print(f"[{done}/{len(jobs)}] {name} seed {seed}: {seconds:.0f} s", flush=True)
    runs = collect(runs_dir, args.output_dir)
    print(f"{len(runs)} realizations collected in {args.output_dir}")
    print(runs.groupby("scenario", sort=False).agg(
        runs=("seed", "size"),
        moving_nothing=("activations_moving_nothing", lambda c: c.sum() / runs.loc[c.index, "activations_recorded"].sum()),
        nodes_with_nothing=("nodes_with_nothing", lambda c: c.sum() / runs.loc[c.index, "nodes"].sum()),
    ).round(4).to_string())


if __name__ == "__main__":
    main()
