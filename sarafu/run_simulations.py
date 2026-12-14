"""Run the simulations of the model with the parameters calibrated on the Sarafu data.

xi is the precision of the Beta-Binomial distribution of the amount that an account sends,
and k is the shape of the Weibull distribution of the times between its activations
(burstiness; k = 1 is exponential). The calibrated values are xi = 1 and k = 0.75.

There are thirty-six runs. Thirty-five are the combinations of xi in {1, 5, 10, 20, 50,
100, 250} and k in {5, 1, 0.75, 0.5, 0.25}, with spending propensities s_i uniform on
(0, 1). In the last one xi = 250, k = 1 and all accounts have the same spending propensity,
s = 0.39, the mean fraction of the balance spent per transaction in the data.

Each run is repeated with ten master seeds (42 to 51), which gives ten realizations. A
master seed sets the seed of the accounts and the seed of the dynamics, the same for all
runs: runs with the same master seed have the same activities and attractivities and,
where s is uniform, the same spending propensities.

The figures of balances and transaction sizes use xi in {1, 250} and k in {1, 0.75, 0.25};
the spending histograms and the degree distributions use xi in {1, 5, 10, 50, 250} with
k = 0.75; the other combinations are used only for the share of activations that move no
Sarafu.

Settings, as reported in the paper (SM Sec. III):
    N = 25,000 accounts, each starting with 1,000 Sarafu; amounts are multiples of
    0.001 Sarafu
    9,000,000 activations; the first 6,000,000 are discarded and the rest are saved
    power-law activity (exponent 1.85, from 1 to 1838) and attractivity (exponent 1.87,
    from 1 to 2118), coupled by a Joe copula with theta = 3.15

Each realization writes transactions.parquet, nodes.csv and metadata.json to
<output-dir>/<run name>/seed_<master seed>/. Activations that move no Sarafu are recorded,
with amount 0. One realization takes 5 to 12 minutes and about 80 MB of disk.

Run from the repo root:
    python sarafu/run_simulations.py                  # all 360 realizations, one after the other
    python sarafu/run_simulations.py --jobs 48        # 48 at a time
    python sarafu/run_simulations.py --missing        # only the realizations not yet in the output
    python sarafu/run_simulations.py --only xi1_k0.75 --seeds 42
    python sarafu/run_simulations.py --smoke          # tiny runs, to check the setup
"""
import argparse
import json
import multiprocessing
import os
import subprocess
import sys

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
sys.path.insert(0, REPO)

import src  # noqa: E402
import src.dists as dists  # noqa: E402
import src.execution as execution  # noqa: E402

# Mean fraction of the balance spent per transaction in the data, to two decimals
# (mean_fraction_spent_per_transaction in the output of sarafu/prepare_data.py).
MEAN_SPENDING_FRACTION = 0.39

ACCOUNTS = 25_000
DECIMALS = 3                # amounts are multiples of 10**-DECIMALS Sarafu (one random walker)
ACTIVATIONS = 9_000_000     # simulated
SAVED = 3_000_000           # the last ones, written to the output; the first 6,000,000 are discarded
SEEDS = tuple(range(42, 52))  # master seeds; one realization of every run for each

XI = (1, 5, 10, 20, 50, 100, 250)
K = (5, 1, 0.75, 0.5, 0.25)

# name: (xi, k, spending propensity; None is uniform on (0, 1))
RUNS = {f"xi{xi}_k{k:g}": (xi, float(k), None) for xi in XI for k in K}
RUNS["xi250_k1_same_s"] = (250, 1.0, MEAN_SPENDING_FRACTION)


def code_revision():
    """Version of the code in src/ with the commit of the checkout, and whether src/ has uncommitted changes."""
    def git(*args):
        return subprocess.run(["git", "-C", REPO, *args], capture_output=True, text=True)
    commit = git("rev-parse", "--short", "HEAD")
    if commit.returncode != 0:
        return {"code_revision": src.__version__, "src_modified": None}
    modified = ", modified" if git("status", "--porcelain", "--untracked-files=no").stdout.strip() else ""
    return {"code_revision": f"{src.__version__} ({commit.stdout.strip()}{modified})",
            "src_modified": bool(git("status", "--porcelain", "--", "src").stdout.strip())}


def run(job):
    name, seed, output_dir, smoke = job
    xi, burstiness, s = RUNS[name]
    N, T, saved = (500, 5_000, 1_000) if smoke else (ACCOUNTS, ACTIVATIONS, SAVED)
    if s is None:
        spending = ("uniform", [0, 1], lambda N, rng: rng.uniform(1e-16, 1, N))
    else:
        spending = ("constant", [s], lambda N, rng: s * np.ones(N))
    grid = {
        "xi": [xi],
        "spending_rate": [spending],
        "initial_balance": [("constant", [1000], lambda N, rng: 1000 * np.ones(N))],
        "decimals": [DECIMALS],
        "copula": [("joe", 3.15, False)],
        "activity_distribution": [("powlaw", [1.85, 1, 1838], lambda unif: dists.powlaw_ppf(1.85, 1, 1838)(unif))],
        "attractivity_distribution": [("powlaw", [1.87, 1, 2118], lambda unif: dists.powlaw_ppf(1.87, 1, 2118)(unif))],
        "N": [N],
        "T": [T],
        # MEAN_IET is the duration of the data in seconds, from the first to the last qualifying
        # transaction: an account with activity x activates on average x times in that time.
        # SIZE_SCALE and LENGTH_SCALE are copied to the metadata and have no effect on the simulation.
        "SIZE_SCALE": [1],
        "LENGTH_SCALE": [6],
        "MEAN_IET": [43706315],
        "burstiness": [burstiness],
    }
    params, = execution.create_parameter_grid(grid, seed=seed)
    transactions, metadata, seconds, nodes = execution.run_simulation(params, saved=saved)

    destination = os.path.join(output_dir, name, f"seed_{seed}")
    os.makedirs(destination, exist_ok=True)
    for column in ("amount", "source_bal", "target_bal"):
        transactions[column] = transactions[column].astype(float)
    transactions.to_parquet(os.path.join(destination, "transactions.parquet"), index=False)
    nodes.drop(columns=["iet"]).to_csv(os.path.join(destination, "nodes.csv"), index=False)
    metadata = execution.convert_metadata_to_serializable(metadata)
    metadata.update(run=name, master_seed=seed, saved=saved, execution_seconds=seconds, **code_revision())
    with open(os.path.join(destination, "metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2)
    return name, seed, len(transactions), seconds


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", nargs="+", choices=list(RUNS), help="Run only these.")
    parser.add_argument("--jobs", type=int, default=1, help="Number of realizations to run at the same time.")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS), help="Master seeds; each run is repeated with each.")
    parser.add_argument("--output-dir", default=os.path.join(REPO, "sarafu", "simulations"))
    parser.add_argument("--smoke", action="store_true", help="Tiny runs, to check the setup.")
    parser.add_argument("--missing", action="store_true",
                        help="Skip the realizations that already have a metadata.json in the output.")
    args = parser.parse_args()

    jobs = [(name, seed, args.output_dir, args.smoke) for seed in args.seeds for name in (args.only or RUNS)]
    if args.missing:
        jobs = [job for job in jobs
                if not os.path.exists(os.path.join(args.output_dir, job[0], f"seed_{job[1]}", "metadata.json"))]
        if not jobs:
            print("Nothing is missing.")
            return
    print(f"{len(jobs)} realizations -> {args.output_dir}  ({code_revision()})", flush=True)
    if args.jobs > 1:
        with multiprocessing.get_context("spawn").Pool(min(args.jobs, len(jobs))) as pool:
            results = pool.imap_unordered(run, jobs)
            for done, (name, seed, rows, seconds) in enumerate(results, 1):
                print(f"[{done}/{len(jobs)}] {name} seed {seed}: {rows:,} activations saved in {seconds:.0f} s", flush=True)
    else:
        for done, job in enumerate(jobs, 1):
            name, seed, rows, seconds = run(job)
            print(f"[{done}/{len(jobs)}] {name} seed {seed}: {rows:,} activations saved in {seconds:.0f} s", flush=True)


if __name__ == "__main__":
    main()
