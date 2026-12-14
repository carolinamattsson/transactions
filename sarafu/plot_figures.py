"""Measure the Sarafu data and the simulations in the same way, and draw the figures.

The data (from sarafu/prepare_data.py) and each realization of each run (from
sarafu/run_simulations.py) go through the same function, measure(). Its input is a set of
qualifying transactions in time order, as many for a realization as for the data:

    data         all the qualifying transactions (STANDARD, at least 1 Sarafu, between
                 standard accounts)
    simulation   after the first 6,000,000 activations, which are discarded, the next
                 activations that move at least 1 Sarafu, up to the number in the data

The accounts retained for the analysis are selected from these transactions. P(w) and the 
spending fractions are then over the transactions that the retained accounts send, whoever 
receives them; the counts, degrees, total amounts and balances of a retained account are 
over all the transactions in which it takes part.

Every realization is measured on its own, and the values of all the realizations of a run
are pooled into one sample before the histograms are made. The calibrated run is the one
with xi = 1 and k = 0.75. SM stands for the supplementary material of the paper.

Accounts
    Retained if they both send and receive at least one qualifying transaction.
Transaction sizes
    P(w), and the average size <w> of an account, are over the qualifying transactions sent
    by retained accounts.
Spending fractions
    The fraction q of a transaction is its size divided by the balance of the sender before
    it. P(q) is over the qualifying transactions sent by retained accounts, and <q> is the
    mean of q over those that an account sends.
Counts, degrees and total amounts
    For each retained account, over all the qualifying transactions: the numbers of
    transactions it receives and sends, the numbers of distinct accounts it receives from
    and sends to, and the total amounts it receives and sends.
Balances
    The balance of a retained account is recorded after each qualifying transaction in which
    it takes part. The observation period is divided into 20 intervals of equal duration, and
    the last balance recorded in each interval is kept. An interval without transactions takes
    the value of the preceding one. The final balance is the value in the last interval. The
    average balance <m> is the mean over the intervals, leaving out those before the first
    transaction of the account.
Distributions
    Histograms with 30 logarithmically spaced bins between the smallest and the largest
    positive value; empty bins are dropped. P(w) is normalized over the transactions. The
    distributions per account are normalized over the retained accounts, so those of balances
    integrate to the fraction of accounts with a non-zero balance. Points below 1 Sarafu are
    not drawn, except for the average balances (SM Fig. 16(a)). A pooled sample is as many
    times the size of the data as there are realizations. A bin of a run is kept only if it
    holds at least one value per realization, so that no point of a run lies below the
    lowest density that a sample of the size of the data can show.
Spending histograms and density scatter plots (main-text Figs. 3 and 4, SM Figs. 13 and 14)
    P(q) and P(<q>) are histograms with 50 equal bins between the smallest and the largest
    value. In the scatter plots each point is an account, colored by a Gaussian kernel
    density estimate (bandwidth factor 0.2) of the plotted pair of values, evaluated at the
    point. The model panels show the first realization of the calibrated run, not the pool.
    SM Fig. 13 shows ranks divided by the number of accounts. In panel (a) they are the
    ranks of the numbers of transactions received and sent in the data, after a uniform
    number in (0, 1) is added to each to break ties. In panel (b) they are the ranks of the
    activity (u) and attractivity (v) assigned to the accounts of that realization
    (nodes.csv), that is, the sample drawn from the copula.
Axes
    The limits of Figs. 2, 3 and 13 to 16 and the top of Fig. 4 are fixed (FRAMES), and the
    script prints a warning if a point falls outside them. In SM Fig. 16(a) the horizontal
    axis extends below 1 Sarafu, to include all the average balances.

Output, in <output-dir>:
    figure_2_main.pdf, figure_15_sm.pdf, figure_16_sm.pdf
    figure_3_main.pdf, figure_4a_main.pdf, figure_4b_main.pdf
    figure_13_sm.pdf, figure_14_sm.pdf, figure_17a_sm.pdf, figure_17b_sm.pdf
    figure_zero_activations.pdf    share of the activations that move no money, for each run
                                   with s uniform (SM Sec. III C quotes three of these)
    measurements.json              counts and fractions for the data and for each
                                   simulation, pooled and for each realization
    distributions.csv              every curve in the figures

The figures of balances and transaction sizes need the runs with xi in {1, 250} and k in
{1, 0.75, 0.25} and the run in which all accounts have the same s. The other runs of
sarafu/run_simulations.py
are used for figure_zero_activations.pdf (all of them) and for the spending histograms
and the degree distributions (k = 0.75); those that are absent are left out of these
figures.

Run from the repo root, after the other two scripts:
    python sarafu/plot_figures.py
"""
import argparse
import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.markers import MarkerStyle  # noqa: E402
from matplotlib.ticker import LogLocator, NullLocator, PercentFormatter, ScalarFormatter  # noqa: E402
from mpl_toolkits.axes_grid1 import Divider, Size  # noqa: E402
from mpl_toolkits.axes_grid1.inset_locator import inset_axes  # noqa: E402
from scipy.stats import gaussian_kde  # noqa: E402

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
INTERVALS = 20
BINS = 30
MINIMUM = 1.0           # Sarafu; smaller amounts are not counted as transactions

# run name: legend label
GRID = {
    "xi1_k1": r"$\xi=1,\ k=1$",
    "xi1_k0.75": r"$\xi=1,\ k=0.75$",
    "xi1_k0.25": r"$\xi=1,\ k=0.25$",
    "xi250_k1": r"$\xi=250,\ k=1$",
    "xi250_k0.75": r"$\xi=250,\ k=0.75$",
    "xi250_k0.25": r"$\xi=250,\ k=0.25$",
}
SAME_S = "xi250_k1_same_s"
CALIBRATED = "xi1_k0.75"
# run name: (xi, k), for the share of activations that move no money
ZERO_GRID = {f"xi{xi}_k{k:g}": (xi, k) for xi in (1, 5, 10, 20, 50, 100, 250) for k in (5, 1, 0.75, 0.5, 0.25)}
# run name: legend label, for the spending histograms
SPENDING = {f"xi{xi}_k0.75": rf"$\xi={xi}$" for xi in (1, 5, 10, 50, 250)}
QUANTITIES = ("final_balance", "transaction_size", "average_balance", "average_transaction_size")
BALANCES = ("final_balance", "average_balance")
FRACTIONS = ("spending_fraction", "mean_spending_fraction")
DEGREES = ("in_degree", "out_degree")


# ----------------------------------------------------------------------------------------
# Measurement, the same for the data and for the simulations
# ----------------------------------------------------------------------------------------

def measure(tx):
    """tx: qualifying transactions in time order, with columns
    time, source, target, weight, source_bal_post, target_bal_post."""
    assert tx["time"].is_monotonic_increasing and (tx["weight"] >= MINIMUM).all()
    accounts = np.intersect1d(tx["source"].unique(), tx["target"].unique())
    sent = tx[tx["source"].isin(accounts)]
    balances = interval_balances(tx, accounts)
    fraction = sent["weight"] / (sent["source_bal_post"] + sent["weight"])
    samples = {
        "final_balance": balances.iloc[:, -1].to_numpy(),
        "transaction_size": sent["weight"].to_numpy(),
        "average_balance": balances.mean(axis=1).to_numpy(),
        "average_transaction_size": sent.groupby("source")["weight"].mean().to_numpy(),
        "spending_fraction": fraction.to_numpy(),
        "mean_spending_fraction": fraction.groupby(sent["source"]).mean().to_numpy(),
    }
    table = account_table(tx)
    samples.update(in_degree=table["k_in"].to_numpy(), out_degree=table["k_out"].to_numpy())
    counts = {"qualifying_transactions": int(len(tx)), "accounts": int(len(accounts)),
              "transactions_sent_by_accounts": int(len(sent))}
    return samples, {**counts, **balance_fractions(samples)}


def account_table(tx):
    """Counts, degrees and total amounts of the retained accounts over the qualifying transactions, ordered by account."""
    accounts = np.intersect1d(tx["source"].unique(), tx["target"].unique())
    sent, received = tx.groupby("source"), tx.groupby("target")
    table = pd.DataFrame({"n_in": received.size(), "n_out": sent.size(),
                          "k_in": received["source"].nunique(), "k_out": sent["target"].nunique(),
                          "m_in": received["weight"].sum(), "m_out": sent["weight"].sum()})
    return table.loc[accounts]


def jittered_ranks(first, second, rng):
    """Ranks, divided by the number of rows, of two columns of counts, after a uniform number in (0, 1) is added to each."""
    table = pd.DataFrame({"first": np.asarray(first, dtype=float), "second": np.asarray(second, dtype=float)})
    ranks = (table + rng.uniform(0, 1, size=table.shape)).rank(pct=True)
    return ranks["first"].to_numpy(), ranks["second"].to_numpy()


def balance_fractions(samples):
    fractions = {}
    for quantity in BALANCES:
        values = samples[quantity]
        fractions[f"{quantity}_nonzero_fraction"] = float((values > 0).mean())
        fractions[f"{quantity}_below_1_fraction"] = float(((values > 0) & (values < MINIMUM)).mean())
    return fractions


def pool(realizations):
    """Pool the realizations of a run: [(samples, counts, info), ...] -> samples, counts."""
    samples = {quantity: np.concatenate([s[quantity] for s, _, _ in realizations])
               for quantity in (*QUANTITIES, *FRACTIONS, *DEGREES)}
    counts = {key: int(sum(c[key] for _, c, _ in realizations))
              for key in ("qualifying_transactions", "accounts", "transactions_sent_by_accounts")}
    counts.update(balance_fractions(samples))
    counts["realizations"] = len(realizations)
    for key in ("activations_in_window", "zero_amount_fraction", "below_1_fraction"):
        counts[f"{key}_mean"] = float(np.mean([info[key] for _, _, info in realizations]))
    counts["per_realization"] = [
        {**info, **c} for _, c, info in realizations
    ]
    return samples, counts


def interval_balances(tx, accounts):
    """Last balance of each account in each of the INTERVALS equal time intervals, carried forward."""
    n = len(tx)
    time = tx["time"].to_numpy()
    elapsed = (time - time[0]) / (time[-1] - time[0])
    interval = np.minimum((elapsed * INTERVALS).astype(int), INTERVALS - 1)
    records = pd.DataFrame({
        "account": np.concatenate([tx["source"], tx["target"]]),
        "balance": np.concatenate([tx["source_bal_post"], tx["target_bal_post"]]),
        "interval": np.tile(interval, 2),        # each balance with the time of its own transaction
        "row": np.tile(np.arange(n), 2),
    })
    records = records[records["account"].isin(accounts)].sort_values("row", kind="stable")
    last = records.groupby(["account", "interval"])["balance"].last().unstack("interval")
    return last.reindex(columns=range(INTERVALS)).ffill(axis=1)


def histogram(values, scale=1.0, least=1):
    """Density in each bin that holds at least `least` values."""
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values) & (values > 0)]
    edges = np.logspace(np.log10(values.min()), np.log10(values.max()), BINS + 1)
    number, _ = np.histogram(values, bins=edges)
    density = number / (number.sum() * np.diff(edges))
    kept = number >= least
    return ((edges[:-1] + edges[1:]) / 2)[kept], scale * density[kept]


def linear_histogram(values, bins=50):
    """Density in equal bins between the smallest and the largest value; empty bins are dropped.
    Returns the centers, the densities and the widths of the bins."""
    edges = np.linspace(values.min(), values.max(), bins + 1)
    number, _ = np.histogram(values, bins=edges)
    density = number / (number.sum() * np.diff(edges))
    kept = number > 0
    return ((edges[:-1] + edges[1:]) / 2)[kept], density[kept], np.diff(edges)[kept]


def distributions(samples, counts):
    curves = {}
    for quantity in (*QUANTITIES, *DEGREES):
        scale = counts[f"{quantity}_nonzero_fraction"] if quantity in BALANCES else 1.0
        curves[quantity] = histogram(samples[quantity], scale, least=counts.get("realizations", 1))
    return curves


# ----------------------------------------------------------------------------------------
# Inputs
# ----------------------------------------------------------------------------------------

def load_data(data_dir):
    """The qualifying transactions of the data."""
    ledger = pd.read_parquet(os.path.join(data_dir, "ledger.parquet"))
    with open(os.path.join(data_dir, "summary.json")) as f:
        summary = json.load(f)
    tx = ledger[ledger["qualifying"]].rename(columns={"date": "time"})
    tx = tx.assign(time=tx["time"].astype("int64") / 1e9)
    return tx, summary


def load_simulation(run_dir, number, columns=None):
    """The first `number` saved activations that move at least 1 Sarafu, and the shares of the saved
    activations up to the last of them that move nothing or less than 1 Sarafu.
    columns: read only these from the file (the shares need only timestamp and amount)."""
    saved = pd.read_parquet(os.path.join(run_dir, "transactions.parquet"), columns=columns)
    saved = saved.sort_values("timestamp", kind="stable").reset_index(drop=True)
    saved = saved.rename(columns={"timestamp": "time", "amount": "weight",
                                  "source_bal": "source_bal_post", "target_bal": "target_bal_post"})
    with open(os.path.join(run_dir, "metadata.json")) as f:
        metadata = json.load(f)
    qualifying = saved[saved["weight"] >= MINIMUM]
    if len(qualifying) < number:
        raise ValueError(f"{run_dir}: only {len(qualifying):,} of the saved activations move at least "
                         f"{MINIMUM:g} Sarafu; {number:,} are needed. Save more activations.")
    tx = qualifying.iloc[:number]
    window = saved.loc[:tx.index[-1], "weight"]
    info = {
        "activations_discarded": int(metadata["T"] - metadata["saved"]),
        "activations_in_window": int(len(window)),
        "zero_amount_fraction": float((window == 0).mean()),
        "below_1_fraction": float(((window > 0) & (window < MINIMUM)).mean()),
        "code_revision": metadata.get("code_revision"),
        "master_seed": metadata.get("master_seed"),
        "seed_setup": metadata.get("seed_setup"),
        "seed_run": metadata.get("seed_run"),
    }
    return tx, info


# ----------------------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------------------

STYLE = {
    "text.usetex": False, "mathtext.fontset": "stix", "font.family": "STIXGeneral",
    "font.size": 32, "axes.labelsize": 34, "axes.linewidth": 1.0,
    "xtick.labelsize": 32, "ytick.labelsize": 32, "xtick.direction": "out", "ytick.direction": "out",
    "xtick.major.size": 5, "ytick.major.size": 5, "xtick.minor.size": 3, "ytick.minor.size": 3,
    "legend.fontsize": 32, "legend.frameon": True, "legend.framealpha": 0.8, "legend.facecolor": "white",
    "legend.borderpad": 0.3, "legend.labelspacing": 0.3, "legend.handlelength": 2, "legend.handletextpad": 0.5,
    "axes.grid": False, "lines.markersize": 6, "lines.markeredgecolor": "auto", "lines.markeredgewidth": 1,
    "lines.dashed_pattern": (3.7, 1.6), "lines.scale_dashes": True, "savefig.dpi": 500,
}
COLORS = {"final_balance": "tab:blue", "transaction_size": "tab:orange"}
FRAMES = {
    "figure_2": dict(xlim=(0.68, 4.1e5), ylim=(3e-11, 0.28)),
    "figure_15": dict(xlim=(0.67, 4.1e5), ylim=(5.6e-11, 0.27)),
    "figure_16": (dict(xlim=(4e-4, 6e5), ylim=(1.3e-10, 1.0)), dict(xlim=(0.71, 5.7e4), ylim=(2e-9, 0.27))),
    "figure_3": {"k": (0.7, 3e3), "m": (0.7, 9e6)},
    "figure_13": (-0.05, 1.05),
    "figure_14": (0.8, 5e3),
    "figure_4": {"mean_spending_fraction": 9, "spending_fraction": 11},     # top of the vertical axis
}


def plot_visible(ax, curve, *args, minimum=MINIMUM, **kwargs):
    x, y = curve
    visible = x >= minimum
    ax.loglog(x[visible], y[visible], *args, **kwargs)


def set_frame(ax, name, xlim, ylim):
    """Fix the limits of the axes, and say so if a point falls outside."""
    for line in ax.lines:
        x, y = line.get_xdata(), line.get_ydata()
        outside = (x < xlim[0]) | (x > xlim[1]) | (y < ylim[0]) | (y > ylim[1])
        if outside.any():
            print(f"WARNING: {int(outside.sum())} point(s) outside the frame of {name}", flush=True)
    ax.set(xlim=xlim, ylim=ylim)


def panels(columns):
    width, height = 11.1 * columns, 8.8
    fig, axes = plt.subplots(1, columns, figsize=(width, height))
    fig.subplots_adjust(left=1.5 / width, right=1 - 0.6 / width,
                        bottom=1.2 / height, top=1 - 0.6 / height, wspace=2.1 / 9)
    return fig, axes


def balance_and_size_panel(ax, data, model):
    for quantity, color in COLORS.items():
        plot_visible(ax, data[quantity], "--", color=color, lw=1.5)
        plot_visible(ax, model[quantity], "o", color=color, ls="")


def data_model_legend(ax):
    ax.legend(handles=[Line2D([], [], color="black", ls="--", lw=1.5, label="Sarafu"),
                       Line2D([], [], color="black", ls="", marker="o", label="Model")], loc="lower left")


def draw_figure_2(curves, path):
    fig, ax = panels(1)
    balance_and_size_panel(ax, curves["Sarafu"], curves["xi1_k0.75"])
    ax.set(xlabel=r"$x=w,m$", ylabel=r"$P(x)$")
    set_frame(ax, "figure_2", **FRAMES["figure_2"])
    data_model_legend(ax)
    fig.savefig(path)
    plt.close(fig)


def draw_figure_15(curves, path):
    fig, axes = panels(3)
    for ax, run, letter in zip(axes, ("xi1_k1", "xi250_k1", SAME_S), "abc"):
        balance_and_size_panel(ax, curves["Sarafu"], curves[run])
        ax.xaxis.set_major_locator(LogLocator(base=10, numticks=8))
        ax.text(0.96, 0.95, f"({letter})", va="top", ha="right", transform=ax.transAxes)
    axes[0].set_ylabel(r"$P(x)$")
    axes[1].set_xlabel(r"$x=w,m$")
    data_model_legend(axes[0])
    for ax in axes:
        set_frame(ax, "figure_15", **FRAMES["figure_15"])
    fig.savefig(path)
    plt.close(fig)


def draw_figure_16(curves, same_s, path):
    fig, axes = panels(2)
    for ax, quantity, symbol, letter in zip(axes, ("average_balance", "average_transaction_size"), "mw", "ab"):
        minimum = 0.0 if quantity == "average_balance" else MINIMUM     # average balances are drawn in full
        plot_visible(ax, curves["Sarafu"][quantity], "k--", lw=5, label="Sarafu", minimum=minimum)
        for run, label in GRID.items():
            plot_visible(ax, curves[run][quantity], "o", ls="", label=label, minimum=minimum)
        plot_visible(ax, curves[SAME_S][quantity], marker=MarkerStyle("D").scaled(2 ** -0.5), color="tab:pink",
                     ls="", label=rf"$\xi=250,\ k=1,\ s={same_s:.2f}$", minimum=minimum)
        ax.set(xlabel=rf"$\langle {symbol}\rangle$", ylabel=rf"$P(\langle {symbol}\rangle)$")
        ax.text(0.96, 0.95, f"({letter})", va="top", ha="right", transform=ax.transAxes)
        set_frame(ax, f"figure_16({letter})", **FRAMES["figure_16"]["ab".index(letter)])
    axes[0].legend(loc="lower left", fontsize=26)
    fig.savefig(path)
    plt.close(fig)


def density_grid(rows, columns, bar, between_x, between_y, margins):
    """A figure with a grid of square axes of 7 inches, each with room for a colorbar on its right.
    Returns the figure and a function that gives the axes and the colorbar slot of a cell (row from the bottom)."""
    side, gap = 7, 0.12                                                    # inches
    left, right, bottom, top = margins
    width = left + columns * (side + gap + bar) + (columns - 1) * between_x + right
    height = bottom + rows * side + (rows - 1) * between_y + top
    fig = plt.figure(figsize=(width, height))
    horizontal = [Size.Fixed(left)]
    for column in range(columns):
        horizontal += [Size.Fixed(v) for v in ((side, gap, bar, between_x) if column < columns - 1 else (side, gap, bar))]
    horizontal.append(Size.Fixed(right))
    vertical = [Size.Fixed(bottom)]
    for row in range(rows):
        vertical += [Size.Fixed(v) for v in ((side, between_y) if row < rows - 1 else (side,))]
    vertical.append(Size.Fixed(top))
    divider = Divider(fig, (0, 0, 1, 1), horizontal, vertical)

    def cell(row, column):
        ax = fig.add_axes(divider.get_position(), axes_locator=divider.new_locator(nx=1 + 4 * column, ny=1 + 2 * row))
        slot = fig.add_axes(divider.get_position(), axes_locator=divider.new_locator(nx=3 + 4 * column, ny=1 + 2 * row))
        slot.set_axis_off()
        return ax, slot
    return fig, cell


def density_scatter(fig, ax, slot, x, y, letter, limits, xlabel, ylabel, log=True):
    """Points colored by the kernel density estimate of (x, y) at each point, with its colorbar."""
    points = np.vstack([np.asarray(x, dtype=float), np.asarray(y, dtype=float)])
    outside = ((points < limits[0]) | (points > limits[1])).any(axis=0)
    if outside.any():
        print(f"WARNING: {int(outside.sum())} point(s) outside the frame of a density scatter plot, panel ({letter}), "
              f"{xlabel} against {ylabel}", flush=True)
    density = gaussian_kde(points, bw_method=0.2)(points)
    dots = ax.scatter(points[0], points[1], c=density, cmap="Spectral_r", s=65, linewidths=0, rasterized=True)
    if log:
        ax.loglog()
    ax.set_facecolor((0.9, 0.9, 0.9, 0.5))
    ax.set(xlim=limits, ylim=limits, xlabel=xlabel, ylabel=ylabel)
    ax.text(0.07, 0.93, f"({letter})", transform=ax.transAxes, va="top")
    inset = inset_axes(slot, width="100%", height="82%", loc="center", bbox_to_anchor=(0.5, 0.0, 1, 1),
                       bbox_transform=slot.transAxes, borderpad=0)
    formatter = ScalarFormatter(useMathText=True)
    formatter.set_powerlimits((0, 0))
    colorbar = fig.colorbar(dots, cax=inset, format=formatter)
    colorbar.ax.yaxis.get_offset_text().set_x(3.5)


def draw_figure_3(data, model, path):
    """Density scatter plots of in- against out-degree (top) and of total amount received against sent
    (bottom) of each account: data (left) and one realization of the calibrated model (right)."""
    sizes = {"font.size": 40, "axes.labelsize": 42, "xtick.labelsize": 40, "ytick.labelsize": 40}
    with plt.rc_context(sizes):
        fig, cell = density_grid(2, 2, bar=0.38, between_x=2.1, between_y=1.6, margins=(1.4, 1.3, 1.4, 1.0))
        # (letter, accounts, symbol, row from the bottom, column)
        for letter, accounts, symbol, row, column in (("a", data, "k", 1, 0), ("b", model, "k", 1, 1),
                                                      ("c", data, "m", 0, 0), ("d", model, "m", 0, 1)):
            ax, slot = cell(row, column)
            density_scatter(fig, ax, slot, accounts[f"{symbol}_in"], accounts[f"{symbol}_out"], letter,
                            FRAMES["figure_3"][symbol], rf"${symbol}_{{in}}$", rf"${symbol}_{{out}}$" if column == 0 else "")
        fig.savefig(path, dpi=150)
        plt.close(fig)


def draw_density_row(left, right, limits, log, path):
    """Two density scatter plots side by side, (a) and (b); left and right are (x, y, xlabel, ylabel)."""
    fig, cell = density_grid(1, 2, bar=0.28, between_x=2.0, between_y=0, margins=(1.2, 1.0, 1.2, 0.4))
    for column, (letter, (x, y, xlabel, ylabel)) in enumerate(zip("ab", (left, right))):
        ax, slot = cell(0, column)
        density_scatter(fig, ax, slot, x, y, letter, limits, xlabel, ylabel, log=log)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def draw_figure_13(data, inputs, path):
    """Jittered ranks of the transactions received and sent in the data (a), and the sample of the
    copula given to the model (b): the ranks of the activity and attractivity of its accounts."""
    left = (*jittered_ranks(data["n_in"], data["n_out"], np.random.default_rng(0)), r"$R(n_{in})$", r"$R(n_{out})$")
    right = (inputs["act_pot"].rank(pct=True).to_numpy(), inputs["att_pot"].rank(pct=True).to_numpy(), r"$u$", r"$v$")
    draw_density_row(left, right, FRAMES["figure_13"], False, path)


def draw_figure_14(data, model, path):
    """Transactions received against sent by each account: data (a) and one realization of the calibrated model (b)."""
    draw_density_row((data["n_in"], data["n_out"], r"$n_{in}$", r"$n_{out}$"),
                     (model["n_in"], model["n_out"], r"$n_{in}$", r"$n_{out}$"), FRAMES["figure_14"], True, path)


def draw_figure_17(curves, quantity, letter, symbol, path):
    """Degree distribution: data (dashed line) and the runs with k = 0.75 (points)."""
    fig, ax = panels(1)
    ax.plot(*curves["Sarafu"][quantity], "k--", label="Sarafu")
    for run, label in SPENDING.items():
        if run in curves:
            ax.plot(*curves[run][quantity], "o", ls="", label=label)
    ax.loglog()
    ax.set(xlabel=rf"${symbol}$", ylabel=rf"$P({symbol})$")
    ax.text(0.9, 0.95, f"({letter})", transform=ax.transAxes, va="top")
    if letter == "a":
        ax.legend(fontsize=26)
    fig.savefig(path)
    plt.close(fig)


def draw_figure_4(spending, quantity, letter, color, xlabel, ylabel, path):
    """Histogram of the spending fractions (bars: data; points: runs with k = 0.75)."""
    fig, ax = panels(1)
    x, y, width = spending["Sarafu"][quantity]
    ax.bar(x, y, width, align="center", edgecolor="k", alpha=0.15, color=color, label="Sarafu")
    top = FRAMES["figure_4"][quantity]
    for run, label in SPENDING.items():
        if run in spending:
            x, y, _ = spending[run][quantity]
            ax.plot(x, y, "o", ls="", label=label)
            if (y > top).any():
                print(f"WARNING: {int((y > top).sum())} point(s) of {run} above the frame of figure_4({letter})", flush=True)
    ax.set(xlabel=xlabel, ylabel=ylabel, ylim=(0, top))
    ax.text(0.9, 0.95, f"({letter})", transform=ax.transAxes, va="top")
    if letter == "a":
        ax.legend(fontsize=26)
    fig.savefig(path)
    plt.close(fig)


def draw_figure_zero(measurements, path):
    """Share of the activations that move no money, mean over the realizations, for the runs of ZERO_GRID."""
    points = [(xi, k, 100 * measurements[run]["zero_amount_fraction_mean"])
              for run, (xi, k) in ZERO_GRID.items() if run in measurements]
    xi, k, share = (np.array(column) for column in zip(*points))
    width, height = 15.5, 8.8
    fig, ax = plt.subplots(figsize=(width, height))
    fig.subplots_adjust(left=1.6 / width, right=1 - 0.2 / width, bottom=1.3 / height, top=1 - 0.4 / height)
    dots = ax.scatter(xi, k, c=share, s=220, cmap="viridis", vmin=0, vmax=60, zorder=3)
    xi_c, k_c = ZERO_GRID[CALIBRATED]
    ax.scatter([xi_c], [k_c], s=700, facecolors="none", edgecolors="black", linewidths=2, zorder=4)
    for x, y, value in points:
        ax.annotate(f"{value:.1f}", (x, y), xytext=(16, 0), textcoords="offset points", va="center", fontsize=22,
                    bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="0.85"), zorder=5)
    ax.set(xscale="log", yscale="log", xlim=(0.6, 700), ylim=(0.19, 6.5), xlabel=r"$\xi$", ylabel=r"$k$")
    ax.set_xticks(sorted(set(xi)), [f"{value:g}" for value in sorted(set(xi))])
    ax.set_yticks(sorted(set(k)), [f"{value:g}" for value in sorted(set(k))])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_minor_locator(NullLocator())
    ax.grid(True, color="0.9")
    bar = fig.colorbar(dots, ax=ax, pad=0.03, format=PercentFormatter(decimals=0))
    bar.set_label("Zero-weight transactions")
    fig.savefig(path)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", default=os.path.join(REPO, "sarafu", "data"))
    parser.add_argument("--simulations-dir", default=os.path.join(REPO, "sarafu", "simulations"))
    parser.add_argument("--output-dir", default=os.path.join(REPO, "sarafu", "figures"))
    args = parser.parse_args()

    curves, spending, measurements = {}, {}, {}
    tx, summary = load_data(args.data_dir)
    samples, counts = measure(tx)
    curves["Sarafu"] = distributions(samples, counts)
    spending["Sarafu"] = {quantity: linear_histogram(samples[quantity]) for quantity in FRACTIONS}
    accounts = {"Sarafu": account_table(tx)}
    measurements["Sarafu"] = {**counts, **summary}
    print(f"Sarafu: {counts}", flush=True)

    def realizations_of(run, required):
        directories = sorted(glob.glob(os.path.join(args.simulations_dir, run, "seed_*")),
                             key=lambda path: int(path.rsplit("_", 1)[1]))
        if not directories and required:
            raise FileNotFoundError(f"No realizations of {run} in {args.simulations_dir}.")
        if not directories:
            print(f"{run}: no realizations, left out", flush=True)
        return directories

    # Runs that are measured in full
    number = counts["qualifying_transactions"]
    for run in dict.fromkeys((*GRID, SAME_S, *SPENDING)):
        directories = realizations_of(run, required=run in GRID or run == SAME_S)
        if not directories:
            continue
        realizations = []
        for directory in directories:
            tx, info = load_simulation(directory, number)
            realizations.append((*measure(tx), info))
            if run == CALIBRATED and directory == directories[0]:
                accounts["model"] = account_table(tx)
                inputs = pd.read_csv(os.path.join(directory, "nodes.csv"))
                measurements["single_realization"] = {"run": run, "master_seed": info["master_seed"],
                                                      "figures": ["3", "13", "14"]}
        samples, counts = pool(realizations)
        curves[run] = distributions(samples, counts)
        spending[run] = {quantity: linear_histogram(samples[quantity]) for quantity in FRACTIONS}
        measurements[run] = counts
        print(f"{run}: " + str({k: v for k, v in counts.items() if k != "per_realization"}), flush=True)

    # Runs for which only the shares of activations that move nothing or less than 1 Sarafu are needed
    for run in ZERO_GRID:
        if run in measurements:
            continue
        directories = realizations_of(run, required=False)
        if not directories:
            continue
        shares = [load_simulation(directory, number, columns=["timestamp", "amount"])[1] for directory in directories]
        measurements[run] = {"realizations": len(shares), "per_realization": shares,
                             **{f"{key}_mean": float(np.mean([info[key] for info in shares]))
                                for key in ("activations_in_window", "zero_amount_fraction", "below_1_fraction")}}
        print(f"{run}: " + str({k: v for k, v in measurements[run].items() if k != "per_realization"}), flush=True)

    directories = realizations_of(SAME_S, required=True)
    with open(os.path.join(directories[0], "metadata.json")) as f:    # the run in which all accounts have the same s
        same_s, = json.load(f)["sprate_params"]
    data_mean = summary["mean_fraction_spent_per_transaction"]
    if abs(same_s - data_mean) > 0.005:
        raise ValueError(f"All accounts have s = {same_s} in {SAME_S}, but the mean fraction spent in the data is {data_mean}.")

    os.makedirs(args.output_dir, exist_ok=True)
    with plt.rc_context(STYLE):
        draw_figure_2(curves, os.path.join(args.output_dir, "figure_2_main.pdf"))
        draw_figure_15(curves, os.path.join(args.output_dir, "figure_15_sm.pdf"))
        draw_figure_16(curves, same_s, os.path.join(args.output_dir, "figure_16_sm.pdf"))
        draw_figure_3(accounts["Sarafu"], accounts["model"], os.path.join(args.output_dir, "figure_3_main.pdf"))
        draw_figure_13(accounts["Sarafu"], inputs, os.path.join(args.output_dir, "figure_13_sm.pdf"))
        draw_figure_14(accounts["Sarafu"], accounts["model"], os.path.join(args.output_dir, "figure_14_sm.pdf"))
        draw_figure_17(curves, "in_degree", "a", "k_{in}", os.path.join(args.output_dir, "figure_17a_sm.pdf"))
        draw_figure_17(curves, "out_degree", "b", "k_{out}", os.path.join(args.output_dir, "figure_17b_sm.pdf"))
        draw_figure_4(spending, "mean_spending_fraction", "a", "tab:green", r"$s = \langle q \rangle_T$", r"$P(s)$",
                      os.path.join(args.output_dir, "figure_4a_main.pdf"))
        draw_figure_4(spending, "spending_fraction", "b", "tab:brown", r"$q$", r"$P(q)$",
                      os.path.join(args.output_dir, "figure_4b_main.pdf"))
        draw_figure_zero(measurements, os.path.join(args.output_dir, "figure_zero_activations.pdf"))
    with open(os.path.join(args.output_dir, "measurements.json"), "w") as f:
        json.dump(measurements, f, indent=2)
    pd.DataFrame([
        {"sample": sample, "quantity": quantity, "x": x, "density": y}
        for table in (curves, spending) for sample, by_quantity in table.items()
        for quantity, (xs, ys, *_) in by_quantity.items() for x, y in zip(xs, ys)
    ]).to_csv(os.path.join(args.output_dir, "distributions.csv"), index=False)
    print(f"Figures in {args.output_dir}")


if __name__ == "__main__":
    main()
