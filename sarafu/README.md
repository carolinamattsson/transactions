# Sarafu: data preparation, simulations and figures

These scripts reproduce the comparison between the model and the Sarafu data: Figs. 2, 3
and 4 of the paper and Figs. 13 to 17 of its supplementary material.

## Data download

The Sarafu Community Inclusion Currency 2020–2021 dataset is available via the UK Data
Service (UKDS) ReShare platform, at https://reshare.ukdataservice.ac.uk/855142/. The dataset
is "safeguarded," meaning that access is limited to those who have registered with the UKDS,
and re-use is constrained by the UKDS End User License. Seeking to re-identify individuals
is explicitly prohibited. The data files are not part of this repository.

To apply for an account, visit https://beta.ukdataservice.ac.uk/myaccount/credentials. Check
the box reading "My organisation is not listed, I need to request a UK Data Service
username" and follow the instructions provided. The particulars are subject to change.

Once approved, download the dataset and place these two files in `sarafu/sarafu_xDAI/`:

```
sarafu_txns_20200125-20210615.csv
sarafu_users_20210615.csv
```

## Steps

Run from the repo root, in the `txns` environment (see the main README).

```
python sarafu/prepare_data.py
python sarafu/run_simulations.py --jobs 48
python sarafu/plot_figures.py
```

1. `prepare_data.py` reconstructs the balance of each account after each transaction and
   marks the transactions that are analyzed. Output in `sarafu/data/`.
2. `run_simulations.py` runs the model in `src/` for 36 sets of parameters (runs), ten
   realizations each. Thirty-five form a grid of 7 values of the precision ξ and 5 of the
   burstiness k, which includes the calibrated values, ξ = 1 and k = 0.75. In the last one
   all accounts have the same spending propensity. Output in `sarafu/simulations/` (about
   28 GB). One realization takes 5 to 12 minutes; `--jobs` sets how many run at the same
   time, and `--missing` skips those that are already there. The seeds are fixed.
3. `plot_figures.py` measures the data and each realization with the same function, pools
   the realizations of each run, and draws the figures. Output in `sarafu/figures/`,
   with the numbers behind the figures in `measurements.json` and `distributions.csv`.

The choices made in each script are listed in the docstring at its top.
