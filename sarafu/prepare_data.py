"""Prepare the Sarafu data: reconstruct account balances and select accounts and transactions.

Input: the two files of the Sarafu 2020-21 dataset (UK Data Service, ReShare 855142),
    sarafu_txns_20200125-20210615.csv
    sarafu_users_20210615.csv

Steps:
1. Accounts are identified by their blockchain address (column xDAI_blockchain_address of
   the users file). Transactions are put in time order.
2. Balances are reconstructed backwards from the final balance in the users file,
   over all transactions of all types. This gives the balance of the sender and of
   the recipient after each transaction. For the accounts without a final balance in
   the users file (8 of the standard accounts), the final balance is set to the absolute
   value of their net flow. If the
   balance of an account would go below zero, its whole history is raised so that
   its lowest balance is zero.
3. Standard accounts are those with role BENEFICIARY, GROUP_ACCOUNT or VENDOR.
   Transactions qualify if their type is STANDARD (a transaction type of the dataset,
   unrelated to the roles of the accounts), they move at least 1 Sarafu, and they are
   between two standard accounts. Accounts are retained if they both send and receive
   at least one qualifying transaction.

Output, in <output-dir>:
    ledger.parquet      every transaction, with reconstructed balances; the column
                        "qualifying" marks the qualifying transactions
    summary.json        counts, and the mean fraction of the balance spent in the
                        qualifying transactions sent by retained accounts

Run from the repo root:
    python sarafu/prepare_data.py --raw-dir sarafu/sarafu_xDAI
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
STANDARD_ROLES = ("BENEFICIARY", "GROUP_ACCOUNT", "VENDOR")
DECIMALS = 3            # amounts and balances are kept to 0.001 Sarafu, as in the simulations
TOLERANCE = 1e-3        # a reconstructed balance below -TOLERANCE counts as negative


def load(raw_dir):
    users = pd.read_csv(os.path.join(raw_dir, "sarafu_users_20210615.csv"), low_memory=False)
    tx = pd.read_csv(os.path.join(raw_dir, "sarafu_txns_20200125-20210615.csv"), parse_dates=["timeset"])
    tx = tx.rename(columns={"timeset": "date", "transfer_subtype": "type"})
    tx = tx.sort_values("date", kind="stable").reset_index(drop=True)
    tx["weight"] = tx["weight"].round(DECIMALS)

    # An account is the first row of the users file with a given address; the row number is its label.
    users = users.rename(columns={"xDAI_blockchain_address": "address", "held_roles": "role"})
    known = users.dropna(subset=["address"]).drop_duplicates("address", keep="first")
    label = pd.Series(known.index, index=known["address"])
    accounts = pd.DataFrame({
        "account": known.index,
        "final_bal": known["final_bal"].to_numpy(),
        "standard": known["role"].isin(STANDARD_ROLES).to_numpy(),
    }).set_index("account")
    # Transactions with an address that is not in the users file get the label -1.
    tx["source"] = tx["source"].map(label).fillna(-1).astype(int)
    tx["target"] = tx["target"].map(label).fillna(-1).astype(int)
    return accounts, tx[["id", "date", "type", "source", "target", "weight"]]


def reconstruct_balances(accounts, tx):
    """Add source_bal_post and target_bal_post to tx, and balance diagnostics to accounts."""
    n = len(tx)
    w = tx["weight"].to_numpy()
    entries = pd.DataFrame({
        "account": np.concatenate([tx["source"], tx["target"]]),
        "change": np.concatenate([-w, w]),
        "row": np.tile(np.arange(n), 2),
    })
    order = np.argsort(entries["row"].to_numpy(), kind="stable")       # time order; sender before recipient
    entries = entries.iloc[order]
    running = entries.groupby("account")["change"].cumsum()
    net = entries.groupby("account")["change"].transform("sum")
    final = entries["account"].map(accounts["final_bal"]).fillna(net.abs())  # no final balance in the users file
    entries["post"] = final - net + running                            # balance after the transaction
    entries["pre"] = entries["post"] - entries["change"]

    lowest = np.minimum(entries.groupby("account")["pre"].min(), entries.groupby("account")["post"].min())
    accounts = accounts.copy()
    accounts["no_final_balance"] = accounts["final_bal"].isna()
    accounts["lowest_balance"] = lowest.reindex(accounts.index)
    accounts["negative_balance"] = accounts["lowest_balance"] < -TOLERANCE
    shift = (-lowest).where(lowest < -TOLERANCE, 0.0)                  # raise histories that go below zero
    entries["post"] += entries["account"].map(shift)

    post = np.empty(2 * n)
    post[order] = entries["post"].to_numpy()
    tx = tx.copy()
    tx["source_bal_post"] = post[:n].round(DECIMALS)
    tx["target_bal_post"] = post[n:].round(DECIMALS)
    return accounts, tx


def select(accounts, ledger):
    """Mark the qualifying transactions; return the retained accounts and the transactions they send."""
    standard = accounts.index[accounts["standard"]]
    qualifying = ((ledger["type"] == "STANDARD") & (ledger["weight"] >= 1)
                  & ledger["source"].isin(standard) & ledger["target"].isin(standard))
    ledger["qualifying"] = qualifying
    both = np.intersect1d(ledger.loc[qualifying, "source"].unique(), ledger.loc[qualifying, "target"].unique())
    return accounts.loc[both], ledger[qualifying & ledger["source"].isin(both)]


def summarize(accounts, ledger, retained, payments):
    standard = ledger[ledger["type"] == "STANDARD"]
    fraction_spent = payments["weight"] / (payments["source_bal_post"] + payments["weight"])
    return {
        "accounts_in_users_file": int(len(accounts)),
        "transactions_in_ledger": int(len(ledger)),
        "standard_transactions": int(len(standard)),
        "standard_transactions_below_1": int((standard["weight"] < 1).sum()),
        "standard_accounts_without_final_balance": int((accounts["standard"] & accounts["no_final_balance"]).sum()),
        "standard_accounts_with_raised_balance": int((accounts["standard"] & accounts["negative_balance"]).sum()),
        "retained_accounts_without_final_balance": int(retained["no_final_balance"].sum()),
        "retained_accounts_with_raised_balance": int(retained["negative_balance"].sum()),
        "qualifying_transactions": int(ledger["qualifying"].sum()),
        "retained_accounts": int(len(retained)),
        "transactions_sent_by_retained_accounts": int(len(payments)),
        "mean_fraction_spent_per_transaction": float(fraction_spent.mean()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw-dir", default=os.path.join(REPO, "sarafu", "sarafu_xDAI"))
    parser.add_argument("--output-dir", default=os.path.join(REPO, "sarafu", "data"))
    args = parser.parse_args()

    accounts, tx = load(args.raw_dir)
    accounts, ledger = reconstruct_balances(accounts, tx)
    retained, payments = select(accounts, ledger)
    summary = summarize(accounts, ledger, retained, payments)

    os.makedirs(args.output_dir, exist_ok=True)
    ledger.to_parquet(os.path.join(args.output_dir, "ledger.parquet"), index=False)
    with open(os.path.join(args.output_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
