"""Consolidated project module; implementation grouped by responsibility."""
from __future__ import annotations

import numpy as np
import pandas as pd

ID = "TransactionID"
TARGET = "isFraud"
FRAUD_ITEM = "isFraud=1"
ITEM_COLUMNS = ["ProductCD", "card4", "card6", "M1", "M4", "DeviceType", "has_identity", "amount_band", "hour_phase", "payer_email_group"]
RAW_COLUMNS = [ID, TARGET, "TransactionDT", "TransactionAmt", "C1", "D1", "V70", "ProductCD", "card6"]
CLUSTER_NUMERIC = ["log_amount", "log_C1", "D1", "V70", "hour_sin", "hour_cos"]
CLUSTER_CATEGORICAL = ["ProductCD", "card6"]

def add_features(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    out["TransactionAmt_log1p"] = np.log1p(out["TransactionAmt"].clip(lower=0))
    # TransactionDT is seconds from a hidden reference point; its cycles remain useful without that date.
    out["transaction_hour"] = (out["TransactionDT"] // 3600 % 24).astype("int8")
    out["transaction_day_of_week"] = (out["TransactionDT"] // 86400 % 7).astype("int8")
    out["transaction_week"] = (out["TransactionDT"] // (86400 * 7)).astype("int16")
    for column in ("P_emaildomain", "R_emaildomain"):
        if column in out:
            out[f"{column}_suffix"] = out[column].fillna("missing").str.rsplit(".", n=1).str[-1]
    return out

def causal_features(data: pd.DataFrame) -> pd.DataFrame:
    """Use only current or earlier raw transactions, never future rows or labels."""
    out = data.copy()
    card = out["card1"].astype("string").fillna("unknown")
    address = out["addr1"].astype("string").fillna("unknown")
    out["uid_card_addr"] = card + "_" + address
    out["card1_prior_count"] = out.groupby("card1", dropna=False).cumcount().astype("int32")
    out["addr1_prior_count"] = out.groupby("addr1", dropna=False).cumcount().astype("int32")
    uid_group = out.groupby("uid_card_addr", sort=False)
    out["uid_prior_count"] = uid_group.cumcount().astype("int32")
    out["uid_seconds_since_previous"] = uid_group["TransactionDT"].diff().fillna(-1).astype("float32")
    return out

def train_period_frequency(data: pd.DataFrame, train_end: int) -> pd.DataFrame:
    """Fit frequency maps on training rows only; unseen values get zero."""
    out = data.copy()
    for column in ("card1", "addr1", "uid_card_addr", "DeviceInfo"):
        values = out[column].astype("string").fillna("unknown")
        counts = values.iloc[:train_end].value_counts()
        out[f"{column}_train_frequency"] = values.map(counts).fillna(0).astype("float32")
    return out

def feature_columns(data: pd.DataFrame, train_end: int, include_history: bool) -> tuple[list[str], list[str]]:
    train = data.iloc[:train_end]
    excluded = {ID, TARGET, "uid_card_addr"}
    if not include_history:
        excluded |= {"card1_prior_count", "addr1_prior_count", "uid_prior_count", "uid_seconds_since_previous"}
    eligible = [c for c in data if c not in excluded and train[c].isna().mean() <= .98]
    categorical = [c for c in eligible if (data[c].dtype == "object" or str(data[c].dtype) == "string")
                   and train[c].nunique(dropna=True) <= 80]
    numeric = [c for c in eligible if c not in categorical and pd.api.types.is_numeric_dtype(data[c])]
    return numeric, categorical

def make_cluster_features(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame[["D1", "V70", "ProductCD", "card6"]].copy()
    out["log_amount"] = np.log1p(frame["TransactionAmt"].clip(lower=0))
    out["log_C1"] = np.log1p(frame["C1"].clip(lower=0))
    hour = (frame["TransactionDT"] // 3600 % 24).to_numpy()
    out["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    out["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    for column in CLUSTER_CATEGORICAL:
        out[column] = out[column].fillna("missing").astype(str)
    return out[CLUSTER_NUMERIC + CLUSTER_CATEGORICAL]

def make_items(frame: pd.DataFrame) -> pd.DataFrame:
    result = pd.DataFrame(index=frame.index)
    for column in ["ProductCD", "card4", "card6", "M1", "M4", "DeviceType", "has_identity"]:
        result[column] = frame[column].fillna("missing").astype(str)
    result["amount_band"] = pd.cut(
        frame["TransactionAmt"], bins=[-np.inf, 50, 100, 200, 500, np.inf],
        labels=["le50", "50to100", "100to200", "200to500", "gt500"],
    ).astype(str)
    phase = (frame["TransactionDT"] // 3600 % 24 // 6).astype("int8")
    result["hour_phase"] = phase.map({0: "phase0", 1: "phase1", 2: "phase2", 3: "phase3"})
    email = frame["P_emaildomain"].fillna("missing").str.lower()
    result["payer_email_group"] = email.where(email.isin(["gmail.com", "yahoo.com", "hotmail.com", "missing"]), "other")
    return result
