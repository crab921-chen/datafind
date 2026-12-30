"""Consolidated project module; implementation grouped by responsibility."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from feature_engineering import (ID, TARGET, RAW_COLUMNS, add_features,
                                 causal_features, make_cluster_features)

RANDOM_STATE = 42
DATA = Path(".")
OUTPUT = Path("artifacts/step1")
PERCENTILES = [.25, .50, .75, .95, .99]
PAIR_COLUMNS = ["TransactionDT", "TransactionAmt", "card1", "addr1", "C1", "C14", "D1", "D4", "V70"]
CATEGORY_COLUMNS = ["ProductCD", "card4", "card6", "M1", "M4", "P_emaildomain", "DeviceType", "id_12"]
TRANSACTION_COLUMNS = [ID, TARGET, "TransactionDT", "TransactionAmt", "ProductCD", "card4", "card6", "M1", "M4", "P_emaildomain"]

def stratified_load(data_dir: Path, negative_sample: int) -> pd.DataFrame:
    """Read train transactions in chunks, retaining all positive rows and sampled negatives."""
    path = data_dir / "train_transaction.csv"
    rng = np.random.default_rng(RANDOM_STATE)
    positives: list[pd.DataFrame] = []
    negatives: list[pd.DataFrame] = []
    # Bernoulli sampling is memory-efficient; exact target is enforced after concatenation.
    rate = min(1.0, negative_sample / 570_000)
    for chunk in pd.read_csv(path, chunksize=50_000):
        positives.append(chunk.loc[chunk[TARGET].eq(1)])
        negatives.append(chunk.loc[(chunk[TARGET].eq(0)) & (rng.random(len(chunk)) < rate)])
    pos = pd.concat(positives, ignore_index=True)
    neg = pd.concat(negatives, ignore_index=True)
    if len(neg) > negative_sample:
        neg = neg.sample(negative_sample, random_state=RANDOM_STATE)
    frame = pd.concat([pos, neg], ignore_index=True)
    return frame.sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)

def profile(frame: pd.DataFrame) -> dict:
    numeric = frame.select_dtypes(include=np.number)
    amount = frame["TransactionAmt"]
    return {
        "rows": int(len(frame)),
        "columns": int(frame.shape[1]),
        "fraud_count": int(frame[TARGET].sum()),
        "fraud_rate": float(frame[TARGET].mean()),
        "identity_match_rate": float(frame["identity_present"].mean()),
        "top_missing_columns": frame.isna().mean().sort_values(ascending=False).head(30).round(5).to_dict(),
        "transaction_amount": {k: float(v) for k, v in amount.describe(percentiles=[.25, .5, .75, .95, .99]).items()},
        "numeric_feature_count": int(numeric.shape[1]),
    }

def prepare_features(frame: pd.DataFrame) -> tuple[pd.DataFrame, list[str], list[str]]:
    drop = {TARGET, ID}
    candidate = [c for c in frame.columns if c not in drop and frame[c].isna().mean() <= 0.98]
    # Extremely high-cardinality strings make OHE impractical and are excluded deliberately.
    categorical = [c for c in candidate if frame[c].dtype == "object" and frame[c].nunique(dropna=True) <= 80]
    numeric = [c for c in candidate if c not in categorical and pd.api.types.is_numeric_dtype(frame[c])]
    return frame[categorical + numeric], numeric, categorical

def make_preprocessor(numeric: list[str], categorical: list[str], scale_numeric: bool) -> ColumnTransformer:
    num_steps = [("imputer", SimpleImputer(strategy="median", add_indicator=True))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))
    return ColumnTransformer([
        ("numeric", Pipeline(num_steps), numeric),
        ("categorical", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=10)),
        ]), categorical),
    ], remainder="drop")

def load_data(data_dir: Path) -> pd.DataFrame:
    frame = pd.read_csv(data_dir / "train_transaction.csv", usecols=RAW_COLUMNS)
    identity_ids = pd.read_csv(data_dir / "train_identity.csv", usecols=[ID])[ID]
    frame["has_identity"] = frame[ID].isin(identity_ids).astype("int8")
    frame.sort_values(["TransactionDT", ID], kind="stable", inplace=True)
    return frame.reset_index(drop=True)

def load_transactions(data_dir: Path) -> pd.DataFrame:
    frame = pd.read_csv(data_dir / "train_transaction.csv", usecols=TRANSACTION_COLUMNS)
    identity = pd.read_csv(data_dir / "train_identity.csv", usecols=[ID, "DeviceType"])
    identity["has_identity"] = "yes"
    frame = frame.merge(identity, on=ID, how="left", validate="one_to_one")
    frame["has_identity"] = frame["has_identity"].fillna("no")
    frame.sort_values(["TransactionDT", ID], kind="stable", inplace=True)
    return frame.reset_index(drop=True)

def load_full(data_dir: Path) -> pd.DataFrame:
    tx = stratified_load(data_dir, 570_000)
    identity = pd.read_csv(data_dir / 'train_identity.csv')
    identity['identity_present'] = np.int8(1)
    data = tx.merge(identity, on=ID, how='left', validate='one_to_one')
    data['identity_present'] = data['identity_present'].fillna(0).astype('int8')
    data = add_features(data).sort_values(['TransactionDT', ID], kind='stable').reset_index(drop=True)
    if len(data) != 590_540 or int(data[TARGET].sum()) != 20_663:
        raise AssertionError('Expected all 590,540 labeled transactions')
    return causal_features(data)

def describe_source(frame: pd.DataFrame, source: str, total_rows: int) -> pd.DataFrame:
    """Identity columns include absent left-join rows in their missing counts."""
    columns = [column for column in frame if column not in (ID, TARGET)]
    missing = frame[columns].isna().sum() + total_rows - len(frame)
    unique = frame[columns].nunique(dropna=True)
    numeric = frame[columns].select_dtypes(include=np.number)
    summary = numeric.describe(percentiles=PERCENTILES).T if not numeric.empty else pd.DataFrame()
    class_mean = numeric.groupby(frame[TARGET]).mean().T if not numeric.empty else pd.DataFrame()
    target_corr = numeric.corrwith(frame[TARGET]) if not numeric.empty else pd.Series(dtype=float)
    records = []
    for column in columns:
        series = frame[column]
        is_numeric = pd.api.types.is_numeric_dtype(series)
        counts = series.value_counts(dropna=True).head(1) if not is_numeric else pd.Series(dtype=int)
        row = {"source": source, "feature": column, "dtype": str(series.dtype),
               "kind": "numeric" if is_numeric else "categorical",
               "present_count": int(total_rows - missing[column]),
               "missing_count": int(missing[column]),
               "missing_rate": float(missing[column] / total_rows),
               "unique_non_null": int(unique[column]),
               "most_common_value": str(counts.index[0]) if len(counts) else None,
               "most_common_count": int(counts.iloc[0]) if len(counts) else None}
        if is_numeric:
            stats = summary.loc[column]
            row.update({"mean": stats["mean"], "std": stats["std"],
                        "min": stats["min"], "p25": stats["25%"],
                        "median": stats["50%"], "p75": stats["75%"],
                        "p95": stats["95%"], "p99": stats["99%"],
                        "max": stats["max"],
                        "mean_normal": class_mean.loc[column, 0],
                        "mean_fraud": class_mean.loc[column, 1],
                        "pearson_with_fraud": target_corr[column]})
        records.append(row)
    return pd.DataFrame.from_records(records)

def category_relationships(transactions: pd.DataFrame, identities: pd.DataFrame) -> pd.DataFrame:
    identity_columns = [column for column in CATEGORY_COLUMNS if column in identities]
    joined = transactions[[ID, TARGET]].merge(identities[[ID] + identity_columns], on=ID, how="left", validate="one_to_one")
    rows = []
    for column in CATEGORY_COLUMNS:
        values = joined[column] if column in identity_columns else transactions[column]
        values = values.astype("string").fillna("<missing>")
        grouped = pd.DataFrame({"category": values, TARGET: transactions[TARGET]}).groupby("category")[TARGET].agg(["size", "sum", "mean"])
        for category, result in grouped.sort_values("size", ascending=False).head(15).iterrows():
            rows.append({"feature": column, "category": category,
                         "transactions": int(result["size"]),
                         "frauds": int(result["sum"]),
                         "fraud_rate": float(result["mean"])})
    return pd.DataFrame(rows)

def pairwise_relationships(transactions: pd.DataFrame, identities: pd.DataFrame) -> pd.DataFrame:
    identity_columns = [column for column in PAIR_COLUMNS if column in identities]
    selected = transactions[[ID] + [column for column in PAIR_COLUMNS if column in transactions]]
    selected = selected.merge(identities[[ID] + identity_columns], on=ID, how="left", validate="one_to_one")
    selected = selected[PAIR_COLUMNS]
    correlation = selected.corr(method="pearson", min_periods=1000)
    present = selected.notna()
    rows = []
    for index, first in enumerate(PAIR_COLUMNS):
        for second in PAIR_COLUMNS[index + 1:]:
            value = correlation.loc[first, second]
            if pd.notna(value):
                rows.append({"feature_a": first, "feature_b": second,
                             "pairwise_observed_rows": int((present[first] & present[second]).sum()),
                             "pearson_r": float(value)})
    return pd.DataFrame(rows).assign(abs_r=lambda table: table.pearson_r.abs()).sort_values("abs_r", ascending=False).drop(columns="abs_r")

def analyze_main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    print("Reading all labeled transactions ...", flush=True)
    transactions = pd.read_csv(DATA / "train_transaction.csv", low_memory=False)
    identities = pd.read_csv(DATA / "train_identity.csv", low_memory=False)
    assert transactions[ID].is_unique and identities[ID].is_unique
    n = len(transactions)
    identities = identities.merge(transactions[[ID, TARGET]], on=ID, how="left", validate="one_to_one")
    identity_present = transactions[ID].isin(identities[ID]).astype("int8")
    transactions["identity_present"] = identity_present
    print("Profiling all raw features ...", flush=True)
    stats = pd.concat([describe_source(transactions, "transaction", n),
                       describe_source(identities, "identity", n)], ignore_index=True)
    stats.to_csv(OUTPUT / "all_feature_statistics.csv", index=False, encoding="utf-8-sig")
    category_relationships(transactions, identities).to_csv(OUTPUT / "category_fraud_rates.csv", index=False, encoding="utf-8-sig")
    pairwise_relationships(transactions, identities).to_csv(OUTPUT / "selected_feature_correlations.csv", index=False, encoding="utf-8-sig")
    amount_groups = pd.qcut(transactions["TransactionAmt"], q=[0, .25, .50, .75, .95, .99, 1], duplicates="drop")
    pd.DataFrame({"amount_band": amount_groups.astype(str), TARGET: transactions[TARGET]}).groupby("amount_band")[TARGET].agg(["size", "sum", "mean"]).rename(columns={"size": "transactions", "sum": "frauds", "mean": "fraud_rate"}).to_csv(OUTPUT / "amount_band_fraud_rates.csv", encoding="utf-8-sig")
    week = (transactions["TransactionDT"] // 604800).astype(int)
    pd.DataFrame({"relative_week": week, TARGET: transactions[TARGET]}).groupby("relative_week")[TARGET].agg(["size", "sum", "mean"]).rename(columns={"size": "transactions", "sum": "frauds", "mean": "fraud_rate"}).to_csv(OUTPUT / "weekly_fraud_rates.csv", encoding="utf-8-sig")
    metadata = {"total_transactions": n, "fraud_count": int(transactions[TARGET].sum()),
                "fraud_rate": float(transactions[TARGET].mean()),
                "identity_matches": int(identity_present.sum()),
                "identity_match_rate": float(identity_present.mean()),
                "raw_feature_count_including_identity_flag": len(stats),
                "numeric_features": int(stats.kind.eq("numeric").sum()),
                "categorical_features": int(stats.kind.eq("categorical").sum()),
                "features_over_98pct_missing": int(stats.missing_rate.gt(.98).sum()),
                "pairwise_correlation_scope": PAIR_COLUMNS,
                "note": "Descriptive statistics on all labeled data; not used to fit or select models. Correlation is association, not causation."}
    (OUTPUT / "summary.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(metadata, ensure_ascii=False), flush=True)
