"""Consolidated project module; implementation grouped by responsibility."""
from __future__ import annotations

import argparse
import itertools
import json
import math
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from data_processing import ID, TARGET, load_data, load_transactions
from feature_engineering import (CLUSTER_CATEGORICAL, CLUSTER_NUMERIC, FRAUD_ITEM,
                                 ITEM_COLUMNS, RAW_COLUMNS, make_cluster_features,
                                 make_items)

CANDIDATE_K = [3, 4, 5, 6, 8]
RANDOM_STATE = 42

ID = "TransactionID"

TARGET = "isFraud"

FRAUD_ITEM = "isFraud=1"

ITEM_COLUMNS = ["ProductCD", "card4", "card6", "M1", "M4",
                "DeviceType", "has_identity", "amount_band",
                "hour_phase", "payer_email_group"]

TRANSACTION_COLUMNS = [ID, TARGET, "TransactionDT", "TransactionAmt",
                       "ProductCD", "card4", "card6",
                       "M1", "M4", "P_emaildomain"]

def association_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Full-data association mining for IEEE-CIS")
    parser.add_argument("--data-dir", type=Path, default=Path("."))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/association"))
    parser.add_argument("--min-support", type=float, default=.001)
    parser.add_argument("--min-confidence", type=float, default=.06)
    parser.add_argument("--min-lift", type=float, default=1.5)
    parser.add_argument("--min-antecedent-count", type=int, default=1000)
    parser.add_argument("--max-len", type=int, default=3)
    return parser.parse_args()

def pack_mask(mask: np.ndarray) -> int:
    return int.from_bytes(np.packbits(mask, bitorder="little").tobytes(), byteorder="little")

def item_masks(items: pd.DataFrame, labels: pd.Series, vocab: dict[str, list[str]]) -> dict[str, int]:
    bits = {}
    for column, values in vocab.items():
        array = items[column].to_numpy()
        for value in values:
            bits[f"{column}={value}"] = pack_mask(array == value)
    bits[FRAUD_ITEM] = pack_mask(labels.to_numpy() == 1)
    return bits

def item_group(item: str) -> str:
    return item.split("=", 1)[0]

def intersection_count(names: tuple[str, ...], masks: dict[str, int]) -> int:
    value = masks[names[0]]
    for name in names[1:]:
        value &= masks[name]
    return value.bit_count()

def apriori(masks: dict[str, int], min_count: int, max_len: int) -> dict[tuple[str, ...], int]:
    frequent = {(name,): bits.bit_count() for name, bits in masks.items() if bits.bit_count() >= min_count}
    previous = set(frequent)
    singles = sorted(name[0] for name in previous)
    for size in range(2, max_len + 1):
        current = {}
        for names in itertools.combinations(singles, size):
            if len({item_group(name) for name in names}) != size:
                continue
            if any(tuple(subset) not in previous for subset in itertools.combinations(names, size - 1)):
                continue
            count = intersection_count(names, masks)
            if count >= min_count:
                current[names] = count
        frequent.update(current)
        previous = set(current)
        if not previous:
            break
    return frequent

def eclat(masks: dict[str, int], min_count: int, max_len: int) -> dict[tuple[str, ...], int]:
    result: dict[tuple[str, ...], int] = {}
    initial = sorted((name, bits) for name, bits in masks.items() if bits.bit_count() >= min_count)

    def extend(prefix: tuple[str, ...], prefix_bits: int | None, options: list[tuple[str, int]]) -> None:
        for index, (name, bits) in enumerate(options):
            if item_group(name) in {item_group(item) for item in prefix}:
                continue
            combined = bits if prefix_bits is None else prefix_bits & bits
            count = combined.bit_count()
            if count < min_count:
                continue
            names = prefix + (name,)
            result[names] = count
            if len(names) < max_len:
                extend(names, combined, options[index + 1:])

    extend((), None, initial)
    return result

def rule_metrics(antecedent: tuple[str, ...], consequent: str, masks: dict[str, int], n: int) -> dict:
    antecedent_count = intersection_count(antecedent, masks)
    consequent_count = masks[consequent].bit_count()
    joint_count = intersection_count(antecedent + (consequent,), masks)
    confidence = joint_count / antecedent_count if antecedent_count else 0.0
    base_rate = consequent_count / n if n else 0.0
    return {"antecedent_count": antecedent_count, "joint_count": joint_count,
            "support": joint_count / n if n else 0.0, "confidence": confidence,
            "lift": confidence / base_rate if base_rate else 0.0}

def fraud_rules(masks: dict[str, int], n: int, min_count: int, min_confidence: float,
                min_lift: float, min_antecedent_count: int, max_len: int) -> list[dict]:
    """Push the required fraud consequent into the itemset search."""
    fraud_bits = masks[FRAUD_ITEM]
    frequent_with_fraud = [(name, bits) for name, bits in sorted(masks.items())
                           if name != FRAUD_ITEM and (bits & fraud_bits).bit_count() >= min_count]
    rows = []
    for size in range(1, min(max_len - 1, 2) + 1):
        for selected in itertools.combinations(frequent_with_fraud, size):
            names = tuple(name for name, _ in selected)
            if len({item_group(name) for name in names}) != size:
                continue
            metrics = rule_metrics(names, FRAUD_ITEM, masks, n)
            if metrics["joint_count"] < min_count or metrics["antecedent_count"] < min_antecedent_count:
                continue
            if metrics["confidence"] < min_confidence or metrics["lift"] < min_lift:
                continue
            rows.append({"antecedent": " AND ".join(names), "consequent": FRAUD_ITEM,
                         "antecedent_items": names, **metrics})
    return sorted(rows, key=lambda row: (-row["lift"], -row["joint_count"], row["antecedent"]))

def general_rules(frequent: dict[tuple[str, ...], int], n: int) -> pd.DataFrame:
    rows = []
    for itemset, count in frequent.items():
        if len(itemset) < 2 or FRAUD_ITEM in itemset or count / n < .005:
            continue
        for consequent in itemset:
            if consequent.startswith("has_identity="):
                continue
            antecedent = tuple(item for item in itemset if item != consequent)
            antecedent_count = frequent[antecedent]
            consequent_count = frequent[(consequent,)]
            confidence = count / antecedent_count
            lift = confidence / (consequent_count / n)
            if confidence >= .3 and lift >= 1.2:
                rows.append({"antecedent": " AND ".join(antecedent),
                             "consequent": consequent, "joint_count": count,
                             "support": count / n, "confidence": confidence, "lift": lift})
    return pd.DataFrame(rows, columns=["antecedent", "consequent", "joint_count", "support", "confidence", "lift"]).sort_values(["lift", "joint_count"], ascending=False)

def association_main() -> None:
    options = association_args()
    if not 0 < options.min_support < 1 or options.max_len not in (2, 3):
        raise ValueError("min-support must be in (0, 1), max-len must be 2 or 3")
    options.output_dir.mkdir(parents=True, exist_ok=True)
    frame = load_transactions(options.data_dir)
    n = len(frame)
    train_end, valid_end = int(.70 * n), int(.85 * n)
    items = make_items(frame)
    vocab = {column: sorted(items[column].iloc[:train_end].unique().tolist()) for column in ITEM_COLUMNS}
    slices = {"train": slice(0, train_end), "validation": slice(train_end, valid_end), "test": slice(valid_end, n)}
    masks = {split: item_masks(items.iloc[section], frame[TARGET].iloc[section], vocab) for split, section in slices.items()}
    split_sizes = {split: len(items.iloc[section]) for split, section in slices.items()}
    min_count = math.ceil(options.min_support * train_end)
    print(f"Rows={n:,}, train={train_end:,}, unique items={len(masks['train'])}, min_count={min_count}", flush=True)
    started = time.perf_counter()
    apriori_sets = apriori(masks["train"], min_count, options.max_len)
    apriori_seconds = time.perf_counter() - started
    started = time.perf_counter()
    eclat_sets = eclat(masks["train"], min_count, options.max_len)
    eclat_seconds = time.perf_counter() - started
    if apriori_sets != eclat_sets:
        raise AssertionError("Apriori and Eclat disagree on frequent itemsets")
    print(f"Frequent itemsets={len(apriori_sets):,}; Apriori={apriori_seconds:.2f}s; Eclat={eclat_seconds:.2f}s", flush=True)
    pd.DataFrame([{"items": " AND ".join(names), "length": len(names), "count": count,
                   "support": count / train_end} for names, count in apriori_sets.items()]).sort_values(["length", "support"], ascending=[True, False]).to_csv(options.output_dir / "frequent_itemsets.csv", index=False)
    general_rules(apriori_sets, train_end).to_csv(options.output_dir / "general_rules.csv", index=False)
    selected = fraud_rules(masks["train"], train_end, min_count, options.min_confidence, options.min_lift, options.min_antecedent_count, options.max_len)
    rows = []
    for rule in selected:
        row = {"antecedent": rule["antecedent"], "consequent": FRAUD_ITEM}
        for split in slices:
            metrics = rule_metrics(rule["antecedent_items"], FRAUD_ITEM, masks[split], split_sizes[split])
            row.update({f"{split}_{key}": value for key, value in metrics.items()})
        rows.append(row)
    pd.DataFrame(rows, columns=["antecedent", "consequent"] + [f"{split}_{key}" for split in slices for key in ["antecedent_count", "joint_count", "support", "confidence", "lift"]]).to_csv(options.output_dir / "constrained_fraud_rules.csv", index=False)
    summary = {"rows": n, "split_sizes": split_sizes, "base_fraud_rate": {split: masks[split][FRAUD_ITEM].bit_count() / split_sizes[split] for split in slices},
               "item_count": len(masks["train"]), "frequent_itemsets": len(apriori_sets),
               "general_rules": len(general_rules(apriori_sets, train_end)), "constrained_fraud_rules": len(rows),
               "apriori_seconds": apriori_seconds, "eclat_seconds": eclat_seconds,
               "algorithms_agree": True, "min_support": options.min_support, "min_count": min_count,
               "min_confidence": options.min_confidence, "min_lift": options.min_lift,
               "min_antecedent_count": options.min_antecedent_count, "max_itemset_length": options.max_len,
               "items": ITEM_COLUMNS, "selection_rule": "constraints and ranking use training split only"}
    (options.output_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Constrained fraud rules={len(rows):,}; general rules={summary['general_rules']:,}", flush=True)

def cluster_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Chronological transaction clustering")
    parser.add_argument("--data-dir", type=Path, default=Path("."))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/clustering"))
    parser.add_argument("--silhouette-sample", type=int, default=2500)
    return parser.parse_args()

def cluster_preprocessor() -> ColumnTransformer:
    return ColumnTransformer([
        ("numeric", Pipeline([
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("scaler", StandardScaler()),
        ]), CLUSTER_NUMERIC),
        ("categorical", OneHotEncoder(handle_unknown="ignore", dtype=np.float32), CLUSTER_CATEGORICAL),
    ], sparse_threshold=0)

def cluster_profile(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.groupby(["split", "cluster"], observed=True).agg(
        transactions=(ID, "size"), frauds=(TARGET, "sum"), fraud_rate=(TARGET, "mean"),
        median_amount=("TransactionAmt", "median"), mean_amount=("TransactionAmt", "mean"),
        median_C1=("C1", "median"), median_D1=("D1", "median"),
        identity_rate=("has_identity", "mean"),
    ).reset_index()

def clustering_main() -> None:
    options = cluster_args()
    if options.silhouette_sample < 100:
        raise ValueError("silhouette-sample must be at least 100")
    options.output_dir.mkdir(parents=True, exist_ok=True)
    frame = load_data(options.data_dir)
    n = len(frame)
    train_end, valid_end = int(.70 * n), int(.85 * n)
    features = make_cluster_features(frame)
    preprocessor = cluster_preprocessor()
    train_matrix = preprocessor.fit_transform(features.iloc[:train_end]).astype(np.float32)
    all_matrix = preprocessor.transform(features).astype(np.float32)
    assert train_matrix.shape[0] == train_end and TARGET not in features.columns
    sample_size = min(options.silhouette_sample, train_end)
    rng = np.random.default_rng(RANDOM_STATE)
    sample_idx = rng.choice(train_end, sample_size, replace=False)
    sample_matrix = train_matrix[sample_idx]
    scores = []
    fitted = {}
    for k in CANDIDATE_K:
        print(f"Clustering k={k} ...", flush=True)
        model = MiniBatchKMeans(n_clusters=k, batch_size=4096, max_iter=100, n_init=3,
                                random_state=RANDOM_STATE)
        model.fit(train_matrix)
        labels = model.predict(sample_matrix)
        score = silhouette_score(sample_matrix, labels) if len(np.unique(labels)) > 1 else -1.0
        train_counts = np.bincount(model.labels_, minlength=k)
        row = {"k": k, "silhouette_train_sample": float(score),
               "smallest_cluster_train": int(train_counts.min()),
               "smallest_cluster_share_train": float(train_counts.min() / train_end),
               "inertia": float(model.inertia_)}
        scores.append(row)
        fitted[k] = model
        print(f"  silhouette={score:.4f}, smallest share={row['smallest_cluster_share_train']:.3%}", flush=True)
    score_frame = pd.DataFrame(scores)
    score_frame.to_csv(options.output_dir / "k_selection.csv", index=False)
    feasible = score_frame.loc[score_frame["smallest_cluster_share_train"] >= .02]
    if feasible.empty:
        feasible = score_frame
    chosen_k = int(feasible.sort_values(["silhouette_train_sample", "k"], ascending=[False, True]).iloc[0]["k"])
    chosen = fitted[chosen_k]
    frame["cluster"] = chosen.predict(all_matrix).astype("int8")
    frame["split"] = np.where(frame.index < train_end, "train", np.where(frame.index < valid_end, "validation", "test"))
    frame[[ID, "split", "cluster", TARGET]].to_csv(options.output_dir / "cluster_assignments.csv", index=False)
    profile = cluster_profile(frame)
    profile.to_csv(options.output_dir / "cluster_profile.csv", index=False)
    joblib.dump(Pipeline([("preprocess", preprocessor), ("cluster", chosen)]), options.output_dir / "cluster_model.joblib")
    metadata = {"rows": n, "split_sizes": {"train": train_end, "validation": valid_end - train_end, "test": n - valid_end},
                "candidate_k": CANDIDATE_K, "selected_k": chosen_k,
                "selection_metric": "silhouette on fixed unlabeled training sample; minimum 2% train cluster when feasible",
                "silhouette_sample_size": sample_size, "random_state": RANDOM_STATE,
                "numeric_features": NUMERIC, "categorical_features": CATEGORICAL,
                "fraud_label_used_in_fitting_or_k_selection": False,
                "note": "Cluster fraud rates are post-fit descriptions, not predictive test metrics."}
    (options.output_dir / "summary.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Selected k={chosen_k}; saved {len(profile)} split-by-cluster profiles", flush=True)

NUMERIC = ["log_amount", "log_C1", "D1", "V70",
           "hour_sin", "hour_cos"]

CATEGORICAL = ["ProductCD", "card6"]

def rule_analysis_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Rule coverage and redundancy analysis')
    parser.add_argument('--data-dir', type=Path, default=Path('.'))
    parser.add_argument('--rules', type=Path, default=Path('artifacts/association/constrained_fraud_rules.csv'))
    parser.add_argument('--output-dir', type=Path, default=Path('artifacts/augmentation'))
    parser.add_argument('--max-rules', type=int, default=20)
    parser.add_argument('--min-marginal-count', type=int, default=250)
    parser.add_argument('--min-marginal-share', type=float, default=.10)
    parser.add_argument('--min-marginal-lift', type=float, default=1.5)
    return parser.parse_args()

def antecedents(frame: pd.DataFrame) -> list[tuple[str, ...]]:
    if frame.empty or not frame['consequent'].eq(FRAUD_ITEM).all():
        raise ValueError('Expected nonempty fraud-consequent rules')
    parsed = [tuple(text.split(' AND ')) for text in frame['antecedent']]
    if any(not parts or FRAUD_ITEM in parts for parts in parsed):
        raise ValueError('A rule antecedent contains the fraud label')
    return parsed

def mask_for(parts: tuple[str, ...], masks: dict[str, int]) -> int:
    match = masks[parts[0]]
    for part in parts[1:]:
        match &= masks[part]
    return match

def coverage(mask: int, fraud_mask: int, size: int) -> dict[str, float | int]:
    covered = mask.bit_count()
    frauds = (mask & fraud_mask).bit_count()
    positives = fraud_mask.bit_count()
    return {'covered': covered, 'frauds': frauds, 'coverage': covered / size,
            'precision': frauds / covered if covered else 0.0,
            'fraud_recall': frauds / positives if positives else 0.0}

def select_rules(rules: pd.DataFrame, masks: list[int], fraud_mask: int,
                 max_rules: int, min_count: int, min_share: float,
                 min_lift: float, base_rate: float) -> tuple[list[int], pd.DataFrame]:
    if max_rules < 1 or min_count < 1 or not 0 <= min_share <= 1 or min_lift < 1:
        raise ValueError('Invalid rule-selection limits')
    ranked = sorted(range(len(rules)), key=lambda i:
                    (-rules.iloc[i]['train_joint_count'] * (rules.iloc[i]['train_lift'] - 1),
                     -rules.iloc[i]['train_confidence'], rules.iloc[i]['antecedent']))
    selected: list[int] = []
    covered = 0
    decisions = []
    for index in ranked:
        row = rules.iloc[index]
        new = masks[index] & ~covered
        new_count = new.bit_count()
        new_fraud = (new & fraud_mask).bit_count()
        share = new_count / masks[index].bit_count()
        marginal_lift = new_fraud / new_count / base_rate if new_count else 0.0
        accepted = (len(selected) < max_rules and new_count >= min_count
                    and share >= min_share and marginal_lift >= min_lift)
        if accepted:
            selected.append(index)
            covered |= masks[index]
        decisions.append({'antecedent': row['antecedent'], 'train_antecedent_count': int(row['train_antecedent_count']),
                          'train_joint_count': int(row['train_joint_count']), 'train_lift': float(row['train_lift']),
                          'marginal_train_count': new_count, 'marginal_train_frauds': new_fraud,
                          'marginal_share': share, 'marginal_lift': marginal_lift,
                          'selected': accepted, 'selection_order': len(selected) if accepted else None})
    return selected, pd.DataFrame(decisions)

def cumulative_rows(parts: list[tuple[str, ...]], selected: list[int],
                    masks_by_split: dict[str, dict[str, int]], sizes: dict[str, int]) -> pd.DataFrame:
    rows = []
    for group, order in [('all_rules', list(range(len(parts)))), ('selected', selected)]:
        for split in ('train', 'validation'):
            masks = masks_by_split[split]
            union = 0
            for rank, index in enumerate(order, 1):
                match = mask_for(parts[index], masks)
                marginal = (match & ~union).bit_count()
                union |= match
                rows.append({'group': group, 'split': split, 'rank': rank,
                             'antecedent': ' AND '.join(parts[index]), 'marginal_count': marginal,
                             **coverage(union, masks[FRAUD_ITEM], sizes[split])})
    return pd.DataFrame(rows)

def unpack(mask: int, size: int) -> np.ndarray:
    raw = mask.to_bytes((size + 7) // 8, byteorder='little')
    return np.unpackbits(np.frombuffer(raw, dtype=np.uint8), bitorder='little', count=size)

def rule_analysis_main() -> None:
    options = rule_analysis_args()
    rules = pd.read_csv(options.rules)
    parts = antecedents(rules)
    frame = load_transactions(options.data_dir)
    items = make_items(frame)
    n = len(frame)
    train_end, valid_end = int(.70 * n), int(.85 * n)
    slices = {'train': slice(0, train_end), 'validation': slice(train_end, valid_end),
              'test': slice(valid_end, n)}
    vocab = {column: sorted(items[column].iloc[:train_end].unique().tolist()) for column in ITEM_COLUMNS}
    masks = {split: item_masks(items.iloc[section], frame[TARGET].iloc[section], vocab)
             for split, section in slices.items()}
    sizes = {split: len(items.iloc[section]) for split, section in slices.items()}
    train_masks = [mask_for(rule, masks['train']) for rule in parts]
    for index, match in enumerate(train_masks):
        if match.bit_count() != int(rules.iloc[index]['train_antecedent_count']):
            raise AssertionError('Rule count or chronological row alignment differs from mining output')
    base_rate = masks['train'][FRAUD_ITEM].bit_count() / train_end
    selected, decisions = select_rules(rules, train_masks, masks['train'][FRAUD_ITEM],
                                       options.max_rules, options.min_marginal_count,
                                       options.min_marginal_share, options.min_marginal_lift, base_rate)
    if not selected:
        raise RuntimeError('No rule passed the training-only redundancy filter')
    options.output_dir.mkdir(parents=True, exist_ok=True)
    decisions.to_csv(options.output_dir / 'rule_selection.csv', index=False)
    decisions.loc[decisions['selected']].sort_values('selection_order').to_csv(
        options.output_dir / 'selected_rules.csv', index=False)
    cumulative_rows(parts, selected, masks, sizes).to_csv(
        options.output_dir / 'cumulative_rule_coverage.csv', index=False)
    frequencies = Counter(item for rule in parts for item in rule)
    selected_frequencies = Counter(item for index in selected for item in parts[index])
    pd.DataFrame([{'condition': item, 'rule_frequency': count,
                   'selected_rule_frequency': selected_frequencies[item],
                   'train_transaction_count': masks['train'][item].bit_count()}
                  for item, count in sorted(frequencies.items(), key=lambda pair: (-pair[1], pair[0]))]).to_csv(
        options.output_dir / 'condition_frequency.csv', index=False)
    counts = np.zeros(n, dtype=np.uint8)
    summary = {'rows': n, 'split_sizes': sizes, 'candidate_rules': len(parts),
               'selected_rules': len(selected), 'selection_uses': 'training rows and labels only',
               'limits': {'max_rules': options.max_rules, 'min_marginal_count': options.min_marginal_count,
                          'min_marginal_share': options.min_marginal_share,
                          'min_marginal_lift': options.min_marginal_lift}, 'coverage': {}}
    for split, section in slices.items():
        split_masks = masks[split]
        all_union = 0
        selected_union = 0
        for rule in parts:
            all_union |= mask_for(rule, split_masks)
        for index in selected:
            match = mask_for(parts[index], split_masks)
            selected_union |= match
            counts[section] += unpack(match, sizes[split])
        summary['coverage'][split] = {'all': coverage(all_union, split_masks[FRAUD_ITEM], sizes[split]),
                                      'selected': coverage(selected_union, split_masks[FRAUD_ITEM], sizes[split])}
    pd.DataFrame({ID: frame[ID], 'rule_hit_count': counts}).to_csv(
        options.output_dir / 'rule_hit_features.csv', index=False)
    (options.output_dir / 'rule_analysis_summary.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print('Selected', len(selected), 'of', len(parts), 'rules', flush=True)
    print('Validation coverage:', summary['coverage']['validation'], flush=True)
