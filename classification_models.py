"""Consolidated project module; implementation grouped by responsibility."""
from __future__ import annotations

import argparse
import gc
import json
import statistics
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score, recall_score,
                             roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from data_processing import (ID, RANDOM_STATE, TARGET, make_preprocessor,
                             prepare_features, profile, stratified_load)
from feature_engineering import (add_features, causal_features, feature_columns,
                                 train_period_frequency)

warnings.filterwarnings("ignore", category=FutureWarning)

RANDOM_STATE = 42

TARGET = "isFraud"

ID = "TransactionID"

def baseline_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train IEEE-CIS fraud classifiers")
    parser.add_argument("--data-dir", type=Path, default=Path("."))
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--negative-sample", type=int, default=570_000,
                        help="Number of non-fraud transactions retained; 570000 retains the complete train set.")
    parser.add_argument("--xgb-estimators", type=int, default=250)
    parser.add_argument("--xgb-max-depth", type=int, default=6)
    parser.add_argument("--xgb-learning-rate", type=float, default=0.05)
    parser.add_argument("--threshold", type=float, default=None,
                        help="Optional fixed decision threshold. Default: choose validation F1 optimum.")
    return parser.parse_args()

def find_threshold(y_true: pd.Series, scores: np.ndarray) -> tuple[float, pd.DataFrame]:
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    curve = pd.DataFrame({"threshold": thresholds, "precision": precision[:-1], "recall": recall[:-1], "f1": f1})
    best = curve.iloc[int(curve["f1"].idxmax())]
    return float(best["threshold"]), curve

def evaluate(name: str, y_true: pd.Series, scores: np.ndarray, threshold: float, split: str) -> dict:
    prediction = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, prediction, labels=[0, 1]).ravel()
    return {"model": name, "split": split, "threshold": threshold,
            "pr_auc": average_precision_score(y_true, scores), "roc_auc": roc_auc_score(y_true, scores),
            "precision": precision_score(y_true, prediction, zero_division=0),
            "recall": recall_score(y_true, prediction, zero_division=0),
            "f1": f1_score(y_true, prediction, zero_division=0),
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}

def baseline_main() -> None:
    args = baseline_args()
    args.artifacts_dir.mkdir(parents=True, exist_ok=True)
    transactions = stratified_load(args.data_dir, args.negative_sample)
    identities = pd.read_csv(args.data_dir / "train_identity.csv")
    data = transactions.merge(identities, on=ID, how="left", validate="one_to_one")
    data["identity_present"] = data["DeviceType"].notna().astype("int8")
    data = add_features(data).sort_values("TransactionDT").reset_index(drop=True)
    (args.artifacts_dir / "data_profile.json").write_text(json.dumps(profile(data), ensure_ascii=False, indent=2), encoding="utf-8")

    X, numeric, categorical = prepare_features(data)
    y = data[TARGET].astype(int)
    n = len(data); train_end, valid_end = int(n * .70), int(n * .85)
    X_train, X_valid, X_test = X.iloc[:train_end], X.iloc[train_end:valid_end], X.iloc[valid_end:]
    y_train, y_valid, y_test = y.iloc[:train_end], y.iloc[train_end:valid_end], y.iloc[valid_end:]
    scale_weight = (y_train.eq(0).sum() / y_train.eq(1).sum())
    definitions = {
        # n_jobs=1 keeps the script compatible with restricted Windows teaching-lab environments.
        "logistic_regression": (LogisticRegression(max_iter=50, tol=1e-3, class_weight="balanced", solver="saga", n_jobs=1), True),
        "decision_tree": (DecisionTreeClassifier(max_depth=12, min_samples_leaf=30, class_weight="balanced", random_state=RANDOM_STATE), False),
        "random_forest": (RandomForestClassifier(n_estimators=80, max_depth=16, min_samples_leaf=12, class_weight="balanced_subsample", n_jobs=1, random_state=RANDOM_STATE), False),
        "xgboost": (XGBClassifier(n_estimators=args.xgb_estimators, max_depth=args.xgb_max_depth, learning_rate=args.xgb_learning_rate,
                                  subsample=.8, colsample_bytree=.8, min_child_weight=5, reg_lambda=5,
                                  scale_pos_weight=scale_weight, eval_metric="aucpr", n_jobs=1, random_state=RANDOM_STATE), False),
    }
    results: list[dict] = []; trained: dict[str, Pipeline] = {}; curves: dict[str, pd.DataFrame] = {}
    for name, (model, scale) in definitions.items():
        print(f"Training {name} ...", flush=True)
        pipeline = Pipeline([( "preprocess", make_preprocessor(numeric, categorical, scale)), ("model", model)])
        pipeline.fit(X_train, y_train)
        valid_scores = pipeline.predict_proba(X_valid)[:, 1]
        threshold, curve = find_threshold(y_valid, valid_scores) if args.threshold is None else (args.threshold, pd.DataFrame())
        results.append(evaluate(name, y_valid, valid_scores, threshold, "validation"))
        trained[name], curves[name] = pipeline, curve
    comparison = pd.DataFrame(results).sort_values("pr_auc", ascending=False)
    winner = comparison.iloc[0]["model"]
    winner_pipeline = trained[winner]
    winner_threshold = float(comparison.iloc[0]["threshold"])
    test_scores = winner_pipeline.predict_proba(X_test)[:, 1]
    comparison = pd.concat([comparison, pd.DataFrame([evaluate(winner, y_test, test_scores, winner_threshold, "test")])], ignore_index=True)
    comparison.to_csv(args.artifacts_dir / "model_comparison.csv", index=False)
    curves[winner].to_csv(args.artifacts_dir / "threshold_curve.csv", index=False)
    joblib.dump(winner_pipeline, args.artifacts_dir / "best_model.joblib")

    model = winner_pipeline.named_steps["model"]
    if hasattr(model, "feature_importances_"):
        feature_names = winner_pipeline.named_steps["preprocess"].get_feature_names_out()
        pd.DataFrame({"feature": feature_names, "importance": model.feature_importances_}).sort_values("importance", ascending=False).head(100).to_csv(args.artifacts_dir / "feature_importance.csv", index=False)
    config = {"random_state": RANDOM_STATE, "sample": {"all_fraud": True, "negative_sample": args.negative_sample},
              "split": "chronological 70%/15%/15%", "features": {"numeric": numeric, "categorical": categorical},
              "model_parameters": {"xgb_estimators": args.xgb_estimators, "xgb_max_depth": args.xgb_max_depth, "xgb_learning_rate": args.xgb_learning_rate},
              "selected_model": winner, "selected_threshold": winner_threshold}
    (args.artifacts_dir / "run_config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Best model: {winner}; validation PR-AUC={comparison.iloc[0]['pr_auc']:.4f}; threshold={winner_threshold:.4f}")

DATA_DIR = Path(".")

OUTPUT = Path("artifacts/improvement")

def improved_main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    print("Loading full labeled data ...", flush=True)
    tx = stratified_load(DATA_DIR, 570_000)
    identity = pd.read_csv(DATA_DIR / "train_identity.csv")
    identity["identity_present"] = np.int8(1)
    data = tx.merge(identity, on=ID, how="left", validate="one_to_one")
    data["identity_present"] = data["identity_present"].fillna(0).astype("int8")
    data = add_features(data).sort_values(["TransactionDT", ID], kind="stable").reset_index(drop=True)
    n = len(data)
    train_end, valid_end = int(n * .70), int(n * .85)
    assert n == 590_540 and data[TARGET].sum() == 20_663
    print(f"Rows: {n:,}; identity matches: {data['identity_present'].sum():,}", flush=True)

    data = causal_features(data)
    data = train_period_frequency(data, train_end)
    # Coded numerical identifiers have no meaningful order. Small-cardinality ones are OHE.
    for column in ("card3", "card5", "addr2"):
        data[column] = data[column].fillna("unknown").astype(str)
    y = data[TARGET].astype("int8")
    y_train, y_valid, y_test = y.iloc[:train_end], y.iloc[train_end:valid_end], y.iloc[valid_end:]
    weight = float(y_train.eq(0).sum() / y_train.eq(1).sum())
    experiments = [
        {"name": "frequency_300", "history": False, "estimators": 300, "depth": 6, "learning_rate": .05},
        {"name": "history_400", "history": True, "estimators": 400, "depth": 6, "learning_rate": .05},
        {"name": "history_deep_500", "history": True, "estimators": 500, "depth": 8, "learning_rate": .04},
    ]
    rows = []
    best: dict | None = None
    for spec in experiments:
        print(f"Training {spec['name']} ...", flush=True)
        numerical, categorical = feature_columns(data, train_end, spec["history"])
        columns = numerical + categorical
        preprocess = make_preprocessor(numerical, categorical, False)
        train_matrix = preprocess.fit_transform(data.loc[:train_end - 1, columns])
        valid_matrix = preprocess.transform(data.loc[train_end:valid_end - 1, columns])
        model = XGBClassifier(
            n_estimators=spec["estimators"], max_depth=spec["depth"],
            learning_rate=spec["learning_rate"], subsample=.8, colsample_bytree=.8,
            min_child_weight=5, reg_lambda=5, scale_pos_weight=weight,
            eval_metric="aucpr", early_stopping_rounds=35,
            tree_method="hist", n_jobs=1, random_state=RANDOM_STATE,
        )
        model.fit(train_matrix, y_train, eval_set=[(valid_matrix, y_valid)], verbose=False)
        scores = model.predict_proba(valid_matrix)[:, 1]
        threshold, curve = find_threshold(y_valid, scores)
        result = evaluate(spec["name"], y_valid, scores, threshold, "validation")
        result["best_iteration"] = int(model.best_iteration)
        rows.append(result)
        print(f"  PR-AUC={result['pr_auc']:.4f}, ROC-AUC={result['roc_auc']:.4f}, F1={result['f1']:.4f}, trees={model.best_iteration + 1}", flush=True)
        if best is None or result["pr_auc"] > best["result"]["pr_auc"]:
            best = {"spec": spec, "result": result, "preprocess": preprocess,
                    "model": model, "columns": columns, "curve": curve}
    assert best is not None
    pd.DataFrame(rows).sort_values("pr_auc", ascending=False).to_csv(OUTPUT / "validation_experiments.csv", index=False)
    # Test is inspected exactly once, after all choices have been fixed by validation.
    test_matrix = best["preprocess"].transform(data.loc[valid_end:, best["columns"]])
    test_scores = best["model"].predict_proba(test_matrix)[:, 1]
    test_result = evaluate(best["spec"]["name"], y_test, test_scores,
                           best["result"]["threshold"], "test")
    pd.DataFrame([test_result]).to_csv(OUTPUT / "selected_model_test.csv", index=False)
    best["curve"].to_csv(OUTPUT / "threshold_curve.csv", index=False)
    names = best["preprocess"].get_feature_names_out()
    pd.DataFrame({"feature": names, "importance": best["model"].feature_importances_}) \
        .sort_values("importance", ascending=False).head(100).to_csv(OUTPUT / "feature_importance.csv", index=False)
    joblib.dump(Pipeline([("preprocess", best["preprocess"]), ("model", best["model"])]),
                OUTPUT / "best_model.joblib")
    metadata = {"rows": n, "train_rows": train_end, "validation_rows": valid_end - train_end,
                "test_rows": n - valid_end, "identity_matches": int(data["identity_present"].sum()),
                "selected_experiment": best["spec"], "selected_features": best["columns"],
                "threshold": best["result"]["threshold"],
                "selection_metric": "validation average precision (PR-AUC)",
                "history_features": "strictly earlier raw transactions only",
                "frequency_mapping": "fit on training-period rows only"}
    (OUTPUT / "run_config.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Selected: {best['spec']['name']} | validation PR-AUC={best['result']['pr_auc']:.4f} | test PR-AUC={test_result['pr_auc']:.4f}", flush=True)

FOLDS = [(0.50, 0.60), (0.60, 0.70), (0.70, 0.85)]

SPECS = [
    {'name': 'depth8_lr004', 'depth': 8, 'learning_rate': .04, 'max_estimators': 800},
    {'name': 'depth6_lr004', 'depth': 6, 'learning_rate': .04, 'max_estimators': 900},
]

def temporal_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Rolling time validation for IEEE-CIS XGBoost')
    parser.add_argument('--data-dir', type=Path, default=Path('.'))
    parser.add_argument('--output-dir', type=Path, default=Path('artifacts/temporal_validation'))
    parser.add_argument('--jobs', type=int, default=8)
    return parser.parse_args()

def prepare_fold(data: pd.DataFrame, train_end: int):
    folded = train_period_frequency(data, train_end)
    for column in ('card3', 'card5', 'addr2'):
        folded[column] = folded[column].fillna('unknown').astype(str)
    numeric, categorical = feature_columns(folded, train_end, True)
    columns = numeric + categorical
    preprocess = make_preprocessor(numeric, categorical, False)
    train_matrix = preprocess.fit_transform(folded.iloc[:train_end][columns])
    return folded, columns, preprocess, train_matrix

def build_model(spec: dict, weight: float, jobs: int, early_stopping: bool) -> XGBClassifier:
    params = {'n_estimators': spec['max_estimators'], 'max_depth': spec['depth'],
              'learning_rate': spec['learning_rate'], 'subsample': .8,
              'colsample_bytree': .8, 'min_child_weight': 5, 'reg_lambda': 5,
              'scale_pos_weight': weight, 'eval_metric': 'aucpr', 'tree_method': 'hist',
              'n_jobs': jobs, 'random_state': RANDOM_STATE}
    if early_stopping:
        params['early_stopping_rounds'] = 45
    return XGBClassifier(**params)

def temporal_main() -> None:
    options = temporal_args()
    if options.jobs < 1:
        raise ValueError('--jobs must be positive')
    options.output_dir.mkdir(parents=True, exist_ok=True)
    data = load_full(options.data_dir)
    n = len(data)
    y = data[TARGET].astype('int8')
    fold_bounds = [(int(n * start), int(n * end)) for start, end in FOLDS]
    fold_rows: list[dict] = []
    oof_by_spec: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {s['name']: [] for s in SPECS}
    best_iterations: dict[str, list[int]] = {s['name']: [] for s in SPECS}
    print(f'Rows={n:,}; rolling folds={fold_bounds}; test starts at {int(.85*n):,}', flush=True)

    for fold_number, (train_end, valid_end) in enumerate(fold_bounds, 1):
        print(f'Preparing fold {fold_number}: train={train_end:,}, validation={valid_end-train_end:,}', flush=True)
        folded, columns, preprocess, train_matrix = prepare_fold(data, train_end)
        valid_matrix = preprocess.transform(folded.iloc[train_end:valid_end][columns])
        y_train, y_valid = y.iloc[:train_end], y.iloc[train_end:valid_end]
        weight = float(y_train.eq(0).sum() / y_train.eq(1).sum())
        for spec in SPECS:
            started = time.perf_counter()
            model = build_model(spec, weight, options.jobs, True)
            model.fit(train_matrix, y_train, eval_set=[(valid_matrix, y_valid)], verbose=False)
            scores = model.predict_proba(valid_matrix)[:, 1]
            threshold, _ = find_threshold(y_valid, scores)
            metrics = evaluate(spec['name'], y_valid, scores, threshold, f'fold_{fold_number}')
            best_iteration = int(model.best_iteration) + 1
            best_iterations[spec['name']].append(best_iteration)
            oof_by_spec[spec['name']].append((y_valid.to_numpy(copy=True), scores.copy()))
            fold_rows.append({**metrics, 'train_rows': train_end, 'validation_rows': valid_end-train_end,
                              'train_fraud_rate': float(y_train.mean()),
                              'validation_fraud_rate': float(y_valid.mean()),
                              'best_iteration': best_iteration,
                              'seconds': time.perf_counter() - started})
            print(f"  {spec['name']}: PR-AUC={metrics['pr_auc']:.5f}; ROC-AUC={metrics['roc_auc']:.5f}; trees={best_iteration}", flush=True)
            del model, scores
            gc.collect()
        del folded, preprocess, train_matrix, valid_matrix
        gc.collect()
        pd.DataFrame(fold_rows).to_csv(options.output_dir / 'fold_results.csv', index=False)

    fold_frame = pd.DataFrame(fold_rows)
    aggregate = []
    for spec in SPECS:
        folds = fold_frame.loc[fold_frame['model'].eq(spec['name'])]
        pairs = oof_by_spec[spec['name']]
        oof_y = np.concatenate([pair[0] for pair in pairs])
        oof_scores = np.concatenate([pair[1] for pair in pairs])
        threshold, curve = find_threshold(pd.Series(oof_y), oof_scores)
        aggregate.append({'model': spec['name'], 'mean_fold_pr_auc': float(folds['pr_auc'].mean()),
                          'std_fold_pr_auc': float(folds['pr_auc'].std(ddof=0)),
                          'mean_fold_roc_auc': float(folds['roc_auc'].mean()),
                          'pooled_oof_pr_auc': float(average_precision_score(oof_y, oof_scores)),
                          'pooled_oof_roc_auc': float(roc_auc_score(oof_y, oof_scores)),
                          'oof_f1_threshold': threshold,
                          'median_best_iteration': int(statistics.median(best_iterations[spec['name']]))})
        if spec['name'] == SPECS[0]['name'] or aggregate[-1]['mean_fold_pr_auc'] >= max(x['mean_fold_pr_auc'] for x in aggregate[:-1]):
            curve.to_csv(options.output_dir / f"{spec['name']}_oof_threshold_curve.csv", index=False)
    aggregate_frame = pd.DataFrame(aggregate).sort_values(['mean_fold_pr_auc', 'pooled_oof_pr_auc'], ascending=False)
    aggregate_frame.to_csv(options.output_dir / 'model_comparison.csv', index=False)
    best_name = str(aggregate_frame.iloc[0]['model'])
    spec = next(item for item in SPECS if item['name'] == best_name)
    final_train_end = int(n * .85)
    print(f'Final refit: {best_name}; train rows={final_train_end:,}; holdout rows={n-final_train_end:,}', flush=True)
    folded, columns, preprocess, train_matrix = prepare_fold(data, final_train_end)
    y_train, y_test = y.iloc[:final_train_end], y.iloc[final_train_end:]
    weight = float(y_train.eq(0).sum() / y_train.eq(1).sum())
    final_spec = {**spec, 'max_estimators': int(aggregate_frame.iloc[0]['median_best_iteration'])}
    model = build_model(final_spec, weight, options.jobs, False)
    model.fit(train_matrix, y_train, verbose=False)
    test_matrix = preprocess.transform(folded.iloc[final_train_end:][columns])
    test_scores = model.predict_proba(test_matrix)[:, 1]
    threshold = float(aggregate_frame.loc[aggregate_frame['model'].eq(best_name), 'oof_f1_threshold'].iloc[0])
    test_result = evaluate(best_name, y_test, test_scores, threshold, 'final_test')
    pd.DataFrame([test_result]).to_csv(options.output_dir / 'selected_model_test.csv', index=False)
    joblib.dump(Pipeline([('preprocess', preprocess), ('model', model)]), options.output_dir / 'best_model.joblib')
    summary = {'rows': n, 'folds': [{'fold': i+1, 'train_rows': bounds[0],
                                   'validation_rows': bounds[1]-bounds[0]} for i, bounds in enumerate(fold_bounds)],
               'final_train_rows': final_train_end, 'final_test_rows': n-final_train_end,
               'selected_model': best_name, 'selected_parameters': final_spec,
               'threshold_source': 'pooled out-of-fold predictions from rolling validation only',
               'selection_metric': 'mean PR-AUC over three chronological folds',
               'test_evaluated_once_after_selection': True,
               'test_result': test_result}
    (options.output_dir / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f"Selected={best_name}; rolling mean PR-AUC={aggregate_frame.iloc[0]['mean_fold_pr_auc']:.5f}; test PR-AUC={test_result['pr_auc']:.5f}", flush=True)

def augmentation_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Full-data XGBoost feature ablation')
    parser.add_argument('--data-dir', type=Path, default=Path('.'))
    parser.add_argument('--association-dir', type=Path, default=Path('artifacts/augmentation'))
    parser.add_argument('--cluster-file', type=Path, default=Path('artifacts/clustering/cluster_assignments.csv'))
    parser.add_argument('--baseline-dir', type=Path, default=Path('artifacts/improvement'))
    parser.add_argument('--output-dir', type=Path, default=Path('artifacts/augmentation'))
    parser.add_argument('--jobs', type=int, default=8, help='XGBoost training threads')
    return parser.parse_args()

def add_sidecar_features(data: pd.DataFrame, rule_file: Path, cluster_file: Path,
                         train_end: int, valid_end: int) -> pd.DataFrame:
    rules = pd.read_csv(rule_file, usecols=[ID, 'rule_hit_count'])
    clusters = pd.read_csv(cluster_file, usecols=[ID, 'split', 'cluster'])
    if len(rules) != len(data) or len(clusters) != len(data):
        raise AssertionError('Feature sidecars must cover the complete labeled dataset')
    if not rules[ID].is_unique or not clusters[ID].is_unique or not data[ID].is_unique:
        raise AssertionError('TransactionID must be unique in every input')
    hits = data[ID].map(rules.set_index(ID)['rule_hit_count'])
    assignments = clusters.set_index(ID)
    cluster = data[ID].map(assignments['cluster'])
    split = data[ID].map(assignments['split'])
    expected = np.where(data.index < train_end, 'train',
                        np.where(data.index < valid_end, 'validation', 'test'))
    if hits.isna().any() or cluster.isna().any() or not np.array_equal(split.to_numpy(), expected):
        raise AssertionError('Sidecar IDs or chronological splits do not match training data')
    data['rule_hit_count'] = hits.astype('uint8')
    data['cluster_id'] = 'cluster_' + cluster.astype('int8').astype(str)
    return data

def augmentation_main() -> None:
    options = augmentation_args()
    if options.jobs < 1:
        raise ValueError('--jobs must be positive')
    config = json.loads((options.baseline_dir / 'run_config.json').read_text(encoding='utf-8'))
    rule_summary = json.loads((options.association_dir / 'rule_analysis_summary.json').read_text(encoding='utf-8'))
    spec = config['selected_experiment']
    if spec['name'] != 'history_deep_500' or not spec['history']:
        raise ValueError('This ablation expects the saved full-history XGBoost baseline')
    baseline_validation = pd.read_csv(options.baseline_dir / 'validation_experiments.csv')
    baseline_validation = baseline_validation.loc[baseline_validation['model'].eq(spec['name'])].iloc[0]
    baseline_test = pd.read_csv(options.baseline_dir / 'selected_model_test.csv').iloc[0]
    print('Loading complete labeled data ...', flush=True)
    tx = stratified_load(options.data_dir, 570_000)
    identity = pd.read_csv(options.data_dir / 'train_identity.csv')
    identity['identity_present'] = np.int8(1)
    data = tx.merge(identity, on=ID, how='left', validate='one_to_one')
    data['identity_present'] = data['identity_present'].fillna(0).astype('int8')
    data = add_features(data).sort_values(['TransactionDT', ID], kind='stable').reset_index(drop=True)
    n = len(data)
    train_end, valid_end = int(.70 * n), int(.85 * n)
    if n != 590_540 or int(data[TARGET].sum()) != 20_663:
        raise AssertionError('Expected the complete IEEE-CIS labeled data')
    if [config['train_rows'], config['validation_rows'], config['test_rows']] != [train_end, valid_end-train_end, n-valid_end]:
        raise AssertionError('Baseline uses a different chronological split')
    if rule_summary['rows'] != n or rule_summary['selected_rules'] < 1:
        raise AssertionError('Rule analysis does not match this dataset')
    data = causal_features(data)
    data = train_period_frequency(data, train_end)
    for column in ('card3', 'card5', 'addr2'):
        data[column] = data[column].fillna('unknown').astype(str)
    data = add_sidecar_features(data, options.association_dir / 'rule_hit_features.csv',
                                options.cluster_file, train_end, valid_end)
    if int(data['rule_hit_count'].max()) > rule_summary['selected_rules']:
        raise AssertionError('Rule hit count exceeds the selected rule count')
    y = data[TARGET].astype('int8')
    y_train, y_valid, y_test = y.iloc[:train_end], y.iloc[train_end:valid_end], y.iloc[valid_end:]
    weight = float(y_train.eq(0).sum() / y_train.eq(1).sum())
    options.output_dir.mkdir(parents=True, exist_ok=True)
    rows = [{**baseline_validation.to_dict(), 'added_features': 'none', 'delta_pr_auc': 0.0}]
    best = None
    for name, use_cluster, use_rules in [('cluster_only', True, False),
                                          ('rules_only', False, True),
                                          ('cluster_and_rules', True, True)]:
        print('Training', name, flush=True)
        numeric, categorical = feature_columns(data, train_end, True)
        if not use_rules:
            numeric.remove('rule_hit_count')
        if not use_cluster:
            categorical.remove('cluster_id')
        columns = numeric + categorical
        preprocess = make_preprocessor(numeric, categorical, False)
        train_matrix = preprocess.fit_transform(data.iloc[:train_end][columns])
        valid_matrix = preprocess.transform(data.iloc[train_end:valid_end][columns])
        model = XGBClassifier(n_estimators=spec['estimators'], max_depth=spec['depth'],
                              learning_rate=spec['learning_rate'], subsample=.8, colsample_bytree=.8,
                              min_child_weight=5, reg_lambda=5, scale_pos_weight=weight,
                              eval_metric='aucpr', early_stopping_rounds=35, tree_method='hist',
                              n_jobs=options.jobs, random_state=RANDOM_STATE)
        model.fit(train_matrix, y_train, eval_set=[(valid_matrix, y_valid)], verbose=False)
        scores = model.predict_proba(valid_matrix)[:, 1]
        threshold, curve = find_threshold(y_valid, scores)
        result = evaluate(name, y_valid, scores, threshold, 'validation')
        result.update({'best_iteration': int(model.best_iteration),
                       'added_features': ','.join(x for x, use in [('cluster_id', use_cluster),
                                                                      ('rule_hit_count', use_rules)] if use),
                       'delta_pr_auc': result['pr_auc'] - float(baseline_validation['pr_auc'])})
        rows.append(result)
        print(name, 'validation PR-AUC', round(result['pr_auc'], 6),
              'delta', round(result['delta_pr_auc'], 6), flush=True)
        if best is None or result['pr_auc'] > best['result']['pr_auc']:
            best = {'result': result, 'preprocess': preprocess, 'model': model,
                    'columns': columns, 'curve': curve}
        del train_matrix, valid_matrix, scores
        gc.collect()
    assert best is not None
    pd.DataFrame(rows).to_csv(options.output_dir / 'validation_ablation.csv', index=False)
    joblib.dump(Pipeline([('preprocess', best['preprocess']), ('model', best['model'])]),
                options.output_dir / 'best_candidate.joblib')
    best['curve'].to_csv(options.output_dir / 'best_candidate_threshold_curve.csv', index=False)
    pd.DataFrame({'feature': best['preprocess'].get_feature_names_out(),
                  'importance': best['model'].feature_importances_}).sort_values(
        'importance', ascending=False).head(100).to_csv(options.output_dir / 'best_candidate_importance.csv', index=False)
    improved = best['result']['pr_auc'] > float(baseline_validation['pr_auc'])
    if improved:
        test_matrix = best['preprocess'].transform(data.iloc[valid_end:][best['columns']])
        test_scores = best['model'].predict_proba(test_matrix)[:, 1]
        test_result = evaluate(best['result']['model'], y_test, test_scores,
                               best['result']['threshold'], 'test')
        source = 'new_candidate_evaluation'
    else:
        test_result = baseline_test.to_dict()
        source = 'existing_baseline_evaluation'
    pd.DataFrame([{**test_result, 'source': source}]).to_csv(
        options.output_dir / 'selected_model_test.csv', index=False)
    summary = {'rows': n, 'split_sizes': {'train': train_end, 'validation': valid_end-train_end, 'test': n-valid_end},
               'baseline_model': spec['name'], 'baseline_validation_pr_auc': float(baseline_validation['pr_auc']),
               'baseline_test_pr_auc': float(baseline_test['pr_auc']),
               'best_candidate': best['result']['model'],
               'best_candidate_validation_pr_auc': float(best['result']['pr_auc']),
               'selected_model': best['result']['model'] if improved else spec['name'],
               'selected_test_pr_auc': float(test_result['pr_auc']), 'test_source': source,
               'selection_metric': 'validation average precision',
               'rule_selection': 'training split only',
               'feature_dependencies': ['rule_feature_analysis.py', 'artifacts/augmentation/selected_rules.csv',
                                        'artifacts/clustering/cluster_model.joblib', 'improve_model.py']}
    (options.output_dir / 'model_ablation_summary.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print('Selected', summary['selected_model'], 'test PR-AUC', round(summary['selected_test_pr_auc'], 6), flush=True)
