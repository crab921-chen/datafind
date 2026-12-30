"""Run one dashboard training experiment in an isolated cancellable process."""
from __future__ import annotations

import json
import math
import sys
import time
import traceback
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, precision_recall_curve, roc_curve,
                             silhouette_score)
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier, callback

from classification_models import evaluate, find_threshold
from cluster_association import (apriori, cluster_preprocessor, eclat, fraud_rules,
                                 item_masks, rule_metrics)
from data_processing import (ID, RANDOM_STATE, TARGET, TRANSACTION_COLUMNS,
                             make_preprocessor)
from feature_engineering import (FRAUD_ITEM, ITEM_COLUMNS, RAW_COLUMNS, add_features,
                                 causal_features, feature_columns, make_cluster_features as cluster_features,
                                 make_items, train_period_frequency)

ROOT = Path(sys.executable).resolve().parent if getattr(sys, 'frozen', False) else Path(__file__).resolve().parent
RUNS = ROOT / 'artifacts' / 'dashboard_runs'
TOTAL_ROWS = 590540


def emit(kind: str, **fields):
    print('EVENT ' + json.dumps({'kind': kind, **fields}, ensure_ascii=True), flush=True)


def points(x, y, limit=160):
    indices = np.unique(np.linspace(0, len(x) - 1, min(limit, len(x)), dtype=int))
    return [[round(float(x[i]), 6), round(float(y[i]), 6)] for i in indices]


class BoostProgress(callback.TrainingCallback):
    def __init__(self, total):
        self.total = total
        self.started = time.monotonic()

    def after_iteration(self, model, epoch, evals_log):
        current = epoch + 1
        if current == 1 or current % max(1, self.total // 30) == 0 or current == self.total:
            score = evals_log['validation_0']['aucpr'][-1]
            remaining = (time.monotonic() - self.started) * (self.total - current) / current
            emit('progress', stage='XGBoost 逐树训练', progress=50 + round(38 * current / self.total),
                 unit=f'{current}/{self.total} 棵树', eta_seconds=round(remaining),
                 latest_score=float(score))
        return False


def load_sample(config):
    pool = int(TOTAL_ROWS * .85 * config['sample_pct'] / 100)
    train_end = int(TOTAL_ROWS * .70 * config['sample_pct'] / 100)
    if config['sample_pct'] == 100:
        pool, train_end = int(TOTAL_ROWS * .85), int(TOTAL_ROWS * .70)
    emit('progress', stage='读取所选时间段的交易', progress=5, unit=f'建模池 {pool:,} 条', eta_seconds=None)
    if config['model'] == 'kmeans':
        frame = pd.read_csv(ROOT / 'train_transaction.csv', usecols=RAW_COLUMNS, nrows=pool)
    else:
        frame = pd.read_csv(ROOT / 'train_transaction.csv', nrows=pool)
    if not frame['TransactionDT'].is_monotonic_increasing:
        raise ValueError('原始交易未按时间排列，无法安全使用前缀采样')
    frame = frame.sort_values(['TransactionDT', ID], kind='stable').reset_index(drop=True)
    return frame, train_end


def classification(config, job_id):
    frame, train_end = load_sample(config)
    emit('progress', stage='连接身份表并生成历史特征', progress=18, unit='特征准备中')
    identity = pd.read_csv(ROOT / 'train_identity.csv')
    identity['identity_present'] = np.int8(1)
    frame = frame.merge(identity, on=ID, how='left', validate='one_to_one')
    frame['identity_present'] = frame['identity_present'].fillna(0).astype('int8')
    frame = causal_features(add_features(frame))
    frame = train_period_frequency(frame, train_end)
    for column in ('card3', 'card5', 'addr2'):
        frame[column] = frame[column].fillna('unknown').astype(str)
    numeric, categorical = feature_columns(frame, train_end, True)
    columns = numeric + categorical
    y_train = frame[TARGET].iloc[:train_end].astype('int8')
    y_valid = frame[TARGET].iloc[train_end:].astype('int8')
    model_name, params = config['model'], config['params']
    emit('progress', stage='仅用训练段拟合预处理器', progress=35, unit='编码与缺失值处理')
    preprocess = make_preprocessor(numeric, categorical, model_name == 'logistic_regression')
    train_matrix = preprocess.fit_transform(frame.iloc[:train_end][columns])
    valid_matrix = preprocess.transform(frame.iloc[train_end:][columns])
    weight = float(y_train.eq(0).sum() / y_train.eq(1).sum())
    history = []
    if model_name == 'xgboost':
        model = XGBClassifier(**params, subsample=.8, colsample_bytree=.8,
                              min_child_weight=5, reg_lambda=5, scale_pos_weight=weight,
                              eval_metric='aucpr', early_stopping_rounds=35, tree_method='hist',
                              n_jobs=2, random_state=RANDOM_STATE,
                              callbacks=[BoostProgress(params['n_estimators'])])
        emit('progress', stage='XGBoost 逐树训练', progress=50, unit='准备训练')
        model.fit(train_matrix, y_train, eval_set=[(valid_matrix, y_valid)], verbose=False)
        history = [[i + 1, float(value)] for i, value in enumerate(model.evals_result()['validation_0']['aucpr'])]
    elif model_name == 'random_forest':
        class_weight = {0: len(y_train) / (2 * int(y_train.eq(0).sum())),
                        1: len(y_train) / (2 * int(y_train.eq(1).sum()))}
        model = RandomForestClassifier(**params, class_weight=class_weight,
                                       warm_start=True, n_jobs=1, random_state=RANDOM_STATE)
        total = params['n_estimators']
        started = time.monotonic()
        for count in list(range(min(10, total), total, 10)) + [total]:
            model.n_estimators = count
            model.fit(train_matrix, y_train)
            score = model.predict_proba(valid_matrix)[:, 1]
            history.append([count, float(average_precision_score(y_valid, score))])
            remaining = (time.monotonic() - started) * (total - count) / count
            emit('progress', stage='随机森林逐批建树', progress=50 + round(38 * count / total),
                 unit=f'{count}/{total} 棵树', eta_seconds=round(remaining),
                 latest_score=history[-1][1])
    elif model_name == 'decision_tree':
        model = DecisionTreeClassifier(**params, class_weight='balanced', random_state=RANDOM_STATE)
        emit('progress', stage='决策树拟合中', progress=50, unit='树构建中，当前阶段无逐轮进度')
        model.fit(train_matrix, y_train)
        history = [[int(model.get_depth()), int(model.get_n_leaves())]]
    else:
        model = LogisticRegression(**params, class_weight='balanced', solver='saga',
                                   tol=.001, n_jobs=1, random_state=RANDOM_STATE)
        emit('progress', stage='逻辑回归求解中', progress=50, unit='求解器运行中，当前阶段无逐轮进度')
        model.fit(train_matrix, y_train)
        history = [[int(model.n_iter_[0]), 0]]
    emit('progress', stage='计算后续验证段指标', progress=91, unit='验证结果计算中', eta_seconds=None)
    scores = model.predict_proba(valid_matrix)[:, 1]
    threshold, _ = find_threshold(y_valid, scores)
    metrics = evaluate(model_name, y_valid, scores, threshold, 'validation')
    fpr, tpr, _ = roc_curve(y_valid, scores)
    precision, recall, _ = precision_recall_curve(y_valid, scores)
    names = preprocess.get_feature_names_out()
    values = np.abs(model.coef_[0]) if model_name == 'logistic_regression' else model.feature_importances_
    top = np.argsort(values)[-15:][::-1]
    importance = [{'feature': str(names[i]), 'importance': float(values[i])} for i in top]
    np.savez_compressed(RUNS / f'{job_id}.npz', labels=y_valid.to_numpy(), scores=scores)
    joblib.dump(Pipeline([('preprocess', preprocess), ('model', model)]), RUNS / f'{job_id}.joblib')
    result = {'metrics': metrics, 'train_rows': train_end, 'validation_rows': len(y_valid),
              'train_fraud_rate': float(y_train.mean()), 'validation_fraud_rate': float(y_valid.mean()),
              'sample_rows': len(frame), 'roc': points(fpr, tpr),
              'pr': points(recall[::-1], precision[::-1]), 'history': history,
              'importance': importance, 'feature_count': int(train_matrix.shape[1])}
    if model_name == 'xgboost':
        result['best_iteration'] = int(model.best_iteration) + 1
    elif model_name == 'decision_tree':
        result['tree_depth'] = int(model.get_depth())
        result['leaf_count'] = int(model.get_n_leaves())
    elif model_name == 'logistic_regression':
        result['solver_iterations'] = int(model.n_iter_[0])
        result['converged'] = int(model.n_iter_[0]) < params['max_iter']
    return result


def clustering(config, job_id):
    frame, train_end = load_sample(config)
    emit('progress', stage='生成聚类特征', progress=25, unit='不使用欺诈标签拟合')
    features = cluster_features(frame)
    preprocess = cluster_preprocessor()
    train_matrix = preprocess.fit_transform(features.iloc[:train_end]).astype('float32')
    valid_matrix = preprocess.transform(features.iloc[train_end:]).astype('float32')
    emit('progress', stage='MiniBatchKMeans 拟合中', progress=50,
         unit='库未提供逐迭代回调，拟合阶段不估计剩余时间')
    model = MiniBatchKMeans(**config['params'], n_init=3, random_state=RANDOM_STATE)
    model.fit(train_matrix)
    emit('progress', stage='计算簇画像与轮廓系数', progress=88, unit='验证簇分布')
    assignments = model.predict(valid_matrix)
    rng = np.random.default_rng(RANDOM_STATE)
    sample = rng.choice(train_end, min(1500, train_end), replace=False)
    silhouette = float(silhouette_score(train_matrix[sample], model.predict(train_matrix[sample])))
    groups = []
    for cluster in range(config['params']['n_clusters']):
        mask = assignments == cluster
        groups.append({'cluster': cluster, 'count': int(mask.sum()),
                       'fraud_rate': float(frame[TARGET].iloc[train_end:].to_numpy()[mask].mean()) if mask.any() else None})
    display = rng.choice(len(assignments), min(800, len(assignments)), replace=False)
    scatter = [[round(float(features['log_amount'].iloc[train_end + i]), 3),
                round(float(features['log_C1'].iloc[train_end + i]), 3), int(assignments[i])] for i in display
               if pd.notna(features['log_C1'].iloc[train_end + i])]
    joblib.dump(Pipeline([('preprocess', preprocess), ('cluster', model)]), RUNS / f'{job_id}.joblib')
    return {'sample_rows': len(frame), 'train_rows': train_end, 'validation_rows': len(assignments),
            'silhouette_train_sample': silhouette, 'inertia': float(model.inertia_),
            'iterations': int(model.n_iter_), 'groups': groups, 'scatter': scatter}


def association(config, job_id):
    pool = int(TOTAL_ROWS * .85 * config['sample_pct'] / 100)
    train_end = int(TOTAL_ROWS * .70 * config['sample_pct'] / 100)
    if config['sample_pct'] == 100:
        pool, train_end = int(TOTAL_ROWS * .85), int(TOTAL_ROWS * .70)
    emit('progress', stage='读取交易及身份字段', progress=8, unit=f'建模池 {pool:,} 条')
    frame = pd.read_csv(ROOT / 'train_transaction.csv', usecols=TRANSACTION_COLUMNS, nrows=pool)
    if not frame['TransactionDT'].is_monotonic_increasing:
        raise ValueError('原始交易未按时间排列')
    identity = pd.read_csv(ROOT / 'train_identity.csv', usecols=[ID, 'DeviceType'])
    identity['has_identity'] = 'yes'
    frame = frame.merge(identity, on=ID, how='left', validate='one_to_one')
    frame['has_identity'] = frame['has_identity'].fillna('no')
    frame = frame.sort_values(['TransactionDT', ID], kind='stable').reset_index(drop=True)
    emit('progress', stage='交易离散化与位掩码准备', progress=28, unit='按训练段确定词表')
    items = make_items(frame)
    vocab = {column: sorted(items[column].iloc[:train_end].unique().tolist()) for column in ITEM_COLUMNS}
    train_masks = item_masks(items.iloc[:train_end], frame[TARGET].iloc[:train_end], vocab)
    valid_masks = item_masks(items.iloc[train_end:], frame[TARGET].iloc[train_end:], vocab)
    limits = config['params']
    minimum = math.ceil(limits['min_support'] * train_end)
    emit('progress', stage='Apriori 频繁项集挖掘', progress=45, unit='最多三项集')
    sets = apriori(train_masks, minimum, 3)
    emit('progress', stage='Eclat 结果交叉核对', progress=65, unit='两种算法计数核对')
    if sets != eclat(train_masks, minimum, 3):
        raise ValueError('Apriori 与 Eclat 计数不一致')
    emit('progress', stage='筛选欺诈关联规则', progress=82, unit='仅按训练段筛选')
    candidates = fraud_rules(train_masks, train_end, minimum, limits['min_confidence'],
                             limits['min_lift'], max(100, round(1000 * config['sample_pct'] / 100)), 3)
    sample_rules = []
    for rule in candidates[:50]:
        row = {'antecedent': rule['antecedent'], 'train_support': rule['support'],
               'train_confidence': rule['confidence'], 'train_lift': rule['lift']}
        row.update({f'validation_{key}': value for key, value in
                    rule_metrics(rule['antecedent_items'], FRAUD_ITEM, valid_masks, len(frame) - train_end).items()})
        sample_rules.append(row)
    return {'sample_rows': len(frame), 'train_rows': train_end,
            'validation_rows': len(frame) - train_end, 'frequent_itemsets': len(sets),
            'rule_count': len(candidates), 'algorithms_agree': True,
            'rules': sample_rules}


def main(config=None, job_id=None):
    if config is None:
        config, job_id = json.loads(sys.argv[1]), sys.argv[2]
    RUNS.mkdir(exist_ok=True)
    started = time.monotonic()
    try:
        if config['model'] == 'kmeans':
            result = clustering(config, job_id)
        elif config['model'] == 'association':
            result = association(config, job_id)
        else:
            result = classification(config, job_id)
        result['seconds'] = round(time.monotonic() - started, 2)
        result['config'] = config
        (RUNS / f'{job_id}.json').write_text(json.dumps(result, ensure_ascii=False), encoding='utf-8')
        emit('done', status='completed', progress=100, stage='训练及验证完成',
             unit='结果已保存', eta_seconds=0, result=result)
    except Exception as exc:
        traceback.print_exc()
        emit('error', status='failed', stage='训练失败', error=str(exc), eta_seconds=None)
        sys.exit(1)


if __name__ == '__main__':
    main()
