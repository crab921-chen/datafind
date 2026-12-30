"""Local API for the course-project dashboard."""
from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
import threading
import time
import uuid
from functools import lru_cache
from pathlib import Path

import numpy as np
from flask import Flask, jsonify, request, send_from_directory

from classification_models import evaluate

ROOT = Path(sys.executable).resolve().parent if getattr(sys, 'frozen', False) else Path(__file__).resolve().parent
BUNDLE_ROOT = Path(getattr(sys, '_MEIPASS', ROOT))
ART = ROOT / 'artifacts'
RUNS = ART / 'dashboard_runs'
RUNS.mkdir(exist_ok=True)
app = Flask(__name__, static_folder=str(BUNDLE_ROOT / 'frontend' / 'dist'), static_url_path='')
jobs: dict[str, dict] = {}
job_lock = threading.Lock()
SIZES = {10, 30, 50, 70, 100}
LIMITS = {
    'xgboost': {'n_estimators': (50, 900, 250), 'max_depth': (2, 12, 8), 'learning_rate': (.01, .3, .04)},
    'random_forest': {'n_estimators': (20, 200, 80), 'max_depth': (3, 30, 16), 'min_samples_leaf': (1, 50, 12)},
    'decision_tree': {'max_depth': (2, 30, 12), 'min_samples_leaf': (1, 100, 30)},
    'logistic_regression': {'C': (.01, 10, 1), 'max_iter': (30, 300, 80)},
    'kmeans': {'n_clusters': (2, 15, 8), 'batch_size': (256, 8192, 4096), 'max_iter': (20, 200, 100)},
    'association': {'min_support': (.001, .02, .001), 'min_confidence': (.06, .5, .06),
                    'min_lift': (1.5, 10, 1.5)},
}
INTEGER_PARAMS = {'n_estimators', 'max_depth', 'min_samples_leaf', 'max_iter', 'n_clusters', 'batch_size'}


def rows(path: Path) -> list[dict]:
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def document(path: Path) -> dict:
    return json.loads(path.read_text(encoding='utf-8'))


@lru_cache(maxsize=1)
def preview_source():
    """A fixed, unlabeled sample for the small interactive clustering preview."""
    import joblib
    import pandas as pd
    from sklearn.decomposition import PCA
    from feature_engineering import RAW_COLUMNS, make_cluster_features as make_features

    frame = pd.read_csv(ROOT / 'train_transaction.csv', usecols=RAW_COLUMNS, nrows=50_000)
    sample = frame.sample(n=1_200, random_state=42).sort_values(['TransactionDT', 'TransactionID'])
    features = make_features(sample)
    saved = joblib.load(ART / 'clustering' / 'cluster_model.joblib')
    matrix = saved.named_steps['preprocess'].transform(features).astype('float32')
    positions = PCA(n_components=2, random_state=42).fit_transform(matrix)
    histograms = []
    lower = min(float(features[name].min()) for name in ('log_amount', 'log_C1'))
    upper = max(float(features[name].max()) for name in ('log_amount', 'log_C1'))
    bins = np.linspace(lower, upper, 29)
    for name, label in [('log_amount', 'log(交易金额 + 1)'), ('log_C1', 'log(C1 + 1)')]:
        values = features[name].dropna().to_numpy()
        counts, bounds = np.histogram(values, bins=bins)
        histograms.append({'name': label, 'values': counts.tolist(),
                           'centers': ((bounds[:-1] + bounds[1:]) / 2).round(2).tolist()})
    return matrix, positions, histograms


@app.get('/api/preview')
def cluster_preview():
    try:
        k = int(request.args.get('k', 3))
        iterations = int(request.args.get('max_iter', 80))
        if not 2 <= k <= 15 or not 20 <= iterations <= 200:
            raise ValueError('预览参数超出范围')
        from sklearn.cluster import MiniBatchKMeans
        matrix, positions, histograms = preview_source()
        labels = MiniBatchKMeans(n_clusters=k, max_iter=iterations, batch_size=256,
                                 n_init=3, random_state=42).fit_predict(matrix)
        order = np.random.default_rng(42).choice(len(labels), size=min(480, len(labels)), replace=False)
        dots = [[round(float(positions[i, 0]), 3), round(float(positions[i, 1]), 3), int(labels[i])]
                for i in order]
        return jsonify(k=k, max_iter=iterations, rows=len(labels), histograms=histograms,
                       points=dots, axes=['PCA 1', 'PCA 2'])
    except (ValueError, OSError) as exc:
        return jsonify(error=str(exc)), 400


@lru_cache(maxsize=5)
def selected_distribution(size: int) -> dict:
    """Describe the chronological prefix selected for an interactive run."""
    import pandas as pd

    pool_rows = int(590_540 * .85 * size / 100)
    frame = pd.read_csv(ROOT / 'train_transaction.csv',
                        usecols=['isFraud', 'TransactionAmt', 'C1'], nrows=pool_rows)
    bounds = np.linspace(0, 14, 29)
    histograms = []
    for column, label in [('TransactionAmt', 'log(交易金额 + 1)'), ('C1', 'log(C1 + 1)')]:
        values = np.log1p(frame[column].dropna().clip(lower=0).to_numpy())
        counts, _ = np.histogram(values, bins=bounds)
        histograms.append({'name': label, 'values': counts.tolist(),
                           'centers': ((bounds[:-1] + bounds[1:]) / 2).round(2).tolist()})
    fraud_count = int(frame['isFraud'].sum())
    return {'sample_pct': size, 'rows': len(frame), 'fraud_count': fraud_count,
            'fraud_rate': fraud_count / len(frame), 'histograms': histograms}


@app.get('/api/distribution')
def get_distribution():
    try:
        size = int(request.args.get('sample_pct', 10))
        if size not in SIZES:
            raise ValueError('数据集大小必须为 10、30、50、70 或 100%')
        return jsonify(selected_distribution(size))
    except (ValueError, OSError) as exc:
        return jsonify(error=str(exc)), 400


@lru_cache(maxsize=1)
def bootstrap() -> dict:
    return {
        'profile': document(ART / 'step1' / 'summary.json'),
        'features': rows(ART / 'step1' / 'all_feature_statistics.csv'),
        'categories': rows(ART / 'step1' / 'category_fraud_rates.csv'),
        'amount_bands': rows(ART / 'step1' / 'amount_band_fraud_rates.csv'),
        'weeks': rows(ART / 'step1' / 'weekly_fraud_rates.csv'),
        'correlations': rows(ART / 'step1' / 'selected_feature_correlations.csv'),
        'classifiers': rows(ART / 'model_comparison.csv'),
        'temporal': document(ART / 'temporal_validation' / 'summary.json'),
        'temporal_folds': rows(ART / 'temporal_validation' / 'fold_results.csv'),
        'cluster_selection': rows(ART / 'clustering' / 'k_selection.csv'),
        'cluster_profile': rows(ART / 'clustering' / 'cluster_profile.csv'),
        'association': document(ART / 'association' / 'summary.json'),
        'rules': rows(ART / 'association' / 'constrained_fraud_rules.csv'),
        'rule_coverage': document(ART / 'augmentation' / 'rule_analysis_summary.json'),
    }


@app.get('/api/bootstrap')
def get_bootstrap():
    try:
        return jsonify(bootstrap())
    except (OSError, ValueError) as exc:
        return jsonify(error=str(exc)), 500


def validated_config(payload: dict) -> dict:
    model = payload.get('model')
    if model not in LIMITS:
        raise ValueError('不支持的模型')
    size = payload.get('sample_pct')
    if type(size) is not int or size not in SIZES:
        raise ValueError('数据集大小必须为 10、30、50、70 或 100%')
    raw = payload.get('params', {})
    if not isinstance(raw, dict) or set(raw) - set(LIMITS[model]):
        raise ValueError('参数不属于所选模型')
    params = {}
    for name, (low, high, default) in LIMITS[model].items():
        value = raw.get(name, default)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not low <= value <= high:
            raise ValueError(f'{name} 超出允许范围')
        if name in INTEGER_PARAMS and int(value) != value:
            raise ValueError(f'{name} 必须为整数')
        params[name] = int(value) if name in INTEGER_PARAMS else float(value)
    return {'model': model, 'sample_pct': size, 'params': params}


def watch_job(job_id: str, process: subprocess.Popen):
    for line in process.stdout:
        line = line.strip()
        with job_lock:
            job = jobs[job_id]
            if line.startswith('EVENT '):
                try:
                    event = json.loads(line[6:])
                    job.update({key: value for key, value in event.items() if key != 'kind'})
                    if event.get('kind') == 'done':
                        job['status'] = 'completed'
                    elif event.get('kind') == 'error':
                        job['status'] = 'failed'
                except ValueError:
                    job['logs'].append('无法解析训练事件')
            elif line:
                job['logs'].append(line[-300:])
            job['logs'] = job['logs'][-12:]
    code = process.wait()
    with job_lock:
        job = jobs[job_id]
        if job['status'] == 'running':
            job['status'] = 'failed'
            job['error'] = f'训练进程退出，代码 {code}'
        job['finished_at'] = time.time()


def public_job(job: dict) -> dict:
    return {key: value for key, value in job.items() if key != 'process'}


@app.post('/api/jobs')
def start_job():
    try:
        config = validated_config(request.get_json(force=True) or {})
    except (ValueError, TypeError) as exc:
        return jsonify(error=str(exc)), 400
    with job_lock:
        if any(job['status'] == 'running' for job in jobs.values()):
            return jsonify(error='已有训练任务正在运行，请等待或停止后重试'), 409
        job_id = uuid.uuid4().hex
        if getattr(sys, 'frozen', False):
            command = [sys.executable, '--worker', json.dumps(config), job_id]
        else:
            command = [sys.executable, '-u', str(ROOT / 'dashboard_worker.py'), json.dumps(config), job_id]
        child_env = os.environ.copy()
        child_env['PYTHONIOENCODING'] = 'utf-8'
        child_env['PYTHONUTF8'] = '1'
        process = subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   text=True, encoding='utf-8', errors='replace', bufsize=1, env=child_env)
        jobs[job_id] = {'id': job_id, 'config': config, 'status': 'running', 'stage': '启动训练进程',
                        'progress': 0, 'unit': '', 'eta_seconds': None, 'logs': [],
                        'started_at': time.time(), 'process': process}
        threading.Thread(target=watch_job, args=(job_id, process), daemon=True).start()
        return jsonify(public_job(jobs[job_id])), 202


@app.get('/api/jobs/<job_id>')
def get_job(job_id: str):
    with job_lock:
        job = jobs.get(job_id)
        if job is None:
            return jsonify(error='任务不存在'), 404
        return jsonify(public_job(job))


@app.post('/api/jobs/<job_id>/cancel')
def cancel_job(job_id: str):
    with job_lock:
        job = jobs.get(job_id)
        if job is None:
            return jsonify(error='任务不存在'), 404
        if job['status'] == 'running':
            job['process'].terminate()
            job['status'] = 'cancelled'
            job['stage'] = '已手动停止'
        return jsonify(public_job(job))


@app.get('/api/jobs/<job_id>/threshold')
def threshold_job(job_id: str):
    with job_lock:
        job = jobs.get(job_id)
        if job is None or job['status'] != 'completed' or job['config']['model'] in ('kmeans', 'association'):
            return jsonify(error='此任务没有可调阈值的验证结果'), 404
    try:
        threshold = float(request.args.get('value', ''))
        if not 0 <= threshold <= 1:
            raise ValueError
    except ValueError:
        return jsonify(error='阈值必须在 0 到 1 之间'), 400
    with np.load(RUNS / f'{job_id}.npz') as data:
        metrics = evaluate(job['config']['model'], data['labels'], data['scores'], threshold, 'validation')
    return jsonify(metrics)


@app.get('/')
def index():
    return send_from_directory(app.static_folder, 'index.html')


if __name__ == '__main__':
    app.run(host='127.0.0.1', port=8000, threaded=True, debug=False)
