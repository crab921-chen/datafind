"""Generate static figures from train.py artifacts; no UI is required."""
from pathlib import Path
import json

import matplotlib.pyplot as plt
import pandas as pd

ARTIFACTS = Path("artifacts")
FIGURES = ARTIFACTS / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)
plt.rcParams["axes.unicode_minus"] = False

comparison = pd.read_csv(ARTIFACTS / "model_comparison.csv")
validation = comparison.query("split == 'validation'").sort_values("pr_auc", ascending=True)
fig, ax = plt.subplots(figsize=(8, 4.5))
ax.barh(validation["model"], validation["pr_auc"], color="#3274a1")
ax.set(xlabel="PR-AUC", title="Validation-set model comparison")
for i, value in enumerate(validation["pr_auc"]):
    ax.text(value + .003, i, f"{value:.3f}", va="center")
ax.set_xlim(0, min(1, validation["pr_auc"].max() + .12))
fig.tight_layout(); fig.savefig(FIGURES / "model_comparison.png", dpi=180); plt.close(fig)

importance = pd.read_csv(ARTIFACTS / "feature_importance.csv").head(15).sort_values("importance")
fig, ax = plt.subplots(figsize=(9, 6))
ax.barh(importance["feature"], importance["importance"], color="#55a868")
ax.set(xlabel="Importance", title="Top 15 features of selected model")
fig.tight_layout(); fig.savefig(FIGURES / "feature_importance.png", dpi=180); plt.close(fig)

curve = pd.read_csv(ARTIFACTS / "threshold_curve.csv")
fig, ax = plt.subplots(figsize=(8, 4.5))
ax.plot(curve["threshold"], curve["precision"], label="Precision")
ax.plot(curve["threshold"], curve["recall"], label="Recall")
ax.plot(curve["threshold"], curve["f1"], label="F1", linewidth=2)
ax.set(xlabel="Fraud score threshold", ylabel="Score", ylim=(0, 1.05), title="Threshold tuning on validation set")
ax.legend(); ax.grid(alpha=.25)
fig.tight_layout(); fig.savefig(FIGURES / "threshold_tuning.png", dpi=180); plt.close(fig)

config = json.loads((ARTIFACTS / "run_config.json").read_text(encoding="utf-8"))
print(f"Created figures for {config['selected_model']} in {FIGURES}")
