from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from 特征实验 import (
    baseline_features,
    classification_accuracy,
    combined_features,
    predict_classes,
    x_train,
    y_train,
)


def survived_f1(model, features, labels):
    return f1_score(labels, predict_classes(model, features))


seeds = [0, 7, 19, 30, 42, 73, 100, 2026]
scoring = {"accuracy": classification_accuracy, "f1": survived_f1}
baseline_scores = {"accuracy": [], "f1": []}
combined_scores = {"accuracy": [], "f1": []}

print("种子 | 基线准确率 | 组合准确率 | 提升（百分点）")
for seed in seeds:
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    model = make_pipeline(SimpleImputer(), StandardScaler(), LinearRegression())
    baseline = cross_validate(
        model, x_train[baseline_features], y_train, cv=cv, scoring=scoring
    )
    combined = cross_validate(
        model, x_train[combined_features], y_train, cv=cv, scoring=scoring
    )
    base_accuracy = baseline["test_accuracy"].mean()
    combined_accuracy = combined["test_accuracy"].mean()
    print(f"{seed:4d} | {base_accuracy:.2%} | {combined_accuracy:.2%} | "
          f"{100 * (combined_accuracy - base_accuracy):+.2f}")
    for metric in scoring:
        baseline_scores[metric].extend(baseline[f"test_{metric}"])
        combined_scores[metric].extend(combined[f"test_{metric}"])

for metric, label in [("accuracy", "准确率"), ("f1", "生还 F1")]:
    base = baseline_scores[metric]
    combined = combined_scores[metric]
    count = len(base)
    wins = sum(new > old for old, new in zip(base, combined))
    print(f"{label}：{sum(base) / count:.4f} → {sum(combined) / count:.4f}，"
          f"组合胜出 {wins}/{count} 折")
