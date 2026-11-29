import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Lasso
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_validate,
    train_test_split,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def predict_classes(model, features):
    return (model.predict(features) >= 0.5).astype(int)


def accuracy(model, features, labels):
    return accuracy_score(labels, predict_classes(model, features))


def survived_f1(model, features, labels):
    return f1_score(labels, predict_classes(model, features))


data = pd.read_csv("data/train.csv")
features = pd.get_dummies(data[["Pclass", "Sex", "Age"]])
labels = data["Survived"]
x_train, x_test, y_train, y_test = train_test_split(
    features, labels, test_size=0.2, random_state=30
)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=30)
scoring = {"accuracy": accuracy, "f1": survived_f1}
baseline = make_pipeline(SimpleImputer(), StandardScaler(), LinearRegression())
baseline_scores = cross_validate(baseline, x_train, y_train, cv=cv, scoring=scoring)

alphas = [0.0001, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3]
lasso = make_pipeline(SimpleImputer(), StandardScaler(), Lasso(max_iter=10000))
search = GridSearchCV(
    lasso, {"lasso__alpha": alphas}, cv=cv, scoring=scoring, refit="accuracy"
)
search.fit(x_train, y_train)

print("交叉验证结果（平均准确率 / 生还 F1）")
print(
    f"普通线性回归：{baseline_scores['test_accuracy'].mean():.2%}"
    f" / {baseline_scores['test_f1'].mean():.3f}"
)
for alpha, acc, f1 in zip(
    alphas, search.cv_results_["mean_test_accuracy"], search.cv_results_["mean_test_f1"]
):
    print(f"Lasso alpha={alpha:g}：{acc:.2%} / {f1:.3f}")
print("选中的 alpha：", search.best_params_["lasso__alpha"])

baseline.fit(x_train, y_train)
baseline_predictions = predict_classes(baseline, x_test)
lasso_predictions = predict_classes(search, x_test)
print(f"测试集结果（{len(y_test)} 条，准确率 / 生还 F1）")
for name, predictions in [
    ("普通线性回归", baseline_predictions),
    ("网格搜索后的Lasso", lasso_predictions),
]:
    print(f"{name}：{accuracy_score(y_test, predictions):.2%} / {f1_score(y_test, predictions):.3f}")
print("分类结果不同的样本数：", (baseline_predictions != lasso_predictions).sum())
