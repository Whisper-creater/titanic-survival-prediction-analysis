from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from joblib import parallel_config
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier, NeighborhoodComponentsAnalysis
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from threadpoolctl import threadpool_limits

from 特征实验 import combined_features, predict_classes, title, x_train, y_train


SEEDS = [0, 7, 19, 30, 42, 73, 100, 2026]
NEIGHBORS = [3, 7, 11, 15, 19]


def load_checkpoint():
    inputs = [Path(__file__), Path("特征实验.py"), Path("data/train.csv")]
    hashes = [sha256(path.read_bytes()).hexdigest() for path in inputs]
    path = Path(".git") / f"knn-{sha256(''.join(hashes).encode()).hexdigest()[:16]}.json"
    folds = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    print(f"检查点：{path.resolve()}，已保存 {len(folds)} 折", flush=True)
    return path, folds


class PrepareFeatures(TransformerMixin, BaseEstimator):
    def __init__(self, encoding="full", age_weight=1.0, fill="mean", scaling="minmax"):
        self.encoding = encoding
        self.age_weight = age_weight
        self.fill = fill
        self.scaling = scaling

    def numeric_features(self, rows):
        columns = combined_features if self.encoding != "master" else [
            "Pclass", "Age", "Sex_male", "FamilySize"
        ]
        features = rows[columns].drop(columns="Sex_female", errors="ignore").astype(float)
        if self.encoding == "master":
            features["IsMaster"] = (rows["Title"] == "Master").astype(float)
        return features

    def fill_by_title(self, rows, features):
        if self.fill in ("title_mean", "title_median"):
            features["Age"] = features["Age"].fillna(rows["Title"].map(self.title_ages_))
        return features

    def fit(self, rows, labels=None):
        features = self.numeric_features(rows)
        if self.fill in ("title_mean", "title_median"):
            group = rows.groupby("Title")["Age"]
            self.title_ages_ = group.mean() if self.fill == "title_mean" else group.median()
        features = self.fill_by_title(rows, features)

        # KNN 填补也用缩放后的距离。缩放器拟合时忽略缺失年龄。
        scaler = MinMaxScaler() if self.scaling == "minmax" else StandardScaler()
        if self.fill == "knn":
            self.pipeline_ = make_pipeline(scaler, KNNImputer(n_neighbors=5))
        else:
            self.pipeline_ = make_pipeline(SimpleImputer(), scaler)
        self.pipeline_.fit(features)
        self.weights_ = np.ones(features.shape[1])
        self.weights_[features.columns.get_loc("Age")] = self.age_weight
        if self.encoding == "half_title":
            self.weights_[features.columns.str.startswith("Title_")] = 0.5
        return self

    def transform(self, rows):
        features = self.fill_by_title(rows, self.numeric_features(rows))
        return self.pipeline_.transform(features) * self.weights_


def knn(k=3, weights="uniform", **preprocessing):
    return Pipeline([
        ("prepare", PrepareFeatures(**preprocessing)),
        ("knn", KNeighborsClassifier(n_neighbors=k, p=1, weights=weights)),
    ])


def split_folds(seed):
    return StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)


def compare(scores, baseline):
    delta = scores - baseline
    return [" / ".join(map(str, counts)) for counts in zip(
        (delta > 0).sum(axis=0), (delta == 0).sum(axis=0), (delta < 0).sum(axis=0)
    )]


def main():
    rows = x_train[combined_features].assign(Title=title.loc[x_train.index])
    models = {f"五特征 k={k}": knn(k) for k in NEIGHBORS}
    models.update({
        "仅保留 Master": knn(encoding="master"),
        "称谓距离减半": knn(encoding="half_title"),
        "年龄距离减半": knn(age_weight=0.5),
        "称谓均值填补": knn(fill="title_mean"),
        "称谓中位数填补": knn(fill="title_median"),
        "KNN 填补": knn(fill="knn"),
        "距离加权投票": knn(weights="distance"),
        "NCA k=3": make_pipeline(
            PrepareFeatures(scaling="standard"),
            NeighborhoodComponentsAnalysis(random_state=30),
            KNeighborsClassifier(n_neighbors=3),
        ),
        "NCA k=11": make_pipeline(
            PrepareFeatures(scaling="standard"),
            NeighborhoodComponentsAnalysis(random_state=30),
            KNeighborsClassifier(n_neighbors=11),
        ),
        "五特征 OLS": make_pipeline(SimpleImputer(), StandardScaler(), LinearRegression()),
    })
    # 特征和填补也在内层选择，避免看完外层分数再决定搜索范围。
    search = GridSearchCV(knn(), {
        "prepare__encoding": ["full", "master", "half_title"],
        "prepare__age_weight": [1.0, 0.5],
        "prepare__fill": ["mean", "title_mean", "title_median", "knn"],
        "knn__n_neighbors": NEIGHBORS,
        "knn__p": [1, 2],
        "knn__weights": ["uniform", "distance"],
    }, cv=split_folds(30), scoring="accuracy", error_score="raise", n_jobs=6)
    models["嵌套网格搜索"] = search
    results = {name: [] for name in models}
    choices = Counter()
    checkpoint, completed = load_checkpoint()

    for seed in SEEDS:
        for fold, (train, valid) in enumerate(split_folds(seed).split(rows, y_train), 1):
            key = f"{seed}:{fold}"
            if key in completed:
                saved = completed[key]
                for name, scores in saved["scores"].items():
                    results[name].append(scores)
                choices[tuple(saved["params"])] += 1
                continue
            train_rows, valid_rows = rows.iloc[train], rows.iloc[valid]
            train_y, valid_y = y_train.iloc[train], y_train.iloc[valid]
            for name, model in models.items():
                if name == "五特征 OLS":
                    model.fit(train_rows[combined_features], train_y)
                    preds = predict_classes(model, valid_rows[combined_features])
                else:
                    model.fit(train_rows, train_y)
                    preds = model.predict(valid_rows)
                results[name].append((accuracy_score(valid_y, preds), f1_score(valid_y, preds)))
            choices[tuple(search.best_params_.values())] += 1
            completed[key] = {
                "scores": {name: values[-1] for name, values in results.items()},
                "params": list(search.best_params_.values()),
            }
            temporary = checkpoint.with_suffix(".tmp")
            temporary.write_text(json.dumps(completed, ensure_ascii=False), encoding="utf-8")
            temporary.replace(checkpoint)
            print(f"种子 {seed} 第 {fold} 折已保存（{len(completed)}/40）", flush=True)

    baseline = np.array(results["五特征 k=3"])
    print("方案 | 平均准确率 | 生还 F1 | 准确率胜/平/负 | F1 胜/平/负（相对 k=3）")
    for name, values in results.items():
        scores = np.array(values)
        acc, f1 = scores.mean(axis=0)
        acc_record, f1_record = compare(scores, baseline)
        print(f"{name} | {acc:.2%} | {f1:.4f} | {acc_record} | {f1_record}")
    print("嵌套 KNN 对 OLS 胜/平/负（准确率、生还 F1）：",
          compare(np.array(results["嵌套网格搜索"]), np.array(results["五特征 OLS"])))
    print("内层参数顺序：", sorted(search.param_grid))
    print("最常选中的内层参数和次数：", choices.most_common(5))


if __name__ == "__main__":
    with threadpool_limits(limits=1), parallel_config(backend="loky", inner_max_num_threads=1):
        main()
