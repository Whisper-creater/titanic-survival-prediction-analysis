import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from 特征实验 import combined_features, predict_classes, titanic_df, x_train, y_train


def candidates(features):
    interactions = features.filter(like="Title_").mul(features["FamilySize"], axis=0)
    yield "称谓 × 家庭人数", features.join(interactions.add_suffix("_FamilySize")), LinearRegression()
    yield "无正则化逻辑回归", features.drop(columns="Sex_male"), LogisticRegression(
        C=np.inf, max_iter=1000, tol=1e-8
    )
    yield "逻辑回归 C=1", features.drop(columns="Sex_male"), LogisticRegression(
        C=1.0, max_iter=1000, tol=1e-8
    )
    people = titanic_df.loc[features.index]
    excess = (features["FamilySize"] - 4).clip(lower=0)
    hinge = features.assign(ExcessFamily=excess)
    hinge_title = hinge.assign(ExcessFamilyNonMr=excess * ~features["Title_Mr"])
    subgroup = ((people["Pclass"] == 3) & (people["Sex"] == "female")
                & (people["Embarked"] == "S"))
    yield "仅保留超过 4 人的家庭人数", hinge.drop(columns="FamilySize"), LinearRegression()
    yield "大家庭折线", hinge, LinearRegression()
    yield "大家庭折线及非 Mr 交互", hinge_title, LinearRegression()
    yield "南安普顿登船的三等舱女性", features.assign(Subgroup=subgroup), LinearRegression()
    yield "大家庭折线及非 Mr 交互 + 登船子群", hinge_title.assign(Subgroup=subgroup), LinearRegression()

    fare = features.assign(LogFarePerFamily=np.log1p(people["Fare"] / features["FamilySize"]))
    has_cabin = people["Cabin"].notna()
    yield "有舱号记录", features.assign(HasCabin=has_cabin), LinearRegression()
    yield "舱内相对票价", fare, LinearRegression()
    yield "舱内相对票价 + 有舱号记录", fare.assign(HasCabin=has_cabin), LinearRegression()


def evaluate(features, folds, estimator):
    scores = []
    for train, valid in folds:
        fit_x = features.iloc[train]
        valid_x = features.iloc[valid]
        if "LogFarePerFamily" in features:
            stats = fit_x.groupby("Pclass")["LogFarePerFamily"].agg(["mean", "std"])
            def relative_fare(rows):
                return ((rows["LogFarePerFamily"] - rows["Pclass"].map(stats["mean"]))
                        / rows["Pclass"].map(stats["std"]))
            fit_x = fit_x.assign(LogFarePerFamily=relative_fare(fit_x))
            valid_x = valid_x.assign(LogFarePerFamily=relative_fare(valid_x))
        model = make_pipeline(SimpleImputer(), StandardScaler(), estimator)
        model.fit(fit_x, y_train.iloc[train])
        if isinstance(estimator, LogisticRegression):
            predictions = model.predict_proba(valid_x)[:, 1] >= 0.5
        else:
            predictions = predict_classes(model, valid_x)
        labels = y_train.iloc[valid]
        scores.append((accuracy_score(labels, predictions), f1_score(labels, predictions)))
    return np.array(scores)


if __name__ == "__main__":
    seeds = [0, 7, 19, 30, 42, 73, 100, 2026]
    folds = []
    for seed in seeds:
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        folds.extend(cv.split(x_train, y_train))

    features = x_train[combined_features]
    baseline = evaluate(features, folds, LinearRegression())
    print("五特征基线（准确率、生还 F1）", baseline.mean(axis=0).round(5))

    for name, candidate, estimator in candidates(features):
        scores = evaluate(candidate, folds, estimator)
        delta = scores - baseline
        seed_delta = delta.reshape(len(seeds), 5, 2).mean(axis=1)
        print(f"\n{name}：准确率 {scores[:, 0].mean():.2%}，生还 F1 {scores[:, 1].mean():.4f}")
        print("逐折胜/平/负（准确率、生还 F1）",
              (delta > 0).sum(axis=0), (delta == 0).sum(axis=0), (delta < 0).sum(axis=0))
        print("各种子准确率差（百分点）", (100 * seed_delta[:, 0]).round(2))
        print("各种子生还 F1 差", seed_delta[:, 1].round(4))
