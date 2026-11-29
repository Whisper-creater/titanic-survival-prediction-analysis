import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Lasso, LinearRegression, Ridge, SGDRegressor
from sklearn.metrics import accuracy_score, classification_report, f1_score


def predict_classes(model, features):
    return (model.predict(features) >= 0.5).astype(int)


def classification_accuracy(model, features, labels):
    return accuracy_score(labels, predict_classes(model, features))

titanic_df = pd.read_csv('./data/train.csv')

x = pd.get_dummies(titanic_df[['Pclass', 'Sex', 'Age']])
y = titanic_df['Survived']
baseline_features = x.columns.tolist()
x['FamilySize'] = titanic_df['SibSp'] + titanic_df['Parch'] + 1
x['IsAlone'] = (x['FamilySize'] == 1).astype(int)
x['Fare'] = titanic_df['Fare']

# 从姓名中提取称谓，把低频称谓合并为 Other。
title = titanic_df['Name'].str.extract(r',\s*([^\.]+)\.', expand=False).str.strip()
title = title.replace({'Mlle': 'Miss', 'Ms': 'Miss', 'Mme': 'Mrs'})
title = title.where(title.isin(['Mr', 'Mrs', 'Miss', 'Master']), 'Other')
title_features = pd.get_dummies(title, prefix='Title', drop_first=True)
x = x.join(title_features)

x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=30
)
combined_features = baseline_features + title_features.columns.tolist() + ['FamilySize']

if __name__ == "__main__":
    for name, columns in [
        ("基础特征", baseline_features),
        ("基础特征 + 家庭人数", baseline_features + ['FamilySize']),
        ("基础特征 + 是否独自出行", baseline_features + ['IsAlone']),
        ("基础特征 + 票价", baseline_features + ['Fare']),
        ("基础特征 + 称谓", baseline_features + title_features.columns.tolist()),
        ("基础特征 + 称谓 + 家庭人数", combined_features),
    ]:
        estimator = make_pipeline(SimpleImputer(), StandardScaler(), LinearRegression())
        estimator.fit(x_train[columns], y_train)
        y_class = predict_classes(estimator, x_test[columns])

        print(name)
        print("准确率", accuracy_score(y_test, y_class))
        print(classification_report(
            y_test, y_class, labels=[0, 1], target_names=["Died", "Survived"]
        ))

    train_combined = x_train[combined_features]
    test_combined = x_test[combined_features]
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=30)
    baseline = make_pipeline(SimpleImputer(), StandardScaler(), LinearRegression())
    baseline_cv = cross_val_score(
        baseline, train_combined, y_train, cv=cv, scoring=classification_accuracy
    )
    baseline.fit(train_combined, y_train)
    baseline_prediction = predict_classes(baseline, test_combined)
    print(f"组合特征的普通最小二乘，交叉验证准确率：{baseline_cv.mean():.2%}")

    for name, model, alphas in [
        ("Ridge", Ridge(), [0.001, 0.01, 0.1, 1, 10, 100, 1000]),
        ("Lasso", Lasso(max_iter=10000), [0.0001, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3]),
    ]:
        pipeline = make_pipeline(SimpleImputer(), StandardScaler(), model)
        alpha_key = f"{name.lower()}__alpha"
        search = GridSearchCV(pipeline, {alpha_key: alphas}, cv=cv, scoring=classification_accuracy)
        search.fit(train_combined, y_train)
        for alpha, score in zip(alphas, search.cv_results_["mean_test_score"]):
            print(f"{name} alpha={alpha:g}，交叉验证准确率：{score:.2%}")

        prediction = predict_classes(search, test_combined)
        print(f"{name} 最佳 alpha：{search.best_params_[alpha_key]:g}")
        print(f"测试集准确率：{accuracy_score(y_test, prediction):.2%}")
        print(f"生还 F1：{f1_score(y_test, prediction):.3f}")
        print(f"与普通最小二乘预测类别不同的样本数：{(prediction != baseline_prediction).sum()}")

    sgd = make_pipeline(
        SimpleImputer(),
        StandardScaler(),
        SGDRegressor(
            loss="squared_error",
            penalty=None,
            learning_rate="invscaling",
            eta0=0.01,
            max_iter=10000,
            tol=1e-7,
            average=True,
            random_state=30,
        ),
    )
    sgd_cv = cross_val_score(
        sgd, train_combined, y_train, cv=cv, scoring=classification_accuracy
    )
    sgd.fit(train_combined, y_train)
    sgd_prediction = predict_classes(sgd, test_combined)
    print(f"随机梯度下降，交叉验证准确率：{sgd_cv.mean():.2%}")
    print(f"测试集准确率：{accuracy_score(y_test, sgd_prediction):.2%}")
    print(f"生还 F1：{f1_score(y_test, sgd_prediction):.3f}")
    print(f"与普通最小二乘预测类别不同的样本数：{(sgd_prediction != baseline_prediction).sum()}")
