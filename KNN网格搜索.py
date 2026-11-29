import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler


def print_test_result(name, labels, predictions):
    print(f"{name}测试集：准确率 {accuracy_score(labels, predictions):.2%}，"
          f"生还 F1 {f1_score(labels, predictions):.3f}")


def titanic_knn_grid_search():
    # 1. 加载数据，准备三特征和五特征。
    data = pd.read_csv("./data/train.csv")
    basic = pd.get_dummies(data[["Pclass", "Sex", "Age"]])
    features = pd.get_dummies(data[["Pclass", "Sex", "Age"]], drop_first=True)
    three_columns = features.columns.tolist()

    title = data["Name"].str.extract(r",\s*([^.]+)\.", expand=False).str.strip()
    title = title.replace({"Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs"})
    title = title.where(title.isin(["Mr", "Mrs", "Miss", "Master"]), "Other")
    features = features.join(pd.get_dummies(title, prefix="Title", drop_first=True))
    features["FamilySize"] = data["SibSp"] + data["Parch"] + 1

    # 2. 两组共用同一次划分。
    x_train, x_test, y_train, y_test = train_test_split(
        features, data["Survived"], test_size=0.2, random_state=30
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=30)

    # 3. 复现基础版的输入编码和 6 近邻设置。
    model = Pipeline([
        ("imputer", SimpleImputer()),
        ("scaler", StandardScaler()),
        ("knn", KNeighborsClassifier(n_neighbors=6)),
    ])
    model.fit(basic.loc[x_train.index], y_train)
    print(f"测试集样本数：{len(y_test)}")
    print_test_result("基础版 KNN", y_test, model.predict(basic.loc[x_test.index]))

    # 4. 只用训练集搜索参数，每折独立拟合填补和缩放。
    params = {
        "knn__n_neighbors": [3, 5, 7, 9, 11, 15, 19],
        "knn__p": [1, 2],
        "scaler": [StandardScaler(), MinMaxScaler()],
    }
    for name, columns in [("三特征", three_columns), ("五特征", features.columns)]:
        search = GridSearchCV(
            model, params, cv=cv, scoring=["accuracy", "f1"], refit="accuracy"
        )
        search.fit(x_train[columns], y_train)
        best = search.best_params_
        print(f"\n{name}最优参数：k={best['knn__n_neighbors']}，p={best['knn__p']}，"
              f"{type(best['scaler']).__name__}")
        cv_f1 = search.cv_results_["mean_test_f1"][search.best_index_]
        print(f"交叉验证：准确率 {search.best_score_:.2%}，生还 F1 {cv_f1:.3f}")

        # 5. 用训练集重拟合后的最优模型评估测试集。
        print_test_result(name, y_test, search.predict(x_test[columns]))


if __name__ == "__main__":
    titanic_knn_grid_search()
