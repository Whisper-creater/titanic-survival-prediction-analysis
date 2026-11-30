import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split

# 加载数据，提取船舱等级、性别和年龄作为特征。
df = pd.read_csv("./data/train.csv")
x = df[["Pclass", "Sex", "Age"]].copy()
y = df["Survived"]

# 先划分训练集和测试集，避免测试集信息进入预处理。
x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=30, stratify=y
)

# 只使用训练集的年龄均值填补两边的缺失年龄，防止数据泄漏。
age_mean = x_train["Age"].mean()
x_train["Age"] = x_train["Age"].fillna(age_mean)
x_test["Age"] = x_test["Age"].fillna(age_mean)

# 对性别做独热编码。
x_train = pd.get_dummies(x_train)
x_test = pd.get_dummies(x_test)

# 网格搜索 + 5 折分层交叉验证；固定随机种子，保证结果可复现。
params = {
    "n_estimators": [30, 50, 90, 110, 130],
    "max_depth": [2, 5, 7, 8],
}
search = GridSearchCV(
    RandomForestClassifier(random_state=30),
    param_grid=params,
    cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=30),
    scoring="accuracy",
)
search.fit(x_train, y_train)

y_pred = search.predict(x_test)
print("预测结果：", y_pred)
print("随机森林测试集准确率：", accuracy_score(y_test, y_pred))
print("最佳参数：", search.best_params_)
print(classification_report(
    y_test, y_pred, labels=[0, 1], target_names=["Died", "Survived"]
))
