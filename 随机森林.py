import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import GridSearchCV, train_test_split

# 加载数据，提取船舱等级、性别和年龄作为特征。
df = pd.read_csv("./data/train.csv")
x = df[["Pclass", "Sex", "Age"]].copy()
y = df["Survived"]

# 填补缺失年龄，并对性别做独热编码。
x["Age"] = x["Age"].fillna(x["Age"].mean())
x = pd.get_dummies(x)

x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=30
)

# 用网格搜索和两折交叉验证为随机森林调参。
params = {"n_estimators": [30, 50, 90, 110, 130], "max_depth": [2, 5, 7, 8]}
search = GridSearchCV(RandomForestClassifier(), param_grid=params, cv=2)
search.fit(x_train, y_train)

y_pred = search.predict(x_test)
print("预测结果：", y_pred)
print("随机森林测试集准确率：", accuracy_score(y_test, y_pred))
print("最佳参数：", search.best_params_)
