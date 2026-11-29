import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import accuracy_score, classification_report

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
age_mean = x_train['Age'].mean()
x_train['Age'] = x_train['Age'].fillna(age_mean)
x_test['Age'] = x_test['Age'].fillna(age_mean)

for name, columns in [
    ("基础特征", baseline_features),
    ("基础特征 + 家庭人数", baseline_features + ['FamilySize']),
    ("基础特征 + 是否独自出行", baseline_features + ['IsAlone']),
    ("基础特征 + 票价", baseline_features + ['Fare']),
    ("基础特征 + 称谓", baseline_features + title_features.columns.tolist()),
    ("基础特征 + 称谓 + 家庭人数", baseline_features + title_features.columns.tolist() + ['FamilySize']),
]:
    scaler = StandardScaler()
    train_features = scaler.fit_transform(x_train[columns])
    test_features = scaler.transform(x_test[columns])

    estimator = LinearRegression()
    estimator.fit(train_features, y_train)
    y_class = (estimator.predict(test_features) >= 0.5).astype(int)

    print(name)
    print("准确率", accuracy_score(y_test, y_class))
    print(classification_report(
        y_test, y_class, labels=[0, 1], target_names=["Died", "Survived"]
    ))
