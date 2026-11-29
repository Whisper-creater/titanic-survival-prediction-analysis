import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import accuracy_score, classification_report

titanic_df = pd.read_csv('./data/train.csv')

x = pd.get_dummies(titanic_df[['Pclass', 'Sex', 'Age']])
y = titanic_df['Survived']
x['FamilySize'] = titanic_df['SibSp'] + titanic_df['Parch'] + 1

x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=30
)
age_mean = x_train['Age'].mean()
x_train['Age'] = x_train['Age'].fillna(age_mean)
x_test['Age'] = x_test['Age'].fillna(age_mean)

baseline_features = x.columns.drop('FamilySize')
for name, columns in [
    ("基础特征", baseline_features),
    ("基础特征 + 家庭人数", x.columns),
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
