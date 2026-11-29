import pandas as pd
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler


def titanic_knn():
    # 1. 数据加载
    titanic_df = pd.read_csv('./data/train.csv')

    # 2. 数据预处理：对性别做独热编码，划分后用训练集均值填补年龄。
    x = pd.get_dummies(titanic_df[['Pclass', 'Sex', 'Age']])
    y = titanic_df['Survived']
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=30
    )
    age_mean = x_train['Age'].mean()
    x_train['Age'] = x_train['Age'].fillna(age_mean)
    x_test['Age'] = x_test['Age'].fillna(age_mean)

    # 3. 特征工程：用训练集拟合标准化参数。
    transfer = StandardScaler()
    x_train = transfer.fit_transform(x_train)
    x_test = transfer.transform(x_test)

    # 4. 模型训练：
    estimator = KNeighborsClassifier(n_neighbors=6)
    estimator.fit(x_train, y_train)

    # 5. 模型预测
    y_predict = estimator.predict(x_test)

    # 6. 模型评估
    print(f'准确率 {accuracy_score(y_test, y_predict):.2%}')
    print(classification_report(
        y_test, y_predict, labels=[0, 1], target_names=['Died', 'Survived']
    ))


if __name__ == '__main__':
    titanic_knn()
