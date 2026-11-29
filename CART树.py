# 导包
import pandas as pd                                         # 数据处理
from sklearn.model_selection import train_test_split        # 划分数据集
from sklearn.preprocessing import StandardScaler            # 标准化对象
from sklearn.tree import DecisionTreeClassifier             # 决策树分类器
from sklearn.metrics import classification_report           # 分类评估报告
import matplotlib.pyplot as plt                             # 绘图
from sklearn.tree import plot_tree                          # 绘制决策树

# 1. 数据加载.
titanic_df = pd.read_csv('./data/train.csv')
# print(titanic_df.head())    # 查看前5条信息
# titanic_df.info()           # 查看数据基本信息

# 2. 数据预处理.
# 2.1 获取特征 和 标签数据.
x = titanic_df[['Pclass', 'Sex', 'Age']]        # 船舱等级, 性别, 年龄
y = titanic_df['Survived']

# 2.2 用Age列的平均值, 来填充空值.
x = x.copy()        # 拷贝x(特征数据), 如果不写, 后续会报一个警告.
x['Age'] = x['Age'].fillna(x['Age'].mean())

# 2.3 查看数据,
# print(len(x), len(y))   # 891 891
# x.info()
# y.info()
#
# print(x.head())
# print(y.head())

# 2.4 对sex列进行(独)热编码处理
x = pd.get_dummies(x)

# 2.5 查看预处理后的结果.
# print(x.head())
# print(y.head())
# x.info()
# y.info()

# 2.6 切分训练集 和 测试集.
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=22)

# 3. 特征工程 -> 这里不需要.
# transfer = StandardScaler()
# x_train = transfer.fit_transform(x_train)
# x_test = transfer.transform(x_test)

# 4. 模型训练.
# 4.1 创建模型对象 -> 分类决策树.
estimator = DecisionTreeClassifier()        # 用默认参数.
# 4.2 模型训练.
estimator.fit(x_train, y_train)

# 5. 模型预测.
y_predict = estimator.predict(x_test)
print("预测结果: \n", y_predict)

# 6. 模型评估.
print("准确率: \n", estimator.score(x_test, y_test))                   #  0.7821229050279329
print("分类评估报告: \n", classification_report(y_test, y_predict, target_names=['Died', 'Survived']))

# 7. 绘制决策树..
# 7.1 设置画布大小.
plt.figure(figsize=(50, 30))
# 7.2 绘制决策树.
# 参1: 模型对象.  参2: 填充颜色,  参3: 节点的深度(树的层数)
plot_tree(estimator, filled=True, max_depth=30)
# 7.3 保存图片.
plt.savefig('./data/titanic_tree.png')
# 7.4 显示图片.
plt.show()