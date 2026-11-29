# 泰坦尼克号生存预测分析

根据乘客的船舱等级、性别和年龄预测其是否生还。仓库包含 CART 分类决策树和基础线性回归两个示例。

## 依赖环境

在 Windows 的 Python 3.14.7 环境中验证通过。使用该版本的 Python，在项目环境中安装以下依赖。

```bash
python -m pip install pandas==3.1.0 scikit-learn==1.9.1 matplotlib==3.11.2
```

## 运行预测

仓库已包含[训练数据](data/train.csv)。脚本读取 `Pclass`、`Sex`、`Age` 和 `Survived` 四列，其中 `Survived` 为预测目标，0 表示遇难，1 表示生还。字段说明见 [Kaggle Titanic 数据页](https://www.kaggle.com/competitions/titanic/data)。

在仓库根目录运行以下命令。

```bash
python "CART分类案例_泰坦尼克号生存预测.py"
```

脚本使用 80% 的数据训练，在剩余 20% 上输出预测结果、准确率和分类报告，并将决策树图保存为 `data/titanic_tree.png`。

### 基础线性回归

```bash
python "线性回归.py"
```

这个版本用普通最小二乘拟合线性回归。正规方程是该问题的一种求解形式，脚本调用 scikit-learn 的 `LinearRegression`，对这里的稠密数据使用 `scipy.linalg.lstsq` 求解。

按 80% / 20% 划分训练集和测试集，用训练集的年龄均值填补两边的缺失年龄，并使用在训练集上拟合的 `StandardScaler` 做标准化。用 0.5 阈值将连续预测转成 0/1，输出测试集准确率和分类报告。脚本只做一次训练集与测试集划分，未使用网格搜索、交叉验证或正则化。
