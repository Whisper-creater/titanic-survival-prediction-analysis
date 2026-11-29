# 泰坦尼克号生存预测分析

用 CART 分类决策树，根据乘客的船舱等级、性别和年龄预测其是否生还。

## 依赖环境

在 Windows 的 Python 3.14.7 环境中验证通过。使用该版本的 Python，在项目环境中安装以下依赖。

```bash
python -m pip install pandas==3.1.0 scikit-learn==1.9.1 matplotlib==3.11.2
```

## 准备数据并运行

从 [Kaggle Titanic 数据页](https://www.kaggle.com/competitions/titanic/data) 下载 `train.csv`。在仓库根目录创建 `data` 文件夹，将文件放到 `data/train.csv`。脚本读取 `Pclass`、`Sex`、`Age` 和 `Survived` 四列，其中 `Survived` 为预测目标，0 表示遇难，1 表示生还。

在仓库根目录运行以下命令。

```bash
python "CART分类案例_泰坦尼克号生存预测.py"
```

脚本使用 80% 的数据训练，在剩余 20% 上输出预测结果、准确率和分类报告，并将决策树图保存为 `data/titanic_tree.png`。
