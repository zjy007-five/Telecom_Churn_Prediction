# 电信客户流失预测

## 项目简介
基于Kaggle电信客户流失数据集，使用机器学习方法预测客户流失概率，识别关键流失因子，并输出可落地的业务建议。

## 技术栈
- Python: Pandas, Scikit-learn, XGBoost, Imbalanced-learn
- 数据库: MySQL
- 可视化: Matplotlib, Seaborn
- 开发工具: PyCharm, MySQL Workbench

## 分析流程
1. 数据探索：分析流失分布、数值特征与目标关系
2. 特征工程：编码、标准化、处理类别变量
3. 建模对比：逻辑回归、随机森林、XGBoost
4. 模型评估：AUC-ROC、召回率、PR曲线
5. 特征重要性分析：排列重要性
6. 业务建议：基于特征制定挽留策略

## 核心发现
- 合同类型、在网时长、月费是Top3流失因子
- 短期合同用户流失率是长期合同的3倍
- 前6个月是新用户流失高危期
- 模型AUC-ROC达到0.85，召回率0.78

## 业务建议
1. 对短期合同用户推送年付优惠，引导转为长期
2. 新用户前3个月提供专属客服和福利包
3. 高月费用户提供个性化套餐调整
4. 光纤用户排查服务质量，提供体验升级
5. 未订阅技术支持的用户赠送试用期

## 项目结构
├── data/                        # 原始数据

├── output/                      # 图表

├── 01_data_exploration.py       # 数据探索

├── 02_feature_engineering.py    # 特征工程

├── 03_modeling.py               # 建模与评估

├── 04_business_insights.py      # 业务解读

├── 05_mysql_integration.py      # MySQL集成

├── processed_data.pkl           # 处理后的数据

├── model_comparison.csv         # 模型对比

├── README.md                    # 本文件

└── requirements.txt             # 项目依赖库