import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sqlalchemy import create_engine
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# -------------------- 1. 加载数据 --------------------
file_path = r'C:\Users\Five\PycharmProjects\ChurnProject\data\WA_Fn-UseC_-Telco-Customer-Churn.csv'
df = pd.read_csv(file_path)

print(f"原始数据形状: {df.shape}")
print(f"前5行:\n{df.head()}")
print(f"\n字段列表:\n{df.dtypes}")

# -------------------- 2. 初步探索 --------------------
print(f"\n缺失值统计:\n{df.isnull().sum()}")
print(f"\n目标变量分布:\n{df['Churn'].value_counts()}")
print(f"流失比例: {df['Churn'].value_counts(normalize=True)}")

# -------------------- 3. 数据清洗 --------------------
# 3.1 TotalCharges 列是object类型，需要转为数值
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
print(f"\nTotalCharges 缺失值数量: {df['TotalCharges'].isnull().sum()}")

# 删除 TotalCharges 为空的少数行（通常是因为tenure=0）
df = df.dropna(subset=['TotalCharges'])
print(f"删除缺失后形状: {df.shape}")

# 3.2 将目标变量 Churn 转为 0/1
df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})

# 3.3 查看数值型字段的基本统计
numeric_cols = ['tenure', 'MonthlyCharges', 'TotalCharges']
print(f"\n数值字段统计:\n{df[numeric_cols].describe()}")

# -------------------- 4. 可视化探索 --------------------
# 4.1 流失与非流失用户的 tenure 分布
plt.figure(figsize=(10,5))
sns.boxplot(x='Churn', y='tenure', data=df)
plt.title('在网时长与流失关系')
plt.savefig('output/churn_tenure_box.png', dpi=300)
plt.show()

# 4.2 合同类型与流失
plt.figure(figsize=(10,5))
churn_by_contract = df.groupby('Contract')['Churn'].mean().reset_index()
sns.barplot(x='Contract', y='Churn', data=churn_by_contract)
plt.title('不同合同类型的流失率')
plt.savefig('output/churn_contract_bar.png', dpi=300)
plt.show()

# 4.3 月费分布
plt.figure(figsize=(10,5))
sns.histplot(data=df, x='MonthlyCharges', hue='Churn', bins=30, kde=True)
plt.title('月费分布与流失')
plt.savefig('output/churn_monthly_charges_hist.png', dpi=300)
plt.show()

print("\n✅ 数据探索完成，图表已保存至 output 文件夹")