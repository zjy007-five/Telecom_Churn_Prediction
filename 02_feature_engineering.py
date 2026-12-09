import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
import warnings
warnings.filterwarnings('ignore')

# 加载清洗后的数据（直接从上一阶段的结果继续）
file_path = r'C:\Users\Five\PycharmProjects\ChurnProject\data\WA_Fn-UseC_-Telco-Customer-Churn.csv'
df = pd.read_csv(file_path)
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
df = df.dropna(subset=['TotalCharges'])
df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})

# -------------------- 1. 特征编码 --------------------
# 1.1 二元分类特征（Yes/No）映射为0/1
binary_cols = ['gender', 'Partner', 'Dependents', 'PhoneService', 'PaperlessBilling']
gender_map = {'Female': 1, 'Male': 0}
for col in binary_cols:
    if col == 'gender':
        df[col] = df[col].map(gender_map)
    else:
        df[col] = df[col].map({'Yes': 1, 'No': 0})

# 1.2 多类别特征使用One-Hot编码
multi_cat_cols = ['MultipleLines', 'InternetService', 'OnlineSecurity', 'OnlineBackup',
                  'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies',
                  'Contract', 'PaymentMethod']
df = pd.get_dummies(df, columns=multi_cat_cols, drop_first=True)

# 1.3 删除 customerID（无意义）
df.drop('customerID', axis=1, inplace=True)

print(f"特征工程后数据形状: {df.shape}")
print(f"所有列:\n{df.columns.tolist()}")

# -------------------- 2. 划分训练集和测试集 --------------------
X = df.drop('Churn', axis=1)
y = df['Churn']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

print(f"\n训练集样本数: {X_train.shape[0]}, 测试集样本数: {X_test.shape[0]}")
print(f"训练集流失比例: {y_train.mean():.3f}, 测试集流失比例: {y_test.mean():.3f}")

# -------------------- 3. 数值特征标准化 --------------------
scaler = StandardScaler()
num_features = ['tenure', 'MonthlyCharges', 'TotalCharges']
X_train[num_features] = scaler.fit_transform(X_train[num_features])
X_test[num_features] = scaler.transform(X_test[num_features])

# -------------------- 4. 保存处理后的数据 --------------------
import joblib
joblib.dump((X_train, X_test, y_train, y_test, scaler), 'processed_data.pkl')
print("\n✅ 特征工程完成，数据已保存至 processed_data.pkl")