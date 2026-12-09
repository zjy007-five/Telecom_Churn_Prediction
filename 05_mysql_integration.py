import pandas as pd
import numpy as np
import joblib
from sqlalchemy import create_engine

# 加载原始数据（用于展示）
file_path = r'C:\Users\Five\PycharmProjects\ChurnProject\data\WA_Fn-UseC_-Telco-Customer-Churn.csv'
df_raw = pd.read_csv(file_path)
df_raw['Churn'] = df_raw['Churn'].map({'Yes': 1, 'No': 0})

# 加载预处理数据（包含训练集和测试集的X、y）
# 假设 processed_data.pkl 保存的顺序是: X_train, X_test, y_train, y_test
data = joblib.load('processed_data.pkl')
X_train = data[0]
X_test = data[1]
y_train = data[2]
y_test = data[3]

# 加载模型并进行预测
model = joblib.load('xgboost_model.pkl')
pred_proba = model.predict_proba(X_test)[:, 1]

# 取测试集中的customerID
result_df = pd.DataFrame({
    'customerID': df_raw.iloc[X_test.index]['customerID'].values,
    'predicted_probability': pred_proba,
    'predicted_churn': (pred_proba >= 0.5).astype(int),
    'actual_churn': y_test.values
})

# 连接MySQL
db_user = 'root'
db_password = '123456'
db_host = 'localhost'
db_port = 3306
db_name = 'churn_analysis'

engine = create_engine(f'mysql+pymysql://{db_user}:{db_password}@{db_host}:{db_port}/{db_name}')

# 写入MySQL
result_df.to_sql('churn_predictions', con=engine, if_exists='replace', index=False)
print("✅ 预测结果已写入MySQL表 churn_predictions")