import pandas as pd
import numpy as np
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, precision_recall_curve, auc
import matplotlib.pyplot as plt
import seaborn as sns
import warnings

warnings.filterwarnings('ignore')

# 加载处理后的数据
X_train, X_test, y_train, y_test, scaler = joblib.load('processed_data.pkl')

# -------------------- 1. 定义模型 --------------------
models = {
    'Logistic Regression': LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42),
    'Random Forest': RandomForestClassifier(n_estimators=200, class_weight='balanced', random_state=42),
    'XGBoost': XGBClassifier(scale_pos_weight=(y_train == 0).sum() / (y_train == 1).sum(), eval_metric='logloss',
                             random_state=42)
}

results = []

for name, model in models.items():
    print(f"\n{'=' * 40}")
    print(f"训练模型: {name}")

    # 训练
    model.fit(X_train, y_train)

    # 预测
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    # 评估指标
    auc_roc = roc_auc_score(y_test, y_proba)
    report = classification_report(y_test, y_pred, output_dict=True)

    # 精确率-召回率曲线下的面积（PR AUC）
    precision, recall, _ = precision_recall_curve(y_test, y_proba)
    pr_auc = auc(recall, precision)

    results.append({
        'Model': name,
        'AUC-ROC': round(auc_roc, 4),
        'PR-AUC': round(pr_auc, 4),
        'Precision (class 1)': round(report['1']['precision'], 4),
        'Recall (class 1)': round(report['1']['recall'], 4),
        'F1-score (class 1)': round(report['1']['f1-score'], 4)
    })

    print(f"AUC-ROC: {auc_roc:.4f}")
    print(f"PR-AUC: {pr_auc:.4f}")
    print(f"混淆矩阵:\n{confusion_matrix(y_test, y_pred)}")
    print(f"分类报告:\n{classification_report(y_test, y_pred)}")

    # 保存模型
    joblib.dump(model, f'{name.replace(" ", "_").lower()}_model.pkl')

# -------------------- 2. 汇总结果 --------------------
results_df = pd.DataFrame(results)
print("\n\n📊 模型对比汇总:")
print(results_df.to_string(index=False))

# 保存结果
results_df.to_csv('model_comparison.csv', index=False)

# -------------------- 3. 特征重要性（以XGBoost为例） --------------------
best_model = models['XGBoost']
feature_names = X_train.columns
importance = best_model.feature_importances_

# 排序并取前15个
idx = np.argsort(importance)[::-1][:15]
top_features = feature_names[idx]
top_importance = importance[idx]

plt.figure(figsize=(10, 6))
sns.barplot(x=top_importance, y=top_features)
plt.title('XGBoost Top 15 特征重要性')
plt.tight_layout()
plt.savefig('output/feature_importance.png', dpi=300)
plt.show()

print("\n✅ 建模完成，模型已保存，特征重要性图已生成")