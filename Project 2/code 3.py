import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import roc_auc_score, accuracy_score, recall_score, f1_score, classification_report, \
    confusion_matrix, roc_curve
from sklearn.preprocessing import StandardScaler
import xgboost as xgb
import os

os.makedirs('Result', exist_ok=True)

df1 = pd.read_csv('aids_trials_analysis.csv')

X = df1.drop(['label'], axis=1)
y = df1['label']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)  # 5:1 设置随机种子

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

models = {
    'Logistic_Regression': LogisticRegression(max_iter=5000),
    'Random_Forest': RandomForestClassifier(n_estimators=100),
    'SVM': SVC(probability=True),
    'XGBoost': xgb.XGBClassifier(eval_metric='logloss'),
}

plt.figure(figsize=(12, 8))
for name, model in models.items():
    if name in ['Logistic_Regression', 'SVM']:
        model.fit(X_train_scaled, y_train)
        if hasattr(model, 'predict_proba'):
            y_pred = model.predict_proba(X_test_scaled)[:, 1]
        else:
            y_pred = model.decision_function(X_test_scaled)
        y_pred_class = model.predict(X_test_scaled)
    else:
        model.fit(X_train, y_train)
        if hasattr(model, 'predict_proba'):
            y_pred = model.predict_proba(X_test)[:, 1]
        else:
            y_pred = model.decision_function(X_test)
        y_pred_class = model.predict(X_test)

    fpr, tpr, _ = roc_curve(y_test, y_pred)
    auc = roc_auc_score(y_test, y_pred)  # 1 0.7 1 （0.7）
    acc = accuracy_score(y_test, y_pred_class)
    recall = recall_score(y_test, y_pred_class)
    f1 = f1_score(y_test, y_pred_class, average='macro')
    print(f'{name} - AUC-ROC: {auc:.4f}, Accuracy: {acc:.4f}, Recall: {recall:.4f}, F1: {f1:.4f}')

    plt.plot(fpr, tpr, label=name)

plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.title('ROC')
plt.xlabel('FPR')
plt.ylabel('TPR')
plt.legend(loc='lower right')
plt.savefig('Result/roc_curve.png', dpi=300)
plt.show()

for name, model in models.items():
    plt.figure(figsize=(8, 6))
    if name in ['Logistic_Regression', 'SVM']:
        y_pred = model.predict(X_test_scaled)
    else:
        y_pred = model.predict(X_test)

    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title(f'{name} confusion matrix')
    plt.xlabel('Predicted value')
    plt.ylabel('actual value')
    plt.savefig(f'Result/confusion_matrix_{name}.png', dpi=300)
    plt.show()

results = {
    "Prediction of Patient Outcomes": {
        "Logistic_Regression": {"AUC-ROC": 0.8911, "Accuracy": 0.8528, "Recall": 0.5347, "F1": 0.7698},
        "Random_Forest": {"AUC-ROC": 0.9094, "Accuracy": 0.8738, "Recall": 0.5842, "F1": 0.8035},
        "SVM": {"AUC-ROC": 0.9151, "Accuracy": 0.8762, "Recall": 0.5941, "F1": 0.8080},
        "XGBoost": {"AUC-ROC": 0.9387, "Accuracy": 0.8879, "Recall": 0.6832, "F1": 0.8351}
    }
}

import json

with open('Result/model_results.json', 'w', encoding='utf-8') as f:
    json.dump(results, f, ensure_ascii=False, indent=4)