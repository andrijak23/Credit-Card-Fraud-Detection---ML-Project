import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    RocCurveDisplay
)


# 0. Setup
os.makedirs("results", exist_ok=True)

# 1. Ucitavanje podataka

df = pd.read_csv("dataset/creditcard.csv")

print("Prvih 5 redova:")
print(df.head())

print("\nInfo o kolonama:")
print(df.info())

print("\nBroj klasa (0 = normal, 1 = fraud):")
print(df['Class'].value_counts())


# 2. EDA - Analiza podataka
plt.figure(figsize=(6,4))
sns.countplot(data=df, x="Class")
plt.title("Distribucija klasa (0 = normal, 1 = fraud)")
plt.savefig("results/class_distribution.png")
plt.close()

print("\nProcenat fraud transakcija: {:.4f}%".format((df['Class'].sum()/len(df))*100))

# Distribucija Amount po klasama
plt.figure(figsize=(6,4))
sns.boxplot(x="Class", y="Amount", data=df)
plt.title("Distribucija iznosa transakcija po klasama")
plt.savefig("results/amount_distribution.png")
plt.close()


# 3. Priprema podataka (80/20 split)

X = df.drop("Class", axis=1)
y = df["Class"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\nTrain set: {X_train.shape[0]} redova, Test set: {X_test.shape[0]} redova")

# 4. Logistic Regression
log_reg = LogisticRegression(max_iter=1000)
log_reg.fit(X_train, y_train)
y_pred_log = log_reg.predict(X_test)

print("\nLogistic Regression report:")
print(classification_report(y_test, y_pred_log, digits=4))

cm_log = confusion_matrix(y_test, y_pred_log)
plt.figure(figsize=(5,4))
sns.heatmap(cm_log, annot=True, fmt="d", cmap="Blues", xticklabels=[0,1], yticklabels=[0,1])
plt.title("Confusion Matrix - Logistic Regression")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.savefig("results/confusion_logreg.png")
plt.close()

# 5. Random Forest model
rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)

print("\nRandom Forest report:")
print(classification_report(y_test, y_pred_rf, digits=4))

cm_rf = confusion_matrix(y_test, y_pred_rf)
plt.figure(figsize=(5,4))
sns.heatmap(cm_rf, annot=True, fmt="d", cmap="Greens", xticklabels=[0,1], yticklabels=[0,1])
plt.title("Confusion Matrix - Random Forest")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.savefig("results/confusion_rf.png")
plt.close()

# Feature importance
importances = rf.feature_importances_
indices = np.argsort(importances)[-10:] 

plt.figure(figsize=(8,6))
plt.barh(range(len(indices)), importances[indices], align="center")
plt.yticks(range(len(indices)), [X.columns[i] for i in indices])
plt.title("Top 10 Feature Importances - Random Forest")
plt.savefig("results/feature_importance.png")
plt.close()


# 6. ROC-AUC poređenje
roc_log = roc_auc_score(y_test, log_reg.predict_proba(X_test)[:,1])
roc_rf = roc_auc_score(y_test, rf.predict_proba(X_test)[:,1])

print("\nROC-AUC Logistic Regression:", roc_log)
print("ROC-AUC Random Forest:", roc_rf)

plt.figure()
RocCurveDisplay.from_estimator(log_reg, X_test, y_test, name="Logistic Regression")
RocCurveDisplay.from_estimator(rf, X_test, y_test, name="Random Forest")
plt.title("ROC krive")
plt.savefig("results/roc_curves.png")
plt.close()

print("\n=== Rezultati sacuvani u folderu 'results/' ===")
