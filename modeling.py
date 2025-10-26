# =============================
# Pertemuan 5 - Modeling & Evaluasi
# =============================

# Langkah 1 - Import Library
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    confusion_matrix, classification_report, roc_auc_score, roc_curve
)

# Langkah 2 - Load Dataset
df = pd.read_csv("processed_kelulusan.csv")

print("Info Dataset:")
print(df.info())
print(df.head())

# Langkah 3 - Pisahkan Fitur & Target
X = df.drop("Lulus", axis=1)
y = df["Lulus"]

# Split Train/Test (80% - 20%)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

print("\nUkuran dataset:")
print("Train:", X_train.shape)
print("Test :", X_test.shape)

# =============================
# Baseline Model - Logistic Regression
# =============================
log_reg = LogisticRegression(max_iter=200)
log_reg.fit(X_train, y_train)

y_pred_lr = log_reg.predict(X_test)

print("\n=== Logistic Regression ===")
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred_lr))
print("Classification Report:\n", classification_report(y_test, y_pred_lr))
print("ROC-AUC:", roc_auc_score(y_test, log_reg.predict_proba(X_test)[:,1]))

# =============================
# Alternatif Model - Decision Tree
# =============================
tree = DecisionTreeClassifier(max_depth=3, random_state=42)
tree.fit(X_train, y_train)

y_pred_tree = tree.predict(X_test)

print("\n=== Decision Tree ===")
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred_tree))
print("Classification Report:\n", classification_report(y_test, y_pred_tree))
print("ROC-AUC:", roc_auc_score(y_test, tree.predict_proba(X_test)[:,1]))

# =============================
# Visualisasi ROC Curve
# =============================
fpr_lr, tpr_lr, _ = roc_curve(y_test, log_reg.predict_proba(X_test)[:,1])
fpr_tree, tpr_tree, _ = roc_curve(y_test, tree.predict_proba(X_test)[:,1])

plt.figure(figsize=(6,6))
plt.plot(fpr_lr, tpr_lr, label="Logistic Regression")
plt.plot(fpr_tree, tpr_tree, label="Decision Tree")
plt.plot([0,1],[0,1],'k--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve Perbandingan Model")
plt.legend()
plt.show()

# =============================
# Catatan Akhir
# =============================
print("\nCatatan: Pilih model final berdasarkan F1-score & ROC-AUC tertinggi.")