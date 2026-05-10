import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, roc_curve, classification_report,
)
warnings.filterwarnings("ignore")
os.makedirs("figures", exist_ok=True)
RNG = 42  



df = pd.read_csv("Churn_Modelling.csv")
df.drop(columns=["RowNumber", "CustomerId", "Surname"], inplace=True)

print("Dataset shape:", df.shape)
print("\nClass distribution:")
print(df["Exited"].value_counts())
print("\nMissing values:", df.isnull().sum().sum())
print("\nDescriptive statistics:")
print(df.describe())


fig, ax = plt.subplots(figsize=(5, 4))
counts = df["Exited"].value_counts()
ax.bar(["Retained (0)", "Churned (1)"], counts.values, color=["#4C72B0", "#DD8452"])
ax.set_title("Class Distribution: Churned vs. Retained")
ax.set_ylabel("Number of Customers")
for i, v in enumerate(counts.values):
    ax.text(i, v + 50, str(v), ha="center", fontweight="bold")
plt.tight_layout()
plt.savefig("figures/fig1_class_dist.png", dpi=150)
plt.close()
print("Saved fig1_class_dist.png")

fig, axes = plt.subplots(1, 3, figsize=(14, 4))
for ax, col in zip(axes, ["Age", "Balance", "CreditScore"]):
    sns.kdeplot(data=df[df.Exited == 0], x=col, ax=ax,
                color="#4C72B0", fill=True, alpha=0.4, label="Retained")
    sns.kdeplot(data=df[df.Exited == 1], x=col, ax=ax,
                color="#DD8452", fill=True, alpha=0.4, label="Churned")
    ax.set_title(f"KDE of {col} by Churn Status")
    ax.set_xlabel(col)
    ax.set_ylabel("Density")
    ax.legend()
plt.tight_layout()
plt.savefig("figures/fig2_kde.png", dpi=150)
plt.close()
print("Saved fig2_kde.png")

fig, axes = plt.subplots(1, 4, figsize=(16, 4))
box_features = ["Age", "Balance", "CreditScore", "Tenure"]
for ax, col in zip(axes, box_features):
    sns.boxplot(data=df, x="Exited", y=col, ax=ax,
                palette=["#4C72B0", "#DD8452"])
    ax.set_xticklabels(["Retained", "Churned"])
    ax.set_xlabel("")
    ax.set_title(f"{col} by Churn Status")
plt.tight_layout()
plt.savefig("figures/fig3_boxplots.png", dpi=150)
plt.close()
print("Saved fig3_boxplots.png")

df_enc = pd.get_dummies(df, columns=["Geography", "Gender"], drop_first=False)
numeric_cols = df_enc.select_dtypes(include=[np.number]).columns
fig, ax = plt.subplots(figsize=(10, 8))
sns.heatmap(df_enc[numeric_cols].corr(), annot=True, fmt=".2f", cmap="coolwarm",
            linewidths=0.5, ax=ax, annot_kws={"size": 7})
ax.set_title("Feature Correlation Matrix")
plt.tight_layout()
plt.savefig("figures/fig4_correlation.png", dpi=150)
plt.close()
print("Saved fig4_correlation.png")


X = df_enc.drop(columns=["Exited"])
y = df_enc["Exited"].astype(int)
feature_names = X.columns.tolist()

X_train_raw, X_test_raw, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RNG, stratify=y
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train_raw)
X_test = scaler.transform(X_test_raw)

print(f"\nTrain size: {X_train.shape} | Test size: {X_test.shape}")
print(f"Churn rate -- Train: {y_train.mean():.4f} | Test: {y_test.mean():.4f}")


models = {
    "Logistic Regression": LogisticRegression(
        class_weight="balanced", max_iter=1000, random_state=RNG),
    "Random Forest": RandomForestClassifier(
        n_estimators=200, class_weight="balanced", random_state=RNG),
    "Gradient Boosting": GradientBoostingClassifier(
        n_estimators=200, random_state=RNG),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RNG)
print("\n" + "=" * 70)
print("5-FOLD CROSS-VALIDATION on TRAINING set (mean +/- std)")
print("=" * 70)
print(f"{'Model':<22} {'CV F1':>14} {'CV ROC-AUC':>16}")
print("-" * 70)
cv_results = {}
for name, model in models.items():
    f1_scores = cross_val_score(model, X_train, y_train,
                                cv=cv, scoring="f1", n_jobs=-1)
    auc_scores = cross_val_score(model, X_train, y_train,
                                 cv=cv, scoring="roc_auc", n_jobs=-1)
    cv_results[name] = {
        "F1_mean": f1_scores.mean(), "F1_std": f1_scores.std(),
        "AUC_mean": auc_scores.mean(), "AUC_std": auc_scores.std(),
    }
    print(f"{name:<22} {f1_scores.mean():.4f} +/- {f1_scores.std():.4f}   "
          f"{auc_scores.mean():.4f} +/- {auc_scores.std():.4f}")
print("=" * 70)


results = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    results[name] = {
        "Accuracy":  accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred),
        "Recall":    recall_score(y_test, y_pred),
        "F1":        f1_score(y_test, y_pred),
        "ROC-AUC":   roc_auc_score(y_test, y_prob),
        "y_prob":    y_prob,
        "y_pred":    y_pred,
        "model":     model,
    }
    print(f"\n-- {name} --")
    print(classification_report(y_test, y_pred, target_names=["Retained", "Churned"]))


fig, ax = plt.subplots(figsize=(6, 5))
colors = ["#4C72B0", "#55A868", "#DD8452"]
for (name, r), col in zip(results.items(), colors):
    fpr, tpr, _ = roc_curve(y_test, r["y_prob"])
    ax.plot(fpr, tpr, label=f"{name} (AUC={r['ROC-AUC']:.3f})", color=col, lw=2)
ax.plot([0, 1], [0, 1], "k--", lw=1)
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.set_title("ROC Curves -- All Models")
ax.legend(loc="lower right")
plt.tight_layout()
plt.savefig("figures/fig5_roc.png", dpi=150)
plt.close()
print("\nSaved fig5_roc.png")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for ax, name in zip(axes, ["Random Forest", "Gradient Boosting"]):
    m = results[name]["model"]
    imp = pd.Series(m.feature_importances_, index=feature_names).sort_values(ascending=True)
    imp.plot.barh(ax=ax, color="#4C72B0")
    ax.set_title(f"{name} -- Feature Importances")
    ax.set_xlabel("Importance")
plt.tight_layout()
plt.savefig("figures/fig6_feature_importance.png", dpi=150)
plt.close()
print("Saved fig6_feature_importance.png")

fig, axes = plt.subplots(1, 3, figsize=(14, 4))
for ax, (name, r) in zip(axes, results.items()):
    cm = confusion_matrix(y_test, r["y_pred"])
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                xticklabels=["Retained", "Churned"],
                yticklabels=["Retained", "Churned"])
    ax.set_title(name)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
plt.suptitle("Confusion Matrices", fontsize=14, fontweight="bold", y=1.02)
plt.tight_layout()
plt.savefig("figures/fig7_confusion.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved fig7_confusion.png")


print("\n" + "=" * 78)
print("FINAL TEST-SET RESULTS")
print("=" * 78)
print(f"{'Model':<22} {'Acc':>7} {'Prec':>7} {'Rec':>7} {'F1':>7} {'AUC':>8}")
print("-" * 78)
for name, r in results.items():
    print(f"{name:<22} {r['Accuracy']:>7.4f} {r['Precision']:>7.4f} "
          f"{r['Recall']:>7.4f} {r['F1']:>7.4f} {r['ROC-AUC']:>8.4f}")
print("=" * 78)

for name in ["Random Forest", "Gradient Boosting"]:
    m = results[name]["model"]
    imp = pd.Series(m.feature_importances_, index=feature_names).sort_values(ascending=False)
    print(f"\nTop 5 features ({name}):")
    for feat, val in imp.head(5).items():
        print(f"  {feat:<22} {val:.4f}")
