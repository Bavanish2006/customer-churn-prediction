import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import json
import pickle

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report, RocCurveDisplay
)
from scipy.sparse import hstack, csr_matrix

DATA = "/home/claude/churn_nlp/data/customer_churn_nlp.csv"
IMG = "/home/claude/churn_nlp/images"
MODELS = "/home/claude/churn_nlp/models"

df = pd.read_csv(DATA)

X_text = df["feedback_text"]
X_struct = df[["tenure_months","monthly_charges","support_calls","satisfaction_score"]]
y = df["churn"]

# Split
X_train_text, X_test_text, X_train_struct, X_test_struct, y_train, y_test = train_test_split(
    X_text, X_struct, y, test_size=0.2, random_state=42, stratify=y
)

# TF-IDF on text
tfidf = TfidfVectorizer(max_features=2000, stop_words="english", ngram_range=(1,2))
X_train_tfidf = tfidf.fit_transform(X_train_text)
X_test_tfidf = tfidf.transform(X_test_text)

# Scale structured features
scaler = StandardScaler()
X_train_struct_scaled = scaler.fit_transform(X_train_struct)
X_test_struct_scaled = scaler.transform(X_test_struct)

# Combine TF-IDF (sparse) + structured (dense -> sparse)
X_train = hstack([X_train_tfidf, csr_matrix(X_train_struct_scaled)])
X_test = hstack([X_test_tfidf, csr_matrix(X_test_struct_scaled)])

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Linear SVM": LinearSVC(random_state=42),
    "Multinomial Naive Bayes": MultinomialNB(),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
}

results = []
trained_models = {}

for name, model in models.items():
    if name == "Multinomial Naive Bayes":
        # NB requires non-negative features; use only TF-IDF
        model.fit(X_train_tfidf, y_train)
        y_pred = model.predict(X_test_tfidf)
        if hasattr(model, "predict_proba"):
            y_proba = model.predict_proba(X_test_tfidf)[:,1]
        else:
            y_proba = y_pred
    else:
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        if hasattr(model, "predict_proba"):
            y_proba = model.predict_proba(X_test)[:,1]
        elif hasattr(model, "decision_function"):
            y_proba = model.decision_function(X_test)
        else:
            y_proba = y_pred

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    try:
        auc = roc_auc_score(y_test, y_proba)
    except Exception:
        auc = np.nan

    results.append({
        "Model": name,
        "Accuracy": round(acc,4),
        "Precision": round(prec,4),
        "Recall": round(rec,4),
        "F1-Score": round(f1,4),
        "ROC-AUC": round(auc,4) if not np.isnan(auc) else None
    })
    trained_models[name] = model

results_df = pd.DataFrame(results).sort_values("F1-Score", ascending=False)
print(results_df)

results_df.to_csv("/home/claude/churn_nlp/outputs/model_comparison.csv", index=False)

# Model comparison bar chart
plt.figure(figsize=(9,5))
metrics_melt = results_df.melt(id_vars="Model", value_vars=["Accuracy","Precision","Recall","F1-Score","ROC-AUC"])
sns.barplot(data=metrics_melt, x="Model", y="value", hue="variable")
plt.title("Model Comparison - Performance Metrics")
plt.ylabel("Score")
plt.ylim(0,1)
plt.xticks(rotation=15)
plt.legend(title="Metric", bbox_to_anchor=(1.02,1), loc="upper left")
plt.tight_layout()
plt.savefig(f"{IMG}/10_model_comparison.png", dpi=120)
plt.close()

# Best model
best_name = results_df.iloc[0]["Model"]
best_model = trained_models[best_name]
print(f"\nBest Model: {best_name}")

# Confusion matrix for best model
if best_name == "Multinomial Naive Bayes":
    y_pred_best = best_model.predict(X_test_tfidf)
else:
    y_pred_best = best_model.predict(X_test)

cm = confusion_matrix(y_test, y_pred_best)
plt.figure(figsize=(5,4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["No Churn","Churn"], yticklabels=["No Churn","Churn"])
plt.title(f"Confusion Matrix - {best_name}")
plt.ylabel("Actual")
plt.xlabel("Predicted")
plt.tight_layout()
plt.savefig(f"{IMG}/11_confusion_matrix.png", dpi=120)
plt.close()

# ROC curves for all models (where probability available)
plt.figure(figsize=(7,6))
for name, model in trained_models.items():
    Xte = X_test_tfidf if name == "Multinomial Naive Bayes" else X_test
    if hasattr(model, "predict_proba"):
        y_score = model.predict_proba(Xte)[:,1]
    elif hasattr(model, "decision_function"):
        y_score = model.decision_function(Xte)
    else:
        continue
    RocCurveDisplay.from_predictions(y_test, y_score, name=name, ax=plt.gca())
plt.plot([0,1],[0,1],'k--', alpha=0.4)
plt.title("ROC Curves - Model Comparison")
plt.tight_layout()
plt.savefig(f"{IMG}/12_roc_curves.png", dpi=120)
plt.close()

# Classification report for best model
report = classification_report(y_test, y_pred_best, target_names=["No Churn","Churn"])
with open("/home/claude/churn_nlp/outputs/classification_report.txt","w") as f:
    f.write(f"Best Model: {best_name}\n\n")
    f.write(report)

print(report)

# Save best model + transformers
with open(f"{MODELS}/best_model.pkl","wb") as f:
    pickle.dump(best_model, f)
with open(f"{MODELS}/tfidf_vectorizer.pkl","wb") as f:
    pickle.dump(tfidf, f)
with open(f"{MODELS}/scaler.pkl","wb") as f:
    pickle.dump(scaler, f)

with open("/home/claude/churn_nlp/outputs/best_model_name.json","w") as f:
    json.dump({"best_model": best_name}, f)

print("\nAll model artifacts saved.")
