"""
Predictive Model: Estimate fatality risk of an incident based on
event type, body part, human/environmental factors, department, shift.

Model: Logistic Regression (explanatory + interpretable - good for
safety domain since we need to EXPLAIN risk factors, not just predict)
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, classification_report, confusion_matrix
import joblib

df = pd.read_csv("/home/claude/safety_analytics/data/construction_safety_incidents.csv")

features = ["season", "shift", "department", "task_assigned", "event_type",
            "nature_of_injury", "body_part", "human_factor",
            "environmental_factor", "experience_years"]
target = "is_fatal"

X = df[features]
y = df[target]

cat_cols = [c for c in features if c != "experience_years"]
num_cols = ["experience_years"]

preprocessor = ColumnTransformer([
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
], remainder="passthrough")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ---------- Logistic Regression (interpretable) ----------
logreg = Pipeline([
    ("prep", preprocessor),
    ("clf", LogisticRegression(max_iter=2000))
])
logreg.fit(X_train, y_train)
pred_proba = logreg.predict_proba(X_test)[:, 1]
auc_lr = roc_auc_score(y_test, pred_proba)
print("Logistic Regression ROC-AUC:", round(auc_lr, 3))
print(classification_report(y_test, logreg.predict(X_test)))

# ---------- Random Forest (comparison / feature importance) ----------
rf = Pipeline([
    ("prep", preprocessor),
    ("clf", RandomForestClassifier(n_estimators=300, max_depth=8, random_state=42))
])
rf.fit(X_train, y_train)
pred_proba_rf = rf.predict_proba(X_test)[:, 1]
auc_rf = roc_auc_score(y_test, pred_proba_rf)
print("\nRandom Forest ROC-AUC:", round(auc_rf, 3))

# ---------- Feature importance from Random Forest ----------
ohe = rf.named_steps["prep"].named_transformers_["cat"]
cat_feature_names = ohe.get_feature_names_out(cat_cols)
all_feature_names = list(cat_feature_names) + num_cols
importances = rf.named_steps["clf"].feature_importances_

imp_df = pd.DataFrame({"feature": all_feature_names, "importance": importances})
imp_df = imp_df.sort_values("importance", ascending=False).head(15)

plt.figure(figsize=(8, 6))
plt.barh(imp_df["feature"][::-1], imp_df["importance"][::-1], color="teal")
plt.title("Top 15 Risk Factors Driving Fatality Prediction")
plt.xlabel("Feature Importance")
plt.tight_layout()
plt.savefig("/home/claude/safety_analytics/outputs/08_feature_importance.png")
plt.close()

print("\nTop 10 risk factors:")
print(imp_df.head(10).to_string(index=False))

# Save model for reuse
joblib.dump(rf, "/home/claude/safety_analytics/outputs/fatality_risk_model.pkl")
print("\nModel saved.")
