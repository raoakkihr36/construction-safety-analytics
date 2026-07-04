# Construction Site Safety Incident Analytics

End-to-end data analytics project analyzing workplace safety incidents on construction sites — identifying high-risk patterns and building a predictive model to flag fatality risk factors.

## 🎯 Problem Statement
Construction sites report thousands of safety incidents yearly, but organizations often lack systematic analysis of *which conditions* (event type, body part affected, human/environmental factors, shift, experience) most strongly correlate with fatal outcomes. This project analyzes incident data to surface actionable safety insights.

## 📦 Dataset
5,000 incident records with 14 fields: event type, nature of injury, body part affected, human factor, environmental factor, department, shift, task assigned, worker experience, season, and injury severity/fatality outcome.
*(Dataset structured to reflect real OSHA construction incident reporting fields; used for portfolio demonstration.)*

## 🔍 Key Insights
- **Electrocution (29.2%)** and **Falls from Height (28.2%)** have the highest fatality rates among all incident types.
- **Whole body** and **Head** injuries are the strongest predictors of fatal outcomes.
- **Worker experience** is the single most influential feature in the predictive model — less experienced workers face disproportionately higher risk.
- Incident volume varies meaningfully across shifts and departments, highlighting where targeted safety interventions matter most.

## 🛠️ Methodology
1. **Data Cleaning & Structuring** (Pandas)
2. **Exploratory Data Analysis** — incident distribution by event type, department, shift, monthly trends, severity heatmaps (Matplotlib, Seaborn)
3. **Predictive Modeling** — Logistic Regression (interpretable baseline) + Random Forest (feature importance ranking) to estimate fatality risk
4. **Model Evaluation** — ROC-AUC, precision/recall, confusion matrix

## 📊 Results
| Model | ROC-AUC |
|---|---|
| Logistic Regression | 0.734 |
| Random Forest | 0.742 |

Top risk factors driving fatality prediction: worker experience, whole-body injuries, falls from height, head injuries, internal injuries.

## 🧰 Tools Used
Python · Pandas · Matplotlib · Seaborn · Scikit-learn · Jupyter

## 📁 Project Structure
```
safety_analytics/
├── data/
│   ├── generate_data.py
│   └── construction_safety_incidents.csv
├── notebooks/
│   ├── eda_analysis.py
│   └── ml_model.py
├── outputs/
│   ├── 01-08_*.png (charts)
│   └── fatality_risk_model.pkl
└── README.md
```

## 💡 Business Impact
These insights can help safety teams prioritize training for less-experienced workers, enforce stricter fall-protection and electrical-safety protocols, and focus audits on highest-risk task types — directly supporting incident reduction goals.

---
**Author:** Alok Yadav | Safety Engineer & AI/Data Science professional
