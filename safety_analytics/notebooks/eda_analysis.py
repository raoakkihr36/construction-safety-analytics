"""
Construction Safety Incident Analytics - EDA + Insights
"""
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style("whitegrid")
plt.rcParams["figure.dpi"] = 110

df = pd.read_csv("/home/claude/safety_analytics/data/construction_safety_incidents.csv")
df["date"] = pd.to_datetime(df["date"])
df["month"] = df["date"].dt.to_period("M").astype(str)

OUT = "/home/claude/safety_analytics/outputs/"

# ---------- 1. Overview ----------
print("Total incidents:", len(df))
print("Fatality rate: {:.1%}".format(df["is_fatal"].mean()))
print(df["degree_of_injury"].value_counts())

# ---------- 2. Incidents by Event Type ----------
plt.figure(figsize=(8, 5))
order = df["event_type"].value_counts().index
sns.countplot(data=df, y="event_type", order=order, palette="viridis")
plt.title("Incidents by Event Type")
plt.xlabel("Count")
plt.ylabel("")
plt.tight_layout()
plt.savefig(OUT + "01_incidents_by_event_type.png")
plt.close()

# ---------- 3. Fatality rate by Event Type ----------
fatal_by_event = df.groupby("event_type")["is_fatal"].mean().sort_values(ascending=False)
plt.figure(figsize=(8, 5))
sns.barplot(x=fatal_by_event.values, y=fatal_by_event.index, palette="Reds_r")
plt.title("Fatality Rate by Event Type")
plt.xlabel("Fatality Rate")
plt.ylabel("")
plt.tight_layout()
plt.savefig(OUT + "02_fatality_rate_by_event_type.png")
plt.close()

# ---------- 4. Incidents by Department & Shift ----------
plt.figure(figsize=(8, 5))
sns.countplot(data=df, x="department", hue="shift", palette="Set2")
plt.title("Incidents by Department & Shift")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig(OUT + "03_incidents_department_shift.png")
plt.close()

# ---------- 5. Monthly Trend ----------
monthly = df.groupby("month").size()
plt.figure(figsize=(10, 4))
monthly.plot(kind="line", marker="o", color="darkorange")
plt.title("Monthly Incident Trend")
plt.ylabel("Incidents")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig(OUT + "04_monthly_trend.png")
plt.close()

# ---------- 6. Body Part vs Fatality (heatmap style) ----------
pivot = pd.crosstab(df["body_part"], df["degree_of_injury"], normalize="index")
plt.figure(figsize=(8, 6))
sns.heatmap(pivot, annot=True, fmt=".0%", cmap="YlOrRd")
plt.title("Injury Severity Distribution by Body Part")
plt.tight_layout()
plt.savefig(OUT + "05_bodypart_severity_heatmap.png")
plt.close()

# ---------- 7. Human Factor contribution ----------
plt.figure(figsize=(8, 5))
order = df["human_factor"].value_counts().index
sns.countplot(data=df, y="human_factor", order=order, palette="mako")
plt.title("Incidents by Human Factor")
plt.xlabel("Count")
plt.ylabel("")
plt.tight_layout()
plt.savefig(OUT + "06_human_factor.png")
plt.close()

# ---------- 8. Experience vs Fatality ----------
plt.figure(figsize=(7, 5))
sns.boxplot(data=df, x="is_fatal", y="experience_years", palette="coolwarm")
plt.xticks([0, 1], ["Non-Fatal", "Fatal"])
plt.title("Worker Experience vs Incident Fatality")
plt.tight_layout()
plt.savefig(OUT + "07_experience_vs_fatality.png")
plt.close()

print("\nAll charts saved to", OUT)
print("\nTop insight table - Fatality rate by event type:")
print(fatal_by_event)
