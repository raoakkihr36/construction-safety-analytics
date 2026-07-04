"""
Generate a realistic Construction Site Safety Incidents dataset.
Structure inspired by real OSHA construction incident fields:
Nature of Injury, Part of Body, Event Type, Human Factor,
Environmental Factor, Task Assigned, Season, Shift, Degree of Injury.

This is SYNTHETIC data built with realistic distributions and
correlations (e.g. falls -> head/whole body -> higher fatality risk),
used for portfolio/learning purposes since real establishment-level
OSHA case data isn't publicly bulk-downloadable in raw CSV form.
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta

np.random.seed(42)

N = 5000

nature_of_injury = ["Fracture", "Laceration", "Sprain/Strain", "Burn",
                     "Contusion", "Asphyxiation", "Electric Shock",
                     "Amputation", "Internal Injury", "Crushing"]
nature_weights = [0.18, 0.16, 0.20, 0.06, 0.14, 0.02, 0.05, 0.04, 0.05, 0.10]

body_part = ["Hand/Fingers", "Back", "Head", "Leg/Foot", "Arm", "Neck",
             "Whole Body", "Internal Organs", "Eyes"]
body_weights = [0.24, 0.16, 0.10, 0.18, 0.14, 0.04, 0.06, 0.04, 0.04]

event_type = ["Fall from Height", "Struck by Object", "Caught in/between",
              "Electrocution", "Overexertion", "Slip/Trip (same level)",
              "Vehicle/Equipment Accident", "Fire/Explosion"]
event_weights = [0.22, 0.20, 0.12, 0.05, 0.18, 0.12, 0.08, 0.03]

human_factor = ["PPE Not Worn", "Improper Lifting", "Lack of Training",
                "Fatigue", "Rule Violation", "Distraction", "None Identified"]
environmental_factor = ["Wet/Slippery Surface", "Poor Lighting", "Unstable Scaffolding",
                         "Extreme Heat", "Noise", "Confined Space", "None Identified"]
task_assigned = ["Scaffolding Work", "Electrical Work", "Excavation",
                  "Material Handling", "Welding", "Crane Operation",
                  "General Labor", "Roofing"]
shift = ["Day", "Night", "Rotational"]
department = ["Civil", "Electrical", "Mechanical", "Housekeeping", "Logistics"]

start_date = datetime(2023, 1, 1)
dates = [start_date + timedelta(days=int(x)) for x in np.random.randint(0, 900, N)]

def season_from_date(d):
    m = d.month
    if m in [12, 1, 2]:
        return "Winter"
    elif m in [3, 4, 5]:
        return "Summer"
    elif m in [6, 7, 8, 9]:
        return "Monsoon"
    else:
        return "Autumn"

rows = []
for i in range(N):
    d = dates[i]
    evt = np.random.choice(event_type, p=event_weights)

    # Correlate body part / nature of injury with event type (realistic patterns)
    if evt == "Fall from Height":
        bp = np.random.choice(["Head", "Whole Body", "Back", "Leg/Foot"], p=[0.30, 0.30, 0.25, 0.15])
        noi = np.random.choice(["Fracture", "Internal Injury", "Crushing"], p=[0.5, 0.3, 0.2])
    elif evt == "Electrocution":
        bp = np.random.choice(["Whole Body", "Arm", "Hand/Fingers"], p=[0.5, 0.3, 0.2])
        noi = "Electric Shock"
    elif evt == "Caught in/between":
        bp = np.random.choice(["Hand/Fingers", "Leg/Foot", "Whole Body"], p=[0.5, 0.3, 0.2])
        noi = np.random.choice(["Amputation", "Crushing", "Fracture"], p=[0.4, 0.4, 0.2])
    else:
        bp = np.random.choice(body_part, p=body_weights)
        noi = np.random.choice(nature_of_injury, p=nature_weights)

    sev_score = 0
    if bp in ["Head", "Whole Body", "Internal Organs", "Neck"]:
        sev_score += 2
    if noi in ["Asphyxiation", "Internal Injury", "Electric Shock", "Crushing"]:
        sev_score += 2
    if evt in ["Fall from Height", "Electrocution", "Fire/Explosion"]:
        sev_score += 1

    fatal_prob = min(0.05 + sev_score * 0.07, 0.55)
    is_fatal = np.random.rand() < fatal_prob
    degree = "Fatal" if is_fatal else np.random.choice(["Lost Time Injury", "Medical Treatment", "First Aid Only"],
                                                         p=[0.25, 0.40, 0.35])

    rows.append({
        "incident_id": f"INC-{10000+i}",
        "date": d.strftime("%Y-%m-%d"),
        "season": season_from_date(d),
        "shift": np.random.choice(shift, p=[0.55, 0.30, 0.15]),
        "department": np.random.choice(department, p=[0.30, 0.20, 0.20, 0.15, 0.15]),
        "task_assigned": np.random.choice(task_assigned),
        "event_type": evt,
        "nature_of_injury": noi,
        "body_part": bp,
        "human_factor": np.random.choice(human_factor, p=[0.22, 0.12, 0.15, 0.13, 0.13, 0.10, 0.15]),
        "environmental_factor": np.random.choice(environmental_factor, p=[0.20, 0.10, 0.15, 0.15, 0.08, 0.07, 0.25]),
        "experience_years": max(0, round(np.random.exponential(4), 1)),
        "degree_of_injury": degree,
        "is_fatal": int(is_fatal),
    })

df = pd.DataFrame(rows)
df.to_csv("/home/claude/safety_analytics/data/construction_safety_incidents.csv", index=False)
print(df.shape)
print(df["is_fatal"].mean())
print(df.head())
