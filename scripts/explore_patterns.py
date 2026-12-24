import re
import time
import numpy as np
import pandas as pd
from mlxtend.frequent_patterns import apriori, fpgrowth, association_rules

CSV_PATH = r"c:\Users\aziel\Downloads\Assigment_Materials\Assignment_Materials\Autism_Support_Episodes.csv"
raw = pd.read_csv(CSV_PATH, dtype=str, keep_default_na=False)

# 1. Drop completely empty rows
all_empty = raw.apply(lambda c: c.str.strip() == "").all(axis=1)
df = raw[~all_empty].copy()

MISSING_TOKENS = {"", "n/a", "na", "null", "unknown", "?", "-", "none"}

def clean_missing(val):
    s = str(val).strip()
    return np.nan if s.lower() in MISSING_TOKENS else s

def parse_num(val):
    s = clean_missing(val)
    if pd.isna(s):
        return np.nan
    s0 = s.lower()
    if "/" in s0:
        s0 = s0.split("/")[0].strip()
    s0 = s0.replace(",", ".")
    m = re.search(r"-?\d+(\.\d+)?", s0)
    return float(m.group(0)) if m else np.nan

# Normalize IDs
df["Episode_ID"] = df["Episode_ID"].str.strip().str.upper()
df["Person_ID"] = df["Person_ID"].apply(lambda s: f"P{int(re.search(r'(\d+)', s).group(1)):03d}")

# Normalize categorical fields
def norm_gender(v):
    s = clean_missing(v)
    if pd.isna(s): return np.nan
    sl = s.lower()
    if sl in {"m", "male"}: return "Male"
    if sl in {"f", "female"}: return "Female"
    if sl in {"nb", "non-binary", "nonbinary"}: return "Non-binary"
    return s

def norm_sl(v):
    s = clean_missing(v)
    if pd.isna(s): return np.nan
    sl = re.sub(r"\s+", " ", s.lower())
    if sl in {"1", "l1", "level 1", "level1", "level one"}: return "Level 1"
    if sl in {"2", "l2", "level 2", "level2", "level two"}: return "Level 2"
    if sl in {"3", "l3", "level 3", "level3", "level three"}: return "Level 3"
    return s

def norm_comm(v):
    s = clean_missing(v)
    if pd.isna(s): return np.nan
    sl = s.lower()
    if "min" in sl: return "Minimally verbal"
    if "aac" in sl: return "AAC device"
    if "verbal" in sl: return "Verbal"
    return s

def norm_sens(v):
    s = clean_missing(v)
    if pd.isna(s): return np.nan
    parts = [p.strip().capitalize() for p in re.split(r"[;,/|]+", s) if p.strip()]
    return ";".join(sorted(set(parts)))

def norm_co(v):
    s = clean_missing(v)
    if pd.isna(s): return np.nan
    sl = s.lower()
    if "adhd" in sl and "anxiety" in sl: return "ADHD+Anxiety"
    if sl == "adhd": return "ADHD"
    if sl == "anxiety": return "Anxiety"
    if "no" in sl or "none" in sl: return "No co-occurring"
    return s

def norm_setting(v):
    s = clean_missing(v)
    if pd.isna(s): return np.nan
    sl = re.sub(r"\s+", " ", s.lower())
    mapping = {
        "classroom": "Classroom", "class room": "Classroom",
        "home": "Home",
        "shopping mall": "Shopping mall", "shoping mall": "Shopping mall", "mall": "Shopping mall",
        "playground": "Playground", "play ground": "Playground",
        "clinic": "Clinic",
        "public transport": "Public transport", "bus/train": "Public transport",
    }
    return mapping.get(sl, s)

def norm_tod(v):
    s = clean_missing(v)
    if pd.isna(s): return np.nan
    sl = s.lower()
    if sl in {"morning", "am"}: return "Morning"
    if sl in {"afternoon", "pm"}: return "Afternoon"
    if sl in {"evening", "night"}: return "Evening"
    return s

def norm_crowd(v):
    s = clean_missing(v)
    if pd.isna(s): return np.nan
    sl = s.lower()
    if sl == "low": return "Low"
    if sl in {"medium", "med", "moderate"}: return "Medium"
    if sl == "high": return "High"
    return s

def norm_bin(v):
    s = clean_missing(v)
    if pd.isna(s): return np.nan
    sl = s.lower()
    if sl in {"yes", "y", "true", "1"}: return "Yes"
    if sl in {"no", "n", "false", "0"}: return "No"
    return s

def norm_trigger(v):
    s = clean_missing(v)
    if pd.isna(s): return np.nan
    s = s.replace("\\", "/")
    parts = [p.strip() for p in s.split("/")]
    parts = [p[0].upper() + p[1:].lower() if p else "" for p in parts]
    return "/".join(parts)

def norm_strategy(v):
    s = clean_missing(v)
    if pd.isna(s): return np.nan
    sl = re.sub(r"\s+", " ", s.lower())
    mapping = {
        "verbal reassurance": "Verbal reassurance", "reassurance": "Verbal reassurance",
        "visual schedule": "Visual schedule", "visual timetable": "Visual schedule",
        "noise-cancelling headphones": "Noise-cancelling headphones",
        "noise cancelling headphones": "Noise-cancelling headphones",
        "headphones": "Noise-cancelling headphones", "ear defenders": "Noise-cancelling headphones",
        "quiet space": "Quiet space", "quiet room": "Quiet space",
        "movement break": "Movement break",
        "weighted blanket": "Weighted blanket",
        "deep pressure": "Deep pressure",
    }
    return mapping.get(sl, s)

def norm_outcome(v):
    s = clean_missing(v)
    if pd.isna(s): return np.nan
    sl = re.sub(r"\s+", " ", s.lower())
    if sl in {"settled", "calm"}: return "Settled"
    if sl in {"meltdown", "melt down"}: return "Meltdown"
    if sl in {"shutdown", "shut down"}: return "Shutdown"
    return s

df["Gender"] = df["Gender"].apply(norm_gender)
df["Support_Level"] = df["Support_Level"].apply(norm_sl)
df["Communication"] = df["Communication"].apply(norm_comm)
df["Sensory_Sensitivity"] = df["Sensory_Sensitivity"].apply(norm_sens)
df["Co_occurring"] = df["Co_occurring"].apply(norm_co)
df["Setting"] = df["Setting"].apply(norm_setting)
df["Time_of_Day"] = df["Time_of_Day"].apply(norm_tod)
df["Crowd_Level"] = df["Crowd_Level"].apply(norm_crowd)
df["Routine_Change"] = df["Routine_Change"].apply(norm_bin)
df["Transition"] = df["Transition"].apply(norm_bin)
df["Trigger"] = df["Trigger"].apply(norm_trigger)
df["Strategy"] = df["Strategy"].apply(norm_strategy)
df["Outcome"] = df["Outcome"].apply(norm_outcome)

# Parse numerics & nullify impossible values
for col in ["Age", "Noise_dB", "Sleep_Hours", "Hours_Since_Meal", "Recovery_Minutes", "Recovery_Hours", "Caregiver_Rating"]:
    df[col] = df[col].apply(parse_num)

df.loc[(df["Age"] < 4) | (df["Age"] > 34), "Age"] = np.nan
df.loc[(df["Noise_dB"] < 20) | (df["Noise_dB"] > 120), "Noise_dB"] = np.nan
df.loc[(df["Sleep_Hours"] < 1) | (df["Sleep_Hours"] > 16), "Sleep_Hours"] = np.nan
df.loc[(df["Hours_Since_Meal"] < 0) | (df["Hours_Since_Meal"] > 16), "Hours_Since_Meal"] = np.nan
df.loc[(df["Recovery_Minutes"] <= 0) | (df["Recovery_Minutes"] > 180), "Recovery_Minutes"] = np.nan
df.loc[(df["Caregiver_Rating"] < 1) | (df["Caregiver_Rating"] > 5), "Caregiver_Rating"] = np.nan

# Coalesce duplicate Episode_IDs (first non-null per column)
df_dedup = df.groupby("Episode_ID", as_index=False).first()
print("After dedup shape:", df_dedup.shape)

# Resolve per-person profile conflicts & impute profile columns using Person_ID mode
for col in ["Age", "Gender", "Support_Level", "Communication", "Sensory_Sensitivity", "Co_occurring"]:
    modes = df_dedup.groupby("Person_ID")[col].agg(lambda s: s.mode().iloc[0] if not s.mode().empty else np.nan)
    df_dedup[col] = df_dedup["Person_ID"].map(modes)

print("\nRemaining missing values after profile reconciliation:")
print(df_dedup.isna().sum()[df_dedup.isna().sum() > 0])

# Impute remaining episode-level missing values
for col in ["Setting", "Time_of_Day", "Crowd_Level", "Routine_Change", "Transition", "Trigger", "Strategy", "Outcome"]:
    if df_dedup[col].isna().any():
        df_dedup[col] = df_dedup[col].fillna(df_dedup[col].mode().iloc[0])

for col in ["Noise_dB", "Sleep_Hours", "Hours_Since_Meal", "Recovery_Minutes", "Caregiver_Rating"]:
    if df_dedup[col].isna().any():
        if col == "Noise_dB":
            # Group median by Setting
            df_dedup[col] = df_dedup[col].fillna(df_dedup.groupby("Setting")[col].transform("median"))
        elif col == "Recovery_Minutes":
            df_dedup[col] = df_dedup[col].fillna(df_dedup.groupby("Outcome")[col].transform("median"))
        elif col == "Caregiver_Rating":
            df_dedup[col] = df_dedup[col].fillna(df_dedup.groupby("Outcome")[col].transform("median")).round()
        else:
            df_dedup[col] = df_dedup[col].fillna(df_dedup[col].median())

print("\n=== CLEANED DISTRIBUTIONS ===")
for col in ["Gender", "Support_Level", "Communication", "Co_occurring", "Setting", "Time_of_Day", "Crowd_Level", "Routine_Change", "Transition", "Strategy", "Outcome", "Caregiver_Rating"]:
    print(f"{col}: {df_dedup[col].value_counts().to_dict()}")

print("\nNumeric summary:")
print(df_dedup[["Age", "Noise_dB", "Sleep_Hours", "Hours_Since_Meal", "Recovery_Minutes", "Caregiver_Rating"]].describe().round(2))

# Split Trigger hierarchy
trig_parts = df_dedup["Trigger"].str.split("/", expand=True)
df_dedup["Trigger_Cat"] = trig_parts[0]
df_dedup["Trigger_Sub"] = trig_parts[0] + "/" + trig_parts[1]
df_dedup["Trigger_Spec"] = trig_parts[2]
print("\nTrigger_Cat:", df_dedup["Trigger_Cat"].value_counts().to_dict())
print("Trigger_Sub:", df_dedup["Trigger_Sub"].value_counts().to_dict())

# Build Strategy B (Domain-guided + Concept Hierarchy Level 2) transaction table to discover strong hidden rules!
tx = pd.DataFrame(index=df_dedup.index)
tx["AgeGrp"] = pd.cut(df_dedup["Age"], bins=[0, 11, 17, 40], labels=["Age=Child(4-11)", "Age=Teen(12-17)", "Age=Adult(18-34)"])
tx["Gender"] = "Gender=" + df_dedup["Gender"]
tx["Support"] = "Support=" + df_dedup["Support_Level"]
tx["Comm"] = "Comm=" + df_dedup["Communication"]
tx["CoOcc"] = "CoOcc=" + df_dedup["Co_occurring"]
tx["Setting"] = "Setting=" + df_dedup["Setting"]
tx["Time"] = "Time=" + df_dedup["Time_of_Day"]
tx["Crowd"] = "Crowd=" + df_dedup["Crowd_Level"]
tx["RoutineChg"] = "RoutineChg=" + df_dedup["Routine_Change"]
tx["Transition"] = "Transition=" + df_dedup["Transition"]
tx["Noise"] = pd.cut(df_dedup["Noise_dB"], bins=[0, 55, 70, 130], labels=["Noise=Quiet(<55dB)", "Noise=Moderate(55-70dB)", "Noise=Loud(>70dB)"])
tx["Sleep"] = pd.cut(df_dedup["Sleep_Hours"], bins=[0, 6.5, 8.5, 20], labels=["Sleep=Short(<6.5h)", "Sleep=Normal(6.5-8.5h)", "Sleep=Long(>8.5h)"])
tx["Meal"] = pd.cut(df_dedup["Hours_Since_Meal"], bins=[-1, 2, 4, 20], labels=["Meal=Recent(<2h)", "Meal=Moderate(2-4h)", "Meal=Long(>4h)"])
tx["TrigCat"] = "TrigCat=" + df_dedup["Trigger_Cat"]
tx["TrigSub"] = "TrigSub=" + df_dedup["Trigger_Sub"]
tx["Strategy"] = "Strategy=" + df_dedup["Strategy"]
tx["Outcome"] = "Outcome=" + df_dedup["Outcome"]
tx["Recov"] = pd.cut(df_dedup["Recovery_Minutes"], bins=[0, 10, 30, 200], labels=["Recov=Quick(<=10m)", "Recov=Moderate(11-30m)", "Recov=Long(>30m)"])
tx["Rating"] = pd.cut(df_dedup["Caregiver_Rating"], bins=[0, 2, 3, 5], labels=["Rating=Low(1-2)", "Rating=Neutral(3)", "Rating=High(4-5)"])

ohe = pd.get_dummies(tx.drop(columns=["TrigCat"]), prefix="", prefix_sep="", dtype=bool)
# Add sensory flags
for s in ["Sound", "Light", "Touch", "Smell", "Texture"]:
    ohe[f"Sensory={s}"] = df_dedup["Sensory_Sensitivity"].str.contains(s, regex=False)

t0 = time.perf_counter()
freq = fpgrowth(ohe, min_support=0.04, use_colnames=True, max_len=4)
t1 = time.perf_counter()
rules = association_rules(freq, metric="lift", min_threshold=1.3)
rules = rules[rules["confidence"] >= 0.55].sort_values("lift", ascending=False)
print(f"\nFP-Growth (min_sup=0.04, conf>=0.55, lift>=1.3): {len(freq)} itemsets, {len(rules)} rules in {t1-t0:.3f}s")

# Inspect top rules where consequent is Outcome, Rating, or Recov (1-item consequent)
r1 = rules[rules["consequents"].apply(lambda s: len(s) == 1)].copy()
r1["cons_str"] = r1["consequents"].apply(lambda s: next(iter(s)))
r1["ant_str"] = r1["antecedents"].apply(lambda s: " & ".join(sorted(s)))

for target in ["Outcome=Meltdown", "Outcome=Shutdown", "Outcome=Settled", "Rating=High(4-5)", "Rating=Low(1-2)", "Recov=Long(>30m)", "Recov=Quick(<=10m)"]:
    sub = r1[r1["cons_str"] == target].head(10)
    print(f"\n=== TOP RULES -> {target} ({len(r1[r1['cons_str']==target])} total) ===")
    for _, row in sub.iterrows():
        print(f"  [{row['ant_str']}] => {target} | sup={row['support']:.3f}, conf={row['confidence']:.3f}, lift={row['lift']:.2f}")
