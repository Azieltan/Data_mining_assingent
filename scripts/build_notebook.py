import os
import nbformat as nbf

os.makedirs(r"c:\Users\aziel\Downloads\Project\Project\assignment\figures", exist_ok=True)
os.makedirs(r"c:\Users\aziel\Downloads\Project\Project\assignment\outputs", exist_ok=True)

nb = nbf.v4.new_notebook()
cells = []

def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip()))

def code(text):
    cells.append(nbf.v4.new_code_cell(text.strip()))

# ==============================================================================
# TITLE & INTRODUCTION
# ==============================================================================
md("""
# CDS6314 Data Mining — Trimester 2630 Assignment
## Association Rule Mining on Autism Support Episodes

**Dataset:** `Autism_Support_Episodes.csv` (2,551 raw records across 160 individuals, 25 attributes)  
**Objective:** Implement a complete, reproducible data mining pipeline—from data exploration and multi-strategy preprocessing to Apriori & FP-Growth association rule mining and knowledge evaluation—to uncover actionable patterns that help support staff, educators, and families prevent distress and tailor support strategies.

> **Ethical Language Note:** This dataset is synthetic and created for educational purposes. In alignment with neurodiversity-affirming practice, meltdowns are understood as involuntary responses to overwhelm and shutdowns as withdrawal responses to overload. Throughout this notebook, person-centred terms such as *support*, *distress*, and *needs* are used.

---

### Formulated Exploratory Questions (Original)
1. **Q1 (Matched Proactive Supports):** Which support strategies are most strongly associated with an individual settling and receiving high caregiver ratings (4–5) when distress is triggered by auditory sensory overload or routine/schedule changes?
2. **Q2 (Compounding Environmental Stressors):** How do compounding environmental stressors—specifically loud noise (>70 dB), routine changes, and activity transitions—associate with meltdown outcomes?
3. **Q3 (Communication & Support Mismatch):** Is verbal reassurance associated with low caregiver ratings (1–2) and prolonged recovery times (>30 min), particularly for minimally verbal individuals, those with co-occurring anxiety, or episodes in loud environments?
4. **Q4 (Quieter Signs of Overwhelm — Shutdowns):** What combinations of sensory sensitivities, crowd levels, and recovery patterns are associated with quieter withdrawal responses (shutdowns) and extended recovery durations (>30 min)?
""")

# ==============================================================================
# SETUP CELL
# ==============================================================================
code("""
# Standard libraries & configuration
import os
import re
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import networkx as nx
from mlxtend.frequent_patterns import apriori, fpgrowth, association_rules

warnings.filterwarnings("ignore")
pd.set_option("display.max_columns", 30)
pd.set_option("display.max_colwidth", 120)
pd.set_option("display.width", 160)

# Visual styling
sns.set_theme(style="whitegrid", palette="Set2", font_scale=1.05)
plt.rcParams["figure.dpi"] = 120
plt.rcParams["savefig.dpi"] = 300
plt.rcParams["axes.titlesize"] = 12
plt.rcParams["axes.titleweight"] = "bold"

# Paths (update CSV_PATH if moving the dataset)
CSV_PATH = Path(r"c:/Users/aziel/Downloads/Assigment_Materials/Assignment_Materials/Autism_Support_Episodes.csv")
FIG_DIR = Path(r"c:/Users/aziel/Downloads/Project/Project/assignment/figures")
OUT_DIR = Path(r"c:/Users/aziel/Downloads/Project/Project/assignment/outputs")
FIG_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

print("Environment ready. Dataset exists:", CSV_PATH.exists())
""")

# ==============================================================================
# STAGE 1: DATA EXPLORATION
# ==============================================================================
md("""
---
# Stage 1: Data Exploration

In this stage, we inspect the raw dataset **before** any automatic type conversion (`dtype=str, keep_default_na=False`) so that hidden data quality issues—such as text placeholders (`N/A`, `unknown`, `?`, `-`, `null`), embedded units (`65.9dB`, `13 yrs`, `1.1h`, `4 stars`), comma decimals (`52,5`), impossible sentinel values (`999`, `-20`, `150`), near-duplicate episode logs, and conflicting individual profiles—are transparently surfaced and quantified.
""")

code("""
# Load raw data as strings to preserve all original formatting and placeholders
raw_df = pd.read_csv(CSV_PATH, dtype=str, keep_default_na=False)
print(f"Raw dataset shape: {raw_df.shape[0]:,} rows x {raw_df.shape[1]} columns")
print("\\nColumn names:")
for i, c in enumerate(raw_df.columns, 1):
    print(f"  {i:2d}. {c}")

raw_df.head(8)
""")

code("""
# Comprehensive Raw Data Quality Audit
MISSING_TOKENS = {"", "n/a", "na", "null", "unknown", "?", "-", "none"}

# 1. Completely empty rows
all_empty_mask = raw_df.apply(lambda col: col.str.strip() == "").all(axis=1)
n_empty_rows = int(all_empty_mask.sum())

# 2. Duplicate Episode_IDs (excluding completely empty rows)
df_non_empty = raw_df[~all_empty_mask].copy()
n_exact_dups = int(df_non_empty.duplicated().sum())
dup_eid_mask = df_non_empty.duplicated(subset=["Episode_ID"], keep=False)
n_dup_eid_unique = int(df_non_empty.loc[dup_eid_mask, "Episode_ID"].nunique())
n_dup_eid_extra = int(df_non_empty.duplicated(subset=["Episode_ID"]).sum())

# Count near-duplicates (same Episode_ID, differing content/formatting)
near_dup_ids = [
    eid for eid, grp in df_non_empty[dup_eid_mask].groupby("Episode_ID")
    if grp.drop_duplicates().shape[0] > 1
]

# 3. Person_ID raw vs normalized
pid_norm = df_non_empty["Person_ID"].apply(lambda s: f"P{int(re.search(r'(\\d+)', s).group(1)):03d}")

print("=== HIGH-LEVEL STRUCTURAL AUDIT ===")
print(f"Total raw rows:                       {len(raw_df):,}")
print(f"Completely empty rows:                {n_empty_rows} (indices: {raw_df.index[all_empty_mask].tolist()})")
print(f"Exact duplicate rows:                 {n_exact_dups}")
print(f"Duplicate Episode_IDs (extra rows):   {n_dup_eid_extra} across {n_dup_eid_unique} unique IDs")
print(f"  - Near-duplicate Episode_IDs:       {len(near_dup_ids)} (differing formatting or complementary missing cells)")
print(f"Expected unique episodes after dedup: {len(df_non_empty) - n_dup_eid_extra:,}")
print(f"Person_ID unique (raw -> normalized): {df_non_empty['Person_ID'].nunique()} -> {pid_norm.nunique()} individuals")

# Per-column audit table
def parse_raw_num(val):
    s = str(val).strip().lower()
    if s in MISSING_TOKENS:
        return np.nan
    if "/" in s:
        s = s.split("/")[0].strip()
    s = s.replace(",", ".")
    m = re.search(r"-?\\d+(\\.\\d+)?", s)
    return float(m.group(0)) if m else np.nan

NUMERIC_RANGES = {
    "Age": (4, 34),
    "Noise_dB": (20, 120),
    "Sleep_Hours": (1, 16),
    "Hours_Since_Meal": (0, 16),
    "Recovery_Minutes": (1, 180),
    "Recovery_Hours": (0.01, 3.0),
    "Caregiver_Rating": (1, 5),
}

audit_rows = []
for col in df_non_empty.columns:
    s = df_non_empty[col].astype(str)
    n_blank = int((s.str.strip() == "").sum())
    n_placeholder = int(s.str.strip().str.lower().isin(MISSING_TOKENS - {""}).sum())
    n_impossible = 0
    if col in NUMERIC_RANGES:
        lo, hi = NUMERIC_RANGES[col]
        nums = s.apply(parse_raw_num)
        n_impossible = int(((nums < lo) | (nums > hi)).sum())
    audit_rows.append({
        "Attribute": col,
        "Raw_Unique": int(s.nunique()),
        "Blank_Cells": n_blank,
        "Text_Placeholders": n_placeholder,
        "Impossible_Values": n_impossible,
        "Total_Problematic": n_blank + n_placeholder + n_impossible,
        "Problem_Pct": round(100 * (n_blank + n_placeholder + n_impossible) / len(df_non_empty), 2),
    })

audit_df = pd.DataFrame(audit_rows)
audit_df.to_csv(OUT_DIR / "raw_data_quality_audit.csv", index=False)
audit_df
""")

code("""
# Figure 1: Raw Data Quality Audit — Missing, Placeholder & Impossible Values per Attribute
plot_audit = audit_df[audit_df["Attribute"] != "Staff_Notes"].copy()
plot_audit = plot_audit[plot_audit["Total_Problematic"] > 0].sort_values("Total_Problematic", ascending=True)

fig, ax = plt.subplots(figsize=(10, 6))
y = np.arange(len(plot_audit))
ax.barh(y, plot_audit["Blank_Cells"], label="Blank Cells", color="#4C72B0")
ax.barh(y, plot_audit["Text_Placeholders"], left=plot_audit["Blank_Cells"],
        label="Text Placeholders (N/A, ?, null, unknown, -)", color="#DD8452")
ax.barh(y, plot_audit["Impossible_Values"],
        left=plot_audit["Blank_Cells"] + plot_audit["Text_Placeholders"],
        label="Impossible / Sentinel Values (e.g., 0 dB, 999 min, Age 150)", color="#C44E52")

ax.set_yticks(y)
ax.set_yticklabels(plot_audit["Attribute"])
ax.set_xlabel("Number of Affected Records (out of 2,546 non-empty rows)")
ax.set_title("Figure 1: Raw Data Quality Audit by Attribute (Excluding 97.1% Empty Staff_Notes)")
ax.legend(loc="lower right", frameon=True)

for idx, total in enumerate(plot_audit["Total_Problematic"]):
    ax.text(total + 4, idx, f"{total}", va="center", fontsize=9, fontweight="bold")

plt.tight_layout()
plt.savefig(FIG_DIR / "fig1_data_quality_audit.png", bbox_inches="tight")
plt.show()
""")

code("""
# Inspect examples of near-duplicate Episode_IDs and redundant/constant columns
print("=== EXAMPLE NEAR-DUPLICATE EPISODE_ID (E0121) ===")
display(df_non_empty[df_non_empty["Episode_ID"] == "E0121"][
    ["Episode_ID", "Person_ID", "Co_occurring", "Setting", "Noise_dB", "Crowd_Level", "Sleep_Hours", "Outcome", "Caregiver_Rating"]
])

print("\\n=== CONSTANT / ULTRA-SPARSE / REDUNDANT ATTRIBUTES ===")
print("Centre unique values:", df_non_empty["Centre"].value_counts().to_dict())
print(f"Staff_Notes non-empty: {(df_non_empty['Staff_Notes'].str.strip() != '').sum()} / {len(df_non_empty)} "
      f"({100*(df_non_empty['Staff_Notes'].str.strip() != '').mean():.2f}%)")

# Check correlation between Recovery_Minutes and Recovery_Hours on valid numeric rows
rm_raw = df_non_empty["Recovery_Minutes"].apply(parse_raw_num)
rh_raw = df_non_empty["Recovery_Hours"].apply(parse_raw_num)
valid_r = rm_raw.notna() & rh_raw.notna() & (rm_raw > 0) & (rm_raw <= 180)
corr_r = rm_raw[valid_r].corr(rh_raw[valid_r])
print(f"Pearson correlation (Recovery_Minutes vs Recovery_Hours): r = {corr_r:.6f} (exact linear redundancy)")
""")

# ==============================================================================
# STAGE 2: DATA PREPROCESSING
# ==============================================================================
md("""
---
# Stage 2: Data Preprocessing

### Part 2A: Shared Data Cleaning & Reconciliation Pipeline
Every cleaning decision is grounded in our Stage 1 audit:
1. **Remove completely empty rows (5 rows):** Contain zero information.
2. **Normalize identifiers (`Episode_ID`, `Person_ID`):** Trim spaces and standardize casing (`P001`–`P160`), collapsing 205 raw `Person_ID` strings into the exact 160 individuals.
3. **Standardize missing placeholders:** Convert `""`, `N/A`, `NA`, `null`, `unknown`, `?`, `-`, `none` (case-insensitive) to `NaN`.
4. **Canonicalize categorical labels & multi-valued attributes:** Unify casing, spacing, typos (`Shoping mall`, `No co-occuring`), abbreviations (`L1`–`L3`, `AM`/`PM`, `Med`, `AAC`), and synonyms (`Quiet room` → `Quiet space`, `Headphones`/`Ear defenders` → `Noise-cancelling headphones`, `Calm` → `Settled`). Parse `Sensory_Sensitivity` across `;` and `,` delimiters into sorted canonical tokens.
5. **Parse numeric strings & nullify impossible values:** Strip embedded units (`dB`, `yrs`, `hrs`, `mins`, `stars`, `/5`), convert comma decimals (`52,5` → `52.5`), and replace domain-impossible or sentinel values (e.g., `Noise_dB=0` or `999`, `Recovery_Minutes=999` or `-10`, `Age=150`, `Caregiver_Rating=10`) with `NaN`.
6. **Coalesce duplicate `Episode_ID`s (2,546 → 2,400 rows):** Grouping by `Episode_ID` and taking the first non-null value per column eliminates all 146 duplicate rows while recovering valid entries from complementary near-duplicates (like `E0121`).
7. **Resolve individual-level profile conflicts & impute profile attributes:** Because each individual's demographic and sensory profile is stable over the 1-year study window (0 conflicts in Gender, Communication, Sensory Sensitivity, Co-occurring; minor single-row typos in Age for 18 people and Support Level for 22 people), mapping each person to their modal profile value resolves all conflicts and achieves **0% missingness across all 6 profile attributes**.
8. **Context-aware imputation for remaining episode-level missingness:**
   - `Noise_dB` → median by `Setting` (acoustic profiles differ strongly between Home ~50 dB and Shopping mall ~80 dB).
   - `Recovery_Minutes` and `Caregiver_Rating` → median by `Outcome` (Settled vs Meltdown vs Shutdown have distinct recovery/rating profiles).
   - `Sleep_Hours`, `Hours_Since_Meal` → global median; categorical episode fields → mode.
9. **Feature selection for ARM:** Drop IDs (`Episode_ID`, `Date`, `Person_ID`), `Recovery_Hours` (exact linear duplicate of `Recovery_Minutes`, `r = 1.0`), `Centre` (zero variance: 100% `Centre A`), and `Staff_Notes` (97.1% empty unstructured remarks).
""")

code("""
# Step-by-step Cleaning Pipeline
df = raw_df[~all_empty_mask].copy()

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
    m = re.search(r"-?\\d+(\\.\\d+)?", s0)
    return float(m.group(0)) if m else np.nan

# 1. Normalize IDs
df["Episode_ID"] = df["Episode_ID"].str.strip().str.upper()
df["Person_ID"] = df["Person_ID"].apply(lambda s: f"P{int(re.search(r'(\\d+)', s).group(1)):03d}")

# 2. Canonicalize categorical attributes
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
    sl = re.sub(r"\\s+", " ", s.lower())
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
    sl = re.sub(r"\\s+", " ", s.lower())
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
    s = s.replace("\\\\", "/")
    parts = [p.strip() for p in s.split("/")]
    parts = [p[0].upper() + p[1:].lower() if p else "" for p in parts]
    return "/".join(parts)

def norm_strategy(v):
    s = clean_missing(v)
    if pd.isna(s): return np.nan
    sl = re.sub(r"\\s+", " ", s.lower())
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
    sl = re.sub(r"\\s+", " ", s.lower())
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

# 3. Parse numeric columns & nullify impossible values
for col in ["Age", "Noise_dB", "Sleep_Hours", "Hours_Since_Meal", "Recovery_Minutes", "Recovery_Hours", "Caregiver_Rating"]:
    df[col] = df[col].apply(parse_num)

df.loc[(df["Age"] < 4) | (df["Age"] > 34), "Age"] = np.nan
df.loc[(df["Noise_dB"] < 20) | (df["Noise_dB"] > 120), "Noise_dB"] = np.nan
df.loc[(df["Sleep_Hours"] < 1) | (df["Sleep_Hours"] > 16), "Sleep_Hours"] = np.nan
df.loc[(df["Hours_Since_Meal"] < 0) | (df["Hours_Since_Meal"] > 16), "Hours_Since_Meal"] = np.nan
df.loc[(df["Recovery_Minutes"] <= 0) | (df["Recovery_Minutes"] > 180), "Recovery_Minutes"] = np.nan
df.loc[(df["Caregiver_Rating"] < 1) | (df["Caregiver_Rating"] > 5), "Caregiver_Rating"] = np.nan

# 4. Coalesce duplicate Episode_IDs (retains first non-null per column)
clean_df = df.groupby("Episode_ID", as_index=False).first()
print(f"Records after Episode_ID coalescing: {len(clean_df):,} unique episodes")

# 5. Resolve per-person profile conflicts & deterministically impute profile fields
PROFILE_COLS = ["Age", "Gender", "Support_Level", "Communication", "Sensory_Sensitivity", "Co_occurring"]
conflict_summary = {}
for col in PROFILE_COLS:
    n_conf = int((clean_df.groupby("Person_ID")[col].nunique(dropna=True) > 1).sum())
    conflict_summary[col] = n_conf
    modes = clean_df.groupby("Person_ID")[col].agg(lambda s: s.mode().iloc[0] if not s.mode().empty else np.nan)
    clean_df[col] = clean_df["Person_ID"].map(modes)

print("Per-person profile conflicts resolved via Person_ID mode:", conflict_summary)
print("Remaining missing in Profile columns:", clean_df[PROFILE_COLS].isna().sum().to_dict())

# 6. Context-aware imputation for remaining episode-level missing values
for col in ["Setting", "Time_of_Day", "Crowd_Level", "Routine_Change", "Transition", "Trigger", "Strategy", "Outcome"]:
    if clean_df[col].isna().any():
        clean_df[col] = clean_df[col].fillna(clean_df[col].mode().iloc[0])

clean_df["Noise_dB"] = clean_df["Noise_dB"].fillna(clean_df.groupby("Setting")["Noise_dB"].transform("median"))
clean_df["Recovery_Minutes"] = clean_df["Recovery_Minutes"].fillna(clean_df.groupby("Outcome")["Recovery_Minutes"].transform("median"))
clean_df["Caregiver_Rating"] = clean_df["Caregiver_Rating"].fillna(clean_df.groupby("Outcome")["Caregiver_Rating"].transform("median")).round().astype(int)
clean_df["Sleep_Hours"] = clean_df["Sleep_Hours"].fillna(clean_df["Sleep_Hours"].median())
clean_df["Hours_Since_Meal"] = clean_df["Hours_Since_Meal"].fillna(clean_df["Hours_Since_Meal"].median())
clean_df["Age"] = clean_df["Age"].astype(int)

# 7. Parse Trigger Concept Hierarchy (Category / Subcategory / Specific)
trig_parts = clean_df["Trigger"].str.split("/", expand=True)
clean_df["Trigger_Category"] = trig_parts[0]
clean_df["Trigger_Subcategory"] = trig_parts[0] + "/" + trig_parts[1]
clean_df["Trigger_Specific"] = trig_parts[2]

# 8. Feature selection: drop redundant/constant/ID/free-text columns for mining
modeling_df = clean_df.drop(columns=["Episode_ID", "Date", "Person_ID", "Recovery_Hours", "Centre", "Staff_Notes"]).copy()
clean_df.to_csv(OUT_DIR / "Autism_Support_Episodes_Cleaned.csv", index=False)

print(f"\\nFinal cleaned modeling table: {modeling_df.shape[0]:,} rows x {modeling_df.shape[1]} features")
print("Total remaining missing values:", int(modeling_df.isna().sum().sum()))
modeling_df[["Age", "Noise_dB", "Sleep_Hours", "Hours_Since_Meal", "Recovery_Minutes", "Caregiver_Rating"]].describe().round(2)
""")

# ==============================================================================
# EXPLORATORY VISUALIZATIONS ON CLEANED DATA (STILL PART OF EXPLORATION INSIGHTS)
# ==============================================================================
code("""
# Figure 2: Multi-Panel Exploratory Overview of Cleaned Dataset
fig, axes = plt.subplots(2, 3, figsize=(16, 9.5))

# (a) Outcome distribution
out_counts = clean_df["Outcome"].value_counts()
colors_out = {"Settled": "#55A868", "Meltdown": "#C44E52", "Shutdown": "#8172B3"}
axes[0, 0].bar(out_counts.index, out_counts.values, color=[colors_out[k] for k in out_counts.index])
axes[0, 0].set_title("(a) Episode Outcome Distribution (n = 2,400)")
axes[0, 0].set_ylabel("Episode Count")
for i, v in enumerate(out_counts.values):
    axes[0, 0].text(i, v + 20, f"{v}\\n({100*v/len(clean_df):.1f}%)", ha="center", fontsize=9, fontweight="bold")
axes[0, 0].set_ylim(0, max(out_counts.values) * 1.18)

# (b) Recovery Minutes by Outcome
sns.boxplot(data=clean_df, x="Outcome", y="Recovery_Minutes", order=["Settled", "Meltdown", "Shutdown"],
            palette=colors_out, ax=axes[0, 1])
axes[0, 1].set_title("(b) Recovery Duration by Outcome")
axes[0, 1].set_ylabel("Recovery Minutes")
axes[0, 1].set_xlabel("")

# (c) Strategy Settled Rate & Mean Rating
strat_stats = clean_df.groupby("Strategy").agg(
    Settled_Rate=("Outcome", lambda s: 100 * (s == "Settled").mean()),
    Count=("Outcome", "size")
).sort_values("Settled_Rate", ascending=True)
axes[0, 2].barh(strat_stats.index, strat_stats["Settled_Rate"], color="#4C72B0")
axes[0, 2].axvline(100 * (clean_df["Outcome"] == "Settled").mean(), color="#C44E52", linestyle="--", label="Overall Avg (43.0%)")
axes[0, 2].set_title("(c) Settled Rate (%) by Support Strategy")
axes[0, 2].set_xlabel("Settled Rate (%)")
axes[0, 2].legend(loc="lower right", fontsize=8.5)
for i, (val, cnt) in enumerate(zip(strat_stats["Settled_Rate"], strat_stats["Count"])):
    axes[0, 2].text(val + 0.8, i, f"{val:.1f}% (n={cnt})", va="center", fontsize=8.5)
axes[0, 2].set_xlim(0, 72)

# (d) Noise_dB distribution by Setting
order_set = clean_df.groupby("Setting")["Noise_dB"].median().sort_values().index
sns.boxplot(data=clean_df, y="Setting", x="Noise_dB", order=order_set, palette="Blues", ax=axes[1, 0])
axes[1, 0].axvline(70, color="#C44E52", linestyle="--", label="Loud Threshold (70 dB)")
axes[1, 0].set_title("(d) Ambient Noise (dB) Across Settings")
axes[1, 0].set_xlabel("Noise Level (dB)")
axes[1, 0].set_ylabel("")
axes[1, 0].legend(loc="lower right", fontsize=8.5)

# (e) Trigger Category breakdown by Outcome
ct_trig = pd.crosstab(clean_df["Trigger_Category"], clean_df["Outcome"], normalize="index") * 100
ct_trig = ct_trig[["Settled", "Meltdown", "Shutdown"]]
ct_trig.plot(kind="bar", stacked=True, color=["#55A868", "#C44E52", "#8172B3"], ax=axes[1, 1])
axes[1, 1].set_title("(e) Outcome Mix (%) by Trigger Category")
axes[1, 1].set_ylabel("Percentage (%)")
axes[1, 1].set_xlabel("")
axes[1, 1].tick_params(axis="x", rotation=20)
axes[1, 1].legend(title="Outcome", fontsize=8, loc="upper right")

# (f) Sensory Sensitivity prevalence across episodes
sens_counts = {s: int(clean_df["Sensory_Sensitivity"].str.contains(s).sum()) for s in ["Sound", "Light", "Touch", "Texture", "Smell"]}
sens_ser = pd.Series(sens_counts).sort_values(ascending=True)
axes[1, 2].barh(sens_ser.index, sens_ser.values, color="#DD8452")
axes[1, 2].set_title("(f) Sensory Sensitivity Prevalence (Multi-Label)")
axes[1, 2].set_xlabel("Episodes Involving Sensitivity")
for i, v in enumerate(sens_ser.values):
    axes[1, 2].text(v + 25, i, f"{v} ({100*v/len(clean_df):.1f}%)", va="center", fontsize=8.5)
axes[1, 2].set_xlim(0, max(sens_ser.values) * 1.25)

plt.suptitle("Figure 2: Exploratory Analysis of Cleaned Autism Support Episodes (n = 2,400)", fontsize=14, fontweight="bold", y=1.01)
plt.tight_layout()
plt.savefig(FIG_DIR / "fig2_outcome_and_distributions.png", bbox_inches="tight")
plt.show()
""")

code("""
# Figure 3: Individual-Level Profile Overview (160 Unique Individuals)
person_df = clean_df.groupby("Person_ID", as_index=False).first()
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

# (a) Age distribution of 160 individuals
sns.histplot(person_df["Age"], bins=15, kde=True, color="#4C72B0", ax=axes[0])
axes[0].axvline(11.5, color="#C44E52", linestyle="--", label="Child/Teen (12)")
axes[0].axvline(17.5, color="#DD8452", linestyle="--", label="Teen/Adult (18)")
axes[0].set_title("(a) Age Distribution (160 Individuals)")
axes[0].set_xlabel("Age (Years)")
axes[0].legend(fontsize=8.5)

# (b) Support Level vs Communication
ct_sc = pd.crosstab(person_df["Support_Level"], person_df["Communication"])
ct_sc.plot(kind="bar", ax=axes[1], color=["#4C72B0", "#DD8452", "#55A868"])
axes[1].set_title("(b) Support Level vs Communication Style")
axes[1].set_xlabel("")
axes[1].set_ylabel("Number of Individuals")
axes[1].tick_params(axis="x", rotation=0)
axes[1].legend(title="Communication", fontsize=8)

# (c) Caregiver Rating vs Outcome
ct_ro = pd.crosstab(clean_df["Caregiver_Rating"], clean_df["Outcome"])[["Settled", "Meltdown", "Shutdown"]]
ct_ro.plot(kind="bar", stacked=True, color=["#55A868", "#C44E52", "#8172B3"], ax=axes[2])
axes[2].set_title("(c) Caregiver Rating (1–5) by Outcome")
axes[2].set_xlabel("Caregiver Rating")
axes[2].set_ylabel("Episode Count")
axes[2].tick_params(axis="x", rotation=0)
axes[2].legend(title="Outcome", fontsize=8)

plt.suptitle("Figure 3: Individual Profiles (n = 160) and Episode Rating Alignment", fontsize=13, fontweight="bold", y=1.02)
plt.tight_layout()
plt.savefig(FIG_DIR / "fig3_person_and_sensory_profile.png", bbox_inches="tight")
plt.show()
""")

# ==============================================================================
# PART 2B: TWO PREPROCESSING STRATEGIES FOR ARM
# ==============================================================================
md("""
### Part 2B: Implementing Two Distinct Preprocessing Strategies for Association Rule Mining

Association Rule Mining requires binary transactional items. How continuous variables are discretized and how hierarchical/ordinal attributes are represented directly controls **item support, combinatorial explosion, and clinical interpretability**. We implement and compare two contrasting strategies:

| Dimension | **Strategy A (Fine-Grained + Quantile Discretization)** | **Strategy B (Concept Hierarchy Roll-Up + Domain Thresholds)** |
|---|---|---|
| **Trigger Hierarchy** | Kept at **Level 3 Specific** (21 leaf triggers, e.g., `Fire alarm`, `Queue`) | Rolled up to **Level 2 Subcategory** (9 mid-level concepts, e.g., `Sensory/Auditory`, `Change/Schedule`) |
| **Continuous Discretization** | Data-driven **Equal-Frequency Quantiles** (`pd.qcut`, 3 balanced tertiles: Q1/Q2/Q3) | **Domain-Meaningful Thresholds** (Child 4–11 / Teen 12–17 / Adult 18–34; WHO Noise <55 / 55–70 / >70 dB; Sleep <6.5 / 6.5–8.5 / >8.5 h; Meal <2 / 2–4 / >4 h; Recovery ≤10 / 11–30 / >30 min) |
| **Caregiver Rating** | Exact 5-point scale (`1, 2, 3, 4, 5`) | Grouped into clinical polarity bands (`Low 1-2`, `Neutral 3`, `High 4-5`) |
| **Sensory Sensitivity** | Multi-hot expanded into 5 binary flags | Multi-hot expanded into 5 binary flags |
| **Expected Impact on Rules** | Higher item cardinality → lower support per trigger/rating item → sparse trigger-specific rules fail `min_support`, missing cross-trigger patterns | Lower cardinality & semantically aligned bins → stronger support for trigger families and rating outcomes → higher yield of actionable, generalizable rules |
""")

code("""
# Helper to build multi-hot sensory flags
SENSORY_TOKENS = ["Sound", "Light", "Touch", "Smell", "Texture"]

def add_sensory_flags(ohe_df, src_df):
    for tok in SENSORY_TOKENS:
        ohe_df[f"Sensory={tok}"] = src_df["Sensory_Sensitivity"].str.contains(tok, regex=False)
    return ohe_df

# ---- STRATEGY A: Fine-Grained (Level 3 Specific Trigger + Quantile Tertiles + Exact 1-5 Rating) ----
tx_A = pd.DataFrame(index=clean_df.index)
tx_A["Age"] = pd.qcut(clean_df["Age"], q=3, labels=["Age=Q1(4-11)", "Age=Q2(12-17)", "Age=Q3(18-34)"])
tx_A["Gender"] = "Gender=" + clean_df["Gender"]
tx_A["Support"] = "Support=" + clean_df["Support_Level"]
tx_A["Comm"] = "Comm=" + clean_df["Communication"]
tx_A["CoOcc"] = "CoOcc=" + clean_df["Co_occurring"]
tx_A["Setting"] = "Setting=" + clean_df["Setting"]
tx_A["Time"] = "Time=" + clean_df["Time_of_Day"]
tx_A["Crowd"] = "Crowd=" + clean_df["Crowd_Level"]
tx_A["RoutineChg"] = "RoutineChg=" + clean_df["Routine_Change"]
tx_A["Transition"] = "Transition=" + clean_df["Transition"]
tx_A["Noise"] = pd.qcut(clean_df["Noise_dB"], q=3, labels=["Noise=Q1_Low", "Noise=Q2_Mid", "Noise=Q3_High"])
tx_A["Sleep"] = pd.qcut(clean_df["Sleep_Hours"], q=3, labels=["Sleep=Q1_Low", "Sleep=Q2_Mid", "Sleep=Q3_High"])
tx_A["Meal"] = pd.qcut(clean_df["Hours_Since_Meal"], q=3, labels=["Meal=Q1_Low", "Meal=Q2_Mid", "Meal=Q3_High"])
tx_A["Trigger"] = "TrigSpec=" + clean_df["Trigger_Specific"]
tx_A["Strategy"] = "Strategy=" + clean_df["Strategy"]
tx_A["Outcome"] = "Outcome=" + clean_df["Outcome"]
tx_A["Recov"] = pd.qcut(clean_df["Recovery_Minutes"], q=3, labels=["Recov=Q1_Short", "Recov=Q2_Med", "Recov=Q3_Long"])
tx_A["Rating"] = "Rating=" + clean_df["Caregiver_Rating"].astype(str)

ohe_A = pd.get_dummies(tx_A, prefix="", prefix_sep="", dtype=bool)
ohe_A = add_sensory_flags(ohe_A, clean_df)

# ---- STRATEGY B: Concept Hierarchy Roll-Up (Level 2 Subcategory + Domain Thresholds + Grouped Rating) ----
tx_B = pd.DataFrame(index=clean_df.index)
tx_B["Age"] = pd.cut(clean_df["Age"], bins=[0, 11, 17, 40], labels=["Age=Child(4-11)", "Age=Teen(12-17)", "Age=Adult(18-34)"])
tx_B["Gender"] = "Gender=" + clean_df["Gender"]
tx_B["Support"] = "Support=" + clean_df["Support_Level"]
tx_B["Comm"] = "Comm=" + clean_df["Communication"]
tx_B["CoOcc"] = "CoOcc=" + clean_df["Co_occurring"]
tx_B["Setting"] = "Setting=" + clean_df["Setting"]
tx_B["Time"] = "Time=" + clean_df["Time_of_Day"]
tx_B["Crowd"] = "Crowd=" + clean_df["Crowd_Level"]
tx_B["RoutineChg"] = "RoutineChg=" + clean_df["Routine_Change"]
tx_B["Transition"] = "Transition=" + clean_df["Transition"]
tx_B["Noise"] = pd.cut(clean_df["Noise_dB"], bins=[0, 55, 70, 130], labels=["Noise=Quiet(<55dB)", "Noise=Moderate(55-70dB)", "Noise=Loud(>70dB)"])
tx_B["Sleep"] = pd.cut(clean_df["Sleep_Hours"], bins=[0, 6.5, 8.5, 20], labels=["Sleep=Short(<6.5h)", "Sleep=Normal(6.5-8.5h)", "Sleep=Long(>8.5h)"])
tx_B["Meal"] = pd.cut(clean_df["Hours_Since_Meal"], bins=[-1, 2, 4, 20], labels=["Meal=Recent(<2h)", "Meal=Moderate(2-4h)", "Meal=Long(>4h)"])
tx_B["Trigger"] = "TrigSub=" + clean_df["Trigger_Subcategory"]
tx_B["Strategy"] = "Strategy=" + clean_df["Strategy"]
tx_B["Outcome"] = "Outcome=" + clean_df["Outcome"]
tx_B["Recov"] = pd.cut(clean_df["Recovery_Minutes"], bins=[0, 10, 30, 200], labels=["Recov=Quick(<=10m)", "Recov=Moderate(11-30m)", "Recov=Long(>30m)"])
tx_B["Rating"] = pd.cut(clean_df["Caregiver_Rating"], bins=[0, 2, 3, 5], labels=["Rating=Low(1-2)", "Rating=Neutral(3)", "Rating=High(4-5)"])

ohe_B = pd.get_dummies(tx_B, prefix="", prefix_sep="", dtype=bool)
ohe_B = add_sensory_flags(ohe_B, clean_df)

print(f"Strategy A transaction matrix: {ohe_A.shape[0]:,} transactions x {ohe_A.shape[1]} binary items")
print(f"Strategy B transaction matrix: {ohe_B.shape[0]:,} transactions x {ohe_B.shape[1]} binary items")
print("\\nQuantile cutpoints in Strategy A:")
for col in ["Noise_dB", "Sleep_Hours", "Hours_Since_Meal", "Recovery_Minutes"]:
    _, bins = pd.qcut(clean_df[col], q=3, retbins=True)
    print(f"  {col:18s}: {[round(float(b), 2) for b in bins]}")
""")

code("""
# Figure 4: Preprocessing Discretization & Trigger Hierarchy Comparison (Strategy A vs Strategy B)
fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

# (a) Noise_dB cutpoints: Quantile vs Domain
sns.histplot(clean_df["Noise_dB"], bins=28, color="#4C72B0", alpha=0.65, ax=axes[0])
_, q_noise = pd.qcut(clean_df["Noise_dB"], q=3, retbins=True)
for b in q_noise[1:-1]:
    axes[0].axvline(b, color="#DD8452", linestyle="--", linewidth=2, label=f"Strategy A Quantile ({b:.1f})")
for b in [55, 70]:
    axes[0].axvline(b, color="#C44E52", linestyle="-", linewidth=2, label=f"Strategy B Domain ({b} dB)")
axes[0].set_title("(a) Noise_dB Discretization Cutpoints")
axes[0].set_xlabel("Noise (dB)")
axes[0].legend(fontsize=7.5, loc="upper left")

# (b) Recovery_Minutes cutpoints: Quantile vs Domain
sns.histplot(clean_df["Recovery_Minutes"], bins=30, color="#55A868", alpha=0.65, ax=axes[1])
_, q_rec = pd.qcut(clean_df["Recovery_Minutes"], q=3, retbins=True)
for b in q_rec[1:-1]:
    axes[1].axvline(b, color="#DD8452", linestyle="--", linewidth=2, label=f"Strategy A Quantile ({b:.1f}m)")
for b in [10, 30]:
    axes[1].axvline(b, color="#C44E52", linestyle="-", linewidth=2, label=f"Strategy B Domain ({b}m)")
axes[1].set_title("(b) Recovery_Minutes Discretization Cutpoints")
axes[1].set_xlabel("Recovery Minutes")
axes[1].set_xlim(0, 90)
axes[1].legend(fontsize=7.5, loc="upper right")

# (c) Trigger Support Distribution: Level 3 Specific (A) vs Level 2 Subcategory (B)
sup_l3 = clean_df["Trigger_Specific"].value_counts(normalize=True)
sup_l2 = clean_df["Trigger_Subcategory"].value_counts(normalize=True)
axes[2].boxplot([sup_l3.values * 100, sup_l2.values * 100], tick_labels=["Strategy A\\n(21 Specific Triggers)", "Strategy B\\n(9 Subcategories)"],
                patch_artist=True, boxprops=dict(facecolor="#8172B3", alpha=0.6))
axes[2].axhline(3.0, color="#C44E52", linestyle="--", label="min_support = 3.0%")
axes[2].set_title("(c) Item Support (%) by Trigger Granularity")
axes[2].set_ylabel("Item Support (%)")
axes[2].legend(fontsize=8.5)

plt.suptitle("Figure 4: Comparison of Preprocessing Strategy A (Fine-Grained/Quantile) vs Strategy B (Hierarchy/Domain)", fontsize=13, fontweight="bold", y=1.02)
plt.tight_layout()
plt.savefig(FIG_DIR / "fig4_preprocessing_comparison.png", bbox_inches="tight")
plt.show()
""")

# ==============================================================================
# STAGE 3: ASSOCIATION RULE MINING (APRIORI VS FP-GROWTH + STRATEGY A VS B)
# ==============================================================================
md("""
---
# Stage 3: Association Rule Mining (Apriori & FP-Growth)

### Algorithm Selection, Thresholds, and Avoiding Trivial Rules
1. **Algorithms:** We run both **Apriori** (candidate generation-and-test) and **FP-Growth** (prefix-tree pattern growth without candidate generation) across multiple minimum support thresholds (`0.03, 0.04, 0.05, 0.07, 0.10`) with `max_len = 4` (to keep rules interpretable with at most 3 antecedent conditions + 1 target consequent).
2. **Preventing Trivial Outcome-Leakage Rules:** Exploratory analysis showed that `Outcome=Settled`, `Recovery_Minutes<=10`, and `Caregiver_Rating in {4, 5}` co-occur almost deterministically (`conf ≈ 1.0`). While mathematically valid, rules like `{Recov=Quick} => {Outcome=Settled}` are post-hoc tautologies. Therefore, we separate:
   - **All Mined Rules** (`confidence >= 0.45`, `lift >= 1.25`)
   - **Actionable Decision Rules**, where the **antecedent (IF)** contains *only* pre-outcome variables (Profile, Environment, Trigger, Strategy) and the **consequent (THEN)** is a single target outcome (`Outcome=*`, `Rating=*`, or `Recov=*`).
3. **Interestingness Measures:** We evaluate rules using **Support**, **Confidence**, **Lift** (>1.25), **Leverage**, **Conviction**, and **Zhang's Metric** (which ranges from -1 to +1 and cleanly measures positive vs negative association).
""")

code("""
OUTCOME_PREFIXES = ("Outcome=", "Rating=", "Recov=")

def is_pre_outcome(itemset):
    return all(not item.startswith(OUTCOME_PREFIXES) for item in itemset)

def is_single_outcome(itemset):
    return len(itemset) == 1 and next(iter(itemset)).startswith(OUTCOME_PREFIXES)

def filter_actionable(rules_df, min_conf=0.45, min_lift=1.25):
    if rules_df.empty:
        return rules_df.copy()
    mask = (
        rules_df["antecedents"].apply(is_pre_outcome) &
        rules_df["consequents"].apply(is_single_outcome) &
        (rules_df["confidence"] >= min_conf) &
        (rules_df["lift"] >= min_lift)
    )
    out = rules_df[mask].copy()
    out["Antecedent (IF)"] = out["antecedents"].apply(lambda s: " AND ".join(sorted(s)))
    out["Consequent (THEN)"] = out["consequents"].apply(lambda s: next(iter(s)))
    return out.sort_values(["lift", "confidence"], ascending=False)

# Benchmark Apriori vs FP-Growth across min_support thresholds on both Strategy A and Strategy B
bench_rows = []
for strat_name, ohe_df in [("Strategy A (Fine/Quantile)", ohe_A), ("Strategy B (Hierarchy/Domain)", ohe_B)]:
    for min_sup in [0.03, 0.04, 0.05, 0.07, 0.10]:
        # FP-Growth
        t0 = time.perf_counter()
        fi_fp = fpgrowth(ohe_df, min_support=min_sup, use_colnames=True, max_len=4)
        t_fp = time.perf_counter() - t0

        # Apriori
        t0 = time.perf_counter()
        fi_ap = apriori(ohe_df, min_support=min_sup, use_colnames=True, max_len=4, low_memory=True)
        t_ap = time.perf_counter() - t0

        # Verify exact equivalence of frequent itemsets
        eq_itemsets = (len(fi_fp) == len(fi_ap)) and (set(fi_fp["itemsets"]) == set(fi_ap["itemsets"]))

        rules_all = association_rules(fi_fp, metric="lift", min_threshold=1.25) if len(fi_fp) > 0 else pd.DataFrame()
        rules_all_c = rules_all[rules_all["confidence"] >= 0.45] if not rules_all.empty else rules_all
        rules_act = filter_actionable(rules_all, min_conf=0.45, min_lift=1.25)

        bench_rows.append({
            "Strategy": strat_name,
            "min_support": min_sup,
            "Itemsets": len(fi_fp),
            "Apriori_Sec": round(t_ap, 4),
            "FPGrowth_Sec": round(t_fp, 4),
            "Speedup_x": round(t_ap / max(t_fp, 1e-6), 2),
            "Identical_Itemsets": eq_itemsets,
            "All_Rules": len(rules_all_c),
            "Actionable_Rules": len(rules_act),
            "Trigger_In_Actionable": int(rules_act["Antecedent (IF)"].str.contains("Trig").sum()) if len(rules_act) > 0 else 0,
            "Max_Lift": round(float(rules_act["lift"].max()), 2) if len(rules_act) > 0 else 0.0,
        })

bench_df = pd.DataFrame(bench_rows)
bench_df.to_csv(OUT_DIR / "apriori_fpgrowth_benchmark.csv", index=False)
bench_df
""")

code("""
# Primary Mining Run at min_support = 0.025 (captures rare but clinically vital patterns like Shutdowns & Trigger-Strategy pairs)
PRIMARY_MIN_SUP = 0.025

t0 = time.perf_counter()
fi_A = fpgrowth(ohe_A, min_support=PRIMARY_MIN_SUP, use_colnames=True, max_len=4)
rules_A_all = association_rules(fi_A, metric="lift", min_threshold=1.25)
rules_A_act = filter_actionable(rules_A_all, min_conf=0.45, min_lift=1.25)
t_A = time.perf_counter() - t0

t0 = time.perf_counter()
fi_B = fpgrowth(ohe_B, min_support=PRIMARY_MIN_SUP, use_colnames=True, max_len=4)
rules_B_all = association_rules(fi_B, metric="lift", min_threshold=1.25)
rules_B_act = filter_actionable(rules_B_all, min_conf=0.45, min_lift=1.25)
t_B = time.perf_counter() - t0

# Also mine Strategy B with Level 1 Trigger Category to inspect broad Change/Sensory category rules
ohe_B_L1 = ohe_B.drop(columns=[c for c in ohe_B.columns if c.startswith("TrigSub=")]).copy()
for cat in clean_df["Trigger_Category"].unique():
    ohe_B_L1[f"TrigCat={cat}"] = (clean_df["Trigger_Category"] == cat)
fi_B_L1 = fpgrowth(ohe_B_L1, min_support=PRIMARY_MIN_SUP, use_colnames=True, max_len=4)
rules_B_L1_act = filter_actionable(association_rules(fi_B_L1, metric="lift", min_threshold=1.25), min_conf=0.45, min_lift=1.25)

print(f"=== STRATEGY COMPARISON AT min_support = {PRIMARY_MIN_SUP} (conf >= 0.45, lift >= 1.25) ===")
print(f"Strategy A (Fine/Quantile):         {len(fi_A):6,} itemsets | {len(rules_A_act):4,} actionable rules | "
      f"Rules with Trigger: {rules_A_act['Antecedent (IF)'].str.contains('Trig').sum():3d} | Max Lift: {rules_A_act['lift'].max():.2f} ({t_A:.2f}s)")
print(f"Strategy B (Subcat/Domain):         {len(fi_B):6,} itemsets | {len(rules_B_act):4,} actionable rules | "
      f"Rules with Trigger: {rules_B_act['Antecedent (IF)'].str.contains('Trig').sum():3d} | Max Lift: {rules_B_act['lift'].max():.2f} ({t_B:.2f}s)")
print(f"Strategy B-L1 (Category/Domain):    {len(fi_B_L1):6,} itemsets | {len(rules_B_L1_act):4,} actionable rules | "
      f"Rules with Trigger: {rules_B_L1_act['Antecedent (IF)'].str.contains('Trig').sum():3d} | Max Lift: {rules_B_L1_act['lift'].max():.2f}")

# Save full actionable rule tables
cols_save = ["Antecedent (IF)", "Consequent (THEN)", "support", "confidence", "lift", "leverage", "conviction", "zhangs_metric"]
rules_A_act[cols_save].to_csv(OUT_DIR / "actionable_rules_strategy_A.csv", index=False)
rules_B_act[cols_save].to_csv(OUT_DIR / "actionable_rules_strategy_B.csv", index=False)
rules_B_L1_act[cols_save].to_csv(OUT_DIR / "actionable_rules_strategy_B_L1.csv", index=False)
""")

code("""
# Display Top Actionable Rules Directly Answering Exploratory Questions Q1–Q4 (Strategy B)
DISPLAY_COLS = ["Antecedent (IF)", "Consequent (THEN)", "support", "confidence", "lift", "conviction", "zhangs_metric"]

print("=== Q1: MATCHED PROACTIVE SUPPORTS -> Settled / High Rating (4-5) ===")
q1_rules = rules_B_act[
    (rules_B_act["Consequent (THEN)"].isin(["Outcome=Settled", "Rating=High(4-5)"])) &
    (rules_B_act["Antecedent (IF)"].str.contains("Strategy=")) &
    (rules_B_act["Antecedent (IF)"].str.contains("TrigSub="))
].head(10)
display(q1_rules[DISPLAY_COLS].round(3))

print("\\n=== Q1 (Level 1 Category View): Visual Schedule + Change Trigger -> Settled / High Rating ===")
q1_l1 = rules_B_L1_act[
    (rules_B_L1_act["Consequent (THEN)"].isin(["Outcome=Settled", "Rating=High(4-5)"])) &
    (rules_B_L1_act["Antecedent (IF)"].str.contains("Strategy=Visual schedule")) &
    (rules_B_L1_act["Antecedent (IF)"].str.contains("TrigCat=Change"))
].head(6)
display(q1_l1[DISPLAY_COLS].round(3))

print("\\n=== Q2: COMPOUNDING ENVIRONMENTAL STRESSORS -> Outcome=Meltdown ===")
q2_rules = rules_B_act[
    (rules_B_act["Consequent (THEN)"] == "Outcome=Meltdown") &
    (rules_B_act["Antecedent (IF)"].str.contains("RoutineChg=Yes"))
].head(10)
display(q2_rules[DISPLAY_COLS].round(3))

print("\\n=== Q3: VERBAL REASSURANCE MISMATCH -> Rating=Low(1-2) / Recov=Long(>30m) ===")
q3_rules = rules_B_act[
    (rules_B_act["Consequent (THEN)"].isin(["Rating=Low(1-2)", "Recov=Long(>30m)"])) &
    (rules_B_act["Antecedent (IF)"].str.contains("Strategy=Verbal reassurance"))
].head(12)
display(q3_rules[DISPLAY_COLS].round(3))

print("\\n=== Q4: SHUTDOWN & PROLONGED RECOVERY SIGNATURES ===")
q4_pre = rules_B_act[rules_B_act["Consequent (THEN)"] == "Outcome=Shutdown"].head(5)
print("Pre-outcome predictors of Shutdown:")
display(q4_pre[DISPLAY_COLS].round(3))

# Also inspect Shutdown -> Long Recovery relationship (explicitly distinguishing outcome-to-recovery signature)
q4_rec = rules_B_all[
    (rules_B_all["antecedents"].apply(lambda s: "Outcome=Shutdown" in s)) &
    (rules_B_all["consequents"].apply(lambda s: s == frozenset({"Recov=Long(>30m)"}))) &
    (rules_B_all["confidence"] >= 0.65)
].copy()
q4_rec["Antecedent (IF)"] = q4_rec["antecedents"].apply(lambda s: " AND ".join(sorted(s)))
q4_rec["Consequent (THEN)"] = "Recov=Long(>30m)"
print("Recovery signature of Shutdown episodes (Outcome=Shutdown => Long Recovery >30 min):")
display(q4_rec.sort_values("lift", ascending=False)[DISPLAY_COLS].head(8).round(3))
""")

# ==============================================================================
# STAGE 4: KNOWLEDGE EVALUATION & VISUALIZATIONS
# ==============================================================================
md("""
---
# Stage 4: Knowledge Evaluation & Visualizations

We visualize:
1. **Algorithm & Preprocessing Performance (`Figure 5`):** Apriori vs FP-Growth runtime scaling and the dramatic gain in trigger-linked actionable rules from Strategy B (Concept Hierarchy + Domain Discretization) over Strategy A (Fine-Grained + Quantile).
2. **Rule Interestingness Landscape (`Figure 6`):** Support–Confidence–Lift distribution and Top 15 Actionable Rules ranked by Lift.
3. **Clinical Support Matrix (`Figure 7`):** Trigger Subcategory × Support Strategy effectiveness heatmap (Settled Rate % and Mean Caregiver Rating) validating Q1 & Q3.
4. **Association Rule Network (`Figure 8`):** Directed graph illustrating the key antecedent → consequent pathways discovered across Q1–Q4.
""")

code("""
# Figure 5: Apriori vs FP-Growth Runtime & Strategy A vs Strategy B Actionable Rule Yield
fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))

# (a) Runtime comparison on Strategy B
b_sub = bench_df[bench_df["Strategy"].str.contains("Strategy B")].sort_values("min_support")
axes[0].plot(b_sub["min_support"] * 100, b_sub["Apriori_Sec"], marker="o", linewidth=2.2, color="#C44E52", label="Apriori")
axes[0].plot(b_sub["min_support"] * 100, b_sub["FPGrowth_Sec"], marker="s", linewidth=2.2, color="#4C72B0", label="FP-Growth")
axes[0].set_title("(a) Runtime Scaling: Apriori vs FP-Growth (Strategy B)")
axes[0].set_xlabel("Minimum Support Threshold (%)")
axes[0].set_ylabel("Execution Time (seconds)")
axes[0].invert_xaxis()
axes[0].legend()
for x, ya, yf in zip(b_sub["min_support"] * 100, b_sub["Apriori_Sec"], b_sub["FPGrowth_Sec"]):
    axes[0].annotate(f"{ya:.2f}s", (x, ya), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8.5, color="#C44E52")
    axes[0].annotate(f"{yf:.2f}s", (x, yf), textcoords="offset points", xytext=(0, -13), ha="center", fontsize=8.5, color="#4C72B0")

# (b) Strategy A vs Strategy B Actionable Rules & Trigger-Linked Rules at min_support=0.025
metrics_labels = ["Total Actionable\\nRules", "Rules Involving\\nTrigger", "Rules -> Settled\\nor High Rating", "Rules -> Long\\nRecovery (>30m)"]
vals_A = [
    len(rules_A_act),
    int(rules_A_act["Antecedent (IF)"].str.contains("Trig").sum()),
    int(rules_A_act["Consequent (THEN)"].isin(["Outcome=Settled", "Rating=4", "Rating=5"]).sum()),
    int(rules_A_act["Consequent (THEN)"].str.contains("Recov=Q3").sum()),
]
vals_B = [
    len(rules_B_act),
    int(rules_B_act["Antecedent (IF)"].str.contains("Trig").sum()),
    int(rules_B_act["Consequent (THEN)"].isin(["Outcome=Settled", "Rating=High(4-5)"]).sum()),
    int(rules_B_act["Consequent (THEN)"].str.contains("Recov=Long").sum()),
]
x = np.arange(len(metrics_labels))
w = 0.36
axes[1].bar(x - w/2, vals_A, width=w, color="#DD8452", label="Strategy A (Fine/Quantile)")
axes[1].bar(x + w/2, vals_B, width=w, color="#55A868", label="Strategy B (Hierarchy/Domain)")
axes[1].set_xticks(x)
axes[1].set_xticklabels(metrics_labels, fontsize=9)
axes[1].set_ylabel("Number of Actionable Rules")
axes[1].set_title("(b) Preprocessing Impact on Actionable Rule Discovery (min_sup = 2.5%)")
axes[1].legend()
for xi, va, vb in zip(x, vals_A, vals_B):
    axes[1].text(xi - w/2, va + 12, str(va), ha="center", fontsize=8.5, fontweight="bold")
    axes[1].text(xi + w/2, vb + 12, str(vb), ha="center", fontsize=8.5, fontweight="bold")
axes[1].set_ylim(0, max(vals_A + vals_B) * 1.15)

plt.suptitle("Figure 5: Algorithm Efficiency and Preprocessing Strategy Impact", fontsize=13.5, fontweight="bold", y=1.02)
plt.tight_layout()
plt.savefig(FIG_DIR / "fig5_algorithm_strategy_comparison.png", bbox_inches="tight")
plt.show()
""")

code("""
# Figure 6: Rule Interestingness Landscape (Support vs Confidence vs Lift) & Top 12 Diverse Actionable Rules
fig, axes = plt.subplots(1, 2, figsize=(16, 6), gridspec_kw={"width_ratios": [1.0, 1.25]})

# (a) Scatter plot of Strategy B actionable rules
sc = axes[0].scatter(
    rules_B_act["support"] * 100,
    rules_B_act["confidence"] * 100,
    c=rules_B_act["lift"],
    cmap="viridis",
    alpha=0.72,
    s=42,
    edgecolors="none"
)
cbar = plt.colorbar(sc, ax=axes[0])
cbar.set_label("Lift")
axes[0].set_title(f"(a) Actionable Rules Landscape (Strategy B, n = {len(rules_B_act):,})")
axes[0].set_xlabel("Support (%)")
axes[0].set_ylabel("Confidence (%)")

# (b) Select top representative non-redundant rules across targets for clean visualization
top_diverse = pd.concat([
    rules_B_act[rules_B_act["Consequent (THEN)"] == "Outcome=Shutdown"].head(1),
    rules_B_act[rules_B_act["Consequent (THEN)"] == "Recov=Long(>30m)"].head(3),
    rules_B_act[rules_B_act["Consequent (THEN)"] == "Outcome=Settled"].head(4),
    rules_B_act[rules_B_act["Consequent (THEN)"] == "Outcome=Meltdown"].head(4),
    rules_B_act[rules_B_act["Consequent (THEN)"] == "Rating=Low(1-2)"].head(2),
]).drop_duplicates(subset=["Antecedent (IF)", "Consequent (THEN)"]).sort_values("lift", ascending=True)

rule_labels = [
    f"{a.replace('Strategy=', '').replace('TrigSub=', '').replace('Noise=', '').replace('RoutineChg=', 'RoutChg=').replace('Transition=', 'Trans=').replace('Sensory=', 'Sens=').replace('CoOcc=', '').replace('Comm=', '')}\\n  => {c}"
    for a, c in zip(top_diverse["Antecedent (IF)"], top_diverse["Consequent (THEN)"])
]
cons_colors = {
    "Outcome=Settled": "#55A868",
    "Rating=High(4-5)": "#55A868",
    "Outcome=Meltdown": "#C44E52",
    "Rating=Low(1-2)": "#DD8452",
    "Recov=Long(>30m)": "#937860",
    "Outcome=Shutdown": "#8172B3",
}
bar_cols = [cons_colors.get(c, "#4C72B0") for c in top_diverse["Consequent (THEN)"]]
y_pos = np.arange(len(top_diverse))
axes[1].barh(y_pos, top_diverse["lift"], color=bar_cols)
axes[1].set_yticks(y_pos)
axes[1].set_yticklabels(rule_labels, fontsize=8)
axes[1].set_xlabel("Lift")
axes[1].set_title("(b) Highlighted Actionable Rules Across Outcome Targets")
axes[1].axvline(1.0, color="gray", linestyle=":", linewidth=1)
for i, (lf, cf) in enumerate(zip(top_diverse["lift"], top_diverse["confidence"])):
    axes[1].text(lf + 0.03, i, f"Lift {lf:.2f} | Conf {cf*100:.0f}%", va="center", fontsize=8)
axes[1].set_xlim(0, top_diverse["lift"].max() * 1.32)

plt.suptitle("Figure 6: Interestingness Evaluation of Discovered Actionable Rules (Strategy B)", fontsize=13.5, fontweight="bold", y=1.01)
plt.tight_layout()
plt.savefig(FIG_DIR / "fig6_rules_scatter_and_top_lift.png", bbox_inches="tight")
plt.show()
""")

code("""
# Figure 7: Trigger Subcategory x Support Strategy Effectiveness Heatmap (Settled Rate & Mean Rating)
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

piv_settled = clean_df.pivot_table(
    index="Trigger_Subcategory", columns="Strategy", values="Outcome",
    aggfunc=lambda s: 100 * (s == "Settled").mean()
)
piv_rating = clean_df.pivot_table(
    index="Trigger_Subcategory", columns="Strategy", values="Caregiver_Rating",
    aggfunc="mean"
)

sns.heatmap(piv_settled, annot=True, fmt=".0f", cmap="YlGn", vmin=15, vmax=85, linewidths=0.5, ax=axes[0],
            cbar_kws={"label": "Settled Rate (%)"})
axes[0].set_title("(a) Settled Rate (%) by Trigger Subcategory × Strategy")
axes[0].set_xlabel("Support Strategy")
axes[0].set_ylabel("Trigger Subcategory")
axes[0].tick_params(axis="x", rotation=30)

sns.heatmap(piv_rating, annot=True, fmt=".2f", cmap="RdYlGn", vmin=2.0, vmax=4.6, linewidths=0.5, ax=axes[1],
            cbar_kws={"label": "Mean Caregiver Rating (1–5)"})
axes[1].set_title("(b) Mean Caregiver Rating (1–5) by Trigger Subcategory × Strategy")
axes[1].set_xlabel("Support Strategy")
axes[1].set_ylabel("")
axes[1].tick_params(axis="x", rotation=30)

plt.suptitle("Figure 7: Support Strategy Effectiveness Across Trigger Subcategories (Validating Q1 & Q3)", fontsize=13.5, fontweight="bold", y=1.02)
plt.tight_layout()
plt.savefig(FIG_DIR / "fig7_strategy_trigger_heatmap.png", bbox_inches="tight")
plt.show()
""")

code("""
# Figure 8: Directed Association Rule Network Graph (Clean Bipartite Left-to-Right Layout)
key_edges = [
    ("Strategy: Noise-cancelling headphones", "Outcome: Settled", 1.85, "#55A868"),
    ("Trigger: Sensory/Auditory", "Outcome: Settled", 1.85, "#55A868"),
    ("Strategy: Visual schedule", "Outcome: Settled", 1.82, "#55A868"),
    ("Trigger: Change/Schedule", "Rating: High (4-5)", 1.77, "#55A868"),
    ("Noise: Loud (>70 dB)", "Outcome: Meltdown", 1.94, "#C44E52"),
    ("Routine Change: Yes", "Outcome: Meltdown", 1.94, "#C44E52"),
    ("Transition: Yes", "Outcome: Meltdown", 1.94, "#C44E52"),
    ("Strategy: Verbal reassurance", "Rating: Low (1-2)", 1.74, "#DD8452"),
    ("Comm: Minimally verbal", "Rating: Low (1-2)", 1.64, "#DD8452"),
    ("Strategy: Verbal reassurance", "Recovery: Long (>30m)", 2.20, "#937860"),
    ("Co-occurring: Anxiety", "Recovery: Long (>30m)", 2.13, "#937860"),
    ("Crowd: High", "Outcome: Shutdown", 2.35, "#8172B3"),
    ("Sensory: Touch", "Outcome: Shutdown", 2.35, "#8172B3"),
    ("Outcome: Shutdown", "Recovery: Long (>30m)", 2.99, "#8172B3"),
]

left_nodes = [
    "Strategy: Noise-cancelling headphones",
    "Trigger: Sensory/Auditory",
    "Strategy: Visual schedule",
    "Trigger: Change/Schedule",
    "Noise: Loud (>70 dB)",
    "Routine Change: Yes",
    "Transition: Yes",
    "Comm: Minimally verbal",
    "Strategy: Verbal reassurance",
    "Co-occurring: Anxiety",
    "Crowd: High",
    "Sensory: Touch",
]
right_nodes = [
    "Outcome: Settled",
    "Rating: High (4-5)",
    "Outcome: Meltdown",
    "Rating: Low (1-2)",
    "Recovery: Long (>30m)",
    "Outcome: Shutdown",
]

pos = {}
for i, n in enumerate(left_nodes):
    pos[n] = (0.0, 1.0 - i / (len(left_nodes) - 1))
for i, n in enumerate(right_nodes):
    pos[n] = (1.0, 0.94 - i * (0.88 / (len(right_nodes) - 1)))

fig, ax = plt.subplots(figsize=(14, 8.2))
for u, v, w, col in key_edges:
    x1, y1 = pos[u]
    x2, y2 = pos[v]
    if u in right_nodes and v in right_nodes:
        # Curved vertical arrow between Shutdown -> Long Recovery
        ax.annotate(
            "", xy=(x2 + 0.14, y2), xytext=(x1 + 0.14, y1),
            arrowprops=dict(arrowstyle="-|>,head_length=0.7,head_width=0.4", color=col, lw=2.8,
                            connectionstyle="arc3,rad=-0.55")
        )
        ax.text(x1 + 0.24, (y1 + y2) / 2, f"Lift {w:.2f}", color=col, fontsize=8.5, fontweight="bold", va="center")
    else:
        ax.annotate(
            "", xy=(x2 - 0.15, y2), xytext=(x1 + 0.23, y1),
            arrowprops=dict(arrowstyle="-|>,head_length=0.65,head_width=0.35", color=col, lw=1.4 + (w - 1.5) * 1.5,
                            alpha=0.85, connectionstyle="arc3,rad=0.05")
        )
        mx = 0.23 + (0.85 - 0.23) * 0.45
        my = y1 + (y2 - y1) * 0.45
        ax.text(mx, my + 0.012, f"{w:.2f}", color=col, fontsize=7.8, fontweight="bold", ha="center",
                bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.8))

for n in left_nodes:
    x, y = pos[n]
    ax.text(x, y, n, ha="center", va="center", fontsize=8.8, fontweight="bold", color="#1F2937",
            bbox=dict(boxstyle="round,pad=0.45", facecolor="#EBF2FA", edgecolor="#4C72B0", linewidth=1.3))

for n in right_nodes:
    x, y = pos[n]
    ax.text(x, y, n, ha="center", va="center", fontsize=9.2, fontweight="bold", color="white",
            bbox=dict(boxstyle="round,pad=0.55", facecolor="#2E4057", edgecolor="#1F2937", linewidth=1.4))

ax.set_xlim(-0.30, 1.38)
ax.set_ylim(-0.08, 1.08)
ax.set_title("Figure 8: Knowledge Network of Key Association Pathways Across Q1–Q4 (Edge Labels = Lift)", fontsize=13, fontweight="bold", pad=12)
ax.text(0.0, 1.05, "Antecedent Factors (Profile / Environment / Trigger / Strategy)", ha="center", fontsize=10, fontweight="bold", color="#4C72B0")
ax.text(1.0, 1.05, "Consequent Targets (Outcome / Rating / Recovery)", ha="center", fontsize=10, fontweight="bold", color="#2E4057")
ax.axis("off")
plt.tight_layout()
plt.savefig(FIG_DIR / "fig8_rule_network_graph.png", bbox_inches="tight")
plt.show()
""")

md("""
---
### Summary of Key Findings & Actionable Insights

1. **Q1 — Trigger-Matched Supports Drive Settling (Lift 1.77–1.96):** Pairing **noise-cancelling headphones** with **auditory sensory triggers** yields an 80–84% settled rate (`lift = 1.85–1.96`), while pairing **visual schedules** with **change/schedule triggers** yields a 76–84% settled and high-rating rate (`lift = 1.77–1.96`). *Action:* Maintain grab-and-go auditory kits and visual transition boards matched to each individual's known triggers.
2. **Q2 — Compounding Stressors Nearly Double Meltdown Risk (Lift 1.94):** When **loud noise (>70 dB)**, **routine change**, and **activity transition** coincide, meltdown probability rises from 37.8% (baseline) to **73.0%** (`conf = 0.730, lift = 1.94`). *Action:* On days with known routine disruptions, proactively buffer transitions and lower ambient noise before distress escalates.
3. **Q3 — Verbal Reassurance Backfires Under High Load or for Minimally Verbal Individuals (Lift 1.56–2.23):** Although verbal reassurance is the single most common staff response (24.1% of episodes), using it with **minimally verbal individuals** (`conf = 0.68–0.71, lift = 1.56–1.64`), during **loud noise (>70 dB)** (`Recov=Long: conf = 0.52, lift = 2.20`), or with **co-occurring anxiety** (`Recov=Long: conf = 0.50–0.52, lift = 2.13–2.23`) is strongly associated with low caregiver ratings and recovery exceeding 30 minutes. *Action:* Train staff to replace default verbal reassurance with low-verbal sensory supports (quiet space, visual cues, headphones).
4. **Q4 — Quieter Shutdowns Carry the Longest Recovery Burden (Lift 2.35–2.99):** Shutdowns are associated with **high crowd density** and **touch sensitivity** even *without* routine changes (`conf = 0.453, lift = 2.35`), and once a shutdown with low strategy effectiveness occurs, **70.1% require >30 minutes to recover** (`lift = 2.99`). *Action:* Monitor quietly withdrawn individuals in crowded spaces and schedule unhurried, low-demand decompression time.
""")

nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.14"},
}

NB_PATH = r"c:\Users\aziel\Downloads\Project\Project\assignment\TTXL_GroupXX_Autism_ARM.ipynb"
with open(NB_PATH, "w", encoding="utf-8") as f:
    nbf.write(nb, f)

print("Notebook written to:", NB_PATH)
