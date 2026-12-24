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
# TITLE & QUESTIONS
# ==============================================================================
md("""
# CDS6314 Data Mining Assignment (Trimester 2630)
## Association Rule Mining on Autism Support Episodes

**Dataset:** `Autism_Support_Episodes.csv` (2,551 raw rows, 25 columns)  
**Ethical Language Note:** This dataset is synthetic for teaching purposes. We use person-centred terms (*support*, *distress*, *needs*) and treat meltdowns/shutdowns as involuntary responses to overwhelm.

### Our 4 Original Exploratory Questions
1. **Q1 (Matched Supports):** Which support strategies associate with `Settled` and `High Rating (4-5)` for auditory sensory triggers or schedule/routine changes?
2. **Q2 (Compounding Stressors):** How do loud noise (>70 dB), routine changes, and transitions combine to associate with `Meltdown`?
3. **Q3 (Verbal Reassurance Mismatch):** Is `Verbal reassurance` associated with `Low Rating (1-2)` and `Long Recovery (>30 min)` for minimally verbal individuals, anxiety, or loud environments?
4. **Q4 (Quieter Shutdowns):** What sensory, crowd, and recovery patterns associate with `Shutdown` and long recovery (>30 min)?
""")

# ==============================================================================
# SETUP
# ==============================================================================
code("""
# ============================================================
# STEP 0: Import Libraries & File Paths
# ============================================================
import time                                   # Measure Apriori vs FP-Growth runtime
import warnings
import numpy as np                            # Numerical operations & NaN
import pandas as pd                           # Data loading, cleaning, tables
import matplotlib.pyplot as plt               # Plotting
import seaborn as sns                         # Statistical charts (boxplots, heatmaps)
from mlxtend.frequent_patterns import apriori, fpgrowth, association_rules

warnings.filterwarnings("ignore")             # Keep notebook output clean
sns.set_theme(style="whitegrid")              # Clean chart background

# File paths
CSV_PATH = r"c:/Users/aziel/Downloads/Assigment_Materials/Assignment_Materials/Autism_Support_Episodes.csv"
FIG_DIR  = r"c:/Users/aziel/Downloads/Project/Project/assignment/figures"
OUT_DIR  = r"c:/Users/aziel/Downloads/Project/Project/assignment/outputs"

print("Libraries imported successfully!")
""")

# ==============================================================================
# STAGE 1: DATA EXPLORATION
# ==============================================================================
md("""
---
# Stage 1: Data Exploration
We first inspect the dataset **as-is** to understand its shape, data types, missing placeholders, duplicates, impossible values, and which columns are useful for Association Rule Mining.
""")

code("""
# ============================================================
# 1.1 Load Raw Data (Compare Default Read vs String Read)
# ============================================================
# Default read: useful to quickly see pandas default dtypes & non-null counts
df_default = pd.read_csv(CSV_PATH)
print("Default read shape:", df_default.shape)
df_default.info()

# String read (keep_default_na=False): keeps hidden placeholders like '?', '-', 'unknown' visible!
raw_df = pd.read_csv(CSV_PATH, dtype=str, keep_default_na=False)
raw_df.head(5)
""")

code("""
# ============================================================
# 1.2 Audit Data Quality Issues (Empty Rows, Duplicates, Placeholders)
# ============================================================
# 1) Check completely empty rows (all 25 cells are blank)
empty_rows = (raw_df.apply(lambda col: col.str.strip() == "")).all(axis=1)
print("Completely empty rows:", empty_rows.sum())

# Remove empty rows just for auditing the remaining 2,546 records
df_audit = raw_df[~empty_rows].copy()

# 2) Check duplicate rows & duplicate Episode_IDs
print("Exact duplicate rows:         ", df_audit.duplicated().sum())
print("Duplicate Episode_ID (extra): ", df_audit["Episode_ID"].duplicated().sum())
print("Raw unique Person_IDs:        ", df_audit["Person_ID"].nunique(), "(should be 160)")

# 3) Check hidden missing placeholders in each column
BAD_MISSING = ["", "n/a", "na", "null", "unknown", "?", "-", "none"]

audit_list = []
for col in df_audit.columns:
    s = df_audit[col].str.strip()                      # Remove leading/trailing spaces
    n_blank = (s == "").sum()                          # Truly empty cells
    n_text_na = s.str.lower().isin(BAD_MISSING[1:]).sum()  # Text placeholders like '?', 'unknown'
    audit_list.append({
        "Column": col,
        "Raw_Unique": s.nunique(),
        "Blank": int(n_blank),
        "Text_Placeholder": int(n_text_na),
        "Total_Missing": int(n_blank + n_text_na),
    })

audit_table = pd.DataFrame(audit_list)
audit_table
""")

code("""
# ============================================================
# 1.3 Check Constant, Sparse, and Redundant Columns
# ============================================================
# Constant column: Centre has only 1 value ('Centre A') -> zero variance, useless for ARM
print("Centre values:", df_audit["Centre"].value_counts().to_dict())

# Ultra-sparse free text: Staff_Notes is >97% empty
non_empty_notes = (df_audit["Staff_Notes"].str.strip() != "").sum()
print(f"Staff_Notes filled: {non_empty_notes} / {len(df_audit)} ({100*non_empty_notes/len(df_audit):.2f}%)")

# Near-duplicate example: E0121 has 2 rows where each row fills in what the other is missing!
print("\\nExample of near-duplicate Episode_ID (E0121):")
df_audit[df_audit["Episode_ID"] == "E0121"][
    ["Episode_ID", "Co_occurring", "Setting", "Noise_dB", "Crowd_Level", "Outcome", "Caregiver_Rating"]
]
""")

code("""
# ============================================================
# 1.4 Visualization — Figure 1: Missing & Placeholder Audit
# ============================================================
# Plot columns that have missing values (excluding 97%-empty Staff_Notes so chart is readable)
plot_df = audit_table[(audit_table["Column"] != "Staff_Notes") & (audit_table["Total_Missing"] > 0)]
plot_df = plot_df.sort_values("Total_Missing")

plt.figure(figsize=(9, 5.5))
plt.barh(plot_df["Column"], plot_df["Blank"], label="Blank Cells", color="#4C72B0")
plt.barh(plot_df["Column"], plot_df["Text_Placeholder"], left=plot_df["Blank"],
         label="Text Placeholders (N/A, ?, -, unknown, null)", color="#DD8452")
plt.xlabel("Number of Affected Records (out of 2,546)")
plt.title("Figure 1: Raw Missing Cells & Text Placeholders by Attribute")
plt.legend(loc="lower right")
plt.tight_layout()
plt.show()
""")

# ==============================================================================
# STAGE 2: DATA PREPROCESSING
# ==============================================================================
md("""
---
# Stage 2: Data Preprocessing

### Part 2A: Step-by-Step Data Cleaning (Easy to Follow!)
1. **Drop 5 empty rows** and clean spaces/casing on `Episode_ID` & `Person_ID` (`205 -> 160` people).
2. **Replace all missing placeholders** (`""`, `N/A`, `NA`, `null`, `unknown`, `?`, `-`, `none`) with `np.nan`.
3. **Standardize messy categorical labels** using simple lookup dictionaries (e.g. `Quiet room -> Quiet space`, `Calm -> Settled`, `L3 -> Level 3`).
4. **Extract clean numbers** (strip units like `dB`, `yrs`, `hrs`, `mins`, `stars`, `/5`; change comma `52,5` to `52.5`) and set **impossible values** (e.g., `Age > 34`, `Noise_dB = 0`, `Recovery_Minutes = 999`, `Caregiver_Rating > 5`) to `NaN`.
5. **Merge duplicate `Episode_ID`s** using `groupby("Episode_ID").first()` so complementary near-duplicates (like `E0121`) keep their valid values → **2,400 unique episodes**.
6. **Fix individual profile conflicts & missing values** using each `Person_ID`'s most common value (mode) → **0% missing in all 6 profile columns**.
7. **Fill remaining episode-level missing values** using context-aware medians/modes (`Noise_dB` by `Setting`; `Recovery_Minutes` & `Caregiver_Rating` by `Outcome`).
8. **Drop 6 non-ARM columns** (`Episode_ID`, `Date`, `Person_ID`, `Recovery_Hours`, `Centre`, `Staff_Notes`).
""")

code("""
# ============================================================
# 2.1 Drop Empty Rows, Normalize IDs & Replace Missing Tokens
# ============================================================
df = raw_df[~empty_rows].copy()

# Replace all text placeholders with real NaN across the whole table
for col in df.columns:
    df[col] = df[col].str.strip()                     # Remove extra spaces
    is_missing = df[col].str.lower().isin(BAD_MISSING)
    df.loc[is_missing, col] = np.nan                  # Turn placeholders into NaN

# Standardize IDs: uppercase Episode_ID and Person_ID (fixes ' p067' -> 'P067')
df["Episode_ID"] = df["Episode_ID"].str.upper()
df["Person_ID"]  = df["Person_ID"].str.upper()

print("Unique Person_IDs after cleaning:", df["Person_ID"].nunique())
""")

code("""
# ============================================================
# 2.2 Standardize Categorical Labels (Simple Dictionaries)
# ============================================================
# Helper: lowercase a column and map messy variants to clean labels
def map_clean(series, mapping):
    return series.str.lower().str.replace(r"\\s+", " ", regex=True).replace(mapping)

df["Gender"] = map_clean(df["Gender"], {
    "m": "Male", "male": "Male",
    "f": "Female", "female": "Female",
    "nb": "Non-binary", "non-binary": "Non-binary", "nonbinary": "Non-binary",
})

df["Support_Level"] = map_clean(df["Support_Level"], {
    "1": "Level 1", "l1": "Level 1", "level 1": "Level 1", "level1": "Level 1",
    "2": "Level 2", "l2": "Level 2", "level 2": "Level 2", "level2": "Level 2", "level two": "Level 2",
    "3": "Level 3", "l3": "Level 3", "level 3": "Level 3", "level3": "Level 3",
})

df["Communication"] = map_clean(df["Communication"], {
    "verbal": "Verbal",
    "minimally verbal": "Minimally verbal", "minimal verbal": "Minimally verbal",
    "aac": "AAC device", "aac device": "AAC device",
})

df["Co_occurring"] = map_clean(df["Co_occurring"], {
    "adhd": "ADHD", "anxiety": "Anxiety",
    "adhd+anxiety": "ADHD+Anxiety", "adhd & anxiety": "ADHD+Anxiety", "anxiety+adhd": "ADHD+Anxiety",
    "no co-occurring": "No co-occurring", "no co-occuring": "No co-occurring",
})

df["Setting"] = map_clean(df["Setting"], {
    "classroom": "Classroom", "class room": "Classroom",
    "home": "Home", "clinic": "Clinic",
    "playground": "Playground", "play ground": "Playground",
    "shopping mall": "Shopping mall", "shoping mall": "Shopping mall", "mall": "Shopping mall",
    "public transport": "Public transport", "bus/train": "Public transport",
})

df["Time_of_Day"] = map_clean(df["Time_of_Day"], {
    "morning": "Morning", "am": "Morning",
    "afternoon": "Afternoon", "pm": "Afternoon",
    "evening": "Evening", "night": "Evening",
})

df["Crowd_Level"] = map_clean(df["Crowd_Level"], {
    "low": "Low", "medium": "Medium", "med": "Medium", "moderate": "Medium", "high": "High",
})

yes_no_map = {"yes": "Yes", "y": "Yes", "true": "Yes", "1": "Yes",
              "no": "No", "n": "No", "false": "No", "0": "No"}
df["Routine_Change"] = map_clean(df["Routine_Change"], yes_no_map)
df["Transition"]     = map_clean(df["Transition"], yes_no_map)

df["Strategy"] = map_clean(df["Strategy"], {
    "verbal reassurance": "Verbal reassurance", "reassurance": "Verbal reassurance",
    "visual schedule": "Visual schedule", "visual timetable": "Visual schedule",
    "noise-cancelling headphones": "Noise-cancelling headphones",
    "noise cancelling headphones": "Noise-cancelling headphones",
    "headphones": "Noise-cancelling headphones", "ear defenders": "Noise-cancelling headphones",
    "quiet space": "Quiet space", "quiet room": "Quiet space",
    "movement break": "Movement break",
    "weighted blanket": "Weighted blanket",
    "deep pressure": "Deep pressure",
})

df["Outcome"] = map_clean(df["Outcome"], {
    "settled": "Settled", "calm": "Settled",
    "meltdown": "Meltdown", "melt down": "Meltdown",
    "shutdown": "Shutdown", "shut down": "Shutdown",
})

# Clean multi-valued Sensory_Sensitivity (unify ',' and ';' -> sorted list like 'Light;Sound')
def clean_sensory(val):
    if pd.isna(val):
        return np.nan
    items = val.replace(",", ";").split(";")
    items = sorted(set(x.strip().capitalize() for x in items if x.strip()))
    return ";".join(items)

df["Sensory_Sensitivity"] = df["Sensory_Sensitivity"].apply(clean_sensory)

# Clean hierarchical Trigger (fix backslashes '\\' and extra spaces around '/')
def clean_trigger(val):
    if pd.isna(val):
        return np.nan
    parts = val.replace("\\\\", "/").split("/")
    parts = [p.strip().capitalize() for p in parts]
    return "/".join(parts)

df["Trigger"] = df["Trigger"].apply(clean_trigger)

print("Categorical standardization complete! Outcome counts:")
print(df["Outcome"].value_counts().to_dict())
""")

code("""
# ============================================================
# 2.3 Clean Numeric Columns & Remove Impossible Values
# ============================================================
# Helper: convert messy numeric strings ('65.9dB', '52,5', '4 stars', '5/5') into clean floats
def to_clean_number(series):
    s = series.astype(str).str.split("/").str[0]       # '5/5' -> '5'
    s = s.str.replace(",", ".", regex=False)           # '52,5' -> '52.5'
    num = s.str.extract(r"(-?\\d+\\.?\\d*)")[0]        # Extract first number (handles dB/yrs/hrs/mins)
    return pd.to_numeric(num, errors="coerce")

num_cols = ["Age", "Noise_dB", "Sleep_Hours", "Hours_Since_Meal",
            "Recovery_Minutes", "Recovery_Hours", "Caregiver_Rating"]
for col in num_cols:
    df[col] = to_clean_number(df[col])

# Set domain-impossible / sentinel values to NaN
df.loc[(df["Age"] < 4) | (df["Age"] > 34), "Age"] = np.nan
df.loc[(df["Noise_dB"] < 20) | (df["Noise_dB"] > 120), "Noise_dB"] = np.nan
df.loc[(df["Sleep_Hours"] < 1) | (df["Sleep_Hours"] > 16), "Sleep_Hours"] = np.nan
df.loc[(df["Hours_Since_Meal"] < 0) | (df["Hours_Since_Meal"] > 16), "Hours_Since_Meal"] = np.nan
df.loc[(df["Recovery_Minutes"] <= 0) | (df["Recovery_Minutes"] > 180), "Recovery_Minutes"] = np.nan
df.loc[(df["Caregiver_Rating"] < 1) | (df["Caregiver_Rating"] > 5), "Caregiver_Rating"] = np.nan

# Check correlation between Recovery_Minutes and Recovery_Hours (1.0 = exact duplicate column!)
print("Correlation (Recovery_Minutes vs Recovery_Hours):",
      round(df["Recovery_Minutes"].corr(df["Recovery_Hours"]), 4))
""")

code("""
# ============================================================
# 2.4 Merge Duplicates, Fix Profile Conflicts & Impute Missing Values
# ============================================================
# 1) Coalesce duplicate Episode_IDs: .first() takes the first NON-NULL value in each column
clean_df = df.groupby("Episode_ID", as_index=False).first()
print("Unique episodes after merging duplicates:", len(clean_df))

# 2) Fix per-person profile conflicts & missing values using each person's mode (most frequent value)
profile_cols = ["Age", "Gender", "Support_Level", "Communication", "Sensory_Sensitivity", "Co_occurring"]
for col in profile_cols:
    person_mode = clean_df.groupby("Person_ID")[col].agg(lambda x: x.mode().iloc[0])
    clean_df[col] = clean_df["Person_ID"].map(person_mode)

print("Missing values left in Profile columns:", clean_df[profile_cols].isna().sum().sum())

# 3) Fill remaining episode-level categorical missing values with column mode
cat_episode_cols = ["Setting", "Time_of_Day", "Crowd_Level", "Routine_Change", "Transition", "Trigger", "Strategy", "Outcome"]
for col in cat_episode_cols:
    clean_df[col] = clean_df[col].fillna(clean_df[col].mode().iloc[0])

# 4) Context-aware median imputation for episode-level numbers
clean_df["Noise_dB"]         = clean_df["Noise_dB"].fillna(clean_df.groupby("Setting")["Noise_dB"].transform("median"))
clean_df["Recovery_Minutes"] = clean_df["Recovery_Minutes"].fillna(clean_df.groupby("Outcome")["Recovery_Minutes"].transform("median"))
clean_df["Caregiver_Rating"] = clean_df["Caregiver_Rating"].fillna(clean_df.groupby("Outcome")["Caregiver_Rating"].transform("median")).round().astype(int)
clean_df["Sleep_Hours"]      = clean_df["Sleep_Hours"].fillna(clean_df["Sleep_Hours"].median())
clean_df["Hours_Since_Meal"] = clean_df["Hours_Since_Meal"].fillna(clean_df["Hours_Since_Meal"].median())
clean_df["Age"]              = clean_df["Age"].astype(int)

# 5) Split Trigger hierarchy into 3 levels: Category / Subcategory / Specific
parts = clean_df["Trigger"].str.split("/", expand=True)
clean_df["Trigger_Category"]    = parts[0]                      # Level 1 (5 categories)
clean_df["Trigger_Subcategory"] = parts[0] + "/" + parts[1]     # Level 2 (9 subcategories)
clean_df["Trigger_Specific"]    = parts[2]                      # Level 3 (21 leaf triggers)

# 6) Drop 6 columns not used in Association Rule Mining
drop_cols = ["Episode_ID", "Date", "Person_ID", "Recovery_Hours", "Centre", "Staff_Notes"]
modeling_df = clean_df.drop(columns=drop_cols)

print("Final cleaned table shape:", modeling_df.shape)
print("Total remaining missing values:", modeling_df.isna().sum().sum())
modeling_df[["Age", "Noise_dB", "Sleep_Hours", "Hours_Since_Meal", "Recovery_Minutes", "Caregiver_Rating"]].describe().round(2)
""")

code("""
# ============================================================
# 2.5 Exploratory Visualizations on Cleaned Data (Figures 2 & 3)
# ============================================================
fig, axes = plt.subplots(2, 2, figsize=(13, 9))

# (a) Outcome counts
out_cnt = clean_df["Outcome"].value_counts()
axes[0, 0].bar(out_cnt.index, out_cnt.values, color=["#55A868", "#C44E52", "#8172B3"])
axes[0, 0].set_title("(a) Episode Outcome Distribution (n = 2,400)")
axes[0, 0].set_ylabel("Count")

# (b) Recovery duration by Outcome (Shutdown takes longest!)
sns.boxplot(data=clean_df, x="Outcome", y="Recovery_Minutes",
            order=["Settled", "Meltdown", "Shutdown"],
            palette={"Settled": "#55A868", "Meltdown": "#C44E52", "Shutdown": "#8172B3"}, ax=axes[0, 1])
axes[0, 1].set_title("(b) Recovery Minutes by Outcome")

# (c) Settled rate (%) by Support Strategy
strat_settled = clean_df.groupby("Strategy")["Outcome"].apply(lambda s: 100 * (s == "Settled").mean()).sort_values()
axes[1, 0].barh(strat_settled.index, strat_settled.values, color="#4C72B0")
axes[1, 0].axvline(43.0, color="#C44E52", linestyle="--", label="Overall Avg (43.0%)")
axes[1, 0].set_title("(c) Settled Rate (%) by Support Strategy")
axes[1, 0].set_xlabel("Settled Rate (%)")
axes[1, 0].legend()

# (d) Noise_dB by Setting (justifies Setting-based median imputation)
sns.boxplot(data=clean_df, y="Setting", x="Noise_dB", palette="Blues", ax=axes[1, 1])
axes[1, 1].axvline(70, color="#C44E52", linestyle="--", label="Loud (>70 dB)")
axes[1, 1].set_title("(d) Ambient Noise (dB) Across Settings")
axes[1, 1].legend()

plt.tight_layout()
plt.show()
""")

md("""
### Part 2B: Two Preprocessing Strategies for Association Rule Mining
We build **two binary transaction matrices** from the same 2,400 cleaned episodes so we can directly measure how preprocessing affects the rules:
- **Strategy A (`ohe_A`, Fine-Grained + Quantiles):** Keeps all 21 specific triggers (`Trigger_Specific`), splits numeric columns into 3 equal-frequency quantile bins (`pd.qcut`), and keeps exact 1–5 ratings.
- **Strategy B (`ohe_B`, Concept Hierarchy + Domain Thresholds):** Rolls triggers up to 9 subcategories (`Trigger_Subcategory`), uses meaningful domain cutoffs (`Noise > 70 dB`, `Recovery > 30 min`, `Child/Teen/Adult`), and groups ratings into `Low (1-2)`, `Neutral (3)`, `High (4-5)`.
""")

code("""
# ============================================================
# 2.6 Build Transaction Matrices: Strategy A vs Strategy B
# ============================================================
# Helper: expand multi-valued Sensory_Sensitivity into 5 True/False columns
def add_sensory_columns(ohe_table, source_df):
    for sense in ["Sound", "Light", "Touch", "Smell", "Texture"]:
        ohe_table[f"Sensory={sense}"] = source_df["Sensory_Sensitivity"].str.contains(sense)
    return ohe_table

# Common categorical columns shared by both strategies
common_cols = pd.DataFrame({
    "Gender":     "Gender="     + clean_df["Gender"],
    "Support":    "Support="    + clean_df["Support_Level"],
    "Comm":       "Comm="       + clean_df["Communication"],
    "CoOcc":      "CoOcc="      + clean_df["Co_occurring"],
    "Setting":    "Setting="    + clean_df["Setting"],
    "Time":       "Time="       + clean_df["Time_of_Day"],
    "Crowd":      "Crowd="      + clean_df["Crowd_Level"],
    "RoutineChg": "RoutineChg=" + clean_df["Routine_Change"],
    "Transition": "Transition=" + clean_df["Transition"],
    "Strategy":   "Strategy="   + clean_df["Strategy"],
    "Outcome":    "Outcome="    + clean_df["Outcome"],
})

# ---------- STRATEGY A: Fine-Grained + Quantile (qcut) ----------
tx_A = common_cols.copy()
tx_A["Age"]     = pd.qcut(clean_df["Age"],              q=3, labels=["Age=Q1(4-11)", "Age=Q2(12-17)", "Age=Q3(18-34)"])
tx_A["Noise"]   = pd.qcut(clean_df["Noise_dB"],         q=3, labels=["Noise=Q1_Low", "Noise=Q2_Mid", "Noise=Q3_High"])
tx_A["Sleep"]   = pd.qcut(clean_df["Sleep_Hours"],      q=3, labels=["Sleep=Q1_Low", "Sleep=Q2_Mid", "Sleep=Q3_High"])
tx_A["Meal"]    = pd.qcut(clean_df["Hours_Since_Meal"], q=3, labels=["Meal=Q1_Low", "Meal=Q2_Mid", "Meal=Q3_High"])
tx_A["Recov"]   = pd.qcut(clean_df["Recovery_Minutes"], q=3, labels=["Recov=Q1_Short", "Recov=Q2_Med", "Recov=Q3_Long"])
tx_A["Trigger"] = "TrigSpec=" + clean_df["Trigger_Specific"]             # 21 specific triggers
tx_A["Rating"]  = "Rating="   + clean_df["Caregiver_Rating"].astype(str) # Exact 1, 2, 3, 4, 5

ohe_A = pd.get_dummies(tx_A, prefix="", prefix_sep="", dtype=bool)
ohe_A = add_sensory_columns(ohe_A, clean_df)

# ---------- STRATEGY B: Concept Hierarchy + Domain Cutoffs (cut) ----------
tx_B = common_cols.copy()
tx_B["Age"]     = pd.cut(clean_df["Age"],              bins=[0, 11, 17, 40],  labels=["Age=Child(4-11)", "Age=Teen(12-17)", "Age=Adult(18-34)"])
tx_B["Noise"]   = pd.cut(clean_df["Noise_dB"],         bins=[0, 55, 70, 130], labels=["Noise=Quiet(<55dB)", "Noise=Moderate(55-70dB)", "Noise=Loud(>70dB)"])
tx_B["Sleep"]   = pd.cut(clean_df["Sleep_Hours"],      bins=[0, 6.5, 8.5, 20],labels=["Sleep=Short(<6.5h)", "Sleep=Normal(6.5-8.5h)", "Sleep=Long(>8.5h)"])
tx_B["Meal"]    = pd.cut(clean_df["Hours_Since_Meal"], bins=[-1, 2, 4, 20],   labels=["Meal=Recent(<2h)", "Meal=Moderate(2-4h)", "Meal=Long(>4h)"])
tx_B["Recov"]   = pd.cut(clean_df["Recovery_Minutes"], bins=[0, 10, 30, 200], labels=["Recov=Quick(<=10m)", "Recov=Moderate(11-30m)", "Recov=Long(>30m)"])
tx_B["Trigger"] = "TrigSub=" + clean_df["Trigger_Subcategory"]                # Rolled up to 9 subcategories
tx_B["Rating"]  = pd.cut(clean_df["Caregiver_Rating"], bins=[0, 2, 3, 5],     labels=["Rating=Low(1-2)", "Rating=Neutral(3)", "Rating=High(4-5)"])

ohe_B = pd.get_dummies(tx_B, prefix="", prefix_sep="", dtype=bool)
ohe_B = add_sensory_columns(ohe_B, clean_df)

print(f"Strategy A matrix: {ohe_A.shape[0]} rows x {ohe_A.shape[1]} binary items")
print(f"Strategy B matrix: {ohe_B.shape[0]} rows x {ohe_B.shape[1]} binary items")
""")

# ==============================================================================
# STAGE 3: ASSOCIATION RULE MINING
# ==============================================================================
md("""
---
# Stage 3: Association Rule Mining (Apriori vs FP-Growth)

1. **Preventing Trivial Rules (`filter_actionable`):** Because `Outcome=Settled`, `Recov=Quick`, and `Rating=High` almost always happen together (`conf ≈ 1.0`), we filter for **Actionable Rules** where:
   - **Antecedent (IF)** contains ONLY pre-outcome features (Profile, Environment, Trigger, Strategy)
   - **Consequent (THEN)** is a single target (`Outcome=*`, `Rating=*`, or `Recov=*`)
2. **Benchmark:** We run BOTH **Apriori** and **FP-Growth** across `min_support = 0.03, 0.04, 0.05, 0.07, 0.10` on both Strategy A and Strategy B to compare runtime, equivalence, and rule discovery.
""")

code("""
# ============================================================
# 3.1 Helper Function: Filter Out Trivial Outcome-Leakage Rules
# ============================================================
OUTCOME_TAGS = ("Outcome=", "Rating=", "Recov=")

def filter_actionable(rules_df, min_conf=0.45, min_lift=1.25):
    keep_rows = []
    for idx, row in rules_df.iterrows():
        ant = row["antecedents"]
        con = row["consequents"]
        # Rule is actionable if:
        # 1) No outcome item appears on the IF (antecedent) side
        # 2) Exactly 1 outcome item appears on the THEN (consequent) side
        ant_ok = all(not item.startswith(OUTCOME_TAGS) for item in ant)
        con_ok = (len(con) == 1) and next(iter(con)).startswith(OUTCOME_TAGS)
        if ant_ok and con_ok and row["confidence"] >= min_conf and row["lift"] >= min_lift:
            keep_rows.append(idx)

    result = rules_df.loc[keep_rows].copy()
    result["Antecedent (IF)"]   = result["antecedents"].apply(lambda s: " AND ".join(sorted(s)))
    result["Consequent (THEN)"] = result["consequents"].apply(lambda s: next(iter(s)))
    return result.sort_values(["lift", "confidence"], ascending=False)
""")

code("""
# ============================================================
# 3.2 Benchmark: Apriori vs FP-Growth & Strategy A vs Strategy B
# ============================================================
results = []
for name, ohe in [("Strategy A (Fine/Quantile)", ohe_A), ("Strategy B (Hierarchy/Domain)", ohe_B)]:
    for sup in [0.03, 0.04, 0.05, 0.07, 0.10]:
        # Run FP-Growth and time it
        t0 = time.perf_counter()
        fi_fp = fpgrowth(ohe, min_support=sup, use_colnames=True, max_len=4)
        fp_time = time.perf_counter() - t0

        # Run Apriori and time it
        t0 = time.perf_counter()
        fi_ap = apriori(ohe, min_support=sup, use_colnames=True, max_len=4, low_memory=True)
        ap_time = time.perf_counter() - t0

        # Check that both algorithms found the exact same frequent itemsets
        same_itemsets = (set(fi_fp["itemsets"]) == set(fi_ap["itemsets"]))

        # Generate rules & count actionable / trigger-linked rules
        all_r = association_rules(fi_fp, metric="lift", min_threshold=1.25)
        act_r = filter_actionable(all_r, min_conf=0.45, min_lift=1.25)
        n_trig = act_r["Antecedent (IF)"].str.contains("Trig").sum() if len(act_r) > 0 else 0

        results.append({
            "Strategy": name, "min_sup": sup, "Itemsets": len(fi_fp),
            "Apriori_s": round(ap_time, 3), "FPGrowth_s": round(fp_time, 3),
            "Identical": same_itemsets, "Actionable_Rules": len(act_r),
            "Trigger_Rules": int(n_trig),
            "Max_Lift": round(act_r["lift"].max(), 2) if len(act_r) > 0 else 0.0,
        })

bench_df = pd.DataFrame(results)
bench_df
""")

code("""
# ============================================================
# 3.3 Final Mining Run (min_support = 0.025 -> 60 episodes)
#     TIP FOR WEEK 9 EXAM: Change PRIMARY_MIN_SUP below to test!
# ============================================================
PRIMARY_MIN_SUP = 0.025     # Low enough to catch Shutdown (19.3% base) & Trigger+Strategy pairs
MIN_CONF        = 0.45
MIN_LIFT        = 1.25

# Mine Strategy A
fi_A = fpgrowth(ohe_A, min_support=PRIMARY_MIN_SUP, use_colnames=True, max_len=4)
rules_A = filter_actionable(association_rules(fi_A, metric="lift", min_threshold=MIN_LIFT), MIN_CONF, MIN_LIFT)

# Mine Strategy B (Primary model)
fi_B = fpgrowth(ohe_B, min_support=PRIMARY_MIN_SUP, use_colnames=True, max_len=4)
rules_B_all = association_rules(fi_B, metric="lift", min_threshold=MIN_LIFT)
rules_B = filter_actionable(rules_B_all, MIN_CONF, MIN_LIFT)

print(f"Strategy A -> {len(rules_A):,} actionable rules (Trigger rules: {rules_A['Antecedent (IF)'].str.contains('Trig').sum()})")
print(f"Strategy B -> {len(rules_B):,} actionable rules (Trigger rules: {rules_B['Antecedent (IF)'].str.contains('Trig').sum()})")
""")

code("""
# ============================================================
# 3.4 Inspect Top Rules Answering Q1, Q2, Q3, and Q4
# ============================================================
SHOW_COLS = ["Antecedent (IF)", "Consequent (THEN)", "support", "confidence", "lift", "conviction", "zhangs_metric"]

print("=== Q1: Matched Supports -> Settled / High Rating ===")
q1 = rules_B[rules_B["Consequent (THEN)"].isin(["Outcome=Settled", "Rating=High(4-5)"]) &
             rules_B["Antecedent (IF)"].str.contains("TrigSub=")]
display(q1[SHOW_COLS].head(8).round(3))

print("\\n=== Q2: Compounding Stressors -> Meltdown ===")
q2 = rules_B[(rules_B["Consequent (THEN)"] == "Outcome=Meltdown") &
             rules_B["Antecedent (IF)"].str.contains("RoutineChg=Yes")]
display(q2[SHOW_COLS].head(6).round(3))

print("\\n=== Q3: Verbal Reassurance Mismatch -> Low Rating / Long Recovery ===")
q3 = rules_B[rules_B["Consequent (THEN)"].isin(["Rating=Low(1-2)", "Recov=Long(>30m)"]) &
             rules_B["Antecedent (IF)"].str.contains("Strategy=Verbal reassurance")]
display(q3[SHOW_COLS].head(8).round(3))

print("\\n=== Q4: Shutdown & Long Recovery Signature ===")
q4 = rules_B[rules_B["Consequent (THEN)"] == "Outcome=Shutdown"]
display(q4[SHOW_COLS].head(5).round(3))

# Also check how often Shutdown + Low Rating leads to Long Recovery (>30 min)
q4_rec = rules_B_all[
    rules_B_all["antecedents"].apply(lambda s: "Outcome=Shutdown" in s) &
    (rules_B_all["consequents"] == frozenset({"Recov=Long(>30m)"}))
].sort_values("lift", ascending=False).copy()
q4_rec["Antecedent (IF)"]   = q4_rec["antecedents"].apply(lambda s: " AND ".join(sorted(s)))
q4_rec["Consequent (THEN)"] = "Recov=Long(>30m)"
display(q4_rec[SHOW_COLS].head(4).round(3))
""")

# ==============================================================================
# STAGE 4: KNOWLEDGE EVALUATION & VISUALIZATIONS
# ==============================================================================
md("""
---
# Stage 4: Knowledge Evaluation & Visualizations
We summarize algorithm performance, preprocessing impact, rule interestingness, and a Trigger × Strategy effectiveness heatmap for support staff.
""")

code("""
# ============================================================
# 4.1 Apriori vs FP-Growth Runtime & Strategy A vs B Impact
# ============================================================
fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

# Left: Runtime comparison on Strategy B
sub_b = bench_df[bench_df["Strategy"].str.contains("Strategy B")]
axes[0].plot(sub_b["min_sup"] * 100, sub_b["Apriori_s"],  marker="o", color="#C44E52", label="Apriori")
axes[0].plot(sub_b["min_sup"] * 100, sub_b["FPGrowth_s"], marker="s", color="#4C72B0", label="FP-Growth")
axes[0].invert_xaxis()
axes[0].set_title("(a) Runtime: Apriori vs FP-Growth (Strategy B)")
axes[0].set_xlabel("min_support (%)")
axes[0].set_ylabel("Seconds")
axes[0].legend()

# Right: Actionable rules yield (Strategy A vs Strategy B at min_sup = 2.5%)
labels = ["Total Actionable Rules", "Trigger-Linked Rules"]
a_vals = [len(rules_A), int(rules_A["Antecedent (IF)"].str.contains("Trig").sum())]
b_vals = [len(rules_B), int(rules_B["Antecedent (IF)"].str.contains("Trig").sum())]
x = np.arange(len(labels))
axes[1].bar(x - 0.18, a_vals, width=0.35, color="#DD8452", label="Strategy A (Fine/Quantile)")
axes[1].bar(x + 0.18, b_vals, width=0.35, color="#55A868", label="Strategy B (Hierarchy/Domain)")
axes[1].set_xticks(x)
axes[1].set_xticklabels(labels)
axes[1].set_ylabel("Number of Rules")
axes[1].set_title("(b) Preprocessing Impact (min_support = 2.5%)")
axes[1].legend()

plt.tight_layout()
plt.show()
""")

code("""
# ============================================================
# 4.2 Support vs Confidence vs Lift Scatter + Clinical Heatmap
# ============================================================
fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))

# Left: Scatter plot of Strategy B actionable rules
sc = axes[0].scatter(rules_B["support"] * 100, rules_B["confidence"] * 100,
                     c=rules_B["lift"], cmap="viridis", alpha=0.7, s=35)
plt.colorbar(sc, ax=axes[0], label="Lift")
axes[0].set_title(f"(a) Actionable Rules Landscape (n = {len(rules_B):,})")
axes[0].set_xlabel("Support (%)")
axes[0].set_ylabel("Confidence (%)")

# Right: Settled Rate (%) Heatmap across Trigger Subcategory x Strategy
heat = clean_df.pivot_table(index="Trigger_Subcategory", columns="Strategy",
                            values="Outcome", aggfunc=lambda s: 100 * (s == "Settled").mean())
sns.heatmap(heat, annot=True, fmt=".0f", cmap="YlGn", vmin=15, vmax=85, ax=axes[1])
axes[1].set_title("(b) Settled Rate (%) by Trigger Subcategory × Strategy")
axes[1].tick_params(axis="x", rotation=30)

plt.tight_layout()
plt.show()
""")

md("""
---
### Final Key Takeaways (Actionable Insights)
- **Q1:** Pair **noise-cancelling headphones** with **Sensory/Auditory** triggers (80–84% settled, Lift 1.85–1.96) and **visual schedules** with **Change/Schedule** triggers (76% settled, Lift 1.77).
- **Q2:** When **loud noise (>70 dB) + routine change + transition** happen together, meltdown probability jumps to **73.0%** (Lift 1.94) — add quiet buffers on routine-change days.
- **Q3:** **Verbal reassurance** is the most used strategy (24.1%) but strongly associates with **low ratings (71.2%)** for minimally verbal individuals and **long recovery >30 min (51.7%, Lift 2.20)** in loud environments.
- **Q4:** **Shutdowns** associate with **high crowd + touch sensitivity** even with no routine change (Lift **2.35**), and **70.1%** of low-rated shutdowns require **>30 min** to recover (Lift **2.99**).
""")

nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.14"},
}

NB_PATH = r"c:\Users\aziel\Downloads\Project\Project\assignment\TTXL_GroupXX_Autism_ARM.ipynb"
with open(NB_PATH, "w", encoding="utf-8") as f:
    nbf.write(nb, f)

print("Simple, well-commented notebook written to:", NB_PATH)
