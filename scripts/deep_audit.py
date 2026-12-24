import re
import pandas as pd
import numpy as np

CSV_PATH = r"c:\Users\aziel\Downloads\Assigment_Materials\Assignment_Materials\Autism_Support_Episodes.csv"
df = pd.read_csv(CSV_PATH, dtype=str, keep_default_na=False)

print("=== 1. COMPLETELY EMPTY ROWS ===")
all_empty = (df.apply(lambda col: col.str.strip() == "")).all(axis=1)
print("Completely empty rows:", all_empty.sum())
if all_empty.sum() > 0:
    print("Indices:", df.index[all_empty].tolist())

df_ne = df[~all_empty].copy()

print("\n=== 2. DUPLICATE EPISODE_ID ANALYSIS ===")
dup_ids = df_ne[df_ne.duplicated(subset=["Episode_ID"], keep=False)].sort_values("Episode_ID")
print("Total rows with duplicate Episode_ID:", len(dup_ids))
print("Unique duplicate Episode_IDs:", dup_ids["Episode_ID"].nunique())
# Check how many are exact duplicates vs near duplicates
exact_dups = df_ne.duplicated().sum()
print("Exact duplicate rows (excluding empty):", exact_dups)
non_exact_dup_ids = []
for eid, grp in dup_ids.groupby("Episode_ID"):
    if grp.drop_duplicates().shape[0] > 1:
        non_exact_dup_ids.append(eid)
print("Episode_IDs with differing content:", len(non_exact_dup_ids))
for eid in non_exact_dup_ids[:5]:
    grp = dup_ids[dup_ids["Episode_ID"] == eid]
    diff_cols = [c for c in grp.columns if grp[c].nunique() > 1]
    print(f"  {eid} differs in {diff_cols}:")
    print(grp[diff_cols].to_dict(orient="records"))

print("\n=== 3. PERSON_ID FORMAT & CONFLICTS ===")
print("Person_ID unique raw:", df_ne["Person_ID"].nunique())
print("Unusual Person_IDs (not P###):", [x for x in df_ne["Person_ID"].unique() if not re.fullmatch(r"P\d{3}", x)])

# Normalize Person_ID
def norm_pid(s):
    s = s.strip().upper()
    m = re.search(r"(\d+)", s)
    if m:
        return f"P{int(m.group(1)):03d}"
    return s

df_ne["PID_norm"] = df_ne["Person_ID"].apply(norm_pid)
print("Person_ID unique normalized:", df_ne["PID_norm"].nunique())

# Check missing placeholders
MISSING_TOKENS = {"", "n/a", "na", "null", "unknown", "?", "-", "none"}
def parse_num(s):
    s0 = s.strip().lower()
    if s0 in MISSING_TOKENS:
        return np.nan
    # handle 5/5 rating
    if "/" in s0:
        s0 = s0.split("/")[0].strip()
    # handle comma decimal like 52,5
    s0 = s0.replace(",", ".")
    m = re.search(r"-?\d+(\.\d+)?", s0)
    return float(m.group(0)) if m else np.nan

for col in ["Age", "Noise_dB", "Sleep_Hours", "Hours_Since_Meal", "Recovery_Minutes", "Recovery_Hours", "Caregiver_Rating"]:
    vals = df_ne[col].apply(parse_num)
    print(f"\n--- Numeric audit: {col} ---")
    print(f"  missing={vals.isna().sum()}, min={vals.min()}, max={vals.max()}, median={vals.median():.2f}")
    if col == "Age":
        print("  <4 or >34:", vals[(vals < 4) | (vals > 34)].value_counts().to_dict())
    elif col == "Noise_dB":
        print("  <20 or >120:", vals[(vals < 20) | (vals > 120)].value_counts().to_dict())
    elif col == "Sleep_Hours":
        print("  <0 or >16:", vals[(vals < 0) | (vals > 16)].value_counts().to_dict())
    elif col == "Hours_Since_Meal":
        print("  <0 or >16:", vals[(vals < 0) | (vals > 16)].value_counts().to_dict())
    elif col == "Recovery_Minutes":
        print("  <=0 or >180:", vals[(vals <= 0) | (vals > 180)].value_counts().to_dict())
    elif col == "Caregiver_Rating":
        print("  <1 or >5:", vals[(vals < 1) | (vals > 5)].value_counts().to_dict())

print("\n=== 4. PROFILE CONFLICTS PER PERSON_ID ===")
# Quick normalization for profile fields
def norm_gender(s):
    s0 = s.strip().lower()
    if s0 in MISSING_TOKENS: return np.nan
    if s0 in {"m", "male"}: return "Male"
    if s0 in {"f", "female"}: return "Female"
    if s0 in {"nb", "non-binary", "nonbinary"}: return "Non-binary"
    return s

def norm_sl(s):
    s0 = s.strip().lower()
    if s0 in MISSING_TOKENS: return np.nan
    if s0 in {"1", "l1", "level 1", "level1", "level  1", "level one"}: return "Level 1"
    if s0 in {"2", "l2", "level 2", "level2", "level  2", "level two"}: return "Level 2"
    if s0 in {"3", "l3", "level 3", "level3", "level  3", "level three"}: return "Level 3"
    return s

def norm_comm(s):
    s0 = s.strip().lower()
    if s0 in MISSING_TOKENS: return np.nan
    if "verbal" in s0 and ("min" in s0): return "Minimally verbal"
    if s0 == "verbal": return "Verbal"
    if "aac" in s0: return "AAC device"
    return s

def norm_sens(s):
    s0 = s.strip()
    if s0.lower() in MISSING_TOKENS: return np.nan
    parts = [p.strip().capitalize() for p in re.split(r"[;,/|]+", s0) if p.strip()]
    return ";".join(sorted(set(parts)))

def norm_co(s):
    s0 = s.strip().lower()
    if s0 in MISSING_TOKENS: return np.nan
    if s0 == "adhd": return "ADHD"
    if s0 == "anxiety": return "Anxiety"
    if "adhd" in s0 and "anxiety" in s0: return "ADHD+Anxiety"
    if "no" in s0 or "none" in s0: return "No co-occurring"
    return s

df_ne["Age_n"] = df_ne["Age"].apply(parse_num)
df_ne.loc[(df_ne["Age_n"] < 4) | (df_ne["Age_n"] > 34), "Age_n"] = np.nan
df_ne["Gender_n"] = df_ne["Gender"].apply(norm_gender)
df_ne["SL_n"] = df_ne["Support_Level"].apply(norm_sl)
df_ne["Comm_n"] = df_ne["Communication"].apply(norm_comm)
df_ne["Sens_n"] = df_ne["Sensory_Sensitivity"].apply(norm_sens)
df_ne["Co_n"] = df_ne["Co_occurring"].apply(norm_co)

for col in ["Age_n", "Gender_n", "SL_n", "Comm_n", "Sens_n", "Co_n"]:
    per_p = df_ne.groupby("PID_norm")[col].nunique(dropna=True)
    conflicts = per_p[per_p > 1]
    print(f"  {col}: {len(conflicts)} individuals with conflicting values")
    if len(conflicts) > 0:
        for pid in conflicts.index[:5]:
            print(f"    {pid}: {df_ne[df_ne['PID_norm']==pid][col].value_counts().to_dict()}")
