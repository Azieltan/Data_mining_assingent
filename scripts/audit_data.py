import importlib
import re
import pandas as pd

print("=== PACKAGE CHECK ===")
for pkg in [
    "pandas", "numpy", "matplotlib", "seaborn", "scipy", "sklearn",
    "mlxtend", "networkx", "nbformat", "nbconvert", "jupyter",
    "reportlab", "weasyprint", "docx", "fpdf", "playwright"
]:
    try:
        m = importlib.import_module(pkg)
        print(f"  {pkg}: {getattr(m, '__version__', 'installed')}")
    except ImportError:
        print(f"  {pkg}: NOT INSTALLED")

print("\n=== DATASET AUDIT ===")
CSV_PATH = r"c:\Users\aziel\Downloads\Assigment_Materials\Assignment_Materials\Autism_Support_Episodes.csv"
df = pd.read_csv(CSV_PATH, dtype=str, keep_default_na=False)
print("Shape:", df.shape)
print("Columns:", list(df.columns))
print("Exact duplicate rows:", df.duplicated().sum())
print("Duplicate Episode_ID:", df["Episode_ID"].duplicated().sum())
print("Duplicate without Episode_ID:", df.drop(columns=["Episode_ID"]).duplicated().sum())
print("Duplicate on (Person_ID, Date, Time_of_Day, Setting, Trigger, Strategy, Outcome):",
      df.duplicated(subset=["Person_ID", "Date", "Time_of_Day", "Setting", "Trigger", "Strategy", "Outcome"]).sum())

for col in df.columns:
    vals = df[col].value_counts()
    empty_cnt = (df[col].str.strip() == "").sum()
    print(f"\n--- {col} (nunique={len(vals)}, empty={empty_cnt}) ---")
    if len(vals) <= 45:
        for k, v in vals.items():
            print(f"  {repr(k)}: {v}")
    else:
        print("  Top 15:")
        for k, v in vals.head(15).items():
            print(f"    {repr(k)}: {v}")
        non_num = [v for v in vals.index if not re.fullmatch(r"-?\d+(\.\d+)?", v.strip())]
        print(f"  Non-pure-numeric unique values ({len(non_num)}), sample 30:", non_num[:30])
