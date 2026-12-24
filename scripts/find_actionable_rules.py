import pandas as pd
import numpy as np
from mlxtend.frequent_patterns import fpgrowth, association_rules

# Reuse cleaning from explore_patterns by importing or running inline
import sys
sys.path.insert(0, r"c:\Users\aziel\Downloads\Project\Project\assignment\scripts")
import explore_patterns as ep

df = ep.df_dedup.copy()
tx = ep.tx.copy()
ohe = ep.ohe.copy()

# Also add TrigCat to see Level 1 vs Level 2 vs Level 3 trigger patterns
ohe_with_cat = ohe.copy()
for c in df["Trigger_Cat"].unique():
    ohe_with_cat[f"TrigCat={c}"] = (df["Trigger_Cat"] == c)

OUTCOME_PREFIXES = ("Outcome=", "Rating=", "Recov=")

def is_pre_outcome(itemset):
    return all(not item.startswith(OUTCOME_PREFIXES) for item in itemset)

def is_single_outcome(itemset):
    return len(itemset) == 1 and next(iter(itemset)).startswith(OUTCOME_PREFIXES)

# Mine with lower min_support=0.025 to catch specific Strategy/Trigger/Profile interactions!
freq = fpgrowth(ohe_with_cat, min_support=0.025, use_colnames=True, max_len=4)
rules = association_rules(freq, metric="lift", min_threshold=1.2)
actionable = rules[
    rules["antecedents"].apply(is_pre_outcome) &
    rules["consequents"].apply(is_single_outcome) &
    (rules["confidence"] >= 0.45)
].copy()
actionable["ant"] = actionable["antecedents"].apply(lambda s: " & ".join(sorted(s)))
actionable["cons"] = actionable["consequents"].apply(lambda s: next(iter(s)))
actionable = actionable.sort_values("lift", ascending=False)

print(f"Total actionable pre-outcome -> outcome rules (sup>=0.025, conf>=0.45, lift>=1.2): {len(actionable)}")

for target in ["Outcome=Settled", "Outcome=Meltdown", "Outcome=Shutdown", "Rating=High(4-5)", "Rating=Low(1-2)", "Recov=Long(>30m)"]:
    sub = actionable[actionable["cons"] == target].head(12)
    print(f"\n=== ACTIONABLE RULES -> {target} ({len(actionable[actionable['cons']==target])} total) ===")
    for _, r in sub.iterrows():
        print(f"  [{r['ant']}] => {target} | sup={r['support']:.3f}, conf={r['confidence']:.3f}, lift={r['lift']:.2f}")
