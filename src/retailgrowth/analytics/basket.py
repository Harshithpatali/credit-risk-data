"""Invoice-level product co-occurrence baseline."""
from __future__ import annotations
from collections import Counter
from itertools import combinations
import pandas as pd

def product_affinity(transactions:pd.DataFrame,min_pair_count:int=3,max_items:int=30)->pd.DataFrame:
    pairs=Counter()
    for _,group in transactions.groupby("Invoice",sort=False):
        items=sorted(set(group["Description"].dropna().astype(str)))
        pairs.update(combinations(items[:max_items],2))
    rows=[{"product_a":a,"product_b":b,"invoice_pair_count":count}
      for (a,b),count in pairs.items() if count>=min_pair_count]
    columns=["product_a","product_b","invoice_pair_count"]
    return pd.DataFrame(rows,columns=columns).sort_values("invoice_pair_count",ascending=False) if rows else pd.DataFrame(columns=columns)
