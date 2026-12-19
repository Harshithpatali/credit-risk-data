import pandas as pd
from retailgrowth.analytics.basket import product_affinity

def test_pair_counts_are_invoice_level():
    data=pd.DataFrame({"Invoice":["1","1","2","2","3","3"],"Description":["A","B","A","B","A","C"]})
    result=product_affinity(data,min_pair_count=2)
    assert len(result)==1 and result.iloc[0]["invoice_pair_count"]==2
