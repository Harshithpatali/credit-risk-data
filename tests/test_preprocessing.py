import pandas as pd
from retailgrowth.data.preprocessing import clean_transactions

def test_cleaning_excludes_returns_and_invalid_prices():
    frame=pd.DataFrame({"Invoice":["100","C101","102","103"],"StockCode":["A","A","B","C"],
      "Description":["item"]*4,"Quantity":[2,1,0,1],
      "InvoiceDate":["2011-01-01","2011-01-02","2011-01-03","2011-01-04"],
      "Price":[3.0,3.0,2.0,-1.0],"Customer ID":[1,1,2,3]})
    clean,audit=clean_transactions(frame)
    assert len(clean)==1 and clean.iloc[0]["LineRevenue"]==6.0
    assert audit["cancelled_invoice_rows"]==1 and audit["rows_excluded"]==3
