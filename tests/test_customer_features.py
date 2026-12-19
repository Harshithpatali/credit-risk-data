import pandas as pd
from retailgrowth.features.customer import build_customer_snapshot

def test_future_orders_are_labels_not_historical_features():
    data=pd.DataFrame({"Customer ID":[1,1,2],"Invoice":["a","b","c"],"StockCode":["x","x","y"],
      "InvoiceDate":pd.to_datetime(["2020-01-01","2020-02-01","2020-01-15"]),
      "Quantity":[1,2,1],"LineRevenue":[10.0,20.0,5.0]})
    result=build_customer_snapshot(data,"2020-01-20",30).set_index("Customer ID")
    assert result.loc[1,"frequency_invoices"]==1 and result.loc[1,"monetary_revenue"]==10.0
    assert result.loc[1,"repeat_purchase_90d"]==1 and result.loc[2,"repeat_purchase_90d"]==0
