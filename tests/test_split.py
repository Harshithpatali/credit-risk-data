import pandas as pd
from lendingclub.split import temporal_split

def test_temporal_split_is_ordered_and_disjoint():
    frame = pd.DataFrame({"issue_d": pd.to_datetime(["2015-01-01", "2015-12-01", "2016-03-01", "2017-02-01"]), "x": [1, 2, 3, 4]})
    train, validation, test = temporal_split(frame, "2016-01-01", "2017-01-01")
    assert len(train) == 2
    assert len(validation) == 1
    assert len(test) == 1
    assert train.issue_d.max() < validation.issue_d.min() < test.issue_d.min()
