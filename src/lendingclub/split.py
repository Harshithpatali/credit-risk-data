import pandas as pd
from lendingclub.config import DATE_COLUMN

def temporal_split(frame, train_end, validation_end):
    dates = pd.to_datetime(frame[DATE_COLUMN])
    train_cut = pd.Timestamp(train_end)
    validation_cut = pd.Timestamp(validation_end)
    if train_cut >= validation_cut:
        raise ValueError("train_end must be earlier than validation_end")
    train = frame.loc[dates < train_cut].copy()
    validation = frame.loc[(dates >= train_cut) & (dates < validation_cut)].copy()
    test = frame.loc[dates >= validation_cut].copy()
    if min(len(train), len(validation), len(test)) == 0:
        raise ValueError("Temporal split produced an empty partition")
    return train, validation, test
