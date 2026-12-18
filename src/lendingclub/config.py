TARGET = "loan_status"
DATE_COLUMN = "issue_d"
POSITIVE_STATUSES = {"Charged Off", "Default", "Does not meet the credit policy. Status:Charged Off"}
NEGATIVE_STATUSES = {"Fully Paid", "Does not meet the credit policy. Status:Fully Paid"}
APPLICATION_FEATURES = (
    "loan_amnt",
    "dti",
    "emp_length",
    "zip_code",
    "addr_state",
    "title",
)
