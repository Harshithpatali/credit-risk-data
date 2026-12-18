TARGET = "loan_status"
DATE_COLUMN = "issue_d"
POSITIVE_STATUSES = {"Charged Off", "Default", "Does not meet the credit policy. Status:Charged Off"}
NEGATIVE_STATUSES = {"Fully Paid", "Does not meet the credit policy. Status:Fully Paid"}
EXCLUDED_COLUMNS = {
    "id", "member_id", "url", "loan_status", "issue_d", "last_pymnt_d",
    "next_pymnt_d", "last_credit_pull_d", "hardship_flag", "hardship_type",
    "hardship_reason", "hardship_status", "hardship_start_date", "hardship_end_date",
    "payment_plan_start_date", "debt_settlement_flag", "settlement_status",
    "settlement_date", "settlement_amount", "settlement_percentage",
    "settlement_term", "recoveries", "collection_recovery_fee",
    "total_pymnt", "total_pymnt_inv", "total_rec_prncp", "total_rec_int",
    "total_rec_late_fee", "out_prncp", "out_prncp_inv", "last_pymnt_amnt",
    "total_rev_hi_lim"
}
