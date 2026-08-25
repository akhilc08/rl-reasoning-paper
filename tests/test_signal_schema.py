import pandas as pd
from passk.train.signal_logger import REQUIRED_COLUMNS, validate_records

def test_required_columns_present():
    # a single fake record with every required field
    rec = {c: 0 for c in REQUIRED_COLUMNS}
    rec["problem_id"] = "math-1"
    df = pd.DataFrame([rec])
    validate_records(df)  # must not raise

def test_missing_column_raises():
    df = pd.DataFrame([{"problem_id": "x"}])
    try:
        validate_records(df)
        assert False, "expected ValueError"
    except ValueError:
        pass
