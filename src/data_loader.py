import pandas as pd
from src.config import TRAIN_FILE, TEST_FILE, ID_COL, TARGET_COL, LEAKY_COL


def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = df.columns.str.strip()

    # Strip whitespace in string columns
    obj_cols = df.select_dtypes(include="object").columns
    for col in obj_cols:
        df[col] = df[col].str.strip()

    # Clip documented binary violation (values 2 and 4 -> 1)
    if "is_ftp_login" in df.columns:
        df["is_ftp_login"] = df["is_ftp_login"].clip(upper=1)

    # Drop row identifier and binary target leak
    drop_cols = [c for c in (ID_COL, LEAKY_COL) if c in df.columns]
    df = df.drop(columns=drop_cols)
    return df


def load_train_test(train_path=TRAIN_FILE, test_path=TEST_FILE):
    raw_train = pd.read_csv(train_path)
    raw_test = pd.read_csv(test_path)

    clean_train = clean_dataframe(raw_train)
    clean_test = clean_dataframe(raw_test)

    X_train = clean_train.drop(columns=[TARGET_COL])
    y_train = clean_train[TARGET_COL]

    X_test = clean_test.drop(columns=[TARGET_COL])
    y_test = clean_test[TARGET_COL]

    assert X_train.shape[1] == 42, f"Expected 42 features, got {X_train.shape[1]}"
    assert list(X_train.columns) == list(X_test.columns), "Train/Test column mismatch"

    return X_train, y_train, X_test, y_test