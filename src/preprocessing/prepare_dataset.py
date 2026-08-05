"""
prepare_dataset.py

Prepares the ISOT Fake and Real News dataset for training.

Output:
    dataset/processed/news_dataset.csv
"""

from pathlib import Path
import pandas as pd
from sklearn.utils import shuffle


# -------------------------------------------------------------------
# Configuration
# -------------------------------------------------------------------

PROJECT_ROOT = Path("/content/drive/MyDrive/Fake-News-Detection-BERT")

RAW_DATA_DIR = PROJECT_ROOT / "dataset" / "raw"
PROCESSED_DATA_DIR = PROJECT_ROOT / "dataset" / "processed"

FAKE_FILE = RAW_DATA_DIR / "Fake.csv"
TRUE_FILE = RAW_DATA_DIR / "True.csv"

OUTPUT_FILE = PROCESSED_DATA_DIR / "news_dataset.csv"

REQUIRED_COLUMNS = [
    "title",
    "text",
    "subject",
    "date"
]


# -------------------------------------------------------------------
# Helper Functions
# -------------------------------------------------------------------

def validate_columns(df: pd.DataFrame, file_name: str) -> None:
    """
    Validate that the required columns exist.
    """

    missing = set(REQUIRED_COLUMNS) - set(df.columns)

    if missing:
        raise ValueError(
            f"{file_name} is missing columns: {missing}"
        )


def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load Fake.csv and True.csv.
    """

    if not FAKE_FILE.exists():
        raise FileNotFoundError(f"{FAKE_FILE} not found.")

    if not TRUE_FILE.exists():
        raise FileNotFoundError(f"{TRUE_FILE} not found.")

    fake_df = pd.read_csv(FAKE_FILE)
    true_df = pd.read_csv(TRUE_FILE)

    validate_columns(fake_df, "Fake.csv")
    validate_columns(true_df, "True.csv")

    return fake_df, true_df


def assign_labels(fake_df, true_df):
    """
    Assign binary labels.
    """

    fake_df = fake_df.copy()
    true_df = true_df.copy()

    fake_df["label"] = 0
    true_df["label"] = 1

    return fake_df, true_df


def merge_datasets(fake_df, true_df):
    """
    Merge Fake and True datasets.
    """

    return pd.concat(
        [fake_df, true_df],
        ignore_index=True
    )


def clean_dataset(df):
    """
    Remove missing values and duplicates.
    """

    before = len(df)

    df = df.dropna()

    after_missing = len(df)

    df = df.drop_duplicates()

    after_duplicates = len(df)

    print(f"Rows before cleaning       : {before}")
    print(f"After removing missing     : {after_missing}")
    print(f"After removing duplicates  : {after_duplicates}")

    return df


def shuffle_dataset(df):
    """
    Shuffle dataset.
    """

    return shuffle(
        df,
        random_state=42
    ).reset_index(drop=True)


def save_dataset(df):
    """
    Save processed dataset.
    """

    PROCESSED_DATA_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print(f"\nDataset saved to:\n{OUTPUT_FILE}")


def print_summary(df):
    """
    Print dataset statistics.
    """

    print("\n========== Dataset Summary ==========")

    print(f"Total samples : {len(df)}")

    print("\nClass Distribution:")

    print(df["label"].value_counts())

    print("\nColumns:")

    print(df.columns.tolist())

    print("\nFirst 5 Rows:")

    print(df.head())


# -------------------------------------------------------------------
# Main Pipeline
# -------------------------------------------------------------------

def main():

    print("Loading datasets...")

    fake_df, true_df = load_data()

    print("Assigning labels...")

    fake_df, true_df = assign_labels(
        fake_df,
        true_df
    )

    print("Merging datasets...")

    df = merge_datasets(
        fake_df,
        true_df
    )

    print("Cleaning dataset...")

    df = clean_dataset(df)

    print("Shuffling dataset...")

    df = shuffle_dataset(df)

    print("Saving dataset...")

    save_dataset(df)

    print_summary(df)


if __name__ == "__main__":
    main()