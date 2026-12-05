
import pandas as pd
import numpy as np


def load_csv(path):
    df = pd.read_csv(path)
    return df


def validate_dataframe(df):

    if "label" not in df.columns:
        raise ValueError("Missing 'label' column")

    pixel_columns = [col for col in df.columns if col != "label"]

    if len(pixel_columns) != 784:
        raise ValueError(
            f"Expected 784 pixel columns, found {len(pixel_columns)}"
        )

    min_pixel = df[pixel_columns].min().min()
    max_pixel = df[pixel_columns].max().max()

    report = {
        "row_count": len(df),
        "missing_values": int(df.isnull().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "min_pixel_value": int(min_pixel),
        "max_pixel_value": int(max_pixel),
        "labels": sorted(df["label"].dropna().unique().tolist())
    }

    return report


def clean_dataframe(df):
    """
    Remove missing values, duplicate rows,
    and rows with impossible labels.
    """

    # Work on a copy to avoid modifying original data
    df = df.copy()

    # 1. Remove rows containing missing values
    df = df.dropna()

    # 2. Remove duplicate rows
    df = df.drop_duplicates()

    # 3. Remove impossible labels
    valid_labels = list(range(9)) + list(range(10, 25))

    df = df[df["label"].isin(valid_labels)]

    # Reset row index
    df = df.reset_index(drop=True)

    return df


def remap_labels(labels):
    """
    Convert original Sign Language MNIST labels
    into contiguous class indices starting from 0.
    """

    original_labels = list(range(9)) + list(range(10, 25))

    # Original label -> new class index
    label_mapping = {
        label: index
        for index, label in enumerate(original_labels)
    }

    labels = np.asarray(labels)

    # Check for unknown labels
    unknown_labels = set(np.unique(labels)) - set(label_mapping)

    if unknown_labels:
        raise ValueError(f"Unknown labels found: {unknown_labels}")

    # Apply mapping
    remapped = [label_mapping[label] for label in labels.flatten()]

    return np.array(remapped, dtype=np.int64).reshape(labels.shape)


def normalize_pixels(x):
    """
    Scale pixel values from 0-255 to 0-1.
    Return float32 array.
    """

    x = np.asarray(x, dtype=np.float32)

    return x / 255.0


def to_images(x):
    """
    Reshape flattened 784-pixel images
    into (n, 28, 28, 1).
    """

    x = np.asarray(x)

    if x.ndim != 2 or x.shape[1] != 784:
        raise ValueError("Expected input shape (n, 784)")

    return x.reshape(-1, 28, 28, 1)


def make_train_val_split(X, y, val_size=0.2, seed=42):
    from sklearn.model_selection import train_test_split

    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=val_size,
        random_state=seed,
        stratify=y
    )

    return X_train, X_val, y_train, y_val

