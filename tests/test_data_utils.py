import numpy as np
import pandas as pd
import pytest

from src.data_utils import (
    validate_dataframe,
    clean_dataframe,
    remap_labels,
    normalize_pixels,
    to_images,
    make_train_val_split
)


def test_validate_wrong_pixel_columns():
    df = pd.DataFrame({"label": [0], "pixel1": [100]})

    with pytest.raises(ValueError):
        validate_dataframe(df)


def test_clean_dataframe():
    df = pd.DataFrame({
        "label": [0, 0, 9, 1],
        **{f"pixel{i}": [10, 10, 10, 20] for i in range(784)}
    })

    result = clean_dataframe(df)

    assert len(result) == 2
    assert 9 not in result["label"].values


def test_remap_labels():
    result = remap_labels(np.array([0, 8, 10, 24]))

    assert result.tolist() == [0, 8, 9, 23]


def test_unknown_label_raises():
    with pytest.raises(ValueError):
        remap_labels(np.array([0, 9, 10]))


def test_normalize_pixels():
    result = normalize_pixels(np.array([0, 128, 255]))

    assert result.dtype == np.float32
    assert result.min() >= 0
    assert result.max() <= 1


def test_to_images():
    result = to_images(np.zeros((5, 784)))

    assert result.shape == (5, 28, 28, 1)


def test_train_val_split():
    X = np.random.rand(100, 784)
    y = np.repeat(np.arange(10), 10)

    X_train, X_val, y_train, y_val = make_train_val_split(X, y)

    assert len(X_train) == 80
    assert len(X_val) == 20
    assert len(set(y_train) & set(y_val)) == 10