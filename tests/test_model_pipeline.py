import pandas as pd
import pytest

from model_pipeline import prepare_data


def test_prepare_data_fichier_introuvable():
    with pytest.raises(FileNotFoundError):
        prepare_data("fichier_inexistant.csv")


def test_prepare_data_shapes(tmp_path):
    # Mini CSV factice avec les colonnes attendues
    df = pd.DataFrame(
        {
            "RowNumber": range(1, 11),
            "CustomerId": range(100, 110),
            "Surname": ["X"] * 10,
            "CreditScore": [600] * 10,
            "Geography": ["France"] * 10,
            "Gender": ["Male", "Female"] * 5,
            "Age": [30] * 10,
            "Exited": [0, 1] * 5,
        }
    )
    csv = tmp_path / "test.csv"
    df.to_csv(csv, index=False)

    X_train, X_test, y_train, y_test = prepare_data(str(csv))

    assert len(X_train) == 8
    assert len(X_test) == 2
    assert "Exited" not in X_train.columns
