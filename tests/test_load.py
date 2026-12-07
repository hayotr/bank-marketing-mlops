from pathlib import Path

from mlops_projet.data.load import load_bank_data

SAMPLE = Path(__file__).parent / "data" / "bank_sample.csv"


def test_shape():
    df = load_bank_data(SAMPLE)
    assert df.shape == (2000, 17)


def test_target_column():
    df = load_bank_data(SAMPLE)
    assert "y" in df.columns
