from pathlib import Path

import pandera.pandas as pa
import pytest

from mlops_projet.data.load import load_bank_data
from mlops_projet.data.schema import validate_bank_data

SAMPLE = Path(__file__).parent / "data" / "bank_sample.csv"


@pytest.fixture
def df():
    return load_bank_data(SAMPLE)


def test_donnees_valides(df):
    validate_bank_data(df)


def test_colonne_renommee(df):
    casse = df.rename(columns={"balance": "solde"})
    with pytest.raises(pa.errors.SchemaErrors):
        validate_bank_data(casse)


def test_age_negatif(df):
    casse = df.copy()
    casse.loc[0, "age"] = -5
    with pytest.raises(pa.errors.SchemaErrors):
        validate_bank_data(casse)


def test_cible_inconnue(df):
    casse = df.copy()
    casse.loc[0, "y"] = "peut-etre"
    with pytest.raises(pa.errors.SchemaErrors):
        validate_bank_data(casse)


def test_campagne_aberrante(df):
    casse = df.copy()
    casse.loc[0, "campaign"] = 500
    with pytest.raises(pa.errors.SchemaErrors):
        validate_bank_data(casse)
