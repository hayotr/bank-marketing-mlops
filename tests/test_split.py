from pathlib import Path

import pytest

from mlops_projet.data.load import load_bank_data
from mlops_projet.features.build import build_features, build_target
from mlops_projet.models.split import decouper

SAMPLE = Path(__file__).parent / "data" / "bank_sample.csv"


@pytest.fixture(scope="module")
def petit_jeu():
    df = load_bank_data(SAMPLE)
    return build_features(df), build_target(df)


def test_tailles_60_20_20(petit_jeu):
    X, y = petit_jeu
    X_train, X_val, X_test, *_ = decouper(X, y)
    assert len(X_train) == 1200
    assert len(X_val) == 400
    assert len(X_test) == 400


def test_pas_de_fuite(petit_jeu):
    X, y = petit_jeu
    X_train, X_val, X_test, *_ = decouper(X, y)
    assert not set(X_train.index) & set(X_val.index)
    assert not set(X_train.index) & set(X_test.index)
    assert not set(X_val.index) & set(X_test.index)


def test_reproductible(petit_jeu):
    X, y = petit_jeu
    a = decouper(X, y)[0].index
    b = decouper(X, y)[0].index
    assert list(a) == list(b)
