from pathlib import Path

import numpy as np
import pytest

from mlops_projet.data.load import load_bank_data
from mlops_projet.features.build import build_features, build_target
from mlops_projet.models.pipeline import (
    NUMERIQUES,
    build_pipeline,
    build_preprocessing,
)

SAMPLE = Path(__file__).parent / "data" / "bank_sample.csv"


@pytest.fixture(scope="module")
def petit_jeu():
    df = load_bank_data(SAMPLE)
    return build_features(df), build_target(df)


def test_scaler_inconnu():
    with pytest.raises(ValueError):
        build_preprocessing("minmax")


@pytest.mark.parametrize("model", ["logreg", "hgb", "rf", "knn"])
def test_proba_valides_avec_robust(petit_jeu, model):
    X, y = petit_jeu
    proba = build_pipeline(model, scaler="robust").fit(X, y).predict_proba(X)[:, 1]
    assert ((proba >= 0) & (proba <= 1)).all()


def test_robust_centre_sur_la_mediane(petit_jeu):
    X, y = petit_jeu
    prep = build_preprocessing("robust").fit(X, y)
    sortie = prep.named_transformers_["numeriques"].transform(X[NUMERIQUES])
    assert np.allclose(np.median(sortie, axis=0), 0)
