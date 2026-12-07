from pathlib import Path

import numpy as np
import pytest

from mlops_projet.data.load import load_bank_data
from mlops_projet.features.build import build_features, build_target
from mlops_projet.models.pipeline import build_pipeline

SAMPLE = Path(__file__).parent / "data" / "bank_sample.csv"


@pytest.fixture(scope="module")
def petit_jeu():
    df = load_bank_data(SAMPLE)
    return build_features(df), build_target(df)


@pytest.mark.parametrize("model", ["logreg", "hgb", "rf", "knn"])
def test_proba_entre_0_et_1(petit_jeu, model):
    X, y = petit_jeu
    proba = build_pipeline(model).fit(X, y).predict_proba(X)[:, 1]
    assert ((proba >= 0) & (proba <= 1)).all()


def test_categorie_inconnue_ne_plante_pas(petit_jeu):
    X, y = petit_jeu
    pipe = build_pipeline("logreg").fit(X, y)
    nouveau = X.head(1).copy()
    nouveau["job"] = "astronaut"
    assert pipe.predict_proba(nouveau).shape == (1, 2)


def test_modele_inconnu():
    with pytest.raises(ValueError):
        build_pipeline("random_forest")


@pytest.mark.parametrize("model", ["logreg", "hgb", "rf", "knn"])
def test_deterministe(petit_jeu, model):
    X, y = petit_jeu
    p1 = build_pipeline(model).fit(X, y).predict_proba(X)[:, 1]
    p2 = build_pipeline(model).fit(X, y).predict_proba(X)[:, 1]
    assert np.allclose(p1, p2)
