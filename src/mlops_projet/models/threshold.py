"""Coût métier et choix du seuil."""

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

COUT_APPEL = 5
COUT_MANQUE = 50
SEUILS = [round(0.05 * i, 2) for i in range(1, 11)]


def cout(y_true: ArrayLike, proba: ArrayLike, seuil: float) -> int:
    """5 € par appel + 50 € par souscripteur non appelé."""
    y = np.asarray(y_true)
    appele = np.asarray(proba) >= seuil
    appels = int(appele.sum())
    manques = int(((~appele) & (y == 1)).sum())
    return COUT_APPEL * appels + COUT_MANQUE * manques


def tableau_seuils(
    y_true: ArrayLike, proba: ArrayLike, seuils: list[float] = SEUILS
) -> pd.DataFrame:
    y = np.asarray(y_true)
    lignes = []
    for s in seuils:
        appele = np.asarray(proba) >= s
        lignes.append(
            {
                "seuil": s,
                "appels": int(appele.sum()),
                "trouves": int((appele & (y == 1)).sum()),
                "manques": int(((~appele) & (y == 1)).sum()),
                "cout": cout(y, proba, s),
            }
        )
    return pd.DataFrame(lignes)


def meilleur_seuil(
    y_true: ArrayLike, proba: ArrayLike, seuils: list[float] = SEUILS
) -> tuple[float, int]:
    couts = {s: cout(y_true, proba, s) for s in seuils}
    seuil = min(couts, key=lambda s: couts[s])
    return seuil, couts[seuil]
