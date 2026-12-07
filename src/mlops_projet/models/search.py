"""Recherche d'hyperparamètres, sur le train uniquement, pour un scaler donné."""

import argparse
import json
from pathlib import Path

from sklearn.model_selection import GridSearchCV, StratifiedKFold

from mlops_projet.data.load import load_bank_data
from mlops_projet.features.build import build_features, build_target
from mlops_projet.models.pipeline import SCALERS, build_pipeline
from mlops_projet.models.split import decouper

DATA = Path("data/bank-full.csv")

GRILLES = {
    "logreg": {"modele__C": [0.01, 0.1, 1, 10]},
    "hgb": {
        "modele__max_depth": [3, 6, None],
        "modele__learning_rate": [0.05, 0.1, 0.2],
    },
    "rf": {
        "modele__n_estimators": [100, 300],
        "modele__max_depth": [8, 16, None],
    },
    "knn": {"modele__n_neighbors": [5, 15, 31, 51]},
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scaler", choices=list(SCALERS), default="standard")
    args = parser.parse_args()

    df = load_bank_data(DATA)
    X, y = build_features(df), build_target(df)
    X_train, _, _, y_train, _, _ = decouper(X, y)  # validation et test restent intacts

    plis = StratifiedKFold(3, shuffle=True, random_state=42)
    meilleurs = {}
    for modele, grille in GRILLES.items():
        recherche = GridSearchCV(
            build_pipeline(modele, args.scaler),
            grille,
            scoring="average_precision",
            cv=plis,
        )
        recherche.fit(X_train, y_train)
        meilleurs[modele] = {
            nom.removeprefix("modele__"): valeur for nom, valeur in recherche.best_params_.items()
        }
        print(modele, meilleurs[modele], round(recherche.best_score_, 4))

    sortie = Path(f"docs/params_{args.scaler}.json")
    sortie.parent.mkdir(exist_ok=True)
    sortie.write_text(json.dumps(meilleurs, indent=2))
    print("écrit :", sortie)


if __name__ == "__main__":
    main()
