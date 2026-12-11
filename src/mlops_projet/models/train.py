"""Entraîne un pipeline et trace tout dans MLflow."""

import argparse
import ast
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

import mlflow
import mlflow.sklearn
from mlflow.models import infer_signature
from sklearn.metrics import average_precision_score, roc_auc_score

from mlops_projet.data.load import load_bank_data
from mlops_projet.features.build import build_features, build_target
from mlops_projet.models.pipeline import MODELES, SCALERS, build_pipeline
from mlops_projet.models.split import SEED, TEST_SIZE, VAL_SIZE, decouper
from mlops_projet.models.threshold import cout, meilleur_seuil, tableau_seuils

DATA = Path("data/bank-full.csv")
MODEL_NAME = "bank-marketing"  # le nom du modèle dans le registre


def git(*args):
    return subprocess.run(["git", *args], capture_output=True, text=True).stdout.strip()


def lire_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=MODELES, required=True)
    parser.add_argument("--scaler", choices=list(SCALERS), default="standard")
    parser.add_argument("--param", action="append", default=[], help="nom=valeur")
    parser.add_argument("--best", action="store_true", help="lit docs/params_<scaler>.json")
    parser.add_argument("--register", action="store_true", help="enregistre dans le registry")
    return parser.parse_args()


def main():
    args = lire_arguments()

    dirty = bool(git("status", "--porcelain"))
    if args.register and dirty:  # un candidat à la prod vient d'un code commité
        raise SystemExit("Refusé : commitez d'abord avant --register.")

    params = {}
    if args.best:
        fichier = Path(f"docs/params_{args.scaler}.json")
        params = json.loads(fichier.read_text())[args.model]
    for p in args.param:
        nom, valeur = p.split("=", 1)
        params[nom] = ast.literal_eval(valeur)

    df = load_bank_data(DATA)
    X, y = build_features(df), build_target(df)
    X_train, X_val, X_test, y_train, y_val, y_test = decouper(X, y)

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("bank-marketing")

    with mlflow.start_run(run_name=f"{args.model}-{args.scaler}"):
        pipe = build_pipeline(args.model, args.scaler, **params)
        pipe.fit(X_train, y_train)

        proba_val = pipe.predict_proba(X_val)[:, 1]
        proba_test = pipe.predict_proba(X_test)[:, 1]

        # le seuil est choisi sur la validation, puis appliqué une seule fois au test
        seuil, cout_val = meilleur_seuil(y_val, proba_val)
        cout_test = cout(y_test, proba_test, seuil)

        mlflow.log_params(
            {
                "model": args.model,
                "scaler": args.scaler,
                "seed": SEED,
                "test_size": TEST_SIZE,
                "val_size": VAL_SIZE,
                "seuil": seuil,
                **{f"hp_{k}": v for k, v in params.items()},
            }
        )
        mlflow.log_metrics(
            {
                "pr_auc": average_precision_score(y_val, proba_val),
                "roc_auc": roc_auc_score(y_val, proba_val),
                "cout_val": float(cout_val),
                "cout_test": float(cout_test),
            }
        )
        mlflow.set_tags(
            {
                "data_md5": hashlib.md5(DATA.read_bytes()).hexdigest(),
                "git_commit": git("rev-parse", "HEAD"),
                "git_dirty": str(dirty),
                "candidat": str(args.register),
            }
        )

        with tempfile.TemporaryDirectory() as dossier:
            chemin = Path(dossier) / "seuil_vs_cout.csv"
            tableau_seuils(y_val, proba_val).to_csv(chemin, index=False)
            mlflow.log_artifact(str(chemin))

            mlflow.sklearn.log_model(
                pipe,
                name="model",
                signature=infer_signature(X_val, proba_val),
                serialization_format="cloudpickle",
                registered_model_name=MODEL_NAME if args.register else None,
            )

    print(f"{args.model}-{args.scaler} : seuil={seuil} cout_val={cout_val} cout_test={cout_test}")


if __name__ == "__main__":
    main()