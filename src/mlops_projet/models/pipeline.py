"""Pipeline : préparation apprise (au fit) + modèle."""

from sklearn.base import BaseEstimator
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler, StandardScaler, TargetEncoder

NUMERIQUES = [
    "age",
    "balance",
    "day",
    "campaign",
    "pdays",
    "previous",
    "deja_contacte",
    "solde_negatif",
    "nb_contacts_total",
]
CATEGORIELLES = [
    "job",
    "marital",
    "education",
    "default",
    "housing",
    "loan",
    "contact",
    "poutcome",
    "tranche_age",
]

SCALERS = {"standard": StandardScaler, "robust": RobustScaler}
MODELES = ["logreg", "hgb", "rf", "knn"]


def build_preprocessing(scaler: str = "standard") -> ColumnTransformer:
    if scaler not in SCALERS:
        raise ValueError(f"Scaler inconnu : {scaler}")
    plis = StratifiedKFold(5, shuffle=True, random_state=42)
    return ColumnTransformer(
        [
            ("numeriques", SCALERS[scaler](), NUMERIQUES),
            ("categorielles", OneHotEncoder(handle_unknown="ignore"), CATEGORIELLES),
            ("taux_mois", TargetEncoder(cv=plis), ["month"]),
        ]
    )


def build_pipeline(
    model: str = "logreg", scaler: str = "standard", **params: float | int | None
) -> Pipeline:
    classifier: BaseEstimator
    if model == "logreg":
        classifier = LogisticRegression(max_iter=1000, **params)
    elif model == "hgb":
        classifier = HistGradientBoostingClassifier(random_state=42, **params)
    elif model == "rf":
        classifier = RandomForestClassifier(random_state=42, n_jobs=-1, **params)
    elif model == "knn":
        classifier = KNeighborsClassifier(**params)
    else:
        raise ValueError(f"Modèle inconnu : {model}")
    return Pipeline(
        [
            ("preparation", build_preprocessing(scaler)),
            ("modele", classifier),
        ]
    )
