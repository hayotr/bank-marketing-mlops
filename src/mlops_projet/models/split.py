"""Découpage 60 / 20 / 20, stratifié, avec une graine fixe."""

from sklearn.model_selection import train_test_split
import os

SEED = 42
TEST_SIZE = 0.2
VAL_SIZE = 0.2


def decouper(X, y):
    """Renvoie X_train, X_val, X_test, y_train, y_val, y_test."""
    X_train, X_reste, y_train, y_reste = train_test_split(
        X, y, test_size=TEST_SIZE + VAL_SIZE, stratify=y, random_state=SEED
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_reste, y_reste, test_size=0.5, stratify=y_reste, random_state=SEED
    )
    return X_train, X_val, X_test, y_train, y_val, y_test
