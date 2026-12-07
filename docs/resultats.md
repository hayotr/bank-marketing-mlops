# Résultats : comparaison des 8 runs

Coût métier : 5 € par appel, 50 € par client intéressé manqué.
Le seuil est choisi sur la validation, puis appliqué une seule fois au test.

| Modèle | Scaler | PR AUC | Coût val | Coût test |
|---|---|---|---|---|
| hgb | standard | 0.446 | 29 535 € | 28 575 € |
| hgb | robust | 0.446 | 29 535 € | 28 575 € |
| rf | robust | 0.414 | 31 050 € | 29 330 € |
| rf | standard | 0.414 | 31 055 € | 29 325 € |
| logreg | standard | 0.400 | 32 305 € | 31 520 € |
| logreg | robust | 0.400 | 32 315 € | 31 445 € |
| knn | standard | 0.348 | 33 815 € | 33 395 € |
| knn | robust | 0.333 | 34 595 € | 34 100 € |

## Champion : hgb (standard)

Il a le coût de validation le plus bas (29 535 €) et le meilleur PR AUC.
Le coût sur le test (28 575 €) reste cohérent avec celui de la validation :
pas de surapprentissage visible. Le seuil retenu est 0.15.
Le modèle est enregistré dans le registry MLflow (bank-marketing, version 1, alias champion).

## Effet de la normalisation

- hgb et rf : résultats identiques ou quasi identiques avec les deux scalers.
  Un arbre compare une variable à un seuil, donc l'échelle ne change rien.
- logreg et knn : dépendent de l'échelle (gradient pour l'un, distances pour l'autre).
  Écart faible pour logreg, plus net pour knn (robust moins bon).

## Limites

- Pour knn, n_neighbors = 51 est le bord de la grille : le meilleur choix est peut-être au-delà.
- Les grilles sont petites et la recherche utilise 3 plis.
- L'écart entre scalers sur logreg est faible : à ne pas surinterpréter.