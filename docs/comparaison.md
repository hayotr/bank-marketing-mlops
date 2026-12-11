# Séance 4 : registre de modèles

Résultat de promote.py : @champion = version 2, hgb (29 535 €) ; @challenger = version 3, rf (31 665 €).
Prédiction du champion sur le premier client : 0.028 (la fiche indique 0.034, notre hgb a un coût de validation un peu différent).

## 1. Pourquoi l'API de la séance 5 chargera-t-elle @champion, et non version 2 ?
L'alias sépare le code du choix du modèle. Pour mettre un nouveau modèle en production, il suffit de déplacer l'étiquette @champion dans le registre : le code de l'API ne change pas et n'a pas besoin d'être redéployé. Avec « version 2 » écrit en dur, il faudrait modifier le code à chaque changement de modèle.

## 2. Pourquoi le challenger doit-il être un autre type de modèle ?
C'est une solution de secours vraiment différente. Si le champion se dégrade (dérive des données, faiblesse propre aux modèles de boosting), un modèle du même type risquerait d'avoir le même problème. Un autre type (rf au lieu de hgb) permet aussi de comparer une autre approche face au champion.