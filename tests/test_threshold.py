from mlops_projet.models.threshold import cout, meilleur_seuil, tableau_seuils


def test_cout_a_la_main():
    # seuil 0,5 : 2 appels (10 €) et 1 souscripteur manqué (50 €)
    assert cout([1, 0, 1, 0], [0.9, 0.8, 0.05, 0.2], 0.5) == 60


def test_appeler_tout_le_monde():
    assert cout([1, 0, 1, 0], [0.9, 0.8, 0.05, 0.2], 0.0) == 4 * 5


def test_meilleur_seuil():
    y = [1, 0, 1, 0]
    proba = [0.9, 0.8, 0.05, 0.2]
    seuil, c = meilleur_seuil(y, proba, [0.5, 0.1, 0.05])
    assert c == min(cout(y, proba, s) for s in [0.5, 0.1, 0.05])
    assert seuil == 0.05


def test_tableau_coherent():
    t = tableau_seuils([1, 0, 1, 0], [0.9, 0.8, 0.05, 0.2], [0.5])
    assert int(t.loc[0, "trouves"] + t.loc[0, "manques"]) == 2
