import pytest

from mlops_projet.models.pipeline import MODELES, build_pipeline
from mlops_projet.models.tuning import GRILLES, rechercher


@pytest.mark.parametrize("model", MODELES)
def test_noms_de_grille_acceptes(model):
    # set_params plante si un nom de la grille est faux (oubli de modele__ par exemple)
    params = {nom: valeurs[0] for nom, valeurs in GRILLES[model].items()}
    build_pipeline(model).set_params(**params)


def test_rechercher_logreg(jeu):
    X, y = jeu
    recherche = rechercher("logreg", "standard", X, y)
    assert recherche.best_params_["modele__C"] in GRILLES["logreg"]["modele__C"]
