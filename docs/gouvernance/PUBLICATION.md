# Publier sur PyPI

Écrit le 27 décembre 2026 (D061). Ce fichier dit ce qu'une personne doit faire une fois, l'ordre d'une publication, et ce qui ne se défait pas. Rien n'a encore été publié.

## Ce qui ne se défait pas

- **Un nom de fichier ne sert qu'une fois.** PyPI n'accepte pas deux fois le même nom de fichier, même après suppression du fichier ou du projet ; or ce nom contient le numéro de version. Une erreur se corrige donc par une version suivante, jamais par un second envoi.
- **Publier l'archive source, c'est publier le code.** Elle contient `src`, `tests`, `docs` et `examples`. Publier sur PyPI pendant que le dépôt est privé rend donc le code public quand même, et la description y montrerait des images et des liens morts : ils pointent vers le dépôt. La règle D024 (dépôt privé jusqu'au palier 5) vaut donc aussi pour PyPI : **le dépôt d'abord, PyPI ensuite**.

## À faire une fois, par Axel seulement

Ces étapes demandent un mot de passe, un code reçu par courriel et un second facteur : personne ne les fait à sa place.

1. Créer un compte sur <https://pypi.org/account/register/>, confirmer l'adresse, activer la double authentification (obligatoire pour tous les comptes depuis 2024) et garder les codes de secours.
2. Faire de même sur <https://test.pypi.org/account/register/> : c'est un site distinct, avec son propre compte.
3. Sur chacun des deux sites, page « Publishing » du compte, ajouter un éditeur de confiance **en attente** (« pending publisher », fournisseur GitHub) avec exactement :

   | Champ | PyPI | TestPyPI |
   |---|---|---|
   | Nom du projet PyPI | `neurovisnn` | `neurovisnn` |
   | Propriétaire | `AxelNoun` | `AxelNoun` |
   | Dépôt | `neurovisnn` | `neurovisnn` |
   | Fichier du flux | `release.yml` | `release.yml` |
   | Environnement | `pypi` | `testpypi` |

   Les intitulés exacts des champs sont ceux du formulaire, qui n'a pas été vu ; l'environnement y est facultatif, on le remplit. Aucun jeton n'est créé ni stocké : PyPI fait confiance au flux `.github/workflows/release.yml` de ce dépôt, dans cet environnement, et à lui seul. Un éditeur en attente ne crée pas le projet et ne réserve pas son nom : si quelqu'un d'autre enregistre `neurovisnn` avant le premier envoi, l'éditeur en attente est invalidé.
4. Faire repartir les flux GitHub, arrêtés depuis le 22 décembre 2026 : voir la page « Billing and plans » du compte. C'est le quota mensuel d'Actions qui est épuisé (constaté, note T047) : il repart le 1er du mois, ou avec un budget Actions au-dessus de 0 dollar ; un dépôt public n'y est pas soumis. Tant que les flux sont bloqués, rien ne part.
5. Facultatif, conseillé : dans les réglages du dépôt, environnement `pypi`, exiger une approbation avant l'exécution. La publication attend alors un clic.

## Une publication, dans l'ordre

1. Le dépôt est public et l'intégration continue est verte sur `main`.
2. Choisir le numéro. Le mettre dans `src/neurovisnn/__init__.py` et transformer la section « Unreleased » de `CHANGELOG.md` en section de cette version, avec sa date.
3. Essai à blanc : onglet Actions, flux « Release », « Run workflow ». Le paquet part sur TestPyPI. Lire la page <https://test.pypi.org/project/neurovisnn/>, puis dans un environnement vide :

   ```bash
   pip install --index-url https://test.pypi.org/simple/ --extra-index-url https://pypi.org/simple/ "neurovisnn[video]"
   neurovisnn doctor
   neurovisnn demo -o out/demo
   ```

   Les images de la description restent mortes à ce stade : elles pointent vers une étiquette qui n'existe pas encore. Un numéro essayé sur TestPyPI n'y est plus disponible ; cela n'engage pas PyPI.
4. Créer l'étiquette `v<version>` sur le commit de `main` et publier une « release » GitHub depuis cette étiquette. Le flux refuse une étiquette qui n'est pas la version du paquet, construit, contrôle, puis envoie sur PyPI.
5. Vérifier <https://pypi.org/project/neurovisnn/> (images, liens), puis `pip install "neurovisnn[video]"` dans un environnement vide, `neurovisnn doctor` et `neurovisnn demo`.
6. Noter la publication dans `DECISIONS.md` et cocher le palier.

## Ce que le flux contrôle avant d'envoyer

- l'étiquette est `v` suivi de la version du paquet ;
- `twine check --strict` : métadonnées et description lisibles par PyPI ;
- l'archive source contient les fichiers suivis par git, et rien d'autre ;
- la roue s'installe dans un environnement vide, et `neurovisnn doctor` puis `neurovisnn demo` y passent depuis un autre dossier.

## Sans le flux

Possible depuis un poste (`python -m build`, puis `twine upload dist/*` avec un jeton d'API créé par Axel), mais non retenu : un jeton est un secret à garder, et un poste de travail peut contenir des fichiers qui n'ont rien à faire dans l'archive (T044).

## Sources

Documentation de PyPI, lue le 27 décembre 2026 : <https://docs.pypi.org/trusted-publishers/creating-a-project-through-oidc/>, <https://docs.pypi.org/trusted-publishers/adding-a-publisher/>, <https://docs.pypi.org/your-account/two-factor-authentication/>, <https://docs.pypi.org/publishing/troubleshooting/>.
