# Charte de Neurovisnn

Version 1.0, projet du 3 décembre 2026. **Non signée** : à relire, corriger et valider par Axel.

Cette charte dit ce que le projet s'interdit et ce qu'il s'impose. Une règle n'y entre que si elle peut être vérifiée : par un test, par une commande, ou par une relecture avec une question précise.

## But

Donner un réseau de neurones à impulsions et ses données à l'outil, et obtenir une vidéo, des figures et les chiffres qui les fondent, dans une notation commune et vérifiés par rapport aux données.

Deux objectifs dans l'ordre : une vitrine publique, puis un article. À terme, un outil de référence pour le neuromorphique.

## Règles

**C1. Ce qui est montré est recompté.** Toute grandeur affichée est recalculée à partir des données brutes par un second chemin de code, sans partage avec le premier. Si les deux diffèrent, rien n'est rendu.
*Vérification :* `core/audit.py`, test `test_pipeline_renders_nothing_when_the_audit_fails`.

**C2. Pas de grandeur sans oracle.** Une grandeur dérivée a une unité, une référence et un test sur un cas dont la réponse est connue par construction. Tant que ce test n'existe pas, elle est marquée « non validée » partout où elle apparaît.
*Vérification :* `neurovisnn modules` ; le statut « validated » d'un module est refusé si une de ses grandeurs ne l'est pas.

**C3. Mêmes entrées, mêmes images.** Horloge virtuelle, police embarquée, aucun hasard sans graine, aucun navigateur.
*Vérification :* tests de répétabilité (SVG, PNG, MP4) ; empreinte affichée par `neurovisnn doctor`.

**C4. Illustration ou preuve, jamais d'ambiguïté.** Chaque rendu porte son régime. Un rendu ne peut pas être une preuve si les groupes de cellules ont été choisis en regardant le résultat montré.
*Vérification :* `Scene.problems`, tests de `test_scene.py`.

**C5. Une seule notation.** Celle de Senk et al. (2022). Un signe existant ne reçoit jamais un second sens. Toute extension est définie dans la légende, dessinée en couleur, et entre dans la légende avant d'entrer dans les schémas.
*Vérification :* la légende et les schémas sortent des mêmes fonctions ; test « les tirets signifient probabiliste et rien d'autre ».

**C6. Le noyau ne connaît aucune question scientifique.** Une question est un module. Un module s'ajoute sans modifier le noyau.
*Vérification :* test du module tiers factice dans `test_registry.py`.

**C7. On n'écrit que ce qui n'existe pas.** Dans l'ordre : dépendre d'une bibliothèque, échanger par un format, étudier et citer, copier du code en dernier recours avec sa notice. Une dépendance directe est sous licence permissive (MIT, BSD, Apache-2.0). Ce qui est sous GPL reste hors du paquet, dans `references/`.
*Vérification :* `docs/prior-art.md`, `THIRD_PARTY.md`, relecture à chaque nouvelle dépendance.

**C8. Données publiques ou synthétiques seulement.** Rien de non publié, rien de reçu à titre privé : ni dans le code, ni dans les tests, ni dans les exemples, ni dans la documentation, ni dans les messages de commit.
*Vérification :* relecture avant chaque fusion.

**C9. Dire ce qui ne marche pas.** Le README tient à jour le tableau « What works today ». Aucune fonction factice : ce qui n'est pas fait est déclaré « planned » et ne calcule rien.
*Vérification :* relecture ; `neurovisnn modules`.

**C10. Les décisions sont écrites.** Toute décision de conception entre dans `DECISIONS.md` avec sa date, sa raison et qui l'a prise. Le travail avance par paliers à critères de sortie (`PALIERS.md`).

## Langues

Code, commentaires et documentation publique en anglais. Gouvernance (ce dossier) et consignes de travail en français.

## Ce que le projet ne fait pas

Il ne simule pas, il n'entraîne pas (hors scripts de `references/`), il ne remplace pas les interfaces des simulateurs.
