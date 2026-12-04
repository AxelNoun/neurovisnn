# Journal des décisions

Une entrée par décision : date, décision, raison, qui a décidé. Une décision qui en annule une autre le dit et ne supprime pas l'ancienne.

**Qui a décidé** prend deux valeurs :

- **Axel** : décision prise par Axel.
- **Technique** : contrainte découverte en construisant, consignée pour mémoire.

## Décisions d'Axel (3 décembre 2026)

| N° | Décision | Raison |
|---|---|---|
| D001 | Nouveau dépôt, nommé Neurovisnn (paquet `neurovisnn`). L'ancien neurovis3d n'est pas modifié. | Repartir sur une base propre, pensée pour le long terme. |
| D002 | Deux modules au départ, sur un noyau commun : `train` (« le réseau s'entraîne-t-il correctement ? ») et `circuit` (explication du circuit). Le code est formalisé pour accueillir d'autres modules. | Garder la fonction existante et ajouter l'explication du circuit. |
| D003 | La notation est standardisée à partir de Senk et al. (2022), avec une section dédiée dans la documentation, une légende normalisée et des exemples de conversion de schémas existants. | Qu'un schéma se lise de la même façon d'un article à l'autre. |
| D004 | Premier format d'entrée : NIR. | Un seul adaptateur ouvre la plupart des cadres d'entraînement. |
| D005 | Sortie de référence : une vidéo, dans le format le plus adapté. | |
| D006 | L'outil propose : pour chaque rendu, trois variantes et trois suggestions de modification chacune ; trois dispositions, chacune expliquée. Il pose des questions quand un choix devient précis (les groupes, par exemple). | Guider sans décider à la place de l'auteur. |
| D007 | Les récits et les groupements sont standardisés (catalogues). | |
| D008 | Deux réseaux de référence publics, connus et assez récents, puis un réseau personnel en vitrine. | Être jugé sur des réseaux que le domaine connaît. |
| D009 | But : vitrine, puis article. Projet de long terme, visant à devenir une référence du neuromorphique. | |
| D010 | Réutiliser l'open source existant plutôt que tout recoder. | |
| D011 | README et mise en place très soignés. | La première impression décide de l'adoption. |

## Décisions à confirmer (3 décembre 2026)

| N° | Décision | Raison | Confirmée |
|---|---|---|---|
| D012 | Licence MIT. Dépendances directes sous licence permissive seulement. Ce qui est sous GPL (code de référence du microcircuit, NEST) reste hors du paquet, dans `references/`. | Ne rien imposer aux utilisateurs ; rester compatible avec l'industrie. | [ ] |
| D013 | Réseau de référence 1 : réseau récurrent entraîné sur Spiking Heidelberg Digits (Cramer et al. 2022), pour `train`. Réseau de référence 2 : microcircuit cortical de Potjans et Diesmann (2014), pour `circuit`. | Les deux sont des références reconnues, publiques, avec données ou code disponibles. | [ ] |
| D014 | Chaîne de rendu sans navigateur : SVG écrit en Python, pixels par resvg, vidéo par ffmpeg. Format : MP4, H.264, yuv420p, 1920 x 1080, 30 images par seconde. | Déterminisme, installation légère, lecture partout. | [ ] |
| D015 | `tonic` est écarté (GPL-3.0). Les fichiers SHD sont lus directement avec h5py. | Cohérence avec D012. | [ ] |
| D016 | Le modèle de données interne est un sur-ensemble de NIR : une projection porte une nature (additive, modulatrice, plastique). L'adaptateur NIR ne produit que de l'additif. | NIR n'a pas de primitive pour une connexion modulée ; il en faut une pour expliquer certains circuits. | [ ] |
| D017 | Extensions de notation : projection modulatrice (trait violet, losange ouvert, posé sur la projection modulée) ; activité (niveau de remplissage du nœud, perles le long des arêtes). Les tirets ne sont jamais animés. | Un tiret signifie déjà « probabiliste » : l'animer lui donnerait deux sens. | [ ] |
| D018 | Deux régimes, « illustration » et « preuve ». Un groupement tiré de l'activité montrée ne peut pas fonder une preuve, sauf s'il a été fixé avant de voir les résultats. Les groupes issus d'un clustering ne sont jamais une preuve. | Éviter l'analyse circulaire (Kriegeskorte et al. 2009). | [ ] |
| D019 | Python 3.11 au minimum. Le noyau ne dépend que de NumPy ; vidéo, NIR et entraînement sont des options d'installation. | Lire le code, dessiner et tester sans installation lourde. | [ ] |
| D020 | Les modules sont découverts par points d'entrée Python (`neurovisnn.modules`). | Un module tiers s'installe sans toucher au noyau. | [ ] |
| D021 | Disposition `flow` : les populations qui se bouclent partagent une colonne ; le reste est rangé de l'entrée vers la sortie. | Les boucles se lisent verticalement, le trajet du signal horizontalement. | [ ] |
| D022 | La police DejaVu Sans est embarquée dans le paquet. | Même texte sur toutes les machines. | [ ] |
| D023 | Les grandeurs du module `train` ne sont pas réécrites de mémoire : elles seront portées depuis neurovis3d avec leurs définitions et leurs tests. D'ici là le module est déclaré « planned » et ne calcule rien. | Règle C9 de la charte. | [ ] |
| D024 | Le dépôt reste privé jusqu'au palier 5 (recommandation). | Publier quand les deux réseaux de référence tournent. | [ ] |

## Décisions à confirmer (4 décembre 2026)

| N° | Décision | Raison | Confirmée |
|---|---|---|---|
| D025 | Un graphe NIR imbriqué est aplati à la lecture : ses nœuds prennent le nom `<graphe>.<nœud>` et ses propres nœuds `Input` et `Output` sont traversés comme des fils, sans devenir des dispositifs. Une arête vers ou depuis un graphe imbriqué rejoint tous ses `Input` ou tous ses `Output`. | C'est la convention de nommage des graphes plats exportés par snnTorch (`lif1.lif`, `lif1.w_rec` dans les fichiers de l'article NIR) : le même réseau donne le même schéma, imbriqué ou non. Une arête NIR ne désigne pas de port. Option écartée : dessiner le bloc comme un cadre englobant, qui demande un élément de notation absent de Senk et al. (2022). | [ ] |
| D026 | Port des trois indicateurs du module `train` depuis neurovis3d (commit `8a1048f`), avec quatre écarts assumés. (1) Les essais ne sont jamais fusionnés : neurovis3d réduit un lot par un OU logique, ce qui masque des neurones morts (son oracle O1 rapporte 0 mort sur 6 à lot de 4). (2) Seul le taux de neurones morts sur un ensemble d'évaluation entier est porté ; la variante à fenêtre glissante dépend de l'horizon (décision D018 de neurovis3d). (3) Le seuil `tau_dead` est une fraction de pas de temps, sans unité, et non des « Hz normalisés ». (4) Une trace de normes de gradient contenant une valeur négative, infinie ou NaN est refusée ; neurovis3d renverrait une pente NaN classée « stable ». Le cas T = 2 ou 3 (corde entre les deux derniers points, fenêtre rapportée d'un seul point) est porté tel quel. Les références citées sont la charte de neurovis3d, pas les articles qu'elle donne comme ancrages. | Les définitions ne sont pas réécrites de mémoire (D023) ; chaque écart est un choix de recherche, écrit ici et dans l'en-tête de `indicators.py`. À lot de 1 le port et neurovis3d donnent les mêmes nombres, ce que vérifie `tests/fixtures/train_reference/`. Les ancrages bibliographiques sont marqués « à re-vérifier » dans la charte de neurovis3d. | [ ] |

## Notes techniques

| N° | Constat | Conséquence |
|---|---|---|
| T001 | Un fichier nommé `types.py` dans un paquet masque le module standard `types` quand un script est lancé depuis ce dossier. | Le vocabulaire vit dans `core/vocab.py`. |
| T002 | Avec trois populations ou plus dans une colonne, une arête droite traverse les nœuds intermédiaires. | Les arêtes se courbent davantage jusqu'à dégager les nœuds ; les nœuds rétrécissent quand ils sont proches. |
| T003 | Une étiquette placée sous un nœud est traversée par les arêtes verticales. | L'étiquette est placée du côté qui couvre le moins d'arêtes. |
| T004 | L'identité des images entre Linux et Windows n'a pas été vérifiée. **Vérifiée le 4 décembre 2026 : identique.** Sous Windows 11 (x86_64), `neurovisnn doctor` donne « legend raster sha256 » = `1b069c87bc564158e2d8f44f840b77893ca3ac40bac534655e7b28a0091d4cc6`, la valeur relevée sous Linux par Axel, avec Python 3.11.15, 3.12.10, 3.13.5 (versions de `constraints/tested.txt`) et 3.14.2 (numpy 2.5.5, hors contraintes). Les 180 images de la démonstration ont la même empreinte dans les quatre environnements Windows ; cette empreinte-là n'a pas été comparée à Linux. | `neurovisnn doctor` affiche une empreinte à comparer ; critère de sortie du palier 0. Intégration continue du 4 décembre 2026 (commit `d68a976`) : même empreinte de légende et même empreinte des 180 images de la démonstration sur Linux x86_64, Windows x86_64 et macOS arm64, avec Python 3.11 et 3.13. |
| T005 | Les enregistrements SHD ne tiennent pas tous dans 1 s : 275 sur 8 156 (entraînement) et 22 sur 2 264 (test) ont des impulsions après 1 s, jusqu'à 1,37 s (fichiers téléchargés le 4 décembre 2026). Les temps sont stockés en float16. | Avec la fenêtre par défaut de `read_shd` (`duration_ms=1000`), 0,017 % des impulsions d'entraînement et 0,004 % des impulsions de test sont écartées. Le choix de la fenêtre est à fixer et à écrire au palier 2. |
| T006 | La notation a été comparée à la figure 8 de Senk et al. (2022) le 4 décembre 2026. Formes, cadres, traits et pointes sont conformes. Écarts : pas d'arête bidirectionnelle dans le modèle de données ; annotations non dessinées sur le schéma ; cadre double non proposé. | La légende reprend les termes de l'article, montre la directionnalité et liste les symboles d'annotation. Son empreinte change : `neurovisnn doctor` donne désormais `f6da56f40eb9a4524700079264a8f23375a77322153231171725664c9f767a18` (Windows 11, Python 3.14.2), valeur qui remplace celle de T004 pour les comparaisons à venir. Intégration continue du 4 décembre 2026 (commit `b95facb`) : même empreinte de légende sur Linux, Windows et macOS, avec Python 3.11 et 3.13 ; l'empreinte des 180 images de la démonstration y est aussi identique (`4060a107f6fe33686448932f8f03356c57c60f284b9e69096247316e04cf2569`). |
| T007 | Les graphes évalués dans l'article NIR (Pedersen et al. 2024) sont publiés dans le dépôt `neuromorphs/NIR`, dossier `paper/`, sous licence BSD-3-Clause (commit `99b89dfe914bb773b9ca7ae695f1e28d7bf8539a`, lu le 4 décembre 2026) : un neurone LIF, un réseau convolutif, un réseau récurrent en deux variantes (38 et 40 neurones cachés). Les deux versions imbriquées du réseau récurrent (`paper/03_rnn/extras/`) sont refusées par `nir.read` avec `nir` 1.0.8 : le graphe interne a des arêtes vers un nœud `lif` alors que le nœud est enregistré sous le nom `lif1`. | Les quatre fichiers lisibles sont copiés tels quels dans `tests/fixtures/nir_paper/` avec leur licence et leurs empreintes SHA-256. Les graphes imbriqués sont testés sur un graphe construit dans le test à partir du fichier plat. Les tailles attendues des tests viennent du texte de l'article, pas de la sortie de l'adaptateur. |
| T008 | Les indicateurs portés ont été comparés aux fonctions de neurovis3d (commit `8a1048f`, torch 2.15.0 CPU, Python 3.13.5) sur 6 trains d'impulsions et 60 traces de normes à graine fixée, à un échantillon par image. Masques de neurones morts, taux, traces de parcimonie, alertes, fenêtres, régimes et nombres de valeurs sous le plancher sont identiques ; l'écart maximal de pente mesuré sur les 60 traces est de 1,1e-16 (Windows 11, Python 3.14.2, numpy 2.5.5). | Les valeurs de neurovis3d sont enregistrées dans `tests/fixtures/train_reference/reference.json`, avec le script qui les produit. Cette comparaison montre que les deux codes s'accordent, pas que la définition est juste : ce rôle revient aux oracles. |

## Questions ouvertes

- Faut-il ajouter l'arête bidirectionnelle au modèle de données (un champ sur `Projection`) ? Pour l'instant elle n'est que dans la légende.

- Le nom `neurovisnn` est libre sur PyPI (vérifié le 3 décembre 2026) : le réserver dès maintenant ?
- Que devient neurovis3d : archivé avec un renvoi vers Neurovisnn, ou maintenu jusqu'au portage du module `train` ?
- Où publier les sorties de simulation du microcircuit (dépôt de données avec DOI) ?
