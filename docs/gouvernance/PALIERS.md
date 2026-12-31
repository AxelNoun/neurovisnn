# Paliers

Un palier est terminé quand ses critères de sortie sont remplis. La version publique, en anglais, est `docs/roadmap.md` ; les deux doivent rester d'accord.

## Palier 0. Fondations (en cours)

Livré dans le squelette de départ :

- [x] modèle de données et validation
- [x] notation et légende générée
- [x] disposition `flow`, dessin SVG statique et animé
- [x] chaîne vidéo sans navigateur, images fixes, fichier des chiffres
- [x] audit par recomptage indépendant
- [x] fichier de scène et règle illustration / preuve
- [x] contrat de module et découverte par points d'entrée
- [x] ligne de commande, démonstration synthétique, exemples
- [x] tests, intégration continue (Linux, Windows, macOS), scripts d'installation

Critères de sortie restants :

- [x] `scripts\bootstrap.ps1` passe sur la machine d'Axel (Windows) : 4 décembre 2026, sans correction
- [x] l'intégration continue est verte sur les trois systèmes : 4 décembre 2026, commit `d68a976`, huit travaux, sans correction
- [x] l'empreinte de `neurovisnn doctor` est comparée entre Linux et Windows, et le résultat noté dans `DECISIONS.md` (T004) : identique
- [x] `references/shd/fetch_shd.py` a été lancé une fois : 4 décembre 2026, sans correction, sommes MD5 conformes
- [x] la charte est relue (16 décembre 2026) ; les décisions D012 à D024 sont confirmées ou renversées : confirmées, 15 décembre 2026
- [x] premier commit, dépôt GitHub créé : 4 décembre 2026, dépôt privé `AxelNoun/neurovisnn`

## Palier 1. NIR et notation

- les trois graphes d'exemple de l'article NIR comme tests de conformité de l'adaptateur (fait le 4 décembre 2026)
- graphes NIR imbriqués (fait le 4 décembre 2026)
- données NIRData événementielles (fait le 8 décembre 2026 : chaque événement va à son pas de temps, les événements hors fenêtre ou confondus dans un pas sont comptés et signalés, D031 ; les événements à valeur ne sont pas lus)
- chaque élément de la notation comparé à la figure 8 de Senk et al. (2022) ; page `docs/notation.md` corrigée (fait le 4 décembre 2026)
- annotations d'arêtes dessinées sur le schéma (fait le 8 décembre 2026 : concept au-dessus, paramétrisation au-dessous, en texte simple, D032 ; images regardées)

Critère de sortie : `neurovisnn inspect` donne un schéma correct pour les trois graphes, sans réglage manuel. Constaté le 4 décembre 2026 sur les quatre fichiers (le réseau récurrent existe en deux variantes) : schémas regardés, ordre des populations et boucle récurrente conformes à l'article.

## Palier 2. Réseau de référence 1 et première vidéo

- script d'entraînement du réseau récurrent sur SHD, dans `references/shd` (écrit et lancé avec une graine le 5 décembre 2026 : 69,0 % en test, l'article donne 71,4 ± 1,9 % sur 10 exécutions ; les dix graines sont terminées le 10 décembre 2026 : moyenne 69,29 %, écart-type 1,98 point, dans la fourchette fixée d'avance par D027, 2,11 points sous l'article ; voir T016)
- module `train` : les trois indicateurs portés depuis neurovis3d, chacun avec son oracle (fait le 4 décembre 2026)
- première vidéo sur données réelles, avec son fichier de chiffres (fait le 5 décembre 2026 : taux moyens sur 20 enregistrements de test ; les indicateurs du module `train` sont dans le fichier de chiffres, pas dessinés)
- récit R5 (au fil de l'entraînement) (fait le 8 décembre 2026 pour les exactitudes et le taux de neurones morts, sur la graine 0 ; commande `neurovisnn render-training` depuis le 10 décembre 2026 ; la parcimonie par pas de temps et les sondes de gradient peuvent être enregistrées pendant l'entraînement depuis le 11 décembre 2026, option `--probes` de `train_srnn.py`, D037 ; le dessin des courbes est fait depuis le 12 décembre 2026, D038 ; graine 8 réentraînée avec l'option, finie le 13 décembre 2026, critère de D037 satisfait ; vidéo rendue sur ses 200 époques et regardée le 15 décembre 2026, T030 ; une seule graine)

Critère de sortie : une personne extérieure reproduit la vidéo à partir du dépôt en suivant le README. Essai sur un clone neuf le 15 décembre 2026 (T031) : l'installation et les tests passent ; les vidéos d'entraînement des graines 0 et 8 sont reproduites à l'empreinte près, leurs réseaux exportés étant versionnés depuis ce jour (D040) ; la première vidéo (`make_video.py`) demande encore un fichier écrit après entraînement (6 à 9 h). Pas encore essayé par une personne extérieure ; protocole et critère écrits d'avance le 16 décembre 2026 dans `ESSAI_EXTERIEUR.md`.

## Palier 3. Propositions et questions

- trois variantes par rendu, avec ce que chacune montre et cache (fait : `flow`, `motif` le 15 décembre 2026, D043, `anatomy` le 16 décembre 2026, D049)
- trois suggestions par variante, appliquées comme retouches du fichier de scène (application faite le 15 décembre 2026, D042 : la commande écrit un nouveau fichier de scène et ne touche pas à celui qu'on lui donne ; les trois variantes ont chacune leurs trois suggestions)
- les cinq questions standard, posées seulement quand la réponse change le sens (fait le 15 décembre 2026, D045 : `neurovisnn scene` pose celles que le fichier laisse ouvertes ; liste validée par Axel le même jour)
- plusieurs conditions côte à côte (récits R2 et R3) (fait le 10 décembre 2026, D034 : panneaux côte à côte, une horloge et une échelle communes, audit par condition ; essayé sur des pointes fabriquées à réponse connue et sur la démonstration synthétique ; essayé avec deux conditions sur le réseau de référence 1 le 15 décembre 2026, chiffres anglais et allemands, D041, T033 ; R3 essayé le même jour sur ce réseau, récurrence coupée puis taux moyen rétabli, D047, T034, dix graines T036 ; la variabilité entre essais est montrée par un intervalle de la moyenne à 95 %, D035, sans test entre conditions)

## Palier 4. Réseau de référence 2

- microcircuit cortical simulé hors paquet (`references/pd14`) (fait le 16 décembre 2026, D051, T038 : pleine échelle, deux conditions, une graine ; critère écrit avant la simulation, non rempli : L2/3e à +22 %, surtout à cause de l'arrondi des probabilités publiées)
- disposition `anatomy` (faite le 16 décembre 2026, D049 ; essayée le même jour sur l'activité simulée, T039)
- entrée synaptique recalculée, à la place de l'approximation actuelle (faite le 16 décembre 2026, D054, T040 : synapses exponentielles déclarées par le réseau, comparée à NEST ; l'approximation reste pour les réseaux qui ne déclarent rien)
- récit R4, une route du circuit à la fois (fait le 22 décembre 2026, D057 : routes nommées dans la scène, montrées l'une après l'autre ; essayé sur la démonstration et sur le microcircuit simulé, illustration)
- adaptateurs Neo et NWB (écrits le 15 décembre 2026, D048 ; testés sur des fichiers fabriqués avec Neo et PyNWB, puis sur trois jeux de données publiés le 16 décembre 2026, D050, T037)

## Palier 5. Publication

- site de documentation, galerie (construits le 27 décembre 2026, D060, T043 : Sphinx, `docs/conf.py` ; la galerie montre les sept rendus du jeu comparé entre systèmes, `scripts/make_gallery.py` ; pas en ligne : le flux `docs.yml` ne publie sur GitHub Pages que si le dépôt est public, et il n'a encore jamais tourné sur GitHub)
- publication sur PyPI (préparée le 27 décembre 2026, D061, T044 : flux `release.yml`, description aux liens absolus, procédure dans `PUBLICATION.md` ; rien n'est publié : il manque le compte PyPI d'Axel, la facturation GitHub et l'ouverture du dépôt)
- page interactive (faite le 22 décembre 2026, D058 : `page.html`, les images SVG de la vidéo dans un seul fichier, avec une ligne de temps ; les cinq récits)
- énoncé de reproductibilité entre systèmes (écrit le 22 décembre 2026, `docs/reproducibility.md`, T041 : SVG, images PNG et chiffres identiques sur Linux, Windows et macOS, comparés à chaque push par `scripts/compare_renders.py` sur les cinq récits et les trois dispositions, rendus par `scripts/render_check_set.py` ; le fichier MP4 dépend du ffmpeg de chaque système et n'entre pas dans l'énoncé)

## Palier 6. Réseau de référence 3 et article

- troisième réseau de référence (fait le 27 décembre 2026, D063, T046 : `references/order`, petit réseau d'Axel sur données synthétiques ; 83,5 % en moyenne sur dix graines pour un plafond de 85 %)
- article : la méthode et les trois cas d'usage (premier jet le 28 décembre 2026, deuxième le 31, D064 : `paper/article.md`, écrit par `paper/build.py` ; ni relu par Axel, ni soumis)
- en toute dernière étape, une fois le reste réglé (décision d'Axel, 22 décembre 2026) : chercher pourquoi L2/3e répond deux à quatre fois trop fort au stimulus thalamique du microcircuit (T042), en commençant par trois autres réseaux à 120 Hz avec les paramètres des auteurs, soit environ 2 h de calcul (fait le 28 décembre 2026, D065, T048 : l'excès persiste, le tirage du réseau ne l'explique pas ; puis le code public actuel des auteurs, fait le 29 décembre 2026, D066, T049 : au-dessus de la figure lui aussi, notre script n'est pas à l'origine de l'excès ; puis le poids de L4e vers L2/3e non doublé, fait le 29 décembre 2026, D067, T050 : hypothèse écartée, l'écart apparaît au passage de L4e à L2/3e ; puis l'écart type de ce poids dans le code de 2014, D068, T051 : écarté aussi ; cause toujours inconnue) ; ne bloque aucun palier, mais ne pas écrire d'ici là que la figure 10 est reproduite
