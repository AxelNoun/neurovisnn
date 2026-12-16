# Essai de reproduction par une personne extérieure

Protocole du critère de sortie du palier 2, écrit le 16 décembre 2026, **avant tout essai**. Il ne change pas après un essai ; une correction donne une nouvelle version datée et un nouvel essai.

## Qui

Une personne qui n'a ni écrit ni relu ce dépôt, et qui sait lancer une commande dans un terminal. Un agent automatique ou un second compte d'Axel ne compte pas.

Le dépôt est privé : Axel donne à cette personne un accès en lecture, ou l'essai attend la publication.

## Quoi

Vidéo demandée : l'entraînement de la graine 0 du réseau de référence 1 (récit R5). Elle se rend sans réentraînement et sans télécharger de données (D040).

1. Cloner le dépôt et l'installer en suivant le README.
2. Lancer `python references/shd/make_training_video.py --seed 0`.
3. Relever la dernière ligne affichée, `600 frames, sha256 of frames: ...`.

Aucune aide orale ou écrite pendant l'essai. Une question posée est notée, avec l'heure ; y répondre met fin à l'essai.

## Critère

Rempli si les trois conditions sont réunies :

1. les étapes 1 et 2 aboutissent sans aide et sans modifier le code ;
2. la sortie contient `audit: series recounted from the spike fractions, pass` ;
3. l'empreinte des images est `166c295cb44303d03f02d3ed2e91db93f381016400856b015bb3d39169b6284d`, celle de `references/shd/video/seed_0_training/numbers.json`.

Sinon le critère n'est pas rempli, et le résultat est publié tel quel avec sa cause. L'empreinte du fichier MP4 est relevée sans faire partie du critère : elle dépend de la version de ffmpeg.

## À relever

Date, commit (`git rev-parse HEAD`), système, processeur, version de Python, sortie de `neurovisnn doctor`, durée totale, questions, erreurs, `numbers.json` produit. Le nom de la personne n'est écrit qu'avec son accord.

## État

- Répétition interne du 16 décembre 2026, qui ne compte pas comme essai : copie propre du commit `5a0c97e`, Windows 11, Python 3.14.2, environnement déjà installé. Audit réussi, empreinte attendue, 70 s de rendu. L'installation n'a pas été refaite ce jour-là ; elle l'avait été le 15 décembre (T031).
- Essai extérieur : pas encore fait.

## Message à envoyer

> Bonjour,
>
> Je cherche une personne extérieure au projet pour vérifier que mon logiciel Neurovisnn se reproduit à partir de son seul dépôt. Il faut un ordinateur avec Python 3.11 ou plus récent et git.
>
> Il s'agit de cloner le dépôt, de suivre le README pour l'installer, puis de lancer une commande qui rend une vidéo. Je ne pourrai pas vous aider pendant l'essai : ce qui bloque est justement ce que je cherche à savoir. Je vous demanderai ensuite votre système, la durée, la sortie affichée et les endroits où le texte n'était pas clair.
>
> Votre nom ne sera cité qu'avec votre accord.
>
> Merci,
> Axel
