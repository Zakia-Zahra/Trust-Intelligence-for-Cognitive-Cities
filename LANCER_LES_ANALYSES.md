# Lancer les analyses de révision dans Spyder (Anaconda)

## 1. Installer les deux paquets manquants (une seule fois)

Ouvrez **Anaconda Prompt** (menu Démarrer) et tapez :
```
conda install -c conda-forge py-xgboost networkx
```
Répondez `y` si on vous le demande. Si `conda` échoue, utilisez plutôt : `pip install xgboost networkx`

Fermez puis rouvrez **Spyder** pour qu'il voie les nouveaux paquets.

## 2. Préparer le dossier

1. Décompressez `trust_intelligence_code_revision.zip`, par exemple dans `F:\Zakia Book Chapters\3-FinTech\1-Trust_intelligence\Final\revision\`.
2. Dans ce dossier, créez un sous-dossier nommé exactement **`ieee`**.
3. Mettez-y les deux fichiers Kaggle IEEE-CIS : **`train_transaction.csv`** et **`train_identity.csv`** (https://www.kaggle.com/c/ieee-fraud-detection/data).

Le dossier doit ressembler à ceci :
```
revision\
   run_revision.py
   prepare_ieee.py
   fold_run.py
   revision_experiments.py
   ... (les autres .py)
   ieee\
      train_transaction.csv
      train_identity.csv
```

## 3. Lancer dans Spyder

1. Dans Spyder : **File > Open**, puis ouvrez **`run_revision.py`**. N'ouvrez que celui-là.
2. Appuyez sur **F5** (ou cliquez sur le triangle vert « Run file »).
3. Le déroulement s'affiche dans la console, de `[1/18]` à `[18/18]`. Comptez **1 à 3 heures**. Ne fermez pas Spyder et empêchez l'ordinateur de se mettre en veille.

**En cas d'interruption** (coupure, veille, erreur) : rappuyez sur F5. Les étapes terminées sont sautées automatiquement.

**Si une erreur s'affiche** : copiez-moi les dernières lignes de la console.

## 4. Ce qu'il faut me renvoyer

À la fin, la console affiche `All done`. Un nouveau dossier **`revision_outputs`** est apparu : faites un clic droit dessus, puis **Envoyer vers > Dossier compressé**, et envoyez-moi le `.zip`.

**Vérification :** au début du fichier `REVISION_RESULTS.txt`, le bloc `CHECK` doit redonner les valeurs du chapitre (en moyenne, XGBoost 0,538, stacking 0,554, TrustScore 0,555). Envoyez-le-moi dans tous les cas.

## Remarques

- **Mémoire** : la préparation des données charge environ 600 000 transactions. Il faut environ 8 Go de RAM. Fermez les autres programmes lourds.
- **Espace disque** : comptez environ 3 Go pour les fichiers intermédiaires (`.pkl`). Ne les supprimez pas avant que je vous aie confirmé que tout est intégré.
- Les réglages de vos scripts n'ont pas changé : les chiffres du chapitre sont reproduits à l'identique.
