# ArachisDiag Web — application Streamlit

Application légère de déploiement du classifieur CNN de maladies foliaires de
l'arachide (projet de fin d'études). L'inférence est **100 % locale** : aucune
image n'est envoyée en ligne, tout se passe sur votre machine.

## Installation (une fois)

```bash
cd arachisdiag_streamlit
python -m venv .venv
source .venv/bin/activate          # Windows : .venv\Scripts\activate
pip install -r requirements.txt
```

> Sous Windows, remplacez `tensorflow` par `tensorflow-cpu` dans
> `requirements.txt` si vous n'avez pas de carte GPU — le modèle de 24 Mo
> s'exécute très bien sur CPU (0,2 à 2 s par photo).

## Déposer votre modèle

Copiez votre modèle entraîné dans le dossier `models/` :

| Modèle | Origine | Classes | Test (scellé) |
|---|---|---|---|
| **best_model_B.keras** (recommandé) | notebook 06, E3-V2 | 5 (jeu B : ALTERNARIA, HEALTHY, LEAF SPOT, ROSETTE, RUST) | F1 macro **0,9913** |
| champion A (notebook 04) | expérience E1 | 6 (jeu A) | F1 macro **0,9919** |

Le modèle `model_demo.keras` livré ne sert qu'à découvrir l'interface :
**ses prédictions sont sans signification** — remplacez-le.

## Lancer l'application

```bash
streamlit run app.py
```

L'application s'ouvre dans le navigateur (http://localhost:8501). Photographiez
la feuille (webcam / mobile) ou importez une image, ou cliquez sur un exemple.

## Ce que fait l'application

1. **Prétraitement identique à l'entraînement** — l'image est convertie en RGB,
   redimensionnée à la taille d'entrée du modèle (lue dans le modèle : 224×224
   pour vos modèles) en interpolation bilinéaire, puis normalisée par
   `keras.applications.resnet50.preprocess_input` (BGR + soustraction des
   moyennes ImageNet). C'est le point critique : tout écart ici fausse la
   prédiction.
2. **Inférence locale** — softmax sur les classes ; la latence mesurée est
   affichée.
3. **Verdict avec seuil de rejet** — si la confiance maximale est inférieure au
   seuil (réglable, 50 % par défaut), l'analyse est déclarée *non concluante*
   et aucune maladie n'est annoncée — réflexion directe de la discipline
   d'évaluation du projet (E2 : hors du domaine, le modèle rabat tout sur
   « sain »).
4. **Fiche conseil** — pour chaque classe prédite, fiche agronomique en
   français : agent, symptômes, conditions favorables, conduite recommandée.
5. **Historique de session** — tableau des analyses de la session (effaçable).

La taxonomie est détectée automatiquement : 5 sorties → classes du jeu B,
6 sorties → classes du jeu A. Déposez les deux modèles dans `models/` et un
sélecteur apparaît dans la barre latérale.

## Structure du dossier

```
arachisdiag_streamlit/
├── app.py            l'application (~330 lignes, sans dépendance exotique)
├── labels.json       noms des classes, taxonomies A (6) et B (5)
├── fiches.json       9 fiches conseils (les 5 classes B + 4 classes A)
├── requirements.txt
├── models/
│   ├── LISEZMOI.txt  où déposer vos modèles
│   └── model_demo.keras  (démo uniquement — prédictions sans signification)
└── exemples/         7 photos de test (5 du jeu B, 2 du jeu A)
```

## Dépannage

- **Erreur au chargement du modèle** : si le `.keras` a été exporté avec une
  ancienne version de Keras (Kaggle TF 2.15), installez la même génération :
  `pip install "tensorflow==2.15.*"` puis relancez. Sinon, `tensorflow>=2.16`.
- **Lenteur CPU** : normale pour ResNet50 (~1-2 s/photo). Pour du temps réel,
  visez la version mobile (projet ArachisDiag Flutter + TFLite).
- **Aucun modèle trouvé** : vérifiez que le fichier est bien dans `models/`
  avec l'extension `.keras` ou `.h5`, puis rechargez la page.

## Avertissement

Outil d'aide à la décision issu d'un projet d'études ; il ne remplace ni un
technicien agricole ni un laboratoire. Pour tout traitement phytosanitaire,
seuls les produits homologués, aux doses autorisées, doivent être utilisés.

— Monique Sène · Aminata Mbengue · Oumaro Titans Djiguimdé
