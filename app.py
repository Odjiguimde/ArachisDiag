# -*- coding: utf-8 -*-
"""
ArachisDiag Web — diagnostic des maladies foliaires de l'arachide par CNN.
Application Streamlit légère : l'inférence est 100 % locale (aucune donnée envoyée).

Fonctionnement :
  1. Déposez un modèle .keras ou .h5 dans le dossier models/ (best_model_B.keras
     de l'expérience E3, ou le champion A du carnet 04).
  2. `streamlit run app.py`
  3. Importez ou photographiez une feuille ; l'application affiche la prédiction,
     les confiances et la fiche conseil correspondante.

Le prétraitement réplique exactement le pipeline d'entraînement :
  image RGB -> redimensionnement (taille d'entrée du modèle) -> float32
  -> keras.applications.resnet50.preprocess_input (BGR + soustraction des moyennes).
"""
import json
import re
import time
from datetime import datetime
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image
from tensorflow.keras.applications.resnet50 import preprocess_input

# ---------------------------------------------------------------- constantes
BASE = Path(__file__).resolve().parent
MODELES_DIR = BASE / "models"
EXEMPLES_DIR = BASE / "exemples"
SEUIL_DEFAUT = 0.50          # seuil de rejet : sous cette confiance -> "non concluante"
MODELE_DEMO = "model_demo.keras"   # nom du modèle de démonstration livré

with open(BASE / "labels.json", encoding="utf-8") as f:
    LABELS = json.load(f)
with open(BASE / "fiches.json", encoding="utf-8") as f:
    FICHES = json.load(f)
DISCLAIMER = FICHES.get("disclaimer", "")

st.set_page_config(page_title="ArachisDiag", page_icon="🌿", layout="wide")


# ---------------------------------------------------------------- modèle
def decouvrir_modeles():
    if not MODELES_DIR.exists():
        return []
    return sorted([*MODELES_DIR.glob("*.keras"), *MODELES_DIR.glob("*.h5")])


@st.cache_resource(show_spinner="Chargement du modèle…")
def charger_modele(chemin_str: str):
    return tf.keras.models.load_model(chemin_str, compile=False)


def taxonomie(modele) -> str | None:
    """5 sorties -> taxonomie B ; 6 sorties -> taxonomie A."""
    n = int(modele.output_shape[-1])
    return "B" if n == 5 else ("A" if n == 6 else None)


# ---------------------------------------------------------------- prétraitement + prédiction
def pretraiter(image_pil: Image.Image, taille: int) -> np.ndarray:
    """Réplique exacte du pipeline d'entraînement (voir docstring du module)."""
    img = image_pil.convert("RGB")
    if img.size != (taille, taille):
        img = img.resize((taille, taille), Image.Resampling.BILINEAR)
    x = np.array(img, dtype=np.float32)[np.newaxis, ...]
    return preprocess_input(x)


def predire(modele, image_pil: Image.Image):
    taille = int(modele.input_shape[1])
    x = pretraiter(image_pil, taille)
    t0 = time.perf_counter()
    probs = modele.predict(x, verbose=0)[0]
    duree = (time.perf_counter() - t0) * 1000.0
    return probs, duree


# ---------------------------------------------------------------- fiches
def fiche_de(classe_canonique: str):
    return FICHES["fiches"].get(classe_canonique.upper())


def corps_de_fiche(fiche: dict):
    """Contenu d'une fiche, rendu dans le conteneur fourni par l'appelant."""
    st.markdown(f"**Agent :** {fiche['agent']}")
    st.markdown(fiche["resume"])
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Symptômes typiques**")
        st.markdown("\n".join(f"- {s}" for s in fiche["symptomes"]))
    with c2:
        st.markdown("**Conditions favorables**")
        st.markdown("\n".join(f"- {s}" for s in fiche["conditions"]))
    st.markdown("**Conduite recommandée**")
    st.markdown("\n".join(f"- {s}" for s in fiche["lutte"]))
    st.info(fiche["note"])


def afficher_fiche(classe_canonique: str):
    """Fiche dans un extenseur autonome (cas concluant)."""
    fiche = fiche_de(classe_canonique)
    if not fiche:
        return
    with st.expander(f"🩺 Fiche conseil — {fiche['titre']}"):
        corps_de_fiche(fiche)


def afficher_fiche_simple(classe_canonique: str):
    """Fiche en corps de page (utilisé sous un extenseur parent : pas d'imbrication)."""
    fiche = fiche_de(classe_canonique)
    if not fiche:
        return
    st.markdown(f"**🩺 {fiche['titre']}** — {fiche['agent']}")
    corps_de_fiche(fiche)


# ---------------------------------------------------------------- interface
st.title("🌿 ArachisDiag — maladies foliaires de l'arachide")
st.caption("Diagnostic par CNN · inférence locale · Projet de fin d'études — Monique Sène, "
           "Aminata Mbengue, Oumaro Titans Djiguimdé")

modeles = decouvrir_modeles()

# ------------------------------- pas de modèle : écran d'installation
if not modeles:
    st.warning("Aucun modèle trouvé dans le dossier `models/`. "
               "Copiez votre fichier de modèle entraîné pour activer le diagnostic.")
    st.code(
        "arachisdiag_streamlit/\n"
        "├── app.py\n"
        "├── models/          <- placez ici best_model_B.keras (E3) ou le champion A\n"
        "├── exemples/         <- 7 photos de test\n"
        "├── labels.json       <- noms des classes (A : 6 classes / B : 5 classes)\n"
        "└── fiches.json       <- fiches conseils par maladie",
        language=None)
    st.markdown(
        "**Exemple** : copiez `best_model_B.keras` (notebook 06, expérience E3) "
        "ou le champion du notebook 04 dans le dossier `models/`, puis rechargez la page. "
        "Le modèle livré `model_demo.keras` ne sert qu'à découvrir l'interface : "
        "ses prédictions sont aléatoires et sans signification.")
    st.stop()

# ------------------------------- barre latérale
with st.sidebar:
    st.header("⚙️ Configuration")

    if len(modeles) == 1:
        chemin_modele = modeles[0]
    else:
        noms = [m.name for m in modeles]
        choix = st.radio("Modèle", noms, index=noms.index(MODELE_DEMO)
                         if MODELE_DEMO in noms else 0)
        chemin_modele = MODELES_DIR / choix

    modele = charger_modele(str(chemin_modele))
    taxo = taxonomie(modele)
    classes = LABELS[taxo]["classes"] if taxo else None

    if chemin_modele.name == MODELE_DEMO:
        st.error("⚠️ **Modèle de démonstration** — ses prédictions sont aléatoires "
                 "et sans signification. Déposez votre vrai modèle "
                 "`best_model_B.keras` dans le dossier `models/` puis "
                 "rechargez la page.")

    seuil = st.slider("Seuil de confiance (rejet)", min_value=0.30,
                      max_value=0.90, value=SEUIL_DEFAUT, step=0.05,
                      help="Sous ce niveau, l'analyse est déclarée non concluante "
                           "et aucune maladie n'est annoncée.")

    with st.expander("ℹ️ Modèle chargé"):
        st.markdown(f"- fichier : `{chemin_modele.name}`")
        st.markdown(f"- référentiel : {LABELS[taxo]['version'] if taxo else 'inconnu'}")
        st.markdown(f"- entrée : {modele.input_shape[1]} × {modele.input_shape[2]} px, "
                    "prétraitement ResNet50")
        st.markdown(f"- paramètres : {modele.count_params():,}".replace(",", " "))
        st.markdown(f"- classes : {len(classes) if classes else 'inconnues'} "
                    "(*(ordre = ordre d'entraînement*)")

    with st.expander("👥 À propos"):
        st.markdown(
            "Classifieur CNN de maladies foliaires de l'arachide entraîné sur des "
            "jeux publics, avec protocole d'évaluation contrôlé (partitionnement "
            "anti-fuite, test scellé). Consultez le mémoire pour les détails.")
    if st.button("🗑️ Effacer l'historique de session"):
        st.session_state.historique = []
        st.toast("Historique effacé.")

    st.caption(DISCLAIMER)

if classes is None:
    st.error(f"Le modèle produit {int(modele.output_shape[-1])} sorties : "
             "ni 5 (jeu B) ni 6 (jeu A). Vérifiez le modèle ou ajustez labels.json.")
    st.stop()

noms_affichage = [c["affichage"] for c in classes]
canoniques = [c["canonical"] for c in classes]

# ------------------------------- sélection d'image
tab_photo, tab_import, tab_ex = st.tabs(
    ["📷 Photographier", "⬆️ Importer une image", "🖼️ Exemples"])

image_pil, nom_fichier = None, None

with tab_photo:
    cam = st.camera_input("Prendre une photo de la feuille")
    if cam is not None:
        image_pil = Image.open(BytesIO(cam.getvalue()))
        nom_fichier = cam.name

with tab_import:
    up = st.file_uploader("Choisir une photo (JPG, PNG, WebP)",
                          type=["jpg", "jpeg", "png", "webp"])
    if up is not None:
        image_pil = Image.open(BytesIO(up.getvalue()))
        nom_fichier = up.name

with tab_ex:
    exemples = sorted(EXEMPLES_DIR.glob("*.jpg")) if EXEMPLES_DIR.exists() else []
    if not exemples:
        st.info("Aucun exemple disponible.")
    else:
        infos = {
            "alternaria.jpg": "Alternariose (jeu B)",
            "healthy.jpg": "Feuille saine (jeu B)",
            "leaf_spot.jpg": "Taches foliaires (jeu B)",
            "rosette.jpg": "Rosette (jeu B)",
            "rust.jpg": "Rouille (jeu B)",
            "early_rust_A.jpg": "Rouille précoce (jeu A)",
            "late_leaf_spot_A.jpg": "Tache tardive (jeu A)",
        }
        cols = st.columns(min(4, len(exemples)))
        for i, chemin in enumerate(exemples):
            with cols[i % len(cols)]:
                st.image(str(chemin), width="stretch")
                if st.button(f"Analyser — {infos.get(chemin.name, chemin.stem)}",
                             key=f"ex_{chemin.name}", width="stretch"):
                    st.session_state.exemple = str(chemin)

if image_pil is None and "exemple" in st.session_state:
    chemin_ex = Path(st.session_state.exemple)
    if chemin_ex.exists():
        image_pil = Image.open(chemin_ex)
        nom_fichier = chemin_ex.name

# ------------------------------- analyse
st.divider()

if image_pil is None:
    st.markdown(
        "**Prenez ou importez une photo de feuille d'arachide pour lancer l'analyse.** "
        "Cadrez une seule feuille, plane, bien éclairée, occupant l'essentiel de l'image — "
        "idéalement la face symptomatique (les pustules de rouille sont sous la feuille).")
    st.stop()

col_img, col_res = st.columns([1, 2], gap="large")

with col_img:
    st.image(image_pil, caption=nom_fichier, width="stretch")
    st.caption("Photo analysée localement — aucune donnée n'est envoyée en ligne.")

with col_res:
    probs, duree = predire(modele, image_pil)
    ordre = np.argsort(probs)[::-1]
    top1, conf1 = ordre[0], probs[ordre[0]]

    # verdict
    if conf1 < seuil:
        st.warning(
            f"🔎 **Analyse non concluante** — confiance maximale "
            f"{conf1:.0%} < seuil {seuil:.0%}.\n\n"
            "La photo ne permet pas un diagnostic fiable : lumière insuffisante, "
            "feuille floue, cadrage trop large ou symptôme absent du référentiel. "
            "**Reprenez la photo** (plan rapproché, lumière naturelle, feuille nette) "
            "ou consultez un conseiller agricole.")
        st.progress(min(float(conf1), 1.0), text=f"Confiance max : {conf1:.1%}")
        st.caption("Les trois hypothèses les plus vraisemblables, à titre indicatif :")
    else:
        st.success(
            f"✅ **Diagnostic : {noms_affichage[top1]}** — confiance {conf1:.1%}")
        st.progress(min(float(conf1), 1.0), text=f"Confiance : {conf1:.1%}")

    # podium top-3
    st.markdown(f"**Hypothèses les plus vraisemblables** "
                f"(les deux premières totalisent {probs[ordre[:2]].sum():.0%}) :")
    for idx in ordre[:3]:
        row = st.columns([0.45, 0.55])
        with row[0]:
            st.markdown(noms_affichage[idx])
        with row[1]:
            st.progress(min(float(probs[idx]), 1.0),
                         text=f"{probs[idx]:.1%}")

    st.caption(f"Inférence : {duree:.0f} ms · seuil de rejet {seuil:.0%} · "
               f"téléchargement du fichier : « {nom_fichier} »")

# répartition complète
with st.expander("📊 Répartition complète des probabilités (softmax)"):
    # étiquettes raccourcies (parenthèses retirées) pour éviter la troncature
    # par des points de suspension sur l'axe du graphique
    def _court(nom: str) -> str:
        return re.sub(r"\s*\([^)]*\)", "", nom)
    serie = pd.Series({_court(noms_affichage[i]): float(probs[i])
                       for i in range(len(probs))})
    st.bar_chart(serie, horizontal=True, height=260)

# fiche conseil
if conf1 >= seuil:
    afficher_fiche(canoniques[top1])
else:
    with st.expander("Fiches des deux hypothèses principales (indicatif)"):
        for idx in ordre[:2]:
            st.markdown(f"**{noms_affichage[idx]}** ({probs[idx]:.0%})")
            afficher_fiche_simple(canoniques[idx])
            st.divider()

# ------------------------------- historique de session
st.session_state.setdefault("historique", [])
verdict = (noms_affichage[top1], f"{conf1:.0%}") if conf1 >= seuil else \
          ("non concluante", f"{conf1:.0%}")
st.session_state.historique.insert(0, {
    "Heure": datetime.now().strftime("%H:%M:%S"),
    "Image": nom_fichier or "photo",
    "Prédiction": verdict[0],
    "Confiance": verdict[1],
})
with st.expander(f"🧾 Historique de la session ({len(st.session_state.historique)} analyse(s))"):
    st.dataframe(pd.DataFrame(st.session_state.historique), width="stretch")

st.markdown("---")
st.caption("ArachisDiag Web · prototype de démonstration — outil d'aide à la décision, "
           "il ne remplace ni un technicien agricole ni un laboratoire. "
           "Modèle : " + (LABELS[taxo]["version"] if taxo else "inconnu") + ".")
