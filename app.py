"""Application web : deviner le vainqueur d'une partie d'échecs avant qu'elle commence.

Projet final MLF110 — Groupe 10 : Aye Ehl Ahmed (23006) · Abdullah Bouka (26207)
Lancement : streamlit run app.py

Le modèle (pipeline scikit-learn enregistré par le notebook, section 9.6) est chargé ici.
Ses paramètres (moyennes et écarts-types de la standardisation, coefficients de la
régression logistique) sont transmis à l'interface `ui/index.html`, qui refait exactement
le même calcul dans le navigateur : les probabilités se mettent à jour instantanément.
"""
import json
from pathlib import Path

import joblib
import streamlit as st
import streamlit.components.v1 as components

DOSSIER = Path(__file__).parent

st.set_page_config(page_title="Pronostic Échecs · Qui va gagner ?", page_icon="♟️",
                   layout="wide", initial_sidebar_state="collapsed")

# Masque les éléments d'interface de Streamlit pour ne garder que la page du projet
st.markdown("""
<style>
  header[data-testid="stHeader"], [data-testid="stToolbar"], [data-testid="stSidebar"],
  [data-testid="stSidebarCollapsedControl"], footer, #MainMenu { display: none !important; }
  .block-container, [data-testid="stMainBlockContainer"] { padding: 0 !important; max-width: 100% !important; }
  [data-testid="stAppViewContainer"], .stApp { background: #F6F1E9; }
  /* La page du projet occupe toute la fenêtre et défile elle-même */
  html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] { overflow: hidden !important; }
  [data-testid="stElementContainer"]:has(iframe) { height: 100vh !important; }
  iframe[data-testid="stIFrame"] { display: block; height: 100vh !important; width: 100% !important; border: 0; }
  [data-testid="stVerticalBlock"] { gap: 0 !important; }
  [data-testid="stElementContainer"]:has(style) { display: none; }
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner=False)
def parametres_modele() -> dict:
    artefact = joblib.load(DOSSIER / "modele_final.joblib")
    pipe = artefact["pipeline"]
    prep, lr = pipe.named_steps["prep"], pipe.named_steps["modele"]
    scaler = prep.named_transformers_["num"].named_steps["scaler"]
    variables = [nom.split("__", 1)[1] for nom in prep.get_feature_names_out()]
    return {
        "variables": variables,                       # ordre des colonnes après préparation
        "moyennes": scaler.mean_.tolist(),            # variables numériques (standardisées)
        "ecarts": scaler.scale_.tolist(),
        "classes": lr.classes_.tolist(),
        "coefs": lr.coef_.tolist(),
        "constantes": lr.intercept_.tolist(),
        "accuracy": artefact["scores_test"]["accuracy test"],
    }


def page_html(params_json: str, accuracy: float) -> str:
    html = (DOSSIER / "ui" / "index.html").read_text(encoding="utf-8")
    js = (DOSSIER / "ui" / "modele.js").read_text(encoding="utf-8")
    return (html.replace("/*__MODELE_JS__*/", js)
                .replace("/*__PARAMS__*/", params_json)
                .replace("__ACCURACY__", f"{accuracy * 100:.0f}"))


try:
    params = parametres_modele()
except FileNotFoundError:
    st.error("Le fichier `modele_final.joblib` est introuvable : exécutez d'abord le notebook (section 9.6).")
    st.stop()

components.html(page_html(json.dumps(params), params["accuracy"]), height=900, scrolling=True)
