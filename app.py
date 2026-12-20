"""Application web : deviner le vainqueur d'une partie d'échecs avant qu'elle commence.

Projet final MLF110 — Groupe 10 : Aye Ehl Ahmed (23006) · Abdullah Bouka (26207)
Lancement : streamlit run app.py
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

DOSSIER = Path(__file__).parent
ORDRE = ["white", "draw", "black"]
LIBELLES = {"white": "Victoire des Blancs", "draw": "Partie nulle", "black": "Victoire des Noirs"}
COULEURS = {"white": "#d9b382", "draw": "#9e9e9e", "black": "#3b3b3b"}

# Taux de réussite du modèle sur le jeu de test selon l'écart absolu d'Elo (notebook, section 10.3)
FIABILITE = [(50, 42.0), (100, 47.6), (200, 59.3), (400, 73.0), (np.inf, 86.6)]


def creer_variables(data: pd.DataFrame) -> pd.DataFrame:
    """Même transformation que `creer_variables` dans le notebook (sans l'ouverture)."""
    out = pd.DataFrame(index=data.index)
    out["diff_rating"] = data["white_rating"] - data["black_rating"]
    out["mean_rating"] = (data["white_rating"] + data["black_rating"]) / 2
    out["abs_diff"] = out["diff_rating"].abs()

    cad = data["increment_code"].str.split("+", expand=True).astype(int)
    base_min, incr_sec = cad[0], cad[1]
    duree = base_min * 60 + 40 * incr_sec
    out["log_base_min"] = np.log1p(base_min)
    out["log_incr_sec"] = np.log1p(incr_sec)
    out["log_duree_estimee"] = np.log1p(duree)
    out["classique"] = (duree >= 1500).astype(int)

    out["rated"] = data["rated"].astype(int)
    return out


@st.cache_resource
def charger_modele():
    return joblib.load(DOSSIER / "modele_final.joblib")


st.set_page_config(page_title="Échecs : qui va gagner ?", page_icon="♟️", layout="centered")

try:
    artefact = charger_modele()
except FileNotFoundError:
    st.error("Le fichier `modele_final.joblib` est introuvable. Exécutez d'abord le notebook "
             "`Projet_Final_Echecs.ipynb` (section 9.6) pour l'enregistrer.")
    st.stop()

modele = artefact["pipeline"]
scores = artefact["scores_test"]

# ---------------- Barre latérale ----------------
with st.sidebar:
    st.header("À propos")
    st.markdown(
        "Projet final **MLF110** · Master DEML\n\n"
        "Groupe 10 : **Aye Ehl Ahmed** (23006) · **Abdullah Bouka** (26207)\n\n"
        "Données : *Chess Game Dataset (Lichess)*, ≈ 19 000 parties (Kaggle)."
    )
    st.subheader("Modèle")
    st.markdown(
        "Régression logistique (`C = 0,1`), poids ×8 pour les nulles, "
        "entraînée uniquement sur des informations **connues avant la partie**."
    )
    st.subheader("Scores sur le jeu de test")
    st.metric("Accuracy", f"{scores['accuracy test']:.1%}")
    st.metric("F1 macro", f"{scores['F1 macro test']:.3f}")
    st.metric("Nulles détectées (rappel)", f"{scores['rappel draw test']:.0%}")
    st.caption("Référence « le mieux classé gagne » : 62,3 % d'accuracy, F1 macro 0,425.")

# ---------------- Saisie ----------------
st.title("♟️ Qui va gagner cette partie ?")
st.write("Renseignez les informations connues **avant le premier coup** : "
         "le modèle estime la probabilité de chaque résultat.")

col_b, col_n = st.columns(2)
with col_b:
    elo_blancs = st.number_input("Elo des Blancs", min_value=600, max_value=3000, value=1650, step=10)
with col_n:
    elo_noirs = st.number_input("Elo des Noirs", min_value=600, max_value=3000, value=1550, step=10)

col_m, col_i, col_r = st.columns([1, 1, 1])
with col_m:
    minutes = st.number_input("Temps de base (min)", min_value=0, max_value=180, value=10, step=1)
with col_i:
    increment = st.number_input("Incrément (s)", min_value=0, max_value=180, value=0, step=1)
with col_r:
    st.write("")
    st.write("")
    classee = st.checkbox("Partie classée", value=True)

if minutes == 0 and increment == 0:
    st.warning("Une cadence 0+0 n'est pas jouable : choisissez un temps de base ou un incrément.")
    st.stop()

partie = pd.DataFrame([{
    "white_rating": elo_blancs,
    "black_rating": elo_noirs,
    "increment_code": f"{minutes}+{increment}",
    "rated": classee,
}])
X = creer_variables(partie)[artefact["variables"]]

# ---------------- Prédiction ----------------
proba = pd.Series(modele.predict_proba(X)[0], index=modele.classes_).reindex(ORDRE)
prediction = modele.predict(X)[0]

st.divider()
st.subheader(f"Prédiction : {LIBELLES[prediction]}")

c1, c2, c3 = st.columns(3)
for col, cl in zip((c1, c2, c3), ORDRE):
    col.metric(LIBELLES[cl], f"{proba[cl]:.0%}")

barre = "".join(
    f'<div style="flex:0 0 {p * 100:.2f}%;background:{COULEURS[c]};height:28px" '
    f'title="{LIBELLES[c]} : {p:.0%}"></div>'
    for c, p in proba.items()
)
st.markdown(f'<div style="display:flex;width:100%;border:1px solid #888;border-radius:4px;'
            f'overflow:hidden">{barre}</div>', unsafe_allow_html=True)
st.caption("Blancs (beige) · Nulle (gris) · Noirs (noir)")

# ---------------- Explications ----------------
ecart = elo_blancs - elo_noirs
favori = "white" if ecart >= 0 else "black"
fiab = next(taux for seuil, taux in FIABILITE if abs(ecart) <= seuil)

st.markdown("#### Comment lire ce résultat")
st.markdown(
    f"- **Écart d'Elo : {ecart:+d}** "
    f"({'en faveur des Blancs' if ecart > 0 else 'en faveur des Noirs' if ecart < 0 else 'joueurs à égalité'}). "
    f"C'est de loin la variable la plus importante du modèle.\n"
    f"- La règle simple « le mieux classé gagne » prédirait : **{LIBELLES[favori]}**.\n"
    f"- Sur le jeu de test, pour un écart de cette taille, le modèle avait raison dans "
    f"**≈ {fiab:.0f} %** des cas."
)
if prediction == "draw":
    st.info("Le modèle prédit une nulle parce que la partie est équilibrée et/ou de haut niveau. "
            "Attention : seule environ 1 nulle prédite sur 10 est une vraie nulle (précision ≈ 9 %).")
if 1500 in (elo_blancs, elo_noirs):
    st.warning("Un joueur est classé **exactement 1 500** : c'est l'Elo de départ sur Lichess, souvent "
               "celui d'un nouveau compte dont le vrai niveau est inconnu. Sur ces parties, le modèle "
               "n'avait raison que dans ≈ 49 % des cas.")

with st.expander("Variables envoyées au modèle"):
    st.dataframe(X.T.rename(columns={0: "valeur"}), use_container_width=True)
