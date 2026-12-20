# Échecs : qui va gagner ?

Application web du projet final **MLF110** (Master DEML) : estimer, **avant le premier coup**, la probabilité de victoire des Blancs, de nulle ou de victoire des Noirs dans une partie d'échecs en ligne.

- **Données :** [Chess Game Dataset (Lichess)](https://www.kaggle.com/datasets/datasnaek/chess), environ 19 000 parties après suppression des doublons.
- **Modèle :** régression logistique (`C = 0,1`, poids ×8 pour les nulles), entraînée uniquement sur des variables connues avant la partie : écart et moyenne des Elo, cadence, partie classée ou non.
- **Scores sur le jeu de test :** accuracy 58,1 %, F1 macro 0,451, 20 % des nulles détectées. La règle « le mieux classé gagne » obtient 62,3 % d'accuracy et un F1 macro de 0,425.

**Application en ligne :** https://echecs-qui-va-gagner.streamlit.app

## Organisation du code

| Fichier | Rôle |
|---|---|
| `app.py` | charge le modèle et transmet ses paramètres à l'interface |
| `ui/index.html` | interface (saisie des Elo et de la cadence, affichage du pronostic) |
| `ui/modele.js` | calcul des probabilités dans le navigateur, identique à celui de scikit-learn |
| `modele_final.joblib` | pipeline entraîné (standardisation + régression logistique) |

## Lancer en local

```bash
pip install -r requirements.txt
streamlit run app.py
```

Le fichier `modele_final.joblib` est produit par le notebook du projet (section 9.6).
