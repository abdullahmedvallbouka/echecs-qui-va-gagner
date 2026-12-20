// Calcul des probabilités dans le navigateur, avec les paramètres extraits du modèle
// scikit-learn (modele_final.joblib) par app.py : mêmes variables que creer_variables(),
// même standardisation, même régression logistique multinomiale (softmax).
function predire(M, entree) {
  const diff = entree.blanc - entree.noir;
  const duree = entree.minutes * 60 + 40 * entree.increment;
  const brutes = {
    diff_rating: diff,
    mean_rating: (entree.blanc + entree.noir) / 2,
    abs_diff: Math.abs(diff),
    log_base_min: Math.log1p(entree.minutes),
    log_incr_sec: Math.log1p(entree.increment),
    log_duree_estimee: Math.log1p(duree),
    rated: entree.classee ? 1 : 0,
    classique: duree >= 1500 ? 1 : 0,
  };
  const x = M.variables.map((nom, i) =>
    i < M.moyennes.length ? (brutes[nom] - M.moyennes[i]) / M.ecarts[i] : brutes[nom]);
  const logits = M.coefs.map((ligne, k) =>
    ligne.reduce((s, c, j) => s + c * x[j], M.constantes[k]));
  const max = Math.max(...logits);
  const exps = logits.map((z) => Math.exp(z - max));
  const total = exps.reduce((a, b) => a + b, 0);
  const proba = {};
  M.classes.forEach((c, k) => { proba[c] = exps[k] / total; });
  const prediction = M.classes[logits.indexOf(max)];
  return { proba, prediction, diff };
}

if (typeof module !== "undefined") module.exports = { predire };
