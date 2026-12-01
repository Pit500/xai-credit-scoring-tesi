"""
Aprire la scatola nera - caso di studio sul credit scoring (Cap. III della tesi)
================================================================================

Riproduce tutti i risultati quantitativi, le tabelle e le figure del terzo
capitolo della tesi di Master di Pietro Maria Amato (Università Telematica
degli Studi IUL, a.a. 2025/2026).

Dati (cartella dati/, vedi FONTI_DATI.md):
  - south_german_credit.csv : South German Credit, versione corretta da
                              Grömping (2019) - analisi principale
  - german.csv              : Statlog German Credit con la codifica originale
                              - usato solo nel paragrafo 6.1

Uscite (cartella risultati/):
  - risultati.json          : tutti i numeri citati nel capitolo
  - *.csv                   : tabelle di dettaglio
  - figure/figura_3_*.png   : le quattro figure del capitolo

Uso:  python esperimento.py        (circa 30-60 secondi)
Poi:  python verifica_risultati.py (confronto automatico con la tesi)
"""
import json
import os
import warnings
from itertools import product

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
import shap
from lime.lime_tabular import LimeTabularExplainer

warnings.filterwarnings("ignore")

SEED = 42                 # seme casuale unico per tutta l'analisi
SOGLIA = 0.5              # richiesta respinta se P(insolvenza) >= 50%
TARGET_CASO = 0.62        # probabilità di riferimento per scegliere il caso analizzato (par. 4.1)
np.random.seed(SEED)

BASE = os.path.dirname(os.path.abspath(__file__))
DATI = os.path.join(BASE, "dati")
OUT = os.path.join(BASE, "risultati")
FIG = os.path.join(OUT, "figure")
os.makedirs(FIG, exist_ok=True)
R = {}


def r3(v):
    return round(float(v), 3)


# ----------------------------------------------------------------------------
# Stile delle figure ed etichette italiane
# ----------------------------------------------------------------------------
plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#52514e", "axes.labelcolor": "#0b0b0b",
                     "xtick.color": "#52514e", "ytick.color": "#52514e", "figure.dpi": 100})
BLU, ARANCIO, GRIGIO, INCHIOSTRO = "#2a78d6", "#eb6834", "#9a9893", "#0b0b0b"

ETICHETTA = {
    "status": "Saldo conto corrente", "duration": "Durata del prestito (mesi)",
    "credit_history": "Storia creditizia", "purpose": "Finalità del prestito",
    "amount": "Importo richiesto (DM)", "savings": "Risparmi", "employment_duration": "Anzianità lavorativa",
    "installment_rate": "Rata / reddito disponibile", "personal_status_sex": "Stato civile e sesso",
    "other_debtors": "Garanti o coobbligati", "present_residence": "Anni nella residenza attuale",
    "property": "Patrimonio", "age": "Età", "other_installment_plans": "Altri finanziamenti rateali",
    "housing": "Abitazione", "number_credits": "Numero di crediti in essere", "job": "Professione",
    "people_liable": "Persone a carico", "telephone": "Telefono intestato", "foreign_worker": "Lavoratore straniero"}

VALORE_IT = {
    "status": {"no checking account": "nessun conto corrente", "... < 0 DM": "saldo < 0 DM",
               "0<= ... < 200 DM": "0 ≤ saldo < 200 DM",
               "... >= 200 DM / salary for at least 1 year": "saldo ≥ 200 DM o stipendio accreditato"},
    "credit_history": {"delay in paying off in the past": "ritardi di pagamento in passato",
                       "critical account/other credits elsewhere": "conto critico / altri crediti altrove",
                       "no credits taken/all credits paid back duly": "nessun credito / tutti rimborsati regolarmente",
                       "existing credits paid back duly till now": "crediti in essere rimborsati regolarmente",
                       "all credits at this bank paid back duly": "tutti i crediti presso la banca rimborsati"},
    "purpose": {"others": "altro", "car (new)": "auto nuova", "car (used)": "auto usata",
                "furniture/equipment": "mobili e arredi", "radio/television": "radio e televisione",
                "domestic appliances": "elettrodomestici", "repairs": "riparazioni", "vacation": "vacanze",
                "retraining": "riqualificazione", "business": "attività"},
    "savings": {"unknown/no savings account": "nessun risparmio / ignoto", "... <  100 DM": "< 100 DM",
                "100 <= ... <  500 DM": "100-500 DM", "500 <= ... < 1000 DM": "500-1.000 DM",
                "... >= 1000 DM": "≥ 1.000 DM"},
    "employment_duration": {"unemployed": "disoccupato", "< 1 yr": "< 1 anno", "1 <= ... < 4 yrs": "1-4 anni",
                            "4 <= ... < 7 yrs": "4-7 anni", ">= 7 yrs": "≥ 7 anni"},
    "installment_rate": {">= 35": "≥ 35%", "25 <= ... < 35": "25-35%", "20 <= ... < 25": "20-25%", "< 20": "< 20%"},
    "personal_status_sex": {"male : divorced/separated": "uomo divorziato o separato",
                            "female : non-single or male : single": "donna non nubile o uomo celibe",
                            "male : married/widowed": "uomo coniugato o vedovo", "female : single": "donna nubile"},
    "other_debtors": {"none": "nessuno", "co-applicant": "coobbligato", "guarantor": "garante"},
    "present_residence": {"< 1 yr": "< 1 anno", "1 <= ... < 4 yrs": "1-4 anni", "4 <= ... < 7 yrs": "4-7 anni",
                          ">= 7 yrs": "≥ 7 anni"},
    "property": {"unknown / no property": "nessuno o sconosciuto", "car or other": "auto o altro",
                 "building soc. savings agr./life insurance": "risparmio edilizio o assicurazione vita",
                 "real estate": "immobili"},
    "other_installment_plans": {"bank": "presso banche", "stores": "presso negozi", "none": "nessuno"},
    "housing": {"for free": "gratuita", "rent": "in affitto", "own": "di proprietà"},
    "number_credits": {"1": "1", "2-3": "2–3", "4-5": "4–5", ">= 6": "≥ 6"},
    "job": {"unemployed/unskilled - non-resident": "disoccupato o non qualificato (non residente)",
            "unskilled - resident": "non qualificato (residente)", "skilled employee/official": "impiegato qualificato",
            "manager/self-empl./highly qualif. employee": "dirigente, autonomo o altamente qualificato"},
    "people_liable": {"0 to 2": "da 0 a 2", "3 or more": "3 o più"},
    "telephone": {"no": "no", "yes (under customer name)": "sì"},
    "foreign_worker": {"no": "no", "yes": "sì"},
}


def valore_it(var, v):
    return VALORE_IT.get(var, {}).get(v, v) if isinstance(v, str) else v


def migliaia(x, _pos=None):
    return f"{x:,.0f}".replace(",", ".")


# ----------------------------------------------------------------------------
# 1. Dati (par. 2.1-2.2)
# ----------------------------------------------------------------------------
df = pd.read_csv(os.path.join(DATI, "south_german_credit.csv"))
y = (df["credit_risk"] == "bad").astype(int).values          # 1 = credito cattivo (insolvenza)
Xraw = df.drop(columns=["credit_risk"])
NUM = ["duration", "amount", "age"]
CAT = [c for c in Xraw.columns if c not in NUM]
X = pd.get_dummies(Xraw, columns=CAT, prefix_sep="=", dtype=float)
# nomi di colonna "sicuri" (XGBoost non accetta caratteri come < > [ ] nei nomi)
SAFE = {}
for c in X.columns:
    if "=" in c:
        v, _lvl = c.split("=", 1)
        SAFE[c] = f"{v}=L{len([k for k in SAFE if k.startswith(v + '=')])}"
    else:
        SAFE[c] = c
X = X.rename(columns=SAFE)
gruppi = {c: [k for k in X.columns if k == c or k.startswith(c + "=")] for c in Xraw.columns}

R["n"] = int(len(df))
R["n_good"], R["n_bad"] = int((y == 0).sum()), int((y == 1).sum())
R["bad_rate"] = r3(y.mean())
R["n_colonne_one_hot"] = int(X.shape[1])

# descrizione delle variabili (Tabella 3.1)
desc = []
for c in Xraw.columns:
    if c in NUM:
        desc.append({"variabile": ETICHETTA[c], "tipo": "numerica",
                     "valori": f"da {Xraw[c].min()} a {Xraw[c].max()} (mediana {Xraw[c].median():g})"})
    else:
        livelli = sorted(Xraw[c].astype(str).unique())
        desc.append({"variabile": ETICHETTA[c], "tipo": f"categoriale ({len(livelli)})",
                     "valori": "; ".join(valore_it(c, l) for l in livelli)})
pd.DataFrame(desc).to_csv(os.path.join(OUT, "descrizione_variabili.csv"), index=False, encoding="utf-8")


# ----------------------------------------------------------------------------
# 2. Modelli e protocollo (par. 2.3-2.4)
# ----------------------------------------------------------------------------
def make_lr():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, C=0.5))


def make_xgb(**extra):
    return XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8,
                         colsample_bytree=0.8, reg_lambda=1.0, random_state=SEED, n_jobs=4,
                         eval_metric="logloss", **extra)


def make_xgb_mono():
    # vincolo: la probabilità stimata non può diminuire all'aumentare di importo e durata (par. 6.2)
    return make_xgb(monotone_constraints={"amount": 1, "duration": 1})


skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)


def oof(model_fn, Xm, target=None):
    target = y if target is None else target
    return cross_val_predict(model_fn(), Xm, target, cv=skf, method="predict_proba")[:, 1]


def prestazioni(p):
    return {"auc": r3(roc_auc_score(y, p)), "accuratezza": r3(accuracy_score(y, p >= SOGLIA)),
            "brier": r3(brier_score_loss(y, p))}


def auc_per_blocco(model_fn, Xm):
    out = []
    for tr, te in skf.split(Xm, y):
        m = model_fn().fit(Xm.iloc[tr], y[tr])
        out.append(r3(roc_auc_score(y[te], m.predict_proba(Xm.iloc[te])[:, 1])))
    return out


# ----------------------------------------------------------------------------
# 3. Prestazioni e spiegazioni globali (par. 3, Tabella 3.3, Figure 3.1-3.2)
# ----------------------------------------------------------------------------
p_lr, p_xgb, p_mono = oof(make_lr, X), oof(make_xgb, X), oof(make_xgb_mono, X)
R["prestazioni_lr"], R["prestazioni_xgb"], R["prestazioni_xgb_monotono"] = \
    prestazioni(p_lr), prestazioni(p_xgb), prestazioni(p_mono)
R["auc_blocchi_lr"], R["auc_blocchi_xgb"] = auc_per_blocco(make_lr, X), auc_per_blocco(make_xgb, X)

xgb_tutti = make_xgb().fit(X, y)
lr_tutti = make_lr().fit(X, y)
sv_x = shap.TreeExplainer(xgb_tutti).shap_values(X)                       # scala log-odds
X_std = lr_tutti[0].transform(X)
# sfondo = tutte le 1.000 richieste (senza sottocampionamento casuale): valori SHAP lineari esatti
sv_l = shap.LinearExplainer(lr_tutti[1], shap.maskers.Independent(X_std, max_samples=len(X_std))) \
    .shap_values(X_std)                                                  # scala log-odds


def aggrega(sv, cols_df, grp):
    """Somma i contributi SHAP delle colonne one-hot che derivano dalla stessa variabile."""
    return pd.DataFrame({g: sv[:, [cols_df.get_loc(c) for c in cols]].sum(1) for g, cols in grp.items()})


A_x, A_l = aggrega(sv_x, X.columns, gruppi), aggrega(sv_l, X.columns, gruppi)
imp_x = A_x.abs().mean().sort_values(ascending=False)
imp_l = A_l.abs().mean().sort_values(ascending=False)
R["importanza_shap_xgb"] = {k: round(float(v), 4) for k, v in imp_x.items()}
R["importanza_shap_lr"] = {k: round(float(v), 4) for k, v in imp_l.items()}
rho, _ = spearmanr(imp_x.rank(), imp_l[imp_x.index].rank())
R["spearman_graduatorie"] = r3(rho)
R["prime5_xgb"], R["prime5_lr"] = list(imp_x.index[:5]), list(imp_l.index[:5])
R["quota_prime5_xgb"] = r3(imp_x.iloc[:5].sum() / imp_x.sum())
pd.DataFrame({"variabile": [ETICHETTA[k] for k in imp_x.index], "xgboost": imp_x.values.round(4),
              "regressione_logistica": imp_l[imp_x.index].values.round(4)}) \
    .to_csv(os.path.join(OUT, "importanza_globale.csv"), index=False, encoding="utf-8")

# Figura 3.1 - importanza globale
fig, ax = plt.subplots(figsize=(6.3, 5.2))
ordine = imp_x.index[::-1]
yy = np.arange(len(ordine))
ax.barh(yy + 0.2, imp_x[ordine], height=0.38, color=BLU, label="XGBoost (scatola nera)")
ax.barh(yy - 0.2, imp_l[ordine], height=0.38, color=ARANCIO, label="Regressione logistica")
ax.set_yticks(yy)
ax.set_yticklabels([ETICHETTA[c].replace(" (mesi)", "").replace(" (DM)", "")
                    if c not in ("duration", "amount") else ETICHETTA[c] for c in ordine], fontsize=8.5)
ax.set_xlabel("Contributo medio assoluto (|valore SHAP|, scala log-odds)")
ax.legend(frameon=False, loc="lower right", fontsize=8.5)
ax.grid(axis="x", color="#e4e3df", lw=0.6)
ax.set_axisbelow(True)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "figura_3_1_importanza_globale.png"), dpi=300)
plt.close(fig)

# Figura 3.2 - dipendenze SHAP delle variabili numeriche
fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.5), sharey=True)
for ax, c in zip(axes, ["duration", "amount", "age"]):
    ax.scatter(Xraw[c], A_x[c], s=6, color=BLU, alpha=0.45, linewidths=0)
    ax.axhline(0, color=GRIGIO, lw=0.8)
    ax.set_xlabel(ETICHETTA[c], fontsize=8.5)
    ax.grid(color="#eeeeea", lw=0.5)
    ax.set_axisbelow(True)
axes[1].xaxis.set_major_locator(mticker.MultipleLocator(8000))
axes[1].xaxis.set_major_formatter(mticker.FuncFormatter(migliaia))
axes[0].set_ylabel("Valore SHAP\n(→ più rischio)", fontsize=8.5)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "figura_3_2_dipendenze.png"), dpi=300)
plt.close(fig)


def media_shap_per_classe(c, bins):
    b = pd.cut(Xraw[c], bins)
    return {str(k): r3(v) for k, v in A_x[c].groupby(b, observed=True).mean().items()}


R["dipendenza_durata"] = media_shap_per_classe("duration", [0, 12, 24, 36, 72])
R["dipendenza_eta"] = media_shap_per_classe("age", [18, 25, 35, 50, 75])
R["dipendenza_importo"] = media_shap_per_classe("amount", [0, 1500, 4000, 8000, 20000])
for c in ["status", "credit_history", "savings"]:
    R[f"shap_per_categoria_{c}"] = {valore_it(c, k): r3(v)
                                   for k, v in A_x[c].groupby(Xraw[c]).mean().sort_values().items()}


# ----------------------------------------------------------------------------
# 4. Spiegazione di una singola decisione (par. 4, Figura 3.3, Tabella 3.4)
# ----------------------------------------------------------------------------
idx = np.arange(len(y))
i_tr, i_te = train_test_split(idx, test_size=0.2, stratify=y, random_state=SEED)
X_tr, X_te, y_tr, y_te = X.iloc[i_tr], X.iloc[i_te], y[i_tr], y[i_te]
xgb_h = make_xgb().fit(X_tr, y_tr)
p_te = xgb_h.predict_proba(X_te)[:, 1]
R["holdout_n_addestramento"], R["holdout_n_prova"] = int(len(i_tr)), int(len(i_te))
R["holdout_auc"] = r3(roc_auc_score(y_te, p_te))
respinti = p_te >= SOGLIA
errati = respinti & (y_te == 0)                    # respinti ma buoni pagatori
R["holdout_respinti"] = int(respinti.sum())
R["holdout_respinti_buoni"] = int(errati.sum())
pe = p_te[errati]
R["respinti_buoni_p_min"], R["respinti_buoni_p_max"], R["respinti_buoni_p_mediana"] = \
    r3(pe.min()), r3(pe.max()), r3(np.median(pe))
cand = np.where(errati)[0]
k = int(cand[np.argsort(np.abs(p_te[cand] - TARGET_CASO), kind="stable")[0]])
i = int(i_te[k])                                   # indice del caso ("Andrea") nel dataset
R["caso_indice_dataset"] = i
R["caso_p_insolvenza"] = r3(p_te[k])
R["caso_profilo"] = {ETICHETTA[c]: (valore_it(c, v) if isinstance(v, str) else int(v))
                     for c, v in Xraw.iloc[i].to_dict().items()}

# SHAP locale
expl_h = shap.TreeExplainer(xgb_h)
sv_h = expl_h.shap_values(X.iloc[[i]])
base = float(np.atleast_1d(expl_h.expected_value)[0])
loc = aggrega(sv_h, X.columns, gruppi).iloc[0].sort_values(key=np.abs, ascending=False)
R["shap_valore_base_logodds"] = r3(base)
R["shap_valore_base_p"] = r3(1 / (1 + np.exp(-base)))
R["shap_locale"] = {k_: r3(v) for k_, v in loc.items()}
pers = loc["personal_status_sex"] + loc["age"]
R["shap_stato_civile_piu_eta"] = r3(pers)
R["p_senza_stato_civile_ed_eta"] = r3(1 / (1 + np.exp(-(base + loc.sum() - pers))))
pd.DataFrame({"variabile": [ETICHETTA[k_] for k_ in loc.index],
              "valore": [valore_it(k_, Xraw.iloc[i][k_]) for k_ in loc.index],
              "contributo_shap_logodds": loc.values.round(3)}) \
    .to_csv(os.path.join(OUT, "shap_locale_andrea.csv"), index=False, encoding="utf-8")

# Figura 3.3 - scomposizione SHAP della decisione
top = loc.iloc[:8]
resto = loc.iloc[8:].sum()
etich = [f"{ETICHETTA[k_]}: {valore_it(k_, Xraw.iloc[i][k_])}" for k_ in top.index] + \
        [f"Altre {len(loc) - 8} variabili"]
valori = list(top.values) + [resto]
fig, ax = plt.subplots(figsize=(6.6, 4.2))
cum = base
for j, v in enumerate(valori):
    ax.barh(j, v, left=cum, color=ARANCIO if v > 0 else BLU, height=0.6)
    ax.text(cum + v + (0.02 if v > 0 else -0.02), j, f"{v:+.2f}".replace("+-", "-"), va="center",
            ha="left" if v > 0 else "right", fontsize=7.5, color=INCHIOSTRO)
    cum += v
ax.set_yticks(range(len(etich)))
ax.set_yticklabels(etich, fontsize=7.6)
ax.invert_yaxis()
ax.axvline(base, color=GRIGIO, lw=0.8, ls="--")
ax.axvline(cum, color=INCHIOSTRO, lw=0.8)
ax.set_xlim(min(base, cum) - 0.4, max(base, cum) + 1.25)
ax.set_xlabel("Log-odds di insolvenza\n(arancio: aumenta il rischio; blu: lo riduce)", fontsize=8.5)
ax.set_title(f"Base {base:.2f} (p = {1 / (1 + np.exp(-base)):.2f})  →  previsione {cum:.2f} "
             f"(p = {1 / (1 + np.exp(-cum)):.2f})", fontsize=8.5, loc="right")
fig.tight_layout()
fig.savefig(os.path.join(FIG, "figura_3_3_spiegazione_locale_andrea.png"), dpi=300)
plt.close(fig)

# LIME sullo stesso caso, ripetuto con 10 semi diversi (par. 4.3)
lime_expl = LimeTabularExplainer(
    X_tr.values, feature_names=list(X.columns), class_names=["buono", "cattivo"],
    categorical_features=[X.columns.get_loc(c) for c in X.columns if "=" in c],
    discretize_continuous=True, random_state=SEED, mode="classification")
LEVEL_OF = {s: o for o, s in SAFE.items()}


def lime_prime(seed, n=5):
    lime_expl.random_state = np.random.RandomState(seed)
    e = lime_expl.explain_instance(X.values[i], xgb_h.predict_proba, num_features=n, num_samples=5000)
    out = []
    for nome, w in e.as_list():
        orig = next(g for g, cols in gruppi.items() if any(nome.startswith(col) or (" " + col + " ") in f" {nome} "
                                                          for col in cols))
        out.append({"variabile": orig, "peso": r3(w), "condizione_lime": nome})
    return out


lime_run = [lime_prime(s) for s in range(10)]
R["lime_ripetizione_0"] = lime_run[0]
insiemi = [set(f["variabile"] for f in r) for r in lime_run]
jac = [len(a & b) / len(a | b) for kk, a in enumerate(insiemi) for b in insiemi[kk + 1:]]
R["lime_jaccard_medio"], R["lime_jaccard_minimo"] = r3(np.mean(jac)), r3(np.min(jac))
shap5 = set(loc.index[:5])
R["lime_shap_fattori_comuni_su5"] = [len(s & shap5) for s in insiemi]
R["lime_unione_variabili"] = sorted(set().union(*insiemi))

# Spiegazioni controfattuali su griglia (par. 4.4, Tabella 3.4)
riga = Xraw.iloc[[i]].copy()
LIV_RISP = ["unknown/no savings account", "... <  100 DM", "100 <= ... <  500 DM",
            "500 <= ... < 1000 DM", "... >= 1000 DM"]


def codifica(righe):
    return pd.get_dummies(righe, columns=CAT, prefix_sep="=", dtype=float).rename(columns=SAFE) \
        .reindex(columns=X.columns, fill_value=0.0)


dur0, imp0 = int(riga.duration.iloc[0]), int(riga.amount.iloc[0])
ris0, gar0 = riga.savings.iloc[0], riga.other_debtors.iloc[0]
opz_dur = sorted(set([dur0] + [d for d in [6, 9, 12, 15, 18, 24, 30, 36, 48] if d < dur0]))
opz_imp = sorted(set([imp0] + [int(imp0 * f) for f in [0.5, 0.6, 0.7, 0.8, 0.9]]))
opz_ris = LIV_RISP[LIV_RISP.index(ris0):]
opz_gar = ["none", "guarantor"] if gar0 == "none" else [gar0]
griglia = []
for d, a, s, g in product(opz_dur, opz_imp, opz_ris, opz_gar):
    rr = riga.copy()
    rr["duration"], rr["amount"], rr["savings"], rr["other_debtors"] = d, a, s, g
    griglia.append(((d, a, s, g), rr))
tutte = pd.concat([g_[1] for g_ in griglia])
ps = xgb_h.predict_proba(codifica(tutte))[:, 1]
ps_mono_h = None
righe_cf = []
for ((d, a, s, g), _), p in zip(griglia, ps):
    nmod = int((d != dur0) + (a != imp0) + (s != ris0) + (g != gar0))
    costo = (dur0 - d) / dur0 + (imp0 - a) / imp0 + (LIV_RISP.index(s) - LIV_RISP.index(ris0)) * 0.5 + (g != gar0) * 0.5
    righe_cf.append({"durata_mesi": d, "importo_DM": a, "risparmi": valore_it("savings", s),
                     "garanti": valore_it("other_debtors", g), "p_insolvenza": r3(p),
                     "esito": "approvato" if p < SOGLIA else "respinto", "n_modifiche": nmod, "costo": r3(costo)})
cf = pd.DataFrame(righe_cf)
cf.sort_values(["n_modifiche", "costo"]).to_csv(os.path.join(OUT, "controfattuali_andrea.csv"),
                                                index=False, encoding="utf-8")
R["cf_combinazioni"] = int(len(cf))
R["cf_combinazioni_approvate"] = int((cf.p_insolvenza < SOGLIA).sum())
singole = cf[cf.n_modifiche <= 1].sort_values(["n_modifiche", "costo"])
singole.to_csv(os.path.join(OUT, "controfattuali_andrea_modifiche_singole.csv"), index=False, encoding="utf-8")
R["cf_modifiche_singole"] = singole.to_dict(orient="records")
migliore = cf[cf.p_insolvenza < SOGLIA].sort_values(["n_modifiche", "costo"]).iloc[0]
R["cf_migliore"] = migliore.to_dict()

# Modello con vincoli di monotonia sullo stesso caso (par. 6.2)
xgb_mono_h = make_xgb_mono().fit(X_tr, y_tr)
R["monotono_caso_p_originale"] = r3(xgb_mono_h.predict_proba(X.iloc[[i]])[:, 1][0])
solo_imp = cf[(cf.durata_mesi == dur0) & (cf.risparmi == valore_it("savings", ris0)) &
              (cf.garanti == valore_it("other_debtors", gar0))].sort_values("importo_DM")
r_imp = pd.concat([riga.assign(amount=a) for a in solo_imp.importo_DM])
p_imp_mono = xgb_mono_h.predict_proba(codifica(r_imp))[:, 1]
R["monotono_caso_p_per_importo"] = {int(a): r3(p) for a, p in zip(solo_imp.importo_DM, p_imp_mono)}


# ----------------------------------------------------------------------------
# 5. Equità (par. 5, Tabella 3.5, Figura 3.4)
# ----------------------------------------------------------------------------
giovani = (Xraw.age <= 25).values
stranieri = (Xraw.foreign_worker == "yes").values
R["n_giovani"], R["n_stranieri"] = int(giovani.sum()), int(stranieri.sum())
R["insolvenza_giovani"], R["insolvenza_altri"] = r3(y[giovani].mean()), r3(y[~giovani].mean())
R["insolvenza_stranieri"], R["insolvenza_non_stranieri"] = r3(y[stranieri].mean()), r3(y[~stranieri].mean())


def equita(p, g):
    appr = p < SOGLIA
    out = {}
    for nome, m in [("protetto", g), ("riferimento", ~g)]:
        out[nome] = {"quota_buoni_pagatori": r3(1 - y[m].mean()),
                     "tasso_approvazione": r3(appr[m].mean()),
                     "buoni_approvati": r3(appr[m & (y == 0)].mean()),       # pari opportunità
                     "cattivi_approvati": r3(appr[m & (y == 1)].mean())}
    out["rapporto_approvazione"] = r3(out["protetto"]["tasso_approvazione"] / out["riferimento"]["tasso_approvazione"])
    out["differenza_buoni_approvati_punti"] = round(
        100 * (out["protetto"]["buoni_approvati"] - out["riferimento"]["buoni_approvati"]), 1)
    out["differenza_cattivi_approvati_punti"] = round(
        100 * (out["protetto"]["cattivi_approvati"] - out["riferimento"]["cattivi_approvati"]), 1)
    return out


R["equita_eta_xgb"], R["equita_eta_lr"] = equita(p_xgb, giovani), equita(p_lr, giovani)
R["equita_stranieri_xgb"] = equita(p_xgb, stranieri)

# "Equità per inconsapevolezza" e variabili proxy (par. 5.2)
sensibili = ["age", "foreign_worker", "personal_status_sex"]
X_sv = X.drop(columns=[c for g in sensibili for c in gruppi[g]])
p_sv = oof(make_xgb, X_sv)
R["prestazioni_xgb_senza_sensibili"] = prestazioni(p_sv)
R["equita_eta_xgb_senza_sensibili"] = equita(p_sv, giovani)
R["proxy_auc_giovani"] = r3(roc_auc_score(giovani.astype(int), oof(make_xgb, X_sv, giovani.astype(int))))
xgb_proxy = make_xgb().fit(X_sv, giovani.astype(int))
sv_p = shap.TreeExplainer(xgb_proxy).shap_values(X_sv)
gruppi_sv = {g: c for g, c in gruppi.items() if g not in sensibili}
imp_p = aggrega(sv_p, X_sv.columns, gruppi_sv).abs().mean().sort_values(ascending=False)
R["proxy_variabili_principali"] = {ETICHETTA[k_]: r3(v) for k_, v in imp_p.head(5).items()}

# Figura 3.4
fig, ax = plt.subplots(figsize=(6.3, 2.9))
cat = ["Tasso reale di\nbuoni pagatori", "XGBoost con\ntutte le variabili", "XGBoost senza età,\nstraniero, stato civile"]
e1, e2 = R["equita_eta_xgb"], R["equita_eta_xgb_senza_sensibili"]
vg = [1 - y[giovani].mean(), e1["protetto"]["tasso_approvazione"], e2["protetto"]["tasso_approvazione"]]
va = [1 - y[~giovani].mean(), e1["riferimento"]["tasso_approvazione"], e2["riferimento"]["tasso_approvazione"]]
xx = np.arange(3)
b1 = ax.bar(xx - 0.19, vg, width=0.36, color=ARANCIO, label="Fino a 25 anni")
b2 = ax.bar(xx + 0.19, va, width=0.36, color=BLU, label="Oltre 25 anni")
for barre in (b1, b2):
    for b in barre:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.015, f"{b.get_height():.0%}",
                ha="center", fontsize=7.5)
ax.set_xticks(xx)
ax.set_xticklabels(cat, fontsize=8)
ax.set_ylim(0, 1.05)
ax.set_ylabel("Quota", fontsize=8.5)
ax.legend(frameon=False, fontsize=8, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.13))
ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0))
ax.grid(axis="y", color="#eeeeea", lw=0.5)
ax.set_axisbelow(True)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "figura_3_4_equita_eta.png"), dpi=300)
plt.close(fig)


# ----------------------------------------------------------------------------
# 6. Codifica originale Statlog (par. 6.1, Tabella 3.6)
# ----------------------------------------------------------------------------
o = pd.read_csv(os.path.join(DATI, "german.csv"), header=None)
col_o = ["status", "duration", "credit_history", "purpose", "amount", "savings", "employment_duration",
         "installment_rate", "personal_status_sex", "other_debtors", "present_residence", "property", "age",
         "other_installment_plans", "housing", "number_credits", "job", "people_liable", "telephone",
         "foreign_worker", "target"]
o.columns = col_o
yo = (o.target == 2).astype(int).values
STATLOG_STORIA = {"A30": "nessun credito / tutti rimborsati regolarmente",
                  "A31": "tutti i crediti presso questa banca rimborsati",
                  "A32": "crediti in essere rimborsati regolarmente finora",
                  "A33": "ritardi di pagamento in passato", "A34": "conto critico / altri crediti altrove"}
STATLOG_CONTO = {"A11": "saldo < 0 DM", "A12": "0 ≤ saldo < 200 DM", "A13": "saldo ≥ 200 DM",
                 "A14": "nessun conto corrente"}
Xo = pd.get_dummies(o.drop(columns=["target"]), columns=[c for c in col_o[:-1] if c not in NUM],
                    prefix_sep="=", dtype=float)
xo = make_xgb().fit(Xo, yo)
svo = shap.TreeExplainer(xo).shap_values(Xo)


def per_categoria(var, mappa):
    cols = [c for c in Xo.columns if c.startswith(var + "=")]
    s = pd.Series(svo[:, [Xo.columns.get_loc(c) for c in cols]].sum(1))
    return {mappa[k_]: {"shap_medio": r3(s[o[var] == k_].mean()), "tasso_insolvenza": r3(yo[o[var] == k_].mean()),
                        "n": int((o[var] == k_).sum())} for k_ in sorted(mappa)}


R["statlog_storia_creditizia"] = per_categoria("credit_history", STATLOG_STORIA)
R["statlog_saldo_conto"] = per_categoria("status", STATLOG_CONTO)
R["statlog_auc"] = r3(roc_auc_score(yo, cross_val_predict(make_xgb(), Xo, yo, cv=skf, method="predict_proba")[:, 1]))


# ----------------------------------------------------------------------------
# Salvataggio e sintesi
# ----------------------------------------------------------------------------
import sklearn, xgboost, lime, scipy  # noqa: E402
R["versioni"] = {"python": ".".join(map(str, __import__("sys").version_info[:3])), "numpy": np.__version__,
                 "pandas": pd.__version__, "scipy": scipy.__version__, "scikit-learn": sklearn.__version__,
                 "xgboost": xgboost.__version__, "shap": shap.__version__,
                 "lime": getattr(lime, "__version__", "0.2.0.1"), "matplotlib": matplotlib.__version__}


def _js(v):
    return v.item() if hasattr(v, "item") else str(v)


with open(os.path.join(OUT, "risultati.json"), "w", encoding="utf-8") as f:
    json.dump(R, f, indent=1, ensure_ascii=False, default=_js)


def pct(v):
    return f"{100 * v:.1f}%".replace(".", ",")


def num(v, d=3):
    return f"{v:.{d}f}".replace(".", ",")


e = R["equita_eta_xgb"]
print("=" * 72)
print("SINTESI DEI RISULTATI (confronta con il Cap. III della tesi)")
print("=" * 72)
print(f"Dataset: {R['n']} richieste, {R['n_bad']} insolventi, {R['n_colonne_one_hot']} colonne dopo one-hot")
print("\nTabella 3.3 - Prestazioni (validazione incrociata a 5 blocchi)")
for nome, kk, blocchi in [("Regressione logistica", "prestazioni_lr", R["auc_blocchi_lr"]),
                          ("XGBoost", "prestazioni_xgb", R["auc_blocchi_xgb"]),
                          ("XGBoost monotono", "prestazioni_xgb_monotono", None)]:
    p_ = R[kk]
    rng = f"{num(min(blocchi))} – {num(max(blocchi))}" if blocchi else "–"
    print(f"  {nome:24s} AUC {num(p_['auc'])}  accuratezza {pct(p_['accuratezza'])}  "
          f"Brier {num(p_['brier'])}  AUC per blocco {rng}")
print(f"\nPar. 3.2 - rho di Spearman {num(R['spearman_graduatorie'], 2)}; quota prime 5 variabili XGBoost "
      f"{R['quota_prime5_xgb']:.0%}")
print(f"\nPar. 4.1 - insieme di prova: AUC {num(R['holdout_auc'])}, respinti {R['holdout_respinti']}, "
      f"di cui buoni pagatori {R['holdout_respinti_buoni']} (p da {pct(R['respinti_buoni_p_min'])} a "
      f"{pct(R['respinti_buoni_p_max'])}, mediana {pct(R['respinti_buoni_p_mediana'])})")
print(f"  Caso analizzato (Andrea): p = {pct(R['caso_p_insolvenza'])}; età {R['caso_profilo']['Età']}, "
      f"importo {R['caso_profilo']['Importo richiesto (DM)']} DM, durata {R['caso_profilo']['Durata del prestito (mesi)']} mesi")
print(f"Par. 4.2 - valore di base p = {R['shap_valore_base_p']:.0%}; contributi principali: " +
      ", ".join(f"{ETICHETTA[k_]} {v:+.2f}" for k_, v in list(R['shap_locale'].items())[:6]))
print(f"  senza stato civile ed età: p = {R['p_senza_stato_civile_ed_eta']:.0%}")
print(f"Par. 4.3 - LIME: fattori in comune con SHAP {R['lime_shap_fattori_comuni_su5']}; Jaccard medio "
      f"{R['lime_jaccard_medio']:.0%}, minimo {R['lime_jaccard_minimo']:.0%}")
print(f"\nTabella 3.4 - controfattuali: {R['cf_combinazioni']} combinazioni, {R['cf_combinazioni_approvate']} approvate")
for r_ in R["cf_modifiche_singole"]:
    print(f"  durata {r_['durata_mesi']:>2} mesi, importo {r_['importo_DM']:>5} DM, risparmi {r_['risparmi']:<26s} "
          f"garanti {r_['garanti']:<8s} -> {pct(r_['p_insolvenza']):>6s} {r_['esito']}")
print("\nTabella 3.5 - Equità rispetto all'età (fino a 25 anni / oltre)")
for nome, ee in [("XGBoost", R["equita_eta_xgb"]), ("Regressione logistica", R["equita_eta_lr"]),
                 ("XGBoost senza variabili sensibili", R["equita_eta_xgb_senza_sensibili"])]:
    print(f"  {nome:34s} approvazione {pct(ee['protetto']['tasso_approvazione'])} / "
          f"{pct(ee['riferimento']['tasso_approvazione'])} (rapporto {num(ee['rapporto_approvazione'], 2)}); "
          f"buoni approvati {pct(ee['protetto']['buoni_approvati'])} / {pct(ee['riferimento']['buoni_approvati'])} "
          f"({ee['differenza_buoni_approvati_punti']:+.1f} punti)")
print(f"  AUC senza variabili sensibili {num(R['prestazioni_xgb_senza_sensibili']['auc'])}; "
      f"AUC del modello proxy {num(R['proxy_auc_giovani'], 2)}")
s_ = R["equita_stranieri_xgb"]
print(f"Par. 5.3 - stranieri: n = {R['n_stranieri']}, insolvenza {R['insolvenza_stranieri']:.0%}, "
      f"approvazione {pct(s_['protetto']['tasso_approvazione'])} contro {pct(s_['riferimento']['tasso_approvazione'])}")
print("\nTabella 3.6 - codifica originale Statlog (AUC " + num(R["statlog_auc"]) + ")")
for gruppo in ("statlog_storia_creditizia", "statlog_saldo_conto"):
    for k_, v in R[gruppo].items():
        print(f"  {k_:48s} SHAP {v['shap_medio']:+.2f}  insolvenza {pct(v['tasso_insolvenza'])}")
print(f"\nPar. 6.2 - modello monotono: p del caso {pct(R['monotono_caso_p_originale'])}; per importo: " +
      ", ".join(f"{a} DM {pct(p)}" for a, p in R["monotono_caso_p_per_importo"].items()))
print("\nRisultati salvati in risultati/ (risultati.json, tabelle CSV, figure/)")
