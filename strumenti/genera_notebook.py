"""
Genera i due notebook del repository a partire dagli script:
  - esperimento_guidato.ipynb : da usare in locale (Jupyter), legge i file del repository
  - esperimento_colab.ipynb   : autosufficiente per Google Colab (contiene codice e dati compressi)

Uso (dalla cartella principale):  python strumenti/genera_notebook.py
"""
import base64
import gzip
import hashlib
import json
import os

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def md(testo):
    return {"cell_type": "markdown", "metadata": {}, "source": testo.strip("\n").splitlines(keepends=True)}


def code(testo):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": testo.strip("\n").splitlines(keepends=True)}


def notebook(celle):
    for n, c in enumerate(celle):
        c["id"] = f"cella-{n:02d}"
    return {"cells": celle, "nbformat": 4, "nbformat_minor": 5,
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                         "language_info": {"name": "python"}}}


MOSTRA_FIGURA = '''from IPython.display import Image, display
display(Image(filename="risultati/figure/{nome}", width=760))'''

SEZIONI = [
    ("Tabella 3.3 e Figure 3.1-3.2 - prestazioni e spiegazioni globali",
     ["figura_3_1_importanza_globale.png", "figura_3_2_dipendenze.png"],
     '''import json, pandas as pd
R = json.load(open("risultati/risultati.json", encoding="utf-8"))
pd.DataFrame({"Regressione logistica": R["prestazioni_lr"], "XGBoost": R["prestazioni_xgb"],
              "XGBoost monotono": R["prestazioni_xgb_monotono"]}).T'''),
    ("Par. 4 - la decisione su Andrea: SHAP, LIME e controfattuali (Figura 3.3, Tabella 3.4)",
     ["figura_3_3_spiegazione_locale_andrea.png"],
     '''import pandas as pd
display(pd.read_csv("risultati/shap_locale_andrea.csv"))
pd.read_csv("risultati/controfattuali_andrea_modifiche_singole.csv")'''),
    ("Par. 5 - equità rispetto all'età (Tabella 3.5, Figura 3.4)",
     ["figura_3_4_equita_eta.png"],
     '''import json, pandas as pd
R = json.load(open("risultati/risultati.json", encoding="utf-8"))
righe = {}
for nome, k in [("XGBoost", "equita_eta_xgb"), ("Regressione logistica", "equita_eta_lr"),
                ("XGBoost senza variabili sensibili", "equita_eta_xgb_senza_sensibili")]:
    e = R[k]
    righe[nome] = {"approvazione <=25": e["protetto"]["tasso_approvazione"],
                   "approvazione >25": e["riferimento"]["tasso_approvazione"],
                   "rapporto": e["rapporto_approvazione"],
                   "buoni approvati <=25": e["protetto"]["buoni_approvati"],
                   "buoni approvati >25": e["riferimento"]["buoni_approvati"]}
pd.DataFrame(righe).T'''),
]


def celle_risultati():
    celle = []
    for titolo, figure, codice in SEZIONI:
        celle.append(md(f"### {titolo}"))
        celle.append(code(codice))
        for f in figure:
            celle.append(code(MOSTRA_FIGURA.format(nome=f)))
    return celle


INTRO = """
# Aprire la scatola nera – caso di studio sul credit scoring

Notebook che riproduce i risultati del **Cap. III** della tesi di Master di Pietro Maria Amato
(Università Telematica degli Studi IUL, a.a. 2025/2026).

L'analisi confronta una regressione logistica e un modello XGBoost sul dataset *South German Credit*,
spiega le decisioni con SHAP, LIME e controfattuali, misura le disparità tra gruppi d'età e mostra come le
spiegazioni rivelino un errore di codifica nella versione originale dei dati. Tutte le scelte di metodo sono
descritte nel paragrafo 2 del capitolo. I confronti sono descrittivi: non sono applicati test statistici
formali, e le metriche di equità misurano disparità statistiche, non accertano discriminazioni in senso
giuridico.
"""


def guidato():
    celle = [md(INTRO + """
**Uso in locale.** Aprire il notebook dalla cartella principale del repository, in un ambiente con le
librerie di `requirements.txt`, ed eseguire le celle in ordine (*Run All*).
"""),
             md("## 1. Verifica dei dati"),
             code("!python prepara_dati.py"),
             md("## 2. Esecuzione dell'analisi completa (circa 30 secondi)"),
             code("%run esperimento.py"),
             md("## 3. Confronto automatico con i valori riportati nella tesi"),
             code("!python verifica_risultati.py"),
             md("## 4. Tabelle e figure")] + celle_risultati()
    return notebook(celle)


def incorpora(percorsi):
    """Comprime e codifica i file da includere nel notebook per Colab."""
    out = {}
    for rel in percorsi:
        dati = open(os.path.join(BASE, rel), "rb").read()
        out[rel] = {"sha256": hashlib.sha256(dati).hexdigest(),
                    "b64": base64.b64encode(gzip.compress(dati, mtime=0)).decode("ascii")}
    return out


def colab():
    file_inclusi = incorpora(["esperimento.py", "verifica_risultati.py", "prepara_dati.py",
                              "risultati_riferimento.json", "dati/south_german_credit.csv", "dati/german.csv",
                              "dati/german.rda", "dati/FONTI_DATI.md"])
    righe = ["# File del repository, compressi (gzip + base64) con la loro impronta SHA-256",
             "import base64, gzip, hashlib, os", "FILE = {"]
    for rel, v in file_inclusi.items():
        righe.append(f'    "{rel}": ("{v["sha256"]}",')
        b64 = v["b64"]
        righe += [f'        "{b64[i:i + 100]}"' for i in range(0, len(b64), 100)]
        righe[-1] += "),"
    righe += ["}",
              "os.makedirs('xai_credit_scoring/dati', exist_ok=True)",
              "os.chdir('xai_credit_scoring')",
              "for rel, (sha, b64) in FILE.items():",
              "    dati = gzip.decompress(base64.b64decode(b64))",
              "    assert hashlib.sha256(dati).hexdigest() == sha, f'File corrotto: {rel}'",
              "    open(rel, 'wb').write(dati)",
              "print('File estratti e verificati in', os.getcwd())"]
    installa = '''# Installa SOLO le librerie da cui dipendono i risultati, alle versioni usate nella tesi.
# numpy, pandas, scipy e matplotlib restano quelle di Colab: sostituirle romperebbe altre librerie
# preinstallate (per esempio numba), e i risultati non cambiano.
import subprocess, sys
pacchetti = ["scikit-learn==1.9.1", "xgboost==3.4.1", "shap==0.54.1", "lime==0.2.0.1"]
subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pacchetti], check=True)
gia_caricati = [m for m in ("sklearn", "xgboost", "shap", "lime") if m in sys.modules]
if gia_caricati:
    raise RuntimeError("Librerie già importate in questa sessione: " + ", ".join(gia_caricati) +
                       ". Usare Runtime > Riavvia sessione e poi rieseguire tutte le celle.")
print(subprocess.run([sys.executable, "-c",
      "import sklearn, xgboost, shap, numpy, pandas; print('scikit-learn', sklearn.__version__, '| xgboost', "
      "xgboost.__version__, '| shap', shap.__version__, '| numpy', numpy.__version__, '| pandas', pandas.__version__)"],
      capture_output=True, text=True, check=True).stdout)'''
    celle = [md(INTRO + """
**Uso in Google Colab.** *Runtime → Esegui tutte*. Il notebook è autosufficiente: contiene il codice e i
dati (con licenza CC BY 4.0, vedi `dati/FONTI_DATI.md`), li estrae in una cartella temporanea, installa le
librerie necessarie ed esegue l'analisi. Non serve caricare file né riavviare la sessione.
"""),
             md("## 1. Installazione delle librerie"), code(installa),
             md("## 2. Estrazione di codice e dati"), code("\n".join(righe)),
             md("## 3. Verifica dei dati"), code("!python prepara_dati.py"),
             md("## 4. Esecuzione dell'analisi completa"), code("!python esperimento.py"),
             md("## 5. Confronto automatico con i valori riportati nella tesi"), code("!python verifica_risultati.py"),
             md("## 6. Tabelle e figure")] + celle_risultati()
    return notebook(celle)


if __name__ == "__main__":
    for nome, nb in [("esperimento_guidato.ipynb", guidato()), ("esperimento_colab.ipynb", colab())]:
        with open(os.path.join(BASE, nome), "w", encoding="utf-8") as f:
            json.dump(nb, f, ensure_ascii=False, indent=1)
        print("Creato", nome)
