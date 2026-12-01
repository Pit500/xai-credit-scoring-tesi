# Aprire la scatola nera – caso di studio sul credit scoring

Codice, dati e istruzioni per riprodurre tutti i risultati del **Cap. III** della tesi di Master

> Amato P.M. (2026), *Aprire la scatola nera. Stato dell'arte dell'Explainable AI dai modelli di frontiera
> alle applicazioni quotidiane, con un caso di studio sul credit scoring*, Tesi di Master di I livello
> in AI & Big Data for Smart Organizations, Università Telematica degli Studi IUL, relatore Prof. Mirto Musci, a.a. 2025/2026.

L'esperimento confronta un modello interpretabile (regressione logistica) e una "scatola nera" (XGBoost)
sul dataset pubblico *South German Credit*, spiega le loro decisioni con **SHAP**, **LIME** e
**spiegazioni controfattuali**, misura le **disparità tra gruppi d'età** e mostra come le spiegazioni
permettano di scoprire un **errore di codifica** nella versione originale dei dati.

[![Apri in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Pit500/xai-credit-scoring-tesi/blob/main/esperimento_colab.ipynb)

---

## Riprodurre i risultati

Serve **Python 3.12 o 3.13**. L'analisi completa richiede meno di un minuto su un normale portatile.

### Opzione A – script automatico (consigliata)

```bash
git clone https://github.com/Pit500/xai-credit-scoring-tesi.git
cd xai-credit-scoring-tesi
./esegui.sh                # Linux / macOS
```

Su Windows: doppio clic su `esegui_windows.bat`.

Lo script crea un ambiente virtuale `.venv`, installa le versioni esatte delle librerie
(`requirements.txt`), verifica l'integrità dei dati, esegue l'analisi e confronta i risultati con
quelli riportati nella tesi.

### Opzione B – passo per passo

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python prepara_dati.py             # verifica le impronte SHA-256 dei dati
python esperimento.py              # esegue l'analisi e scrive risultati/
python verifica_risultati.py       # confronta 103 valori con quelli della tesi
```

Con conda: `conda env create -f environment.yml && conda activate xai-tesi`, poi gli ultimi tre comandi.

### Opzione C – Google Colab, senza installare nulla

Aprire `esperimento_colab.ipynb` con il pulsante **Apri in Colab** qui sopra ed eseguire
*Runtime → Esegui tutte*. Il notebook è autosufficiente (contiene codice e dati) e installa solo le
quattro librerie da cui dipendono i risultati, lasciando invariate quelle preinstallate in Colab.

### Opzione D – Jupyter in locale

`esperimento_guidato.ipynb` esegue gli stessi passi della opzione B e mostra tabelle e figure.

### Esito atteso

```
Tutti i 103 controlli sono superati: i risultati coincidono con quelli della tesi.
```

Il seme casuale è fissato (`SEED = 42`): esecuzioni ripetute con le stesse versioni producono file
identici. La verifica è stata eseguita in un ambiente Python nuovo e in un ambiente con le librerie
preinstallate di Google Colab, con gli stessi risultati.

---

## Contenuto del repository

| File | Descrizione |
|---|---|
| `esperimento.py` | Analisi completa: modelli, validazione, SHAP, LIME, controfattuali, equità, codifica originale |
| `verifica_risultati.py` | Confronto automatico con i valori della tesi (`risultati_riferimento.json`) |
| `prepara_dati.py` | Verifica l'integrità dei dati; con `--scarica` li riscarica dalle fonti originali |
| `dati/` | Dataset usati, con fonti e licenze in `dati/FONTI_DATI.md` |
| `risultati/` | Uscite già calcolate: `risultati.json`, tabelle CSV e `figure/` (rigenerate da `esperimento.py`) |
| `esperimento_guidato.ipynb` | Notebook per Jupyter in locale |
| `esperimento_colab.ipynb` | Notebook autosufficiente per Google Colab |
| `requirements.txt`, `environment.yml` | Versioni esatte delle librerie |
| `esegui.sh`, `esegui_windows.bat` | Esecuzione automatica |
| `strumenti/genera_notebook.py` | Rigenera i due notebook dagli script |

### Corrispondenza con la tesi

| Tesi | Dove si trova nei risultati |
|---|---|
| Tabella 3.1 – variabili del dataset | `risultati/descrizione_variabili.csv` |
| Tabella 3.3 – prestazioni | `risultati.json`: `prestazioni_*`, `auc_blocchi_*` |
| Figura 3.1 – importanza globale | `figure/figura_3_1_importanza_globale.png`, `importanza_globale.csv` |
| Figura 3.2 – dipendenze | `figure/figura_3_2_dipendenze.png`, `dipendenza_*` |
| Par. 4.1-4.3 – caso analizzato, SHAP e LIME | `caso_*`, `shap_locale`, `lime_*`, `shap_locale_andrea.csv` |
| Figura 3.3 – spiegazione locale | `figure/figura_3_3_spiegazione_locale_andrea.png` |
| Tabella 3.4 – controfattuali | `controfattuali_andrea_modifiche_singole.csv` (tutte le 360 combinazioni in `controfattuali_andrea.csv`) |
| Tabella 3.5 e Figura 3.4 – equità rispetto all'età | `equita_*`, `proxy_*`, `figure/figura_3_4_equita_eta.png` |
| Tabella 3.6 – codifica originale | `statlog_*` |
| Par. 6.2 – vincoli di monotonia | `prestazioni_xgb_monotono`, `monotono_*` |

---

## Metodo in breve

- **Dati**: 1.000 richieste di credito (1973-1975), 20 variabili, 30% di crediti cattivi; codifica
  one-hot (71 colonne).
- **Modelli**: regressione logistica L2 (C = 0,5) su variabili standardizzate; XGBoost con 300 alberi,
  profondità 3, tasso di apprendimento 0,05, sottocampionamento 0,8 di righe e colonne, L2 = 1;
  variante con vincoli di monotonia su importo e durata. Iperparametri fissati, senza ottimizzazione.
- **Validazione**: validazione incrociata stratificata a 5 blocchi per prestazioni ed equità; divisione
  stratificata 800/200 per la spiegazione della singola decisione. Soglia di rifiuto: 50%.
- **Spiegazioni**: TreeSHAP e SHAP lineare (scala log-odds, contributi delle colonne one-hot sommati per
  variabile); LIME ripetuto con 10 semi (5.000 campioni); controfattuali su una griglia di 360 modifiche
  azionabili (importo, durata, risparmi, garante).
- **Equità**: parità demografica e pari opportunità per età (≤ 25 anni) e lavoratori stranieri; modello
  senza variabili sensibili; modello ausiliario per misurare le variabili *proxy* dell'età.

### Avvertenze sull'interpretazione

- I confronti tra modelli e tra gruppi sono **descrittivi**: non sono stati applicati test statistici
  formali; la variabilità tra i blocchi di validazione serve solo come termine di paragone.
- Le metriche di equità misurano **disparità statistiche** nei risultati del modello e non accertano una
  discriminazione in senso giuridico, che richiede la valutazione delle giustificazioni oggettive da parte
  delle autorità competenti. La soglia dei "quattro quinti" è un riferimento descrittivo della prassi
  statunitense, senza valore normativo nel diritto dell'Unione.
- I dati sono storici, di una sola banca e con i crediti cattivi sovrarappresentati: i risultati hanno
  valore illustrativo e non si generalizzano a modelli reali.

---

## Dati e licenze

| Dataset | Riferimento | Licenza |
|---|---|---|
| South German Credit (codifica corretta) | UCI Machine Learning Repository (2020), https://doi.org/10.24432/C5QG88; Grömping U. (2019), Report 4/2019, Beuth University of Applied Sciences | CC BY 4.0 |
| Statlog (German Credit Data), codifica originale | Hofmann H. (1994), UCI Machine Learning Repository, https://doi.org/10.24432/C5NC77 | CC BY 4.0 |

I dati sono redistribuiti senza modifiche (salvo la conversione di formato descritta in
`dati/FONTI_DATI.md`) con l'indicazione della fonte, come richiesto dalla licenza CC BY 4.0.
Il **codice** è rilasciato con licenza **MIT** (file `LICENSE`).

## Come citare

Amato P.M. (2026), *Aprire la scatola nera: codice e istruzioni per riprodurre il caso di studio sul
credit scoring*, GitHub, https://github.com/Pit500/xai-credit-scoring-tesi.
