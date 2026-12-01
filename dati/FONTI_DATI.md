# Fonti dei dati e licenze

I file di questa cartella sono copie dei dataset pubblici usati nel Cap. III della tesi.
Sono redistribuiti nel rispetto della licenza **Creative Commons Attribution 4.0 International
(CC BY 4.0)** con cui li pubblica l'archivio UCI, che consente copia e riutilizzo con
l'indicazione della fonte. I file non sono stati modificati, salvo la conversione di formato
indicata sotto.

| File | Contenuto | Fonte da cui è stato scaricato | SHA-256 |
|---|---|---|---|
| `south_german_credit.csv` | South German Credit (codifica corretta, 1.000 righe, 21 colonne) | ottenuto da `german.rda` con `prepara_dati.py` (conversione da formato R a CSV) | `102cf41e00a57858798dae47373debf90b99ac869f55355aac2e038213edf049` |
| `german.rda` | South German Credit, dataset `german` del pacchetto R *rchallenge* | https://raw.githubusercontent.com/cran/rchallenge/master/data/german.rda | `1250a747b66924bf93104533f9f8963bf741348a67e13bb71950b28d1367e022` |
| `german.csv` | Statlog German Credit, codifica originale (1.000 righe, 20 variabili + esito; 1 = buono, 2 = cattivo) | https://raw.githubusercontent.com/jbrownlee/Datasets/master/german.csv | `ec12a88b9fc14d74ba646ea0410cf7ff4533bec2eb61652f8ad76796bbfec017` |

## Riferimenti

- **South German Credit** – UCI Machine Learning Repository (2020), *South German Credit*,
  https://doi.org/10.24432/C5QG88, licenza CC BY 4.0.
  Documentazione della codifica corretta: Grömping U. (2019), *South German Credit Data:
  Correcting a Widely Used Data Set*, Report 4/2019, Reports in Mathematics, Physics and
  Chemistry, Department II, Berlino, Beuth University of Applied Sciences.
- **Statlog (German Credit Data)** – Hofmann H. (1994), *Statlog (German Credit Data)*,
  UCI Machine Learning Repository, https://doi.org/10.24432/C5NC77, licenza CC BY 4.0.

I due file scaricati da GitHub sono copie fedeli dei dataset UCI usate abitualmente nella
didattica; l'integrità rispetto ai file usati nella tesi si verifica con
`python prepara_dati.py`, che confronta le impronte SHA-256 riportate sopra.

## Avvertenze sull'uso (dal Cap. III, par. 2.1)

- I dati risalgono al 1973-1975 e riguardano una sola banca: i risultati hanno valore
  illustrativo e non descrivono il mercato attuale del credito.
- I crediti cattivi sono sovrarappresentati (30% nel campione contro circa il 5% nella
  popolazione originaria) e il dataset contiene solo prestiti concessi.
- La variabile "stato civile e sesso" non permette di ricavare il sesso (Grömping, 2019):
  non va usata per analisi di genere.
