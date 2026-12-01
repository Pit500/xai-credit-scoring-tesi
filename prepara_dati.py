"""
Verifica (ed eventualmente riscarica) i dati usati nell'esperimento.

  python prepara_dati.py            verifica l'integrità dei file in dati/ (SHA-256)
  python prepara_dati.py --scarica  riscarica i dati dalle fonti originali, li converte
                                    e ne verifica l'integrità (richiede: pip install pyreadr)

Fonti e licenze: vedi dati/FONTI_DATI.md.
"""
import hashlib
import os
import sys
import urllib.request

BASE = os.path.dirname(os.path.abspath(__file__))
DATI = os.path.join(BASE, "dati")

FONTI = {
    # South German Credit (Grömping, 2019), distribuito anche nel pacchetto R "rchallenge" (dataset "german")
    "german.rda": "https://raw.githubusercontent.com/cran/rchallenge/master/data/german.rda",
    # Statlog German Credit con la codifica originale (Hofmann, 1994), copia in formato CSV
    "german.csv": "https://raw.githubusercontent.com/jbrownlee/Datasets/master/german.csv",
}
SHA256 = {
    "german.rda": "1250a747b66924bf93104533f9f8963bf741348a67e13bb71950b28d1367e022",
    "german.csv": "ec12a88b9fc14d74ba646ea0410cf7ff4533bec2eb61652f8ad76796bbfec017",
    "south_german_credit.csv": "102cf41e00a57858798dae47373debf90b99ac869f55355aac2e038213edf049",
}


def sha256(percorso):
    h = hashlib.sha256()
    with open(percorso, "rb") as f:
        for blocco in iter(lambda: f.read(1 << 16), b""):
            h.update(blocco)
    return h.hexdigest()


def verifica():
    tutto_ok = True
    for nome, atteso in SHA256.items():
        p = os.path.join(DATI, nome)
        if not os.path.exists(p):
            print(f"MANCANTE  {nome}")
            tutto_ok = False
            continue
        ok = sha256(p) == atteso
        tutto_ok &= ok
        print(f"{'OK      ' if ok else 'DIVERSO '}  {nome}")
    print("Dati integri." if tutto_ok else "Attenzione: alcuni file mancano o sono diversi da quelli usati nella tesi.")
    return tutto_ok


def scarica():
    os.makedirs(DATI, exist_ok=True)
    for nome, url in FONTI.items():
        print(f"Scarico {nome} da {url}")
        urllib.request.urlretrieve(url, os.path.join(DATI, nome))
    try:
        import pyreadr
    except ImportError:
        sys.exit("Per convertire german.rda serve il pacchetto pyreadr:  pip install pyreadr")
    df = list(pyreadr.read_r(os.path.join(DATI, "german.rda")).values())[0]
    for c in df.columns:
        if str(df[c].dtype) == "category":
            df[c] = df[c].astype(str)
    df.to_csv(os.path.join(DATI, "south_german_credit.csv"), index=False)
    print("Creato dati/south_german_credit.csv")


if __name__ == "__main__":
    if "--scarica" in sys.argv:
        scarica()
    sys.exit(0 if verifica() else 1)
