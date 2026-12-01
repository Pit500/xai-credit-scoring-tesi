"""
Confronta i risultati prodotti da esperimento.py (risultati/risultati.json)
con i valori riportati nel Cap. III della tesi (risultati_riferimento.json).

Uso:  python verifica_risultati.py
Esce con codice 0 se tutti i controlli sono superati, 1 altrimenti.
"""
import json
import os
import sys

BASE = os.path.dirname(os.path.abspath(__file__))
TOLLERANZA = 0.005


def carica(nome):
    with open(os.path.join(BASE, nome), encoding="utf-8") as f:
        return json.load(f)


def risolvi(d, percorso):
    """Segue un percorso 'a.b.c' scegliendo, a ogni livello, la chiave più lunga che combacia
    (alcune chiavi contengono spazi o punti, per esempio '500-1.000 DM')."""
    nodo, resto = d, percorso
    while resto:
        if isinstance(nodo, list) and resto in ("min", "max"):
            return min(nodo) if resto == "min" else max(nodo)
        cand = [k for k in nodo if resto == k or resto.startswith(k + ".")]
        if not cand:
            raise KeyError(percorso)
        k = max(cand, key=len)
        nodo, resto = nodo[k], resto[len(k) + 1:]
    return nodo


def valori_derivati(R):
    """Aggiunge alcune grandezze calcolate a partire da quelle salvate."""
    R = dict(R)
    singole = {}
    orig = next(r for r in R["cf_modifiche_singole"] if r["n_modifiche"] == 0)
    for r in R["cf_modifiche_singole"]:
        if r["n_modifiche"] != 1:
            continue
        for campo in ("durata_mesi", "importo_DM", "risparmi", "garanti"):
            if r[campo] != orig[campo]:
                singole[f"{campo}={r[campo]}"] = r["p_insolvenza"]
    R["cf_singola"] = singole
    importi = R["monotono_caso_p_per_importo"]
    massimo = max(int(a) for a in importi)
    R["monotono_importi_ridotti_max"] = max(p for a, p in importi.items() if int(a) < massimo)
    return R


def main():
    if not os.path.exists(os.path.join(BASE, "risultati", "risultati.json")):
        print("Manca risultati/risultati.json: eseguire prima  python esperimento.py")
        return 1
    R = valori_derivati(carica(os.path.join("risultati", "risultati.json")))
    rif = carica("risultati_riferimento.json")["controlli"]
    falliti = 0
    print(f"{'Esito':6s} {'Dove':12s} {'Descrizione':58s} {'Tesi':>8s} {'Ottenuto':>9s}")
    print("-" * 97)
    for c in rif:
        tol = c.get("tolleranza", TOLLERANZA)
        try:
            v = risolvi(R, c["chiave"])
            ok = abs(float(v) - float(c["valore"])) <= tol + 1e-9
        except (KeyError, TypeError, ValueError):
            v, ok = "assente", False
        falliti += not ok
        print(f"{'OK' if ok else 'DIVERSO':6s} {c['dove']:12s} {c['descrizione'][:58]:58s} "
              f"{c['valore']:>8} {v if isinstance(v, str) else round(float(v), 3):>9}")
    print("-" * 97)
    n = len(rif)
    if falliti == 0:
        print(f"Tutti i {n} controlli sono superati: i risultati coincidono con quelli della tesi.")
    else:
        print(f"{falliti} controlli su {n} non superati. Verificare le versioni delle librerie "
              f"(requirements.txt) e l'integrità dei dati (python prepara_dati.py --verifica).")
    return 0 if falliti == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
