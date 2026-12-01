#!/usr/bin/env bash
# Crea un ambiente virtuale, installa le versioni esatte, esegue l'analisi e verifica i risultati.
set -e
cd "$(dirname "$0")"
PY=${PYTHON:-python3}
if [ ! -d .venv ]; then
  "$PY" -m venv .venv
fi
. .venv/bin/activate
python -m pip install --upgrade pip >/dev/null
python -m pip install -r requirements.txt
python prepara_dati.py
python esperimento.py
python verifica_risultati.py
