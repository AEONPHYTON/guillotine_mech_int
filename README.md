# GuillotineMI (Study 2)

Mechanistic look inside small open models on the 30-item English "La Ghigliottina" dataset
(continuation of "Idioms, Polysemy, and Lexical Collocations Across AI Models").

Read `docs/STUDIO2_disegno_decisioni_promemoria.md` first: it holds the design, the pre-registered
hypotheses, the decisions log and the checks. Nothing in this repo should contradict it; if reality
forces a change, log it in `docs/deviazioni.md`.

## Quick start
```
python -m venv .venv && .\.venv\Scripts\Activate.ps1
pip install -r requirements-lock.txt --extra-index-url https://download.pytorch.org/whl/cu128
pip install -e .
pytest
python scripts/01_token_check.py
python scripts/00_sae_hook_check.py
```
