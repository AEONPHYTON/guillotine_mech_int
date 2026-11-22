# Studio 2 — Riepilogo della giornata 2026-11-17

Giornata di passaggio: dalla chiusura della produzione (5 modelli, tutti verificati) a un piano
di analisi scritto prima di guardare i dati, un notebook eseguito sui dati completi e il lancio
preparato di un run lungo su una sola cella. Questo documento dice cosa è stato deciso, cosa
è stato trovato, cosa è cambiato nel codice e cosa resta da fare.

---

## 1. Stato della produzione

- `07_verify_production.py` eseguito su gpt2-small, gpt2-medium, gpt2-large, gpt2-xl e gemma-2-2b:
  **nessun problema** (300 item, 4.500.300 sementi distinte, HDF5 e Parquet coerenti).
- Scansione `--deep` eseguita con esito positivo e registrata (documento di disegno v18, `deviazioni.md`).
- Informativo, non un problema: i rifiuti del test binomiale sampler-contro-analitico sono sotto l'atteso
  (20 celle con p < 0.01 su circa 38 attese nei 5 modelli) e non c'è nessun evento impossibile.
- Provenienza da ricordare nei limiti: `transformer_lens` risulta «unknown» in tutti i file (dal lock: 3.5.1);
  gpt2-xl riporta `cee4c349` con albero non committato.

## 2. Decisione: che cosa farne

Obiettivo di Luca: mostrare a Fondazione ENIA (gruppo Data Science & AI, call aperta fino al 18/12/2026) che sa
affrontare cose complicate e può contribuire. Scelta: un lavoro breve di circa 10 pagine, in italiano (poi
traduzione), pubblicabile in una decina di giorni come «analisi a tappe». Tema: **l'affidabilità della misura di
accuratezza** (una cifra di accuratezza non è una proprietà del modello), non l'interpretabilità. Usa i dati
che esistono già.

Da fare entro inizio dicembre: candidatura (email a dsai@enia.ai con CV, area, motivazione in al più 10 righe).

## 3. Piano di analisi M3 e notebook

`docs/PIANO_ANALISI_M3.md` (scritto **prima** di eseguire qualsiasi tabella sui cinque modelli) e
`notebooks/m3_analysis.ipynb` (usa `guillomi/m3_analysis.py` e `guillomi/answers.py`).

- **M3** = probabilità analitica del primo token della soluzione per cella (T, top_p), già nei Parquet.
- **A1 (H4, confermativa):** copertura con intervallo di **Clopper-Pearson** invece di Wilson. A n = 100 Wilson
  ha copertura vera 0.90–0.92 per p ≈ 0.001–0.01 e farebbe sembrare «difettoso» un campionatore corretto.
  Registrato come deviazione dal §3.3 del disegno.
- **A2–A4 (descrittive/esplorative):** tre letture dell'accuratezza (greedy, campionamento puro, media sulla
  griglia), quota di celle invisibili a n = 100, entropia contro p (in parte meccanica).
- **A5:** cosa ha risposto ogni modello a ogni item (aggiunta dopo aver visto A1–A4, dichiarata come tale).
- **A6:** tabella del budget di estrazioni (100 / 1.000 / 10.000) per item, con numero atteso di item
  raggiungibili ed il tetto.
- Unità di analisi = item; bootstrap sugli item (2.000 ricampionamenti, seme 42).

**Risultato:** H4 sostenuta in tutti e 5 i modelli. Il resto, come previsto, non mostra niente di nuovo sul
piano delle capacità: i modelli sono piccoli e l'accuratezza è vicina a zero. A6a: il numero osservato di item con
almeno un successo a 100 estrazioni è compatibile con la formula (entro 2 sd).

**Errori trovati e corretti il giorno stesso:** A4 era stata calcolata unendo guillotine e sanitize, contro il piano
(sanitize solo contrasto): corretta prima di interpretarla e registrata in `deviazioni.md`; colonna `iteration`
mancante in `summarize_item_file`; etichetta fuori asse nella figura F3/F4.

## 4. Domanda sul run lungo, e calcolo

«Se faccio 10.000 estrazioni invece di 100, trovo 28.5 soluzioni su 30 con gpt2-xl?»

Numero atteso di item con almeno un successo (primo token, T = 1, top_p = 1, 30 item guillotine), E_k ± sd:

| modello | a 100 | a 10.000 | a 100.000 |
|---|---|---|---|
| gpt2-small | — | 27.9 ± 1.0 | 30.0 ± 0.2 |
| gpt2-medium | — | 27.2 ± 1.0 | 29.4 ± 0.6 |
| gpt2-large | — | 27.9 ± 0.7 | 29.3 ± 0.6 |
| gpt2-xl | 15.0 ± 1.6 | 28.5 ± 0.7 | 29.3 ± 0.5 |
| gemma-2-2b | 24.1 ± 1.1 | 28.1 ± 0.4 | 28.9 ± 0.5 |

Lettura onesta: da 10.000 a 100.000 il guadagno è meno di un item per xl, large e gemma (circa due per small e
medium). Il run lungo serve alle code (p ≈ 10⁻⁶: una soluzione per xl, due per gemma), alle risposte e al confronto
pass@k contro majority@k, non a cambiare il numero di item. Reachability (pass@k) non è findability
(majority@k, vicino al greedy): è questo il contrasto che rende interessante lo scritto.

## 5. Addendum A7 (esplorativo) — registrato prima di generare

- Una sola cella (T = 1, top_p = 1), **100.000 estrazioni**, 30 item guillotine.
- Modelli: gpt2-xl e gemma-2-2b (primari); gpt2-large, gpt2-medium e gpt2-small come replica di scala
  (domanda dichiarata: la curva pass@k cambia con la dimensione dentro la famiglia GPT-2?).
- Valutazione **a posteriori sui prefissi** (10.000, 20.000, … 100.000): le sementi dipendono dall'indice
  dell'estrazione, quindi le prime k sono un campione iid valido.
- Quantità: item con ≥ 1 successo contro E_k; successi contro Binomiale(k, p) per item; pass@k contro majority@k;
  risposte distinte e rango della soluzione come parola intera in funzione di k.
- «Anomalo» = successi a 100.000 fuori dall'intervallo binomiale esatto al 99.9% (attesi circa 0.03 per modello);
  un totale fuori da ±2 sd da E_k indica un problema. Tutto il resto è post hoc.
- Attivazioni: non si salvano durante il run (stesso prompt per tutte le estrazioni). Un eventuale insieme di
  contrasto (soluzione, risposta greedy, errori frequenti, eco degli indizi) si decide dopo, con una domanda.

## 6. Cambiamenti al codice (la produzione resta identica)

- `config/study2_k100000.yaml` (nuovo): una cella, 100.000 estrazioni, solo guillotine, `output.summary_suffix`.
- `data/prompt_variants.yaml`: alias `C_fewshot_k100000` (YAML merge con `C_fewshot`: stesso testo, sementi e
  cartelle diverse).
- `scripts/06_run_production.py`: categorie di default dalla configurazione; `--n-iterations` solo con
  `--limit-items`; il riepilogo finale non sovrascrive `production_summary_<modello>.json`.
- `tests/test_k100000_config.py` (nuovo, 3 test): prompt identico a `C_fewshot` per tutti i 30 item, griglia di
  100.001 righe, sementi e cartelle distinte dalla produzione.
- Documenti: `PIANO_ANALISI_M3.md` (A5, A6, A7), `deviazioni.md` (righe del 17/11), disegno v18.

## 7. Prova generale (gpt2-small, 2 item, 2.000 estrazioni)

Riuscita: 8 secondi, 0 fallimenti. 2.001 righe per item, sementi tutte distinte e nessuna coincidente con la
produzione; frequenza osservata del primo token compatibile con p (guillo_01: 37 contro 31.9 attesi, p-value 0.37;
guillo_02: 63 contro 74.1, p-value 0.21); `logits_last` e `tokens` dell'h5 rigenerato **identici bit per bit** a
quelli della produzione; il riepilogo di produzione non è stato toccato.

## 8. Piano di esecuzione

| quando | cosa | tempo stimato |
|---|---|---|
| mer 18/11, ore 5 | `--models gpt2-xl gpt2-large gpt2-medium gpt2-small` | circa 13 h (5 + 3,7 + 2,6 + 1,5) |
| gio 19/11 | `--models gemma-2-2b` | circa 13 h (stima sbagliata: il run è durato 19,5 h, vedi `deviazioni.md`, 21/11) |

Comando: `python scripts/06_run_production.py --config config/study2_k100000.yaml --models ...`

I tempi per large, medium e gemma sono stime scalate dalle misure di `scripts/05`; la prima riga `ETA` del log
dirà se reggono. Prima di partire: commit, sospensione e aggiornamenti di Windows disattivati, GPU libera (un
errore di memoria ferma tutta la catena). Se si interrompe, si rilancia lo stesso comando: si perdono al massimo
10 minuti su xl e 26 su gemma. Spazio: circa 20 GB (xl) e 13 GB (gemma) di h5.

## 9. Ancora aperto

- Codice di analisi A7 (prefissi, E_k contro osservato, pass@k contro majority@k, item anomali): da scrivere e
  provare sui due file di prova mentre i modelli girano.
- A6b: E_k sull'intera griglia (nessuna cella scelta a posteriori) per k ∈ {1, 3, 10, 30, 100, 300, 1.000, 10.000}.
- `item_accuracy_article1.csv` (serve a H2–H3), `verified_by_author`, C11.
- Tassonomia degli errori su 150 risposte greedy (Luca codifica alla cieca, Claude secondo valutatore dichiarato):
  proposta, non decisa.
- «Scheda di riporto» (riportare T, top_p, n e la distribuzione, non una cifra): proposta per la parte finale
  dello scritto.
- Calcolo di cross-entropia, perplexity e bit per carattere: discusso il 17/11 come fuori dal disegno; implementato il 21/11 come misura analitica sul primo token nell'analisi A7 (vedi `PIANO_ANALISI_M3.md`).
- Candidatura ENIA entro inizio dicembre; scritto di circa 10 pagine in italiano, poi traduzione in inglese.

## 10. Note pratiche

- Dopo ogni commit via ponte: ristagiare il file e confrontare l'md5. Oggi una scrittura di `deviazioni.md` sul
  disco è stata ripristinata alla versione precedente (forse git o un editor): rimessa e riverificata.
- Se `outputs_rehearsal/` resta sul disco non dà problemi: i test accorciati vanno lì per costruzione.
- Il notebook `m3_analysis.ipynb` sul disco è la versione pulita; la copia eseguita va rigenerata rieseguendolo.
