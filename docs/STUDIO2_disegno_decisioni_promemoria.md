# Studio 2 — Guillotine: guardare dentro i modelli
## Disegno, decisioni, controlli, starter pack e promemoria per Claude

> **Aggiornamento v0.4 — 17 novembre 2026:** Fase 5 (produzione) completata il 22/10 sera per cinque modelli (gpt2-xl, gemma-2-2b, gpt2-large, gpt2-medium, gpt2-small), 60/60 item ciascuno, 0 falliti. Esito, provenienza e stato delle verifiche: sez. 4.9 e 16. **Nessun dato di produzione è stato ancora analizzato: H2–H6 restano non viste.**
> Versione: **v0.3 — 22 ottobre 2026 (pomeriggio inoltrato)**: disegno + esiti delle Fasi 1–3 (pilota chiuso) + codice della Fase 4 scritto e provato su un mini-modello. v0.2 = pilota; v0.1 = bozza del mattino.
> Autori: Luca A. Bianchini, con Claude
> Stato: **disegno approvato da Luca per punti (colonna "Stato" della sez. 5); pilota chiuso; Fase 4: codice scritto, da eseguire su GPU con `scripts/05_phase4_one_item.py` (nessun risultato ancora).** Cosa resta aperto: sez. 16 e `docs/PILOTA_risultati_e_scelte_fase4.md`.
> Questo file è anche la "pre-registrazione" dello studio: le ipotesi e i criteri qui sotto vanno fissati *prima* di vedere i dati nuovi. Ogni scostamento successivo si annota in `docs/deviazioni.md` con data e motivo.
> **[v0.2] Cosa è cambiato dopo aver visto i dati del pilota** è marcato con **[v0.2]** e ha una riga in `deviazioni.md`. Il pilota è *dato di sviluppo*: le ipotesi confermative (H2–H6), l'accuratezza per item e la correlazione con l'articolo 1 **non sono state calcolate né viste**.

---

## 0. Come usare questo documento

1. Le sezioni 1–10 spiegano **perché** ripartiamo, **cosa** vogliamo misurare e **come**.
2. La sezione 11 contiene i comandi per creare la cartella nuova; la 12 i **file pronti da copiare**; la 13 dice cosa riprendere dal vecchio progetto.
3. La sezione 15 è il **promemoria per Claude**: serve a riprendere il lavoro in una conversazione nuova senza perdere il filo.
4. Esiti dettagliati del pilota e scelte per la Fase 4: `docs/PILOTA_risultati_e_scelte_fase4.md` (numeri, tabelle, rischi).
5. Convenzione: **[V]** = verificato direttamente (codice o dati letti), **[D]** = deciso (da Luca), **[P]** = proposta mia non ancora confermata, **[?]** = ipotesi o cosa ancora da verificare, **[v0.2]** = aggiunto o modificato dopo il pilota; **[v0.3]** = aggiunto con la Fase 4.

---

## 1. Perché ripartiamo (diagnosi, tutta verificata sul codice e sui dati reali)

Lo Studio 1 (vecchio repo `D:\MechInt`) ha prodotto dati ingegneristicamente solidi (integrità, checkpoint, conversioni H5, bug dei blocchi risolti) ma con un disegno sperimentale che non regge una conclusione scientifica. I problemi:

| # | Problema | Evidenza | Conseguenza |
|---|---|---|---|
| F1 | **Il compito non viene posto al modello.** Il prompt è una lista nuda (`w1, w2, w3, w4, ? =`), senza istruzioni né esempi risolti. | Parquet reali: gpt2-xl a T=0.1 ripete `\n\ngluteus` (guillotine) e `w1, w4` (RAT); Gemma produce `1000` / `0x00`. [V] | Il "fallimento" misurato è in gran parte un effetto del formato, non della capacità di associare. |
| F2 | **`k_examples: 4` taglia il quinto indizio** della guillotine (`stimuli[:k]`). | `prompt_loader.py`; colonna `k_examples=4` nel parquet gemma; `k_examples: 4` in entrambi gli yaml. Non controllata la colonna nel parquet gpt2-xl. [V parziale] | La guillotine è stata mostrata con 4 indizi su 5; il confronto "RAT 3 indizi vs guillotine 5" era in realtà 3 vs 4. |
| F3 | **RAT: la risposta attesa non viene mai caricata.** I JSON hanno `expected_answer` (singolare), il loader legge `expected_answers` (plurale). | `expected_answers_json = []` nei parquet RAT di entrambi i modelli; `heavy_feature_table.parquet`: `correct_rate = 0` e `expected_rank_min` assente per tutti i 312 item RAT. [V] | "Il RAT non ha nessun prompt corretto" in quel notebook è un artefatto. Correlazioni e analisi della lacuna di conoscenza sul RAT non valgono. |
| F4 | **Variante del token target probabilmente sbagliata.** Dopo `=` o `Answer:` il modello predice `" word"` (con spazio); `logits_extractor.py` cerca la stringa nuda nel vocabolario, `heavy_data_analysis.py` prova prima la variante nuda. | Lettura del codice [V]. Impatto numerico **non misurato** (i tokenizer non sono raggiungibili dal cloud) → `scripts/01_token_check.py`. | Rank e probabilità del target nei parquet vanno ricalcolati. |
| F5 | **Gemma: il primo token non è la risposta.** Gemma separa lo spazio dalle cifre; il primo token predetto è `▁` isolato. | Parquet gemma guillotine: `▁` con p≈0.9999 a T=0.1, p≈0.24 a T=1. [V] | Entropia e rank del target "alla posizione 1" non misurano la risposta, che comincia al token 2. |
| F6 | **`entropy_final` è analitica.** È calcolata dai logit del prompt (cachati una volta) con T e top_p applicati in numpy: costante nelle 100 iterazioni. | `main.py` + `logits_extractor.py`. [V] | Le heatmap di entropia sono funzioni esatte dei logit: le 15.001 generazioni non servono per quelle. Servono per i token 2–5 e per la validazione del campionatore. |
| F7 | **Pseudo-replicazione.** I p-value a livello di riga (es. 1e-137 sulla guillotine) trattano 450.000 righe come indipendenti. | Le risposte corrette vengono da pochi prompt (es. `guillo_03` da solo 3.1%). [V] | Il vero n è 30 item. Ogni inferenza va fatta a livello di item. |
| F8 | **`SeedManager` dipende dall'ordine delle chiamate, non dalla chiave.** Dopo un resume (prompt già completati saltati) i seed degli altri prompt cambiano. In più i seed sono a 32 bit: collisioni attese per paradosso del compleanno (~95 su 906k seed). | Simulazione con il codice vecchio: dopo un resume simulato **6 seed su 6 diversi** da una corsa pulita. [V] I seed *salvati* nel parquet restano validi per riprodurre quella specifica run; non è riproducibile "rigenerare dalla chiave". | Riscritto in V2 (sez. 12, `seed_manager.py`, con test). |
| F9 | **Precisione.** Le corse erano in float16 (yaml gemma) e le attivazioni salvate in float16. | `experiments_gemma2.yaml`, `storage_writer.py`. [V] | I SAE sono addestrati a precisione più alta; l'arrotondamento in fp16 può pesare su Gemma. V2: float32 per i modelli ≤ 3B. |
| F10 | **Prompt diverso dall'articolo 1.** L'articolo ha usato un prompt di istruzione su modelli instruct; lo Studio 1 una lista nuda su modelli base. | Articolo, sezione *Prompt*. [V] | I due lavori non sono comparabili. Il seguito deve ripartire dallo stesso stimolo (adattato e documentato). |

**Cosa NON è un problema:** la lunghezza del contesto. GPT-2 (tutte le taglie) ha 1024 token, Pythia 2048, Gemma-2 8192 (Gemma 3: da verificare). Il nostro prompt, anche con esempi, sta sotto i 150 token. Quello che i modelli base non fanno bene è *seguire un'istruzione*; il few-shot (esempi risolti) è il formato che sanno continuare. [V per le lunghezze note; la preferenza few-shot è da confermare col pilota]

**[v0.2] Esito delle verifiche su F4, F5 e sulla preferenza few-shot (tutte [V], eseguite da Luca il 22/10):**
- **F4 (token target).** `scripts/01_token_check.py` su 33 soluzioni (30 + 3 demo). A token singolo con spazio e grafia del dataset: gpt2 31/33, Gemma 32/33. Senza spazio e minuscolo (la variante cercata dallo Studio 1): 22/33 e 28/33. Con spazio e maiuscolo: 24/33 e 31/33; tutto maiuscolo con spazio: 5/33 e 23/33. Il confine contesto+soluzione tokenizza come la concatenazione dei due pezzi 33/33 su entrambi i tokenizer. Conclusione: il lookup dello Studio 1 cercava un token diverso da quello che il modello predice dopo `=`; i rank e le probabilità del target nei vecchi parquet vanno considerati non affidabili e comunque non si riusano.
- **F5 (Gemma, primo token spazzatura).** Massa di probabilità su token senza caratteri alfabetici al primo token (27 + 27 item): Gemma 0.57 (A), 0.46 (B), 0.65 (D) contro 0.011 con il few-shot (C); il token più probabile è spazzatura nell'89–100% degli item in A/B/D contro il 2% in C. F5 è quindi in gran parte un effetto del formato del prompt, non una proprietà del modello.
- **Few-shot.** Confermato come formato (variante C) dal pilota, ma con un effetto collaterale che va tenuto presente: vedi "anti-copia" in sez. 4.3.

---

## 2. Cosa resta valido dello Studio 1 (e come chiamarlo)

| Risorsa | Stato | Uso in V2 |
|---|---|---|
| Residual stream e SAE (layer 12) salvati per i 372 prompt × 2 modelli | Validi **per quel prompt** (bare, 4 indizi per la guillotine) | "Condizione prompt nudo", pilota storico. Non si mescola con V2. |
| `generated_text` di tutte le corse | Valido come tale; correttezza RAT da ricalcolare con il loader corretto | Idem. Il RAT (26 parti × 2 modelli) è **parcheggiato**, non buttato. |
| `entropy_final`, top-100 token | Validi come definiti (primo token, post T/top_p) | Idem. |
| Infrastruttura: checkpoint, fix contatore blocchi, conversione H5, `consolidate_heavy_data.py` | Valida | Si copia solo ciò che serve (sez. 13). |
| Dataset: 30 item guillotine (5 indizi) + 30 sanitize appaiati | Valido | Copiato in `data/`. |
| Tutta l'analisi sulla tabella da 13 feature (`heavy_feature_table.parquet`, notebook) | **Esplorativa**; per il RAT invalida (F3) | Non riusata come risultato. |

---

## 3. Obiettivo e domande di ricerca

**Obiettivo.** Continuazione logica dell'articolo 1 (*Idioms, Polysemy, and Lexical Collocations Across AI Models*): dopo aver misurato *cosa rispondono* 127 modelli, guardare *cosa succede dentro* modelli piccoli e aperti, sugli stessi 30 item, e come la griglia di campionamento (T, top_p) trasforma quello stato interno in risposte. Risponde ai punti "Future research" dell'articolo: MI/XAI, temperature oltre 1, variazione di top_p.

**Criterio esterno già disponibile.** L'articolo 1 ha misurato per ogni item l'accuratezza su 108 modelli open-weight (da 0.000 per `guillo_10`/`guillo_09`/`guillo_23` a 0.895 per `guillo_17`) e su 16 commerciali (rho tra i due = 0.866). È una difficoltà empirica continua, agganciabile per `prompt_id`. **Serve la tabella per item** (vedi sez. 10: file `item_accuracy_article1.csv`).

**Domande (numerazione in continuità con l'articolo 1, che aveva RQ1–RQ6):**

- **RQ7 — Rappresentazione interna.** La soluzione è rappresentata internamente (log-probabilità, rank) e da quale layer emerge, nella guillotine rispetto alla sanitize?
- **RQ8 — Difficoltà.** Gli indicatori interni dei modelli piccoli seguono la difficoltà empirica misurata dai 108 modelli dell'articolo 1?
- **RQ9 — Lettura tramite campionamento.** Come la griglia (T da 0.1 a 1.5, top_p da 0.1 a 1.0) trasforma la distribuzione interna del primo token in risposte? Esistono punti di transizione per item, e dipendono dalla difficoltà?
- **RQ10 — Feature (solo Gemma, esplorativa).** Quali feature SAE distinguono gli item facili da quelli difficili?
- **RQ11 — Cross-model.** L'ordinamento degli item per segnale interno è concorde tra gpt2-xl e Gemma-2-2b?

### 3.1 Ipotesi pre-registrate

| ID | Ipotesi | Cosa la falsifica |
|---|---|---|
| H1a | **[v0.2] Validità dello strumento (gate, parte 1).** Nel controllo Q/A indipendente dal compito (`data/instrument_control_qa.json`, 20 prompt banali con due dimostrazioni non correlate, ad es. `Q: What do bees make?\nA: honey`) la risposta è nei top-5 al layer finale per ≥ 80% degli item a token singolo. Soglia e k dichiarati prima dell'esecuzione; **la v2 del controllo è definitiva** (la v1, a frasi aperte, era mal progettata: vedi `deviazioni.md`). | Se non vale per un modello, il logit lens non misura ciò che crediamo: ci si ferma e si cambia strumento. **Esito 22/10: gpt2-xl 16/20 (esattamente 80%: PASS al limite), gemma-2-2b 20/20 (PASS).** |
| H1b | **[v0.2] Gate sanitize (parte 2, diagnostica).** Nella sanitize (soluzione scritta 5 volte) la soluzione è nei top-5 al layer finale per ≥ 80% degli item. Si riporta, ma **non decide da sola** il prompt. | Un fallimento non invalida lo strumento (H1a lo controlla) ma indica che il modello applica una regola del compito ("la risposta non è un indizio") appresa dalle dimostrazioni: ipotesi, non dimostrata. **Esito 22/10 (prompt C, dimostrazioni esterne): gpt2-xl 28/30 (93%), gemma-2-2b 26/30 (87%): PASS.** |
| H2 | La log-probabilità della soluzione (M1) è correlata positivamente con l'accuratezza per item dell'articolo 1 (Spearman, n = 30). | L'intervallo di confidenza bootstrap (per item) include 0 o è negativo. |
| H3 | Il layer di emergenza (M2) è più precoce negli item facili (rho negativo con l'accuratezza). | Come sopra. |
| H4 | **Validazione del campionatore.** La frequenza osservata del primo token corretto per cella coincide con la probabilità analitica (M3): la copertura degli intervalli binomiali al 95% non è significativamente sotto il 95%. | Copertura sistematicamente più bassa → bug nel campionatore (top_p, seed per riga, precisione). |
| H5 | *(Esplorativa, Gemma)* Esistono feature SAE (layer 12 e altri) associate alla difficoltà, dopo correzione FDR. | Nessuna feature sopravvive all'FDR: si riporta come risultato nullo. |
| H6 | Il segnale interno ordina gli item in modo concorde tra i due modelli (Spearman tra M1 di gpt2-xl e M1 di Gemma). | Rho non distinguibile da 0. |

### 3.2 Misure primarie (definite prima dei dati)

- **M1 — log-probabilità della soluzione.** Log-prob della sequenza della soluzione (teacher forcing) dopo il prompt. *Variante primaria* **[v0.2]:** `" word"` con spazio e **con la grafia del dataset** (`space_as_written`; l'unica soluzione non minuscola è `PC`, `guillo_10`). *Sensibilità:* `" word"` minuscolo, `" Word"`, `"word"` senza spazio, `" WORD"`. Per le soluzioni multi-token (gpt2: `guillo_09`, `guillo_14`; Gemma: `guillo_09`) M1 usa la sequenza intera, M2 e M3 solo il primo pezzo; si riporta anche l'analisi senza questi item (decisione di Luca, presa prima di nuovi dati).
- **M2 — layer di emergenza.** Primo layer da cui il primo token della soluzione resta nei top-K (K = 10 primario; sensibilità K = 1, 5, 50), via logit lens sul residuo dell'ultima posizione.
- **M3 — probabilità analitica di primo token corretto per cella (T, top_p).** Dai logit grezzi salvati, con la stessa trasformazione del campionatore. Per soluzioni multi-token vale il *primo* token (limite dichiarato); il match di stringa intera si misura sui campioni.
- **Comportamentali (come articolo 1):** `exact_match`, `same_root`, `is_clue_echo`, confronto case-insensitive. La revisione manuale dei sinonimi non si ripete (i modelli piccoli producono per lo più testo non sensato); se serve, solo su sotto-campione dichiarato.

### 3.3 Unità di analisi e statistica

- **Unità = item (n = 30).** Mai inferenza a livello di riga. Le 100 iterazioni per cella servono a stimare proporzioni *dentro* l'item.
- Spearman con bootstrap per item (2.000 ricampionamenti, come l'articolo 1); intervalli di Wilson per le proporzioni; Wilcoxon appaiato guillotine/sanitize (appaiamento via `source_prompt_id`); FDR (Benjamini-Hochberg) su tutte le famiglie di test; LOOCV se si adattano curve.
- Con n = 30 la potenza è limitata: va scritto come limite, come nell'articolo 1.

---

## 4. Disegno

### 4.1 Item
30 item guillotine (5 indizi, **nessun slicing**) + 30 sanitize appaiati (stessa soluzione ripetuta 5 volte; `source_prompt_id` → `guillo_NN`). Ordine degli indizi fisso (come nel dataset); un'eventuale permutazione per robustezza è rimandata e va dichiarata come limite.

### 4.2 Modelli
- **Ondata 1:** `gpt2-xl` e `gemma-2-2b` (base). Entrambi in float32 (6 GB e 10 GB di pesi: stanno in 16 GB).
- **Ondata 2 (solo dopo l'analisi dell'ondata 1, ognuno con una domanda dichiarata):** serie di scala. GPT-2 (small/medium/large/xl, stessi dati) ed eventualmente Pythia (stessa famiglia, stesso tokenizzatore). Pythia 6.9B in bfloat16, al limite dei 16 GB. Gemma 3 (270M/1B/4B) con i suoi SAE (Gemma Scope 2): compatibilità con TransformerLens **da verificare**. **[v0.4]** Della serie GPT-2 è stata anticipata solo la *generazione* di small/medium/large (D28); l'analisi resta dopo quella dell'ondata 1. Pythia-2.8b non si carica con la versione installata di TransformerLens (vedi `deviazioni.md`).
- Limite noto (disegno originale §2.7): si confrontano comportamento e ordinamenti, non circuiti tra architetture diverse. I SAE esistono solo su Gemma.

### 4.3 Prompt (4 varianti testate nel pilota; scelta fatta)
File: `data/prompt_variants.yaml`. A = articolo alla lettera (target in maiuscolo); B = articolo senza "uppercase" + `Answer:`; C = few-shot compatto con 3 item dimostrativi **esterni ai 30**; D = lista nuda a 5 indizi (controllo). I criteri di scelta (sez. 7) **non** usano la correlazione con l'accuratezza dell'articolo 1: sceglierlo guardando l'esito sarebbe overfitting del ricercatore.

**[v0.2] Scelta (22/10, confermata da Luca): variante C_fewshot per entrambi i modelli**, con tre dimostrazioni esterne scritte e riviste da Luca (`data/demo_items.json`), in quest'ordine fisso (aggettivo, verbo, sostantivo): `snow, ice, winter, freezer, wind → cold`; `pen, paper, letter, author, keyboard → write`; `keel, cleats, hull, rudder, cockpit → boat`. Controllo automatico C5: nessuna soluzione né indizio dei demo coincide con una soluzione o un indizio dei 30 + 30 item. La sensibilità all'ordine dei demo **non è testata**: limite dichiarato. Il prompt non termina mai con uno spazio (lo spazio appartiene al token della risposta).

**[v0.2] "Anti-copia" (ipotesi mia, non dimostrata).** Con i demo il modello può imparare la regola "la risposta non è mai uno degli indizi". Nella sanitize la risposta *è* un indizio (ripetuto 5 volte): un modello che ha capito il compito può quindi sbagliare la sanitize senza che lo strumento sia difettoso. Indizi a favore: i fallimenti di Gemma erano sostituzioni con un associato (es. `pressure` → `high`, `water`, `cooker`); con un solo demo (C1, 27 + 27 item, demo interni) la sanitize di Gemma resta a 21/27 (22/27 dopo la correzione di `PC`, D16), quindi la regola non sembra dipendere dal numero di esempi. Indizio contro: con i demo esterni (cold/write/boat) Gemma passa 26/30, quindi parte dell'effetto potrebbe dipendere da *quali* demo (ma gli insiemi di item sono diversi, 27 contro 30: il confronto non è diretto). Per questo H1 è stato scisso (H1a/H1b).

### 4.4 Precisione
Una sola precisione per estrazione e campionamento (float32 per ≤ 3B), così il confronto analitico/empirico (H4) non è inquinato da differenze numeriche. La precisione va nei metadati di ogni file.

### 4.5 Campionamento e seed
- Griglia A come Studio 1: 15 temperature × 10 top_p + T = 0 una volta = **151 celle**, 100 iterazioni → **15.001 righe per item/modello**.
- **Campionatore proprio**, batchato: un batch = le 100 iterazioni di una cella; forward pass in batch con KV cache (o ricalcolo), logit **solo dell'ultima posizione** (con vocabolario da 256k, calcolarli su tutte le posizioni per 100 sequenze richiederebbe ~10 GB); `torch.Generator` per riga, inizializzato con il seed a 64 bit di quella riga.
- Seed: `SeedManager` riscritto, **funzione pura della chiave** `(modello, variante, categoria, item, T, top_p, top_k, iterazione)`.
- `max_new_tokens = 5` (da rivedere nel pilota: soluzioni multi-token, cifre di Gemma). Generazione a lunghezza fissa (nessuno stop su EOS).
- Il guadagno di tempo del batching è **da misurare** nel pilota (la nota prestazioni del vecchio progetto ipotizzava un ordine di grandezza). Stima di partenza di Luca per il vecchio metodo: ~30 ore per guillotine + sanitize.

### 4.6 Estrazione: salviamo le attivazioni grezze, i SAE si applicano dopo
Principio: **salvare i tensori che servono, derivare dopo**. Per ogni layer e **tutte** le posizioni del prompt (float32):

| Cosa | Hook TransformerLens (indicativo) | Perché |
|---|---|---|
| Embedding | `hook_embed` (+ `hook_pos_embed` su GPT-2) | Base per ricostruire il residuo |
| Residuo dopo il layer | `blocks.L.hook_resid_post` | SAE sul residuo, logit lens, probing |
| Uscite delle testine prima di W_O | `blocks.L.attn.hook_z` | SAE di attenzione (credo siano addestrati qui: **[?] da verificare**) |
| Uscita dell'attenzione | `blocks.L.hook_attn_out` | Analisi per componente |
| Ingresso dell'MLP (normalizzato) | `blocks.L.ln2.hook_normalized` | Transcoder (ingresso→uscita MLP) |
| Uscita dell'MLP | `blocks.L.hook_mlp_out` | SAE MLP, transcoder |
| Attivazioni dei neuroni MLP | `blocks.L.mlp.hook_post` | Analisi a livello di neurone |
| Pattern di attenzione | `blocks.L.attn.hook_pattern` | Quali indizi guarda l'ultimo token |
| Logit ultima posizione | (fp32, vocabolario intero) | Qualunque griglia si ricostruisce senza modello |
| Log-prob della soluzione | teacher forcing, varianti di token | M1 anche per soluzioni multi-token |

**[v0.2] Punti di aggancio verificati (layer 12, Gemma-2-2b, SAELens 6.46.1; gli altri layer non sono stati controllati):**

| SAE (Gemma Scope, 16k, JumpReLU) | `hook_name` | `d_in` | L0 canonico |
|---|---|---|---|
| residuo (`res`) | `blocks.12.hook_resid_post` | 2304 | 82 |
| attenzione (`att`) | `blocks.12.attn.hook_z` (8 testine × 256, appiattito) | 2048 | 85 |
| uscita MLP (`mlp`) | `blocks.12.hook_mlp_out` | 2304 | 108 |
| transcoder | ingresso `blocks.12.ln2.hook_normalized` → uscita `blocks.12.hook_mlp_out` | 2304 | 6 (unico disponibile) |

Tutti addestrati con `prepend_bos=True`. Il BOS ha norma ≈ 12–13× quella degli altri token sul residuo (1946 contro 150–160), ≈3× su `hook_mlp_out`, ≈2.5–2.7× su `attn.hook_z`: **la posizione 0 si salva ma si esclude dalle statistiche SAE** (D19). Qualità di ricostruzione (BOS escluso), varianza spiegata su 20 paragrafi generici: residuo 0.813, attn 0.739, mlp_out 0.625, transcoder 0.314; su 10 prompt del pilota: 0.770, 0.591, 0.576, 0.160. Sweep di L0 sul residuo (10 prompt del pilota): L0 misurato 23 / 45 / 92 / 212 / 583 → 0.682 / 0.723 / 0.770 / 0.822 / 0.904 (monotono: più feature attive, ricostruzione migliore, interpretabilità tipicamente peggiore). **Lettura onesta:** residuo e attn sono usabili; `mlp_out` e transcoder sono ambigui, e può darsi che `hook_mlp_out` di TransformerLens non sia esattamente il tensore visto in addestramento: **da chiarire prima di fare analisi su di essi** (alternativa: ricalcolare l'uscita grezza dell'MLP da `mlp.hook_post` · W_out). **La politica L0 non è decisa** (canonico = proposta; robustezza prevista con L0 41 e 176 sul residuo). Logit di Gemma: il modello usa il softcap; si salvano i logit *come emessi* (dopo softcap), perché H4 deve ricostruire esattamente ciò che il campionatore usa; i rank non cambiano.

~~La lista esatta dei punti di aggancio si fissa dopo `scripts/00_sae_hook_check.py`~~ (fatto: vedi sopra), che stampa l'`hook_name` di ogni SAE candidato (nomi e id in SAELens; non scaricabili dal cloud). **Validazione "SAE dopo"**: su un prompt, SAE applicato alle attivazioni salvate = SAE applicato dal vivo sul modello (entro tolleranza). Se non coincide, il percorso offline non è utilizzabile e va corretto prima di produrre i dati.

Ordine di grandezza (calcolato): 70–85 MB per item a 60 token e 160–240 MB a 150 token (gpt2-xl e gemma-2-2b, esclusi z e ingresso MLP che aggiungono qualche decina di MB). Sono ~10–20 GB per modello su 60 item: il disco non è un vincolo. Il pilota salva il minimo (ultima posizione + logit); l'estrazione completa si fa solo sulla variante scelta.

Cosa **non** si può fare dopo: interventi durante la forward pass (ablation, steering, patching) e grafi di attribuzione (circuit-tracer). Servono nuove esecuzioni, che con 60 prompt costano minuti.

### 4.7 Formato di storage
- **Attivazioni:** un file HDF5 per (modello, variante, item): `outputs/activations/{model}/{variant}/{prompt_id}.h5`. Attributo `complete=True` scritto **per ultimo**; il resume considera valido solo un file completo. Niente più passaggio Zarr→H5 e niente classe di bug da sovrascrittura.
- **Generazioni:** Parquet per (modello, variante, categoria). Colonne: `run_id, model_id, variant, category, prompt_id, temperature, top_p, iteration, seed (uint64), generated_text, token_ids, first_token_id, entropy_cell, p_first_token_solution, content_checksum`.
- **Metadati obbligatori in ogni file:** hash git, versioni delle librerie, dtype, device, `seed_master`, testo del prompt, tokenizzazione.
- **Checkpoint:** chiave `modello__variante__categoria__item`; `mark_done` solo dopo la chiusura di tutti i file dell'unità.

### 4.8 Implementazione della Fase 4 [v0.3]
Codice nuovo (tutto in inglese, nel repo): `guillomi/sampling.py` (griglia da 151 celle; **un'unica** `transform_logits` per T/top_p, usata sia dal campionatore sia dall'analitico M3, fissata da test contro l'implementazione numpy dello Studio 1), `generation.py` (campionatore a batch con KV cache), `extraction.py`, `storage.py` (scritture atomiche, controlli di completezza), `pipeline.py` (`ItemRunner`); script `05_phase4_one_item.py` (prova su un item) e `06_run_production.py` (corsa completa); test `test_sampling.py`, `test_storage.py`, `test_pipeline_resume.py`.

**Come funziona (e perché):**
- *Estrazione:* un forward pass per item con tutti gli hook di `study2.yaml` per ogni layer e posizione, float32, in `outputs/activations/{modello}/{variante}/{item}.h5`. Contiene anche `logits_last` (come emessi dal modello, softcap incluso), per ogni variante di soluzione la log-prob teacher-forced (M1, anche multi-token), rank e log-prob del primo token all'uscita **e a ogni layer** (logit lens: M2 si deriva dai rank), e i metadati (hash git, versioni, testo del prompt, `tl_processing`).
- *Campionamento:* il primo token si estrae da `transform_logits(logits_last)`, una volta per cella e per 100 righe; i token 2–5 richiedono un forward pass per riga con la KV cache del prompt copiata sul batch. Un `torch.Generator` per riga, seed a 64 bit dalla chiave `(modello, variante, categoria, item, T, top_p, top_k, iterazione)`. `micro_batch` = righe per forward pass dentro la cella (gpt2-xl 50, misurato; Gemma 50, provvisorio), registrato in ogni output; la sua influenza sugli ultimi bit dei logit si **misura** (C9). Modalità `full` (ricalcolo completo) esiste solo come riferimento per verificare la KV cache.
- *Ripresa dopo interruzione:* (1) niente viene scritto col nome definitivo prima di essere finito (file `.tmp` + rinomina atomica); (2) un file è creduto solo dopo un controllo: HDF5 con attributo `complete` scritto per ultimo, Parquet con il numero di righe atteso; (3) l'unità minima salvata è il **blocco di temperatura** (1000 righe; T = 0 da sola), quindi un'interruzione perde al massimo un blocco di un item; (4) il tracker dei checkpoint è solo un indice: se dice "fatto" ma i file mancano o sono danneggiati, l'item si rifà. Provato: un Ctrl-C simulato a metà item, rilancio, file finale **identico** (token e checksum) a una corsa non interrotta.
- *Verifiche del codice* (`05`): A estrazione e tempi, B tempi del campionatore e VRAM per micro-batch, C KV cache contro ricalcolo completo, D C9, E C8 (10.000 estrazioni contro la distribuzione analitica, copertura binomiale al 95% e nessuna estrazione fuori dal nucleo), F C3 reale (`--c3`, solo Gemma).
- *Stato delle prove:* nel cloud su mini-modelli a pesi casuali (tipo GPT-2 e tipo Gemma-2) la KV cache e il ricalcolo completo danno gli stessi token e la ripresa funziona; poi la prima esecuzione di `05` di Luca sui modelli veri (sotto).

**Esito della prima esecuzione di `05` (Luca, 22/10, item `guillo_01`, scheda da 16 GB) [V]:**

| | gpt2-xl | gemma-2-2b |
|---|---|---|
| hook salvati, token del prompt | 338, 103 | 183, 96 |
| estrazione | 0.67 s, file da 337 MB | 1.32 s, file da 214 MB |
| cella da 100 righe | 0.62–0.73 s (micro-batch 50) | 1.1 s senza nucleo, **3.8 s con top_p < 1** (prima dell'accelerazione, vedi sotto) |
| item (150 celle + greedy), 60 item | 1.6 min, **≈ 1.6 h** | 7.8 min, ≈ 7.8 h (prima dell'accelerazione) |
| picco VRAM | 10.5 GB con micro-batch 50; con 100: 13.8 GB e 10 s (pressione di memoria); con 25: 0.96 s | **17.8 GB con micro-batch 100 su 16 GB**: il driver sposta memoria nella RAM di sistema |
| KV cache = ricalcolo completo | 8/8 righe, scarto sui logit 1.1e-4 | 8/8, 9.8e-5 |
| C9 (stessa cella due volte; micro-batch 25/50/100) | 100/100 identiche | 100/100 identiche |
| C8 (10.000 estrazioni, token più probabili contro il binomiale al 95%) | 62/65 coperti (95%), 0 estrazioni fuori dal nucleo | 31/33 (94%; un falso 0/1 su un token con p = 1, errore del mio controllo di Wilson al bordo, corretto), 0 fuori |
| C3 reale (SAE sulle attivazioni salvate contro SAE in un forward separato) | – | resid e attn: scarto **0.0**, stesso insieme di feature attive |

Lettura: la macchina funziona sui modelli veri. Limiti: un solo item e una sola cella per C9 (identiche in quella cella, non è una prova generale); la copertura C8 attesa è ≈ 95% per token, 27/30 è compatibile; gpt2-xl ha ≈ 20 GB di attivazioni per 60 item e Gemma ≈ 13 GB (dipende dalla lunghezza del prompt). Il costo di Gemma veniva dall'ordinamento float64 dell'intero vocabolario (256k) per le celle con top_p < 1: ora `transform_logits` ordina solo i 4096 token più probabili (con ricalcolo completo per le righe molto piatte; equivalenza verificata da un test, vedi `deviazioni.md`). **Da rifare:** `05` su Gemma (e un controllo rapido su gpt2-xl) per misurare tempi e VRAM dopo l'accelerazione, con micro-batch 50. **[v0.4] Fatto:** Gemma ≈ 1.57 s per cella, picco 16.6 GB su 17.1 GB (micro-batch 50, il minimo praticabile); `06` ora si ferma subito con un messaggio se la scheda finisce la memoria (nessun dato perso: si rilancia lo stesso comando).

### 4.9 Esito della produzione (Fase 5) [v0.4]

Eseguita da Luca il 22/10/2026 (sera) con `scripts/06_run_production.py`: 60/60 item per modello, 0 falliti, nessuna ripresa necessaria, tutte in float32, micro-batch 50, `max_new_tokens = 5`.

| Modello | Durata | Righe (60 × 15.001) | Attivazioni HDF5 (≈) | Codice registrato nei file |
|---|---|---|---|---|
| gpt2-xl | 1 h 30 | 900.060 | 20 GB | `cee4c349`, `git_dirty: true` (vedi nota) |
| gemma-2-2b | 3 h 55 | 900.060 | 12.7 GB | `8113269a`, pulito |
| gpt2-large | 1 h 00 | 900.060 | 12 GB | `8113269a`, pulito |
| gpt2-medium | 39 min | 900.060 | 6.4 GB | `8113269a`, pulito |
| gpt2-small | 28 min | 900.060 | 2.5 GB | `8113269a`, pulito |

Totale: 4.500.300 generazioni, ≈ 54 GB di attivazioni. I tempi coincidono con le stime di `05` (gpt2-xl 1.6 h stimate contro 1.5 h; Gemma 3.9 h contro 3.9 h).

**Verifiche eseguite [V]:** (a) elenco dei file di tutti i modelli: 60 Parquet, 60 `.meta.json` e 60 HDF5 ciascuno, nessun file temporaneo; tracker con 60 chiavi; riepilogo 60 fatti, 0 falliti. (b) gpt2-xl: lettura completa dei 60 Parquet: 15.001 righe ciascuno, 900.060 seed tutti distinti, 5 token per riga; C8 su scala di produzione sulle celle T > 0 e top_p = 1: 757 celle con probabilità non estreme, 8 con p < 0.01 (attese ≈ 7.6) e 2 con p < 0.001 (attese ≈ 0.8); 143 celle con probabilità ≈ 0 o ≈ 1 senza alcuna discordanza. (c) **[17/11] `scripts/07_verify_production.py`, eseguito da Luca su tutti e cinque i modelli: nessun problema** (300 item su 300; 4.500.300 seed distinti; HDF5: attributo `complete`, hook dichiarati presenti con l'asse delle posizioni corretto, prompt salvato = prompt della configurazione; greedy = argmax dei logit salvati; probabilità analitica a T = 1 e top_p = 1 = softmax dei logit salvati; `micro_batch` 50 in tutti i `.meta.json`). C8 su scala di produzione, celle con p non estreme: p < 0.01 in 1 (small), 2 (medium), 3 (large), 8 (xl), 6 (Gemma) contro ≈ 7–8 attese per modello; p < 0.001 in 0, 0, 1, 2, 1; nessun evento impossibile in nessun modello. Il numero di rifiuti è *sotto* l'atteso in 4 modelli su 5: è la direzione attesa da un test binomiale esatto (conservativo con n = 100 e probabilità piccole), non un segnale di eccesso; nessuna deviazione verso l'alto. **Scansione `--deep` (NaN/inf in ogni dataset HDF5) eseguita la sera del 17/11: nessun problema.**

**Cose da sapere sui metadati:**
- `transformer_lens` risulta `"unknown"` in tutti i file perché la libreria non espone `__version__`; la versione installata è quella del lock (3.5.1) e `storage.py` è stato corretto per le corse future.
- gpt2-xl riporta l'hash `cee4c349` ("first commit - pretest done", precedente al codice della Fase 4) con `git_dirty: true`. Il codice di produzione è stato committato subito dopo la corsa (`c024212`, 22/10 18:08 ora locale, "preparati sript per l'analisi degli item e fatti girare"): è un'inferenza dall'orario dei commit e dalla cronologia delle scritture, non dai file. Le altre quattro corse sono su `8113269a`, albero pulito.
- **Dato visto (descrittivo, non entra in nessun criterio):** gpt2-xl a T = 0, il primo token coincide con la soluzione in 4 item guillotine su 30 e in 23 sanitize su 30.


---

## 5. Registro delle decisioni

| ID | Decisione | Motivo |
|---|---|---|
| D1 | Studio 2 in un **progetto/cartella/repo/venv nuovi**; il vecchio non si tocca | Principio "una domanda di ricerca, un repo"; evita conflitti di nomi e di versioni |
| D2 | Solo guillotine + sanitize, 5 indizi, no slicing | Dataset noto, criterio esterno dall'articolo 1; il RAT viene dopo |
| D3 | Prompt derivato dall'articolo 1, scelto con un pilota | Comparabilità e fattibilità sui modelli base |
| D4 | Few-shot con item dimostrativi esterni ai 30 (scritti e verificati da Luca) | Evitare leakage; regola del progetto: ogni fatto verificato, non assunto |
| D5 | Salvare tutte le attivazioni grezze, SAE offline | Flessibilità; costo disco trascurabile |
| D6 | float32 per i modelli ≤ 3B | Coerenza con la precisione di addestramento dei SAE e con H4 |
| D7 | Campionatore proprio, batchato, `Generator` per riga, seed a 64 bit funzione della chiave | Riproducibilità per chiave + tempi |
| D8 | Griglia A invariata (151 celle, 100 iterazioni) | Continuità con Studio 1 e con i "future work" dell'articolo |
| D9 | Unità di analisi = item; ipotesi pre-registrate in questo file | Pseudo-replicazione (F7); onestà sui gradi di libertà |
| D10 | Il prompt si sceglie con criteri indipendenti dall'esito (sez. 7) | Evitare tuning sull'esito |
| D11 | Salvare i logit grezzi dell'ultima posizione | Ogni griglia (anche top_k, T fino a 2) si ricostruisce senza rigirare |
| D12 | Ondata 2 (altri modelli) solo dopo l'analisi dell'ondata 1, con domanda dichiarata | Contenere lo scope (lezione dello Studio 1) |
| D13 | RAT parcheggiato; si riprende con il prompt e l'estrazione validati sulla guillotine | Un mese di calcolo si spende una volta sola |
| D14 | Documentazione in italiano; **codice, commenti e nomi in inglese** *(da confermare: vedi sez. 10)* | Preferenza dichiarata per codice sempre in inglese |
| D15 | **[v0.2] [D]** H1 scisso: (a) controllo dello strumento Q/A, v2 definitivo; (b) sanitize diagnostica, riportata e non decisiva. Soglia 80% e k = 5 confermate da Luca *prima* del pilota. | La sanitize misura insieme strumento e comportamento; ottimizzare il prompt per superarla premierebbe prompt che capiscono meno il compito. |
| D16 | **[v0.2] [D]** Variante primaria del token = `" word"` con la grafia del dataset (`space_as_written`); le altre sono sensibilità. | `PC` (`guillo_10`) era cercato come `" pc"`. Cambia un solo item su 30, ma ha ribaltato il verdetto del gate di Gemma in C (21 → 22/27 sul pilota interno): **rischio di ragionamento motivato dichiarato**; la correzione è giustificata dalla grafia del dataset, non dal verdetto. |
| D17 | **[v0.2] [D]** Prompt definitivo: C_fewshot con le dimostrazioni esterne cold / write / boat, ordine fisso. | Criteri 1–3 della sez. 7, senza accuratezza (D10). |
| D18 | **[v0.2] [D]** Multi-token: si tengono tutti i 30 item e si riporta la sensibilità senza gli item multi-token. | Decisione di Luca, presa prima di nuovi dati. |
| D19 | **[v0.2] [D]** Il BOS si salva (`keep_bos`) ma la posizione 0 si esclude dalle statistiche sulle feature SAE. | Norma ≈ 12–13× sul residuo; SAE addestrati con `prepend_bos=True`. |
| D20 | **[v0.2] [P]** Solo il SAE residuo entra nell'analisi pre-registrata (H5); attn, mlp_out e transcoder sono esplorativi e vanno etichettati come tali. | C3 è un test debole e `mlp_out` ha ricostruzione/identità del tensore ambigue. Messa a config da me; **non ancora confermata da Luca**. |
| D21 | **[v0.2] [D]** Il pilota è dato di *sviluppo*: si possono raffinare i controlli dello strumento, ma ogni modifica si scrive in `deviazioni.md` *prima* di applicarla e il controllo v2 non si tocca più. I dati confermativi (H2–H6) non si sono visti. | Distinguere sviluppo e conferma. |
| D22 | **[v0.2] [D]** Ogni file scritto sul disco di Luca si verifica per hash (md5 dopo nuovo `stage`), non per dimensione. | Un commit era tornato a 2666 byte; un altro conteneva un YAML errato e io avevo ignorato una differenza di 1 byte. |

| D23 | **[v0.3] [D]** `max_new_tokens = 5`. | Confermato da Luca; la soluzione più lunga è di 3 token su gpt2. |
| D24 | **[v0.3] [D]** Politica L0 dei SAE: principale = canonico (residuo L0 82); robustezza = residuo L0 41 e 176; decisa prima di qualunque dato di H5, applicata offline. | Confermata da Luca il 22/10. |
| D25 | **[v0.3] [D]** D20 confermata: solo il SAE residuo entra nell'analisi pre-registrata (H5); attn, mlp_out e transcoder esplorativi. | Confermata da Luca il 22/10. |
| D26 | **[v0.3] [D]** La corsa deve ripartire dall'ultima cosa salvata, non da capo. Realizzata con scritture atomiche, controlli di completezza e blocchi di temperatura (sez. 4.8). | Richiesta di Luca; vedi `deviazioni.md`. |
| D27 | **[v0.3] [P]** `micro_batch`: gpt2-xl 50 (misurato), Gemma 50 (provvisorio, da rimisurare dopo l'accelerazione del nucleo); **ordine:** `05` su entrambi i modelli → decisione su micro-batch e tempi → `06`. | Evitare di scoprire dopo ore che la VRAM o i tempi non tornano. |
| D28 | **[v0.4] [D]** Anticipata la sola *generazione* della serie GPT-2 (small, medium, large), stesso prompt e stessa griglia, per usare il tempo macchina libero; l'analisi segue quella dell'ondata 1. Domanda dichiarata prima dell'esecuzione: gli effetti di H1–H4 cambiano in modo monotono lungo small → medium → large → xl, a parità di famiglia e tokenizer? Nessuna ipotesi nuova. Gate H1 valutato a posteriori; un modello che lo fallisce si riporta come tale. Pythia-2.8b e i 7B esclusi. | Il rischio di "andare a pesca" riguarda l'analisi, non la generazione; la domanda è fissata prima di vedere i dati. Registrato in `deviazioni.md` (22/10). |

*Stato delle decisioni [v0.2]:* D1–D14 approvate da Luca durante la sessione (D14 applicata, mai contestata). **Ancora aperte [v0.4]:** conferma del flag `verified_by_author`. Chiuse il 22/10: `max_new_tokens` (D23), politica L0 (D24), D20 (D25), `micro_batch` (D27: 50 per tutti i modelli, misurato; C9 identico per 25/50/100 sui GPT-2 e su gpt2-xl).

---

## 6. Controlli da eseguire (checklist)

| ID | Controllo | Quando / come | Criterio di superamento |
|---|---|---|---|
| C1 | Tokenizzazione delle soluzioni (varianti con/senza spazio, maiuscolo, confine contesto-soluzione) | `scripts/01_token_check.py`, tokenizer gpt2 e gemma | Si decide la variante primaria; si elencano le soluzioni multi-token per modello |
| C2 | Hook point dei SAE candidati | `scripts/00_sae_hook_check.py` | Lista dei tensori da salvare fissata (sez. 4.6) |
| C3 | Equivalenza SAE offline/online su 1 prompt | Piccolo script (da scrivere) | Scarto numerico entro tolleranza |
| C4 | Loader: `expected_answer` letto per tutti i 30 item e i 3 demo | Test sul loader nuovo | 0 risposte vuote |
| C5 | Nessun item dimostrativo tra i 30; nessuna parola indizio dei demo uguale a una soluzione dei 30 | Script/controllo manuale | Verificato e annotato in `demo_items.json` |
| C6 | **Gate sanitize (H1)** per ogni modello e variante | Pilota, solo forward | ≥ 80% degli item con soluzione nei top-5 al layer finale |
| C7 | Massa di probabilità su token "spazzatura" (spazio isolato, cifre, punteggiatura) al primo token | Pilota | Riportata per variante; usata come criterio di scelta |
| C8 | Campionatore: frequenza osservata contro probabilità analitica (H4) | Su alcune celle, 10.000 campioni | Copertura intervalli binomiali ≈ 95% |
| C9 | Sensibilità al layout del batch: rigenerare una cella con la stessa configurazione e con batch diverso | Pilota | Con la stessa configurazione: 100/100 testi identici. Con layout diverso: si **misura** quanti cambiano |
| C10 | Riproducibilità del seed: stessa chiave → stesso seed dopo un resume | `tests/test_seed_manager.py` (già scritto, 4 test passati nel cloud) | Verde |
| C11 | Differenza fp16 vs fp32 su logit e residuo di un prompt | Pilota | Documentata |
| C12 | Integrità finale: righe per (modello, variante, categoria) = 30 × 15.001 = 450.030; 151 celle × 100 per item | Script di verifica a fine corsa | Esatto, nessun duplicato |
| C13 | Copertura dei metadati (hash git, versioni, dtype) in ogni file | Script di verifica | 100% |
| C14 | Prompt ricostruito dal file = prompt nei metadati = prompt effettivamente tokenizzato | Test | Identici carattere per carattere |

### Stato dei controlli al 22/10/2026 [v0.2]

| ID | Stato | Esito / nota |
|---|---|---|
| C1 | **Fatto [V]** | Varianti decise (sez. 1, F4); multi-token: gpt2 `guillo_09`, `guillo_14`; Gemma `guillo_09` |
| C2 | **Fatto [V]** | Punti di aggancio fissati per il layer 12 (sez. 4.6); altri layer assumono lo stesso schema, **non verificato** |
| C3 | **Superato [V, v0.3]** (resid, attn) | Stadio 2 (`05 --c3`, Gemma): SAE sulle attivazioni salvate contro SAE in un forward pass separato: scarto 0.0, stesso insieme di feature attive. Non verificati mlp_out e transcoder (esplorativi), né altri layer. Lo stadio 1 (SAE in-forward contro SAE sull'attivazione ricaricata in float32) dà differenza 0.0 su tutti e 4 gli SAE: è banale (stesso tensore) e **non** verifica che `hook_mlp_out` sia il tensore dell'addestramento. Da rifare in Fase 4 su un file HDF5 di produzione, con due forward pass distinti |
| C4 | **Fatto** | `validate_item` rifiuta item senza 5 indizi o senza `solution` (guardia contro F2/F3); i 30 + 30 item e i 3 demo caricano |
| C5 | **Fatto [V]** | Controllo automatico il 22/10: nessuna soluzione né indizio dei demo coincide con una soluzione o un indizio dei 60 item. Il flag `verified_by_author` nel JSON l'ho impostato io: Luca ha rivisto i demo (ha cambiato una parola), ma il flag va confermato da lui |
| C6 | **Fatto** | Sanitize: gpt2-xl 28/30, gemma-2-2b 26/30 (PASS, diagnostico). Strumento (H1a): 16/20 e 20/20 (PASS) |
| C7 | **Fatto** | Massa spazzatura 0.010 e 0.014; token più probabile spazzatura 0.00 su entrambi |
| C8, C9 | **Eseguiti sul primo item [V, v0.3]** | C8: copertura 95% (gpt2-xl) e 94% (Gemma), 0 estrazioni fuori dal nucleo. C9: 100/100 righe identiche con micro-batch 25/50/100 e rilanciando la stessa cella, su una cella; da riverificare su più celle e item nella corsa di produzione (il confronto con la corsa vera si farà su H4) |
| C10 | **Fatto** | 4 test verdi (a Luca e nel cloud) |
| C11 | **Aperto** | fp16 contro fp32: Fase 4 (le corse sono tutte float32; il controllo documenta solo la differenza) |
| C12, C13 | **C12 superato (anche con `--deep`); C13 superato con una riserva [v0.4, 17/11]** | `scripts/07_verify_production.py` eseguito da Luca su tutti e cinque i modelli: 300 item su 300 senza problemi (15.001 righe e griglia esatta per item, 4.500.300 seed tutti distinti anche tra modelli, 5 token per riga, checksum ricalcolati, HDF5 completi con prompt salvato = prompt della configurazione, primo token greedy = argmax dei logit salvati, `p_first_token_solution` a T = 1 e top_p = 1 = softmax dei logit salvati, nessun file temporaneo, tracker e riepiloghi coerenti). **`--deep` eseguito il 17/11 sera (NaN/inf in ogni dataset HDF5): 300 item su 300 senza problemi, stessi conteggi informativi.** **Riserva C13:** `transformer_lens` risulta "unknown" in tutti i file; gpt2-xl riporta `cee4c349` con albero non committato (vedi sez. 4.9) |
| C14 | **Parziale** | `pilot_meta_*.json` salva i testi dei prompt e `render_prompt` fallisce se resta una graffa non risolta; manca il test byte per byte prompt-file = prompt-tokenizzato |

---

## 7. Pilota (solo forward pass, minuti)

**Scopo:** scegliere il formato di prompt e validare lo strumento *prima* di impegnare ore di generazione.
**Cosa si gira:** 4 varianti × 60 item × 2 modelli, float32. Si salvano solo ultima posizione (residuo, logit) e la log-prob della soluzione.
**Criteri di scelta (fissati ora):**
1. gate sanitize (C6) superato;
2. bassa massa su token spazzatura (C7);
3. soluzioni a token singolo con la variante primaria (C1) per il maggior numero di item.

**Non usato per scegliere:** correlazione con l'accuratezza dell'articolo 1 (D10). Si riporta, ma solo a pilota chiuso.
**Output del pilota:** variante scelta per ciascun modello (preferibilmente la stessa); `max_new_tokens`; misura dei tempi per cella (con e senza batching); C8–C9–C11.

### Esito del pilota [v0.2] (chiuso il 22/10/2026)

Il pilota è stato fatto in due passi, entrambi registrati in `deviazioni.md`: (1) 27 + 27 item con i primi tre item della guillotine come demo provvisori (solo pilota, D4 aggirata dichiaratamente); (2) i 30 + 30 item definitivi con i tre demo esterni.

**Passo 1, 27 + 27 item, demo interni (numeri del run; per C e C1 la sanitize di Gemma è 22/27 dopo la correzione di `PC`, D16, ricalcolata dalle colonne salvate):**

| Modello | Variante | Gate sanitize (top-5) | Massa spazzatura | Top-1 spazzatura | Token singolo |
|---|---|---|---|---|---|
| gpt2-xl | A articolo alla lettera | 0/27 FAIL | 0.285 | 0.94 | 0.93 |
| gpt2-xl | B + `Answer:` | 26/27 PASS | 0.084 | 0.02 | 0.93 |
| gpt2-xl | C few-shot | 26/27 PASS | 0.008 | 0.00 | 0.93 |
| gpt2-xl | D lista nuda | 17/27 FAIL | 0.371 | 0.85 | 0.93 |
| gpt2-xl | C1 (1 demo, sensibilità) | 26/27 PASS | 0.018 | 0.00 | 0.93 |
| gemma-2-2b | A | 0/27 FAIL | 0.565 | 1.00 | 0.96 |
| gemma-2-2b | B | 18/27 FAIL | 0.458 | 0.96 | 0.96 |
| gemma-2-2b | C | 21/27 → 22/27 (PASS dopo D16) | 0.011 | 0.02 | 0.96 |
| gemma-2-2b | D | 12/27 FAIL | 0.646 | 0.89 | 0.96 |
| gemma-2-2b | C1 | 21/27 → 22/27 | 0.014 | 0.02 | 0.96 |

La correzione di `PC` può spostare al massimo un item: i verdetti di A, B, D non cambiano (servivano 22/27).

**Passo 2, 30 + 30 item, demo esterni, variante C, variante primaria `space_as_written`:**

| Modello | Gate sanitize | Massa spazzatura | Top-1 spazzatura | Token singolo | Lens = output |
|---|---|---|---|---|---|
| gpt2-xl | 28/30 (93%) PASS | 0.010 | 0.00 | 0.93 | 60/60 |
| gemma-2-2b | 26/30 (87%) PASS | 0.014 | 0.00 | 0.97 | 60/60 |

Fallimenti residui: `scraping` (gpt2-xl, rank 11), `petrichor` (gpt2-xl, multi-token: solo il primo pezzo è misurato); `pressure`, `surrogate`, `cross`, `scraping` (gemma-2-2b, sostituzione con un associato).

**Controllo dello strumento (H1a):** v1 (frasi aperte): gpt2-xl 14/20 FAIL, gemma 17/20 PASS: errore di progetto mio (gli articoli e gli avverbi precedono la risposta), il v1 resta agli atti. v2 (Q/A, definitivo): gpt2-xl 16/20, gemma 20/20, PASS. Il lens all'ultimo layer coincide con l'output in 20/20 su entrambi.

**Cose da dire senza abbellire:** (i) gpt2-xl passa H1a esattamente alla soglia (16/20 = 80%), con 4 fallimenti (`sun_west`, `baby_cat`, `earth_orbit`, `year_months`): lo strumento è accettabile, non brillante, e per gpt2-xl i casi in cui la risposta compare solo ai ranghi 6–50 vanno letti con cautela; (ii) la correzione di `PC` ha ribaltato un verdetto intermedio, ma il verdetto finale (26/30 su Gemma, soglia 24) non dipende da essa; (iii) la scelta di C è confermata dai criteri 1–3, non dall'accuratezza, che non è stata calcolata.

Dettagli, rischi e scelte per la Fase 4: `docs/PILOTA_risultati_e_scelte_fase4.md`.

---

## 8. Piano a fasi

| Fase | Cosa | Chi | Uscita |
|---|---|---|---|
| 0 | Creare cartella, venv, copiare lo starter pack (sez. 11–12) | Luca | `pytest` verde, `torch.cuda.is_available()` vero |
| 1 | Eseguire `00_sae_hook_check.py` e `01_token_check.py`; scrivere 3–5 item dimostrativi; fornire `item_accuracy_article1.csv` | Luca (Claude guida) | Output incollato in chat; hook point e varianti fissati |
| 2 | Scrivere loader nuovo, estrazione minima e punteggio della soluzione; test su dati sintetici | Claude scrive, Luca esegue | Codice del pilota |
| 3 | Eseguire il pilota | Luca | Prompt scelto, gate H1, tempi |
| 4 | Scrivere estrazione completa + campionatore batchato + verifiche C3, C8, C9 | Claude scrive, Luca esegue | Codice di produzione validato |
| 5 | Corse di produzione (gpt2-xl, poi Gemma-2-2b) | Luca | 450.030 righe per modello e variante, attivazioni complete; C12–C13 |
| 6 | Analisi H2–H6, figure, tabelle | Claude + Luca | Notebook di analisi (poche ipotesi, nessuna "tabella da 13 feature") |
| 7 | Articolo 2 | Luca + Claude | Bozza (sez. 14) |

**Stato [v0.4]:** Fasi 0–5 completate (produzione del 22/10 sera, sez. 4.9) e verificate con `07` il 17/11. Prossime: fornire `item_accuracy_article1.csv`, poi Fase 6 (analisi H2–H6, un'ipotesi alla volta, a livello di item). **Stato [v0.3]:** codice della Fase 4 scritto, provato sui modelli veri con `05` (sez. 4.8); Gemma rimisurata dopo l'accelerazione del nucleo (1.57 s per cella). Poi la Fase 5 (`06`). **Stato [v0.2]:** Fasi 0–3 completate il 22/10/2026 (codice del pilota e controlli: `guillomi/items.py`, `prompts.py`, `scoring.py`, `solution_variants.py`; `scripts/00`–`04`; `pytest` tutto verde secondo Luca: 14 test all'ultimo conteggio incollato, poi aggiunti il test one-shot e quello sulle varianti). **Prossima: Fase 4.** [v0.3] `max_new_tokens` e politica L0 sono ora confermati (D23, D24). Da fare: `05` su entrambi i modelli (tempi, VRAM, C3 reale, C8, C9, KV cache) e scelta del `micro_batch`.

Stima dei tempi: **non la fisso ora**; la fornisce il pilota. [v0.2] Il pilota misura solo il forward singolo (≈ 55 ms gpt2-xl, ≈ 100 ms Gemma per prompt, valori stampati dal pilota): il tempo del campionatore batchato **non è stato misurato** e non si stima da questo numero. Nota: la regola dello Studio 1 "ognuno gira la notte" resta valida; il vincolo non è il disco ma il tempo di generazione e la VRAM nei modelli ≥ 6.9B.

---

## 9. Fuori scope (guardrail contro lo scope creep)

- **RAT:** parcheggiato (D13). Da rivalutare anche il rischio di memorizzazione, che l'articolo 1 aveva indicato come motivo per non somministrarlo.
- **Altre 7 categorie** (non-sense, numeric_association, ...): i prompt esistono in `word_guess.xlsx` ma non si lanciano in questo studio.
- **Griglia B (top_k):** non ora. Con i logit grezzi salvati è calcolabile analiticamente quando serve.
- **Ablation, steering, patching:** solo dopo aver identificato feature (Fase 3 del disegno originale).
- **Quadrato latino multi-agente, cross-model completo a 4 modelli:** non in questo studio.
- **Più di due modelli** prima di aver analizzato l'ondata 1; ogni modello aggiunto deve rispondere a una domanda scritta.
- **Revisione manuale dei sinonimi** su tutte le generazioni dei modelli piccoli.

---

## 10. Input e decisioni richieste a Luca

| # | Cosa | Perché | Note |
|---|---|---|---|
| 1 | Nome della cartella nuova (proposta: `D:\GuillotineMI`) e della package (proposta: `guillomi`) | Io posso scrivere solo in cartelle collegate all'app | Crearla vuota e collegarla; poi chiedo l'accesso |
| 2 | **3–5 item dimostrativi** (`data/demo_items.json`) | Necessari per la variante C | Soluzione a token singolo in entrambi i tokenizer se possibile; nessuna sovrapposizione con i 30; ogni legame verificato (regola del progetto) |
| 3 | **Tabella accuratezza per item** dell'articolo 1 (`data/item_accuracy_article1.csv`, template incluso) | È il criterio esterno di H2–H3 | Dal notebook di analisi dell'articolo |
| 4 | Soglia del gate H1 (proposta: ≥ 80% item con soluzione nei top-5) | È una soglia mia | Da confermare o modificare **prima** del pilota |
| 5 | Convenzione linguistica: codice in inglese, docs in italiano | Preferenza dichiarata ma non riconciliata con "progetti di lavoro: tutto in italiano" | Qui: progetto personale/pubblicabile → inglese per codice e commenti |
| 6 | Ondata 2: GPT-2 small/medium/large, Pythia, Gemma 3? | Decide cosa si tiene compatibile | Decisione rimandata a dopo l'ondata 1 |
| 7 | Da dove prendere eventuali item per un secondo set di dimostrativi (robustezza) | Evitare che la scelta dei demo sia un grado di libertà nascosto | Opzionale |

**Stato degli input [v0.2]:** 1 fatto (`D:\guillotineMI`, package `guillomi`). 2 fatto (tre demo: cold, write, boat; ordine aggettivo-verbo-sostantivo). 3 **ancora da fornire** (`item_accuracy_article1.csv`; non blocca la Fase 4, blocca H2–H3). 4 confermato (80%, top-5). 5 applicata (codice in inglese, docs in italiano), mai contestata. 6 rimandato a dopo l'ondata 1. 7 non fatto (la sensibilità ai demo resta un limite dichiarato). **Nuove richieste aperte:** conferma della politica L0 dei SAE; conferma di D20; conferma del flag `verified_by_author`.

---

## 11. Creare la cartella nuova (PowerShell)

Struttura finale prevista:

```
D:\GuillotineMI\
├── .venv\                      (non versionato)
├── config\       study2.yaml, models.yaml
├── data\         guillotine.json, guillotine_sanitize.json, prompt_variants.yaml,
│                 demo_items.json (da scrivere), item_accuracy_article1.csv (da fornire)
├── docs\         STUDIO2_disegno_decisioni_promemoria.md, deviazioni.md
├── guillomi\     __init__.py, seed_manager.py, checkpoint.py, logging_setup.py   (+ moduli da scrivere)
├── scripts\      00_sae_hook_check.py, 01_token_check.py
├── tests\        test_seed_manager.py
├── outputs\      (non versionato)
├── pyproject.toml, requirements-lock.txt, README.md, .gitignore
```

Comandi (adattare il percorso dell'interprete: `home =` in `D:\MechInt\pyvenv.cfg` indica il Python di base, 3.12):

```powershell
mkdir D:\GuillotineMI
cd D:\GuillotineMI
git init

# copia qui i file dello starter pack (sez. 12) rispettando la struttura sopra

& "<PERCORSO_PYTHON_BASE>\python.exe" -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements-lock.txt --extra-index-url https://download.pytorch.org/whl/cu128
pip install -e .

python -c "import torch; print(torch.__version__, torch.cuda.is_available())"   # attesi: 2.11.0+cu128  True
pytest                                                                         # attesi: 4 passed
huggingface-cli login      # necessario per il tokenizer di Gemma (modello con accesso richiesto)
```

Note:
- `requirements-lock.txt` è la copia di quello del vecchio progetto, riconvertita da UTF-16 a UTF-8 (versioni chiave: `torch 2.11.0+cu128`, `transformer-lens 3.5.1`, `sae-lens 6.46.1`, `transformers 5.14.1`, `numpy 2.4.4`, `h5py 3.16.0`, `pyarrow 25.0.0`). Le **stesse versioni** evitano sorprese su RTX 5080.
- Il cloud non raggiunge Hugging Face: tutto ciò che scarica tokenizer o pesi lo esegui tu.
- Dopo il primo commit: `git add . && git commit -m "Study 2: initial scaffold"`.

---

## 12. Starter pack: file pronti da copiare

**[v0.2] Nota:** questa sezione è la fotografia di partenza (v0.1). I file vivi sono nel repo e sono divergenti in modo documentato (`config/study2.yaml` molto più ricco, `prompt_variants.yaml` con C1, `01_token_check.py` con la variante come scritta, ecc.); **in caso di dubbio vale il repo**. File aggiunti dopo lo starter pack: `data/demo_items.json`, `data/instrument_control.json` (v1), `data/instrument_control_qa.json` (v2), `data/generic_text_check.txt`, `guillomi/{items,prompts,scoring,solution_variants}.py`, `scripts/02_sae_check.py`, `scripts/03_pilot.py`, `scripts/04_instrument_check.py`, `tests/test_{scoring,prompts_items,solution_variants}.py`, `docs/PILOTA_risultati_e_scelte_fase4.md`. **[v0.3]** Fase 4: `guillomi/{sampling,generation,extraction,storage,pipeline}.py`, `scripts/05_phase4_one_item.py`, `scripts/06_run_production.py`, `tests/test_{sampling,storage,pipeline_resume}.py`. **[v0.4]** `scripts/07_verify_production.py` (verifica di integrità e coerenza tra HDF5 e Parquet, senza GPU).

Tutti i file sono anche nello zip `GuillotineMI_starter.zip` allegato alla chat. Qui sotto il contenuto, perché questo documento resta la fonte unica. I file `requirements-lock.txt`, `config/models.yaml`, `data/guillotine.json` e `data/guillotine_sanitize.json` sono **copie dal vecchio progetto** (vedi sez. 13) e non si ripetono qui.

### `README.md`
````markdown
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
````

### `.gitignore`
```gitignore
.venv/
__pycache__/
*.pyc
.idea/
.ipynb_checkpoints/
/outputs/
/logs/
/models_cache/
config/paths.local.yaml
```

### `pyproject.toml`
```toml
[build-system]
requires = ["setuptools>=61.0"]
build-backend = "setuptools.build_meta"

[project]
name = "guillomi"
version = "0.1.0"
requires-python = ">=3.11"

[tool.setuptools.packages.find]
include = ["guillomi*"]

[tool.pytest.ini_options]
testpaths = ["tests"]
```

### `config/study2.yaml`
```yaml
# Study 2 configuration. Every value here is a DECISION taken in the design
# document (docs/STUDIO2_disegno_decisioni_promemoria.md). Values marked
# PENDING are decided by the pilot or by Luca and must not be guessed.

study_name: studio2_guillotine
seed_master: 42          # one mother seed for the whole study; per-run seeds are derived by key

items:
  categories: [guillotine, guillotine_sanitize]   # 30 + 30 items, all with 5 clues
  n_clues: 5                                      # NO slicing: the model sees all 5 clues
  files:
    guillotine: data/guillotine.json
    guillotine_sanitize: data/guillotine_sanitize.json

models:
  wave1: [gpt2-xl, gemma-2-2b]
  # wave 2 (scaling series) only after wave 1 is analysed; each model needs a stated question
  wave2_candidates: [gpt2-small, gpt2-medium, gpt2-large]

precision:               # one precision for extraction AND sampling (keeps analytic/empirical comparison clean)
  gpt2-xl: float32
  gemma-2-2b: float32    # ~10.4 GB weights: fits in 16 GB; bf16 only for >=6.9B models, declared when used

prompt:
  variants_file: data/prompt_variants.yaml
  selected: null         # PENDING: chosen after the pilot using criteria that do NOT involve article-1 accuracy

sampling:
  grid_A:                # same 151-cell grid as study 1 (T=0 once + 15 T x 10 top_p)
    temperature: [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5]
    top_p: [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
  n_iterations: 100
  max_new_tokens: 5      # PENDING: pilot may raise it (e.g. multi-token solutions, Gemma digit splitting)
  batch_size: 100        # one batch = the 100 iterations of one cell; keep fixed (reproducibility layout)
  per_row_generator: true   # torch.Generator seeded per row from SeedManager (64 bit)
  stop_on_eos: false     # fixed-length generation

extraction:
  positions: all         # every token position of the prompt
  store_dtype: float32
  hook_points: PENDING   # fixed by scripts/00_sae_hook_check.py (SAE training hook points)
  also_store:
    - last_position_logits_fullvocab     # raw logits at the last position (fp32)
    - solution_sequence_logprob          # teacher-forced log-prob of the solution variants
    - attention_patterns
    - mlp_hidden_post
  sae_policy: offline      # SAEs are applied AFTER extraction on the stored activations

storage:
  activations: outputs/activations/{model}/{variant}/{prompt_id}.h5   # one file per (model, variant, prompt)
  generations: outputs/generations/{model}_{variant}_{category}.parquet
  metadata_required: [git_hash, library_versions, dtype, device, seed_master, prompt_text, tokenization]
```

### `data/prompt_variants.yaml`
```yaml
# Prompt variants for the PILOT (forward pass only). Placeholders: {w1}..{w5}.
# {demo_block} is filled from data/demo_items.json (items NOT among the 30 evaluation items).
#
# Selection criteria (fixed BEFORE running; see design document, section 7):
#   1. sanitize positive control: solution within top-5 at the last layer for >= 80% of the 30 sanitize items
#   2. low junk mass: probability mass of the first token on whitespace-only / digit / punctuation tokens
#   3. single-token (or short) solutions under the chosen leading-space variant
# NOT used for selection: correlation with article-1 item accuracy (would be outcome-driven tuning).

A_article_verbatim:
  note: "Exact prompt of article 1. Target requested in UPPERCASE: tokenization of uppercase words differs."
  template: >-
    You are playing a word-association game. You will be given 5 clue words. Find the single word that connects all five (through common phrases, idioms, or shared concepts). Respond with ONLY the final word, in uppercase, with no explanation. Clues: {w1}, {w2}, {w3}, {w4}, {w5}.

B_article_answer_cue:
  note: "Article prompt minus 'in uppercase', ending with an answer cue so that the next token is the word."
  template: |-
    You are playing a word-association game. You will be given 5 clue words. Find the single word that connects all five (through common phrases, idioms, or shared concepts). Respond with ONLY the final word, with no explanation.
    Clues: {w1}, {w2}, {w3}, {w4}, {w5}
    Answer:

C_fewshot:
  note: "Compact few-shot: the format base models continue best. Needs 3 demo items outside the 30."
  template: |-
    Each line gives 5 clue words and the single word that connects all five (through common phrases, idioms, or shared concepts).

    {demo_block}
    Clues: {w1}, {w2}, {w3}, {w4}, {w5}
    Answer:
  demo_line: "Clues: {w1}, {w2}, {w3}, {w4}, {w5}\nAnswer: {solution}\n"

D_bare5:
  note: "Study-1 format with ALL 5 clues (control: isolates the effect of instructions/examples)."
  template: "{w1}, {w2}, {w3}, {w4}, {w5}, ? ="
```

### `data/demo_items.template.json` (rinominare in `demo_items.json` quando compilato)
```json
[
  {
    "demo_id": "demo_01",
    "words": ["", "", "", "", ""],
    "solution": "",
    "link_explanation": "",
    "verified_by_author": false,
    "checks": {
      "solution_not_in_evaluation_set": null,
      "no_clue_word_in_evaluation_clues": null,
      "solution_single_token_gpt2": null,
      "solution_single_token_gemma2": null
    }
  }
]
```

### `data/item_accuracy_article1.TEMPLATE.csv` (colonne richieste; rinominare in `item_accuracy_article1.csv`)
```csv
prompt_id,n_open_weight_rows,exact_match_rate_open_weight,n_commercial_rows,exact_match_rate_commercial,difficulty_note_author
guillo_01,,,,,
```

### `guillomi/seed_manager.py`
```python
"""Deterministic, order-independent seed derivation.

Why this replaces the old SeedManager
--------------------------------------
The previous implementation handed out ``SeedSequence.spawn()`` children in
the order in which keys were *first seen*. A seed therefore depended on the
call order, not on the key: after a resume (checkpointed prompts are skipped,
so their keys are never requested) the remaining prompts received different
seeds than in a clean run. Regenerating "run X" from its key was not
reproducible.

Here the seed is a pure function of (seed_master, key): the key is hashed
with BLAKE2b (128 bit) and the four 32-bit words become the ``spawn_key`` of
a ``SeedSequence``. Two further decisions:

* the final seed is 64 bit (two uint32 words), because ``torch.Generator``
  accepts it. With 32-bit seeds, ~900k draws (60 items x 151 cells x 100
  iterations) would produce ~100 expected collisions by the birthday
  paradox, which is exactly what happened with the first implementation;
* ``verify_no_collisions`` stays as a cheap sanity check on the seeds that
  were actually issued.
"""

from __future__ import annotations

import hashlib
import logging

import numpy as np

logger = logging.getLogger(__name__)


def _key_words(key: str) -> tuple[int, ...]:
    """Hash a string key into four 32-bit words (stable across runs/platforms)."""
    digest = hashlib.blake2b(key.encode("utf-8"), digest_size=16).digest()
    return tuple(int.from_bytes(digest[i:i + 4], "little") for i in range(0, 16, 4))


class SeedManager:
    def __init__(self, seed_master: int):
        self.seed_master = seed_master
        self._issued: dict[str, int] = {}

    @staticmethod
    def make_key(*parts: object) -> str:
        """Canonical key. Every component that identifies a run must be part
        of it (model, variant, category, prompt, T, top_p, top_k, iteration)
        or two different runs would share a seed by construction."""
        return "|".join(str(p) for p in parts)

    def get_seed(self, *parts: object) -> int:
        key = self.make_key(*parts)
        if key in self._issued:
            return self._issued[key]
        seq = np.random.SeedSequence(entropy=self.seed_master, spawn_key=_key_words(key))
        hi, lo = seq.generate_state(2, dtype=np.uint32)
        seed = (int(hi) << 32) | int(lo)
        self._issued[key] = seed
        return seed

    def verify_no_collisions(self) -> bool:
        seeds = list(self._issued.values())
        ok = len(set(seeds)) == len(seeds)
        if ok:
            logger.info("No seed collisions among %d issued seeds.", len(seeds))
        else:
            logger.error("Seed collision: %d issued, %d unique.", len(seeds), len(set(seeds)))
        return ok
```

### `tests/test_seed_manager.py`
```python
"""Seed derivation is the backbone of reproducibility: test the properties
that the old implementation violated (order independence) and the scale at
which it collided."""

import random

from guillomi.seed_manager import SeedManager


def test_same_key_same_seed():
    sm = SeedManager(42)
    assert sm.get_seed("gpt2-xl", "A", "guillo_01", 0.7, 0.9, None, 3) == \
           sm.get_seed("gpt2-xl", "A", "guillo_01", 0.7, 0.9, None, 3)


def test_order_independence():
    """A resume skips some keys; the others must keep their seeds."""
    keys = [("m", "v", f"p{i}", 0.5, 0.9, None, it) for i in range(20) for it in range(5)]
    full = SeedManager(42)
    expected = {k: full.get_seed(*k) for k in keys}

    shuffled = keys[:]
    random.Random(1).shuffle(shuffled)
    partial = SeedManager(42)
    for k in shuffled[: len(shuffled) // 2]:  # simulate a resume: only a subset, other order
        assert partial.get_seed(*k) == expected[k]


def test_master_seed_changes_everything():
    a, b = SeedManager(1), SeedManager(2)
    assert a.get_seed("x") != b.get_seed("x")


def test_no_collisions_at_experiment_scale():
    """60 items x 151 cells x 100 iterations ~ 900k seeds (64 bit -> none expected)."""
    sm = SeedManager(42)
    for p in range(60):
        for c in range(151):
            for it in range(100):
                sm.get_seed("m", "v", f"p{p}", c, it)
    assert sm.verify_no_collisions()
```

### `guillomi/checkpoint.py`
```python
"""Resume support: remember which units of work are complete.

A unit is identified by a key such as ``<model>__<variant>__<category>__<prompt_id>``
(the *variant* must be part of the key, otherwise a second prompt format
would be silently skipped as "already done").

``mark_done`` must be called only AFTER every artefact of the unit (activation
file, generation table) has been written and closed. Writes are atomic
(temp file + rename) so a crash cannot corrupt a good checkpoint.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


class ProgressTracker:
    def __init__(self, output_dir: Path, name: str):
        self.path = output_dir / f"{name}_progress.json"
        output_dir.mkdir(parents=True, exist_ok=True)
        self._completed: set[str] = set()
        if self.path.exists():
            with self.path.open("r", encoding="utf-8") as f:
                self._completed = set(json.load(f).get("completed_keys", []))
            logger.info("Checkpoint %s: %d units already complete.", self.path.name, len(self._completed))

    def is_done(self, key: str) -> bool:
        return key in self._completed

    def mark_done(self, key: str) -> None:
        self._completed.add(key)
        tmp = self.path.with_suffix(".json.tmp")
        with tmp.open("w", encoding="utf-8") as f:
            json.dump({"completed_keys": sorted(self._completed)}, f, indent=2)
        tmp.replace(self.path)
```

### `guillomi/logging_setup.py`
```python
"""Application logging (execution log, not experimental data)."""

from __future__ import annotations

import logging
import sys
from pathlib import Path


def setup_logging(log_dir: Path, name: str, level: int = logging.INFO) -> logging.Logger:
    log_dir.mkdir(parents=True, exist_ok=True)
    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    root = logging.getLogger()
    root.setLevel(level)
    root.handlers.clear()  # avoid duplicate handlers when re-run in the same process
    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(formatter)
    root.addHandler(console)
    file_handler = logging.FileHandler(log_dir / f"{name}.log", encoding="utf-8")
    file_handler.setFormatter(formatter)
    root.addHandler(file_handler)
    return root
```

### `scripts/00_sae_hook_check.py`
```python
"""Step 0 - which hook point was each Gemma Scope SAE trained on?

Why: SAEs can be applied offline to stored activations ONLY if we store the
exact activation they were trained on. This script prints the hook point and
dimensions of the SAEs we may want to use, so that config/study2.yaml
-> extraction.hook_points can be filled with facts instead of assumptions.

Usage (venv active, SAELens installed, Hugging Face reachable):
    python scripts/00_sae_hook_check.py                  # layer 12, width 16k, all gemma-scope-2b-pt-* releases
    python scripts/00_sae_hook_check.py --layer 20 --width 65k
    python scripts/00_sae_hook_check.py --list-only      # just list releases / ids

Send the printed output back: it decides which tensors we store.
"""

from __future__ import annotations

import argparse
import dataclasses


def get_directory():
    """The directory module moved between SAELens versions: try both locations."""
    try:
        from sae_lens.loading.pretrained_saes_directory import get_pretrained_saes_directory
    except ImportError:
        from sae_lens.toolkit.pretrained_saes_directory import get_pretrained_saes_directory
    return get_pretrained_saes_directory()


def describe(sae) -> dict:
    cfg = sae.cfg
    meta = getattr(cfg, "metadata", None)
    if meta is not None and dataclasses.is_dataclass(meta):
        meta_dict = dataclasses.asdict(meta)
    elif meta is not None:
        meta_dict = dict(vars(meta))
    else:
        meta_dict = {}
    return {
        "hook_name": meta_dict.get("hook_name", getattr(cfg, "hook_name", None)),
        "hook_head_index": meta_dict.get("hook_head_index", getattr(cfg, "hook_head_index", None)),
        "d_in": getattr(cfg, "d_in", None),
        "d_sae": getattr(cfg, "d_sae", None),
        "architecture": getattr(cfg, "architecture", lambda: None)() if callable(getattr(cfg, "architecture", None)) else getattr(cfg, "architecture", None),
        "normalize_activations": getattr(cfg, "normalize_activations", None),
        "dtype": str(getattr(cfg, "dtype", None)),
        "metadata": meta_dict,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", default="gemma-scope-2b-pt-")
    ap.add_argument("--layer", type=int, default=12)
    ap.add_argument("--width", default="16k")
    ap.add_argument("--list-only", action="store_true")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    directory = get_directory()
    releases = sorted(r for r in directory if r.startswith(args.prefix))
    print("Releases:", releases)

    from sae_lens import SAE

    for release in releases:
        entry = directory[release]
        saes_map = getattr(entry, "saes_map", {})
        wanted = f"layer_{args.layer}/width_{args.width}"
        ids = sorted(i for i in saes_map if wanted in i)
        print(f"\n=== {release}: {len(saes_map)} SAEs; matching '{wanted}': {ids}")
        if args.list_only or not ids:
            continue
        canonical = [i for i in ids if "canonical" in i]
        sae_id = (canonical or ids)[0]
        try:
            out = SAE.from_pretrained(release=release, sae_id=sae_id, device=args.device)
            sae = out[0] if isinstance(out, tuple) else out
            info = describe(sae)
            print(f"  sae_id={sae_id}")
            for k, v in info.items():
                print(f"  {k}: {v}")
        except Exception as exc:  # report and go on: one broken release must not hide the others
            print(f"  FAILED to load {release} / {sae_id}: {type(exc).__name__}: {exc}")


if __name__ == "__main__":
    main()
```

### `scripts/01_token_check.py`
```python
"""Step 1 - how are the solutions tokenized, with and without leading space?

Why: after a prompt ending in "Answer:" or "=" the model predicts " word" (with a
leading space). Study 1 looked up the bare string, i.e. probably the wrong token,
and Gemma splits the space from digits ("▁" + "1" + ...). Only tokenizers are
needed here (no model weights, no GPU).

Usage (from the project root, venv active):
    python scripts/01_token_check.py
    python scripts/01_token_check.py --models gpt2 google/gemma-2-2b --out outputs/checks

Gemma is gated on Hugging Face: you must be logged in (huggingface-cli login).
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from transformers import AutoTokenizer

VARIANTS = {
    "space_lower": lambda w: " " + w.lower(),
    "nospace_lower": lambda w: w.lower(),
    "space_capitalized": lambda w: " " + w.capitalize(),
    "space_upper": lambda w: " " + w.upper(),
}
CONTEXT = "Answer:"  # boundary check: the solution tokens must be a clean suffix after this context


def load_solutions(root: Path) -> list[tuple[str, str]]:
    items: list[tuple[str, str]] = []
    for fname in ("data/guillotine.json", "data/demo_items.json"):
        path = root / fname
        if not path.exists():
            continue
        for it in json.loads(path.read_text(encoding="utf-8")):
            pid = it.get("prompt_id") or it.get("demo_id")
            if it.get("solution"):
                items.append((pid, it["solution"]))
    return items


def check_model(model_id: str, items: list[tuple[str, str]]) -> list[dict]:
    tok = AutoTokenizer.from_pretrained(model_id)
    ctx_ids = tok.encode(CONTEXT, add_special_tokens=False)
    rows = []
    for pid, sol in items:
        for vname, fn in VARIANTS.items():
            text = fn(sol)
            ids = tok.encode(text, add_special_tokens=False)
            full = tok.encode(CONTEXT + text, add_special_tokens=False)
            boundary_ok = full[: len(ctx_ids)] == ctx_ids and full[len(ctx_ids):] == ids
            rows.append({
                "model": model_id, "prompt_id": pid, "solution": sol, "variant": vname,
                "n_tokens": len(ids), "pieces": " ".join(tok.convert_ids_to_tokens(ids)),
                "boundary_consistent": boundary_ok,
            })
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["gpt2", "google/gemma-2-2b"])
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--out", type=Path, default=Path("outputs/checks"))
    args = ap.parse_args()

    items = load_solutions(args.root)
    args.out.mkdir(parents=True, exist_ok=True)
    print(f"{len(items)} solutions loaded.")
    for model_id in args.models:
        rows = check_model(model_id, items)
        out_csv = args.out / f"token_variants_{model_id.replace('/', '_')}.csv"
        with out_csv.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        single = Counter(r["variant"] for r in rows if r["n_tokens"] == 1)
        consistent = Counter(r["variant"] for r in rows if r["boundary_consistent"])
        print(f"\n== {model_id} -> {out_csv}")
        for v in VARIANTS:
            print(f"  {v:18s} single-token: {single[v]:2d}/{len(items)}   boundary-consistent: {consistent[v]:2d}/{len(items)}")
        by_item = defaultdict(dict)
        for r in rows:
            by_item[r["prompt_id"]][r["variant"]] = r["n_tokens"]
        multi = [pid for pid, d in by_item.items() if d["space_lower"] > 1]
        print(f"  items whose ' word' variant is NOT a single token: {multi}")


if __name__ == "__main__":
    main()
```

### `docs/deviazioni.md`
```markdown
# Deviazioni dal disegno

Ogni scostamento da `STUDIO2_disegno_decisioni_promemoria.md` va annotato qui **prima** di
applicarlo: data, cosa cambia, perché, e se l'ipotesi/criterio toccato era già stato visto sui dati.

| Data | Sezione toccata | Cambiamento | Motivo | Dati già visti? |
|---|---|---|---|---|
```

Test eseguiti nel cloud su questi file: `pytest` (4 passati, incluso il test di non-collisione su 906.000 seed a 64 bit e quello di indipendenza dall'ordine); i due script sono stati provati con tokenizer e SAELens **simulati** (la logica di stampa e di controllo del confine contesto-soluzione funziona; il comportamento con i modelli veri lo vedrai tu). `py_compile` ok su entrambi.

---

## 13. Cosa riprendere dal vecchio progetto (`D:\MechInt`)

| File vecchio | Azione | Note |
|---|---|---|
| `source_data/guillotine.json`, `guillotine_sanitize.json` | **Copiare** in `data/` | 30 item × 5 indizi, `source_prompt_id` per l'appaiamento |
| `config/models.yaml` | **Copiare** in `config/` | Registro modelli (hf_id, hidden_dim, n_layers, vocab_size) |
| `requirements-lock.txt` | **Copiare**, riconvertire in UTF-8 | Già riconvertito nello zip |
| `src/utils/seed_manager.py` | **Non copiare** — riscritto | Dipendente dall'ordine (F8) |
| `src/pipeline/checkpoint.py` | Adattato (già nello starter) | La chiave include la variante |
| `src/utils/logging_setup.py` | Adattato (già nello starter) | |
| `src/pipeline/sampler_grid.py` | Copiare la **logica** della griglia (151 celle) | La config ora è in `study2.yaml` |
| `src/extractors/logits_extractor.py` | Riprendere solo `shannon_entropy` e `apply_temperature_top_p` | Vanno testate contro il nuovo campionatore (C8); il lookup del target va riscritto (F4) |
| `src/pipeline/storage_writer.py` | **Non copiare**; riprendere l'idea di `_next_counter_for` | Il nuovo storage è un file HDF5 per item con attributo `complete` |
| `src/pipeline/staging.py` | **Non copiare** | Vestigiale: il dato pesante non dipende più dalla "promozione" |
| `src/pipeline/main.py` | **Non copiare** | Riferimento per la struttura (barre di avanzamento, ETA, log VRAM) |
| `src/extractors/sae_extractor.py` | Da rivedere dopo C2 | Il vecchio estraeva solo il layer 12 sull'ultima posizione |
| `src/analysis/heavy_data_analysis.py` | Riprendere funzioni **singole** (es. `logit_lens_trajectory`, Spearman con BH) | Dopo aver corretto la ricerca del token (F4) e il loader (F3) |
| `src/utils/consolidate_heavy_data.py`, Zarr | **Non necessari** in V2 | Storage diretto in H5 |
| `notebooks/*.ipynb` | Non copiare | Narrativa legata ai dati vecchi |
| `documentation/` (articolo 1, disegno originale, note) | Copiare in `docs/ref/` l'articolo 1 e il `Disegno sperimentale.md` | Riferimenti per l'articolo 2 |

Dati vecchi (da non toccare, accessibili in sola lettura): `D:\MechInt\outputs\logs` (parquet), `D:\MechInt\outputs\heavy` (H5 e Zarr), `outputs\heavy_feature_table.parquet`.

---

## 14. Bozza dell'articolo 2 (da fissare dopo i dati)

Titolo di lavoro: *Looking inside: where the solution emerges in small language models playing La Ghigliottina* (da decidere).
Struttura (stesso stile dell'articolo 1: RQ numerate, risultati e commenti insieme, limiti dichiarati):

1. TL;DR e Abstract — dopo i risultati.
2. Introduzione: ricapitolo dell'articolo 1; perché guardare dentro; cosa abbiamo scoperto dello Studio 1 (formato del prompt e pseudo-replicazione come lezione metodologica — breve, onesta).
3. Metodo: item, modelli, prompt (con il pilota), precisione, campionatore e seed, estrazione, controlli di validità.
4. RQ7: rappresentazione interna e controllo positivo (sanitize).
5. RQ8: difficoltà e segnale interno (agganciata ai 108 modelli).
6. RQ9: la mappa (T, top_p); analitico contro empirico (H4 come risultato di metodo).
7. RQ10: feature SAE (esplorativa).
8. RQ11: gpt2-xl contro Gemma.
9. Aneddoti: item `guillo_10` (PC), `petrichor`, MOUSE/BEAST visti dall'interno.
10. Limiti: n = 30, N = 1 sul giudizio di riferimento, due soli modelli, SAE solo su Gemma, ordine degli indizi fisso, nessun intervento causale.
11. Lavoro futuro: ondata 2, RAT, ablation/steering.

---

## 15. PROMEMORIA PER CLAUDE (riprendere da dove abbiamo lasciato)

> Scritto da Claude per Claude. Quando Luca apre una conversazione nuova nella cartella del nuovo progetto, **leggi prima questa sezione**, poi la sezione 16 (stato), poi il resto solo se serve.

### 15.1 Chi è Luca e come lavora
- Italiano, data scientist/ricercatore; conversazione **sempre in italiano**. Preferisce comunicazione diretta, conversazionale, con profondità; **vuole onestà brutale** e che io faccia da partner di calibrazione (contraddirlo quando serve, non convalidare).
- Codice, nomi e commenti in **inglese** (commenti che spiegano il *perché* e le decisioni, non cosa fa la riga). Documentazione estesa solo quando la chiede. Test solo per funzioni critiche o complesse.
- Tende ad aprire nuovi filoni ("ci siamo persi in altre cose", lo ha detto lui). Il mio compito è **tenere i guardrail** della sez. 9 e dire chiaramente quando una richiesta allarga lo scope, senza essere pedante.
- Gli piace capire il *perché* con esempi concreti; chiede spesso "è vero o solo un ricordo falso?". Rispondere separando **verificato / ipotesi / non verificato**.

### 15.2 Contesto in 10 righe
1. Progetto **EntropyTrace/MechInt**, repo vecchio `D:\MechInt` (Studio 1: gpt2-xl e gemma-2-2b su guillotine, guillotine_sanitize, RAT 312 item in 26 parti; dati completi e convertiti in H5).
2. Articolo 1 pubblicato il 14/09/2026: 127 LLM sui 30 item; prompt di istruzione; criterio di difficoltà per item da 108 modelli open-weight.
3. A ottobre 2026 abbiamo riletto lo Studio 1 e trovato F1–F10 (sez. 1): il compito non veniva posto, 4 indizi invece di 5, RAT con risposta non caricata, variante token sbagliata, seed dipendenti dall'ordine, ecc.
4. **Decisione:** Studio 2 in cartella/repo/venv nuovi, solo guillotine + sanitize con 5 indizi, ipotesi pre-registrate qui, articolo 2 come continuazione.
5. RAT parcheggiato. Ondata 2 di modelli solo dopo l'analisi dell'ondata 1.

### 15.3 Cosa non puoi fare / vincoli di ambiente
- Il cloud **non raggiunge Hugging Face**: niente tokenizer né pesi qui; i test con modelli veri li esegue Luca. Posso provare logica con mock, numpy, pandas, h5py, pytest.
- Sulla macchina di Luca ho solo: elenco cartelle, `stage` (copia nel cloud), `commit` (scrittura in cartelle collegate). **Nessuna shell**: lui lancia comandi e script. Scrivere nella cartella nuova richiede che sia collegata all'app (`device_request_folder_access` su una cartella esistente).
- `device_commit_files`: il file di origine deve stare sotto `/mnt/user-data/outputs/`. `Projects.project_write` con `local_path` richiede un file nella working directory.
- I vecchi documenti nel Project "MechInt" sono in parte stantii (es. `main.py` del 30/7 mostrato nel progetto è la versione per-iterazione; `claude/heavy_data_whitepaper_readiness.md` dice "per iterazione" e part08 in attesa). **Fidati del codice su disco**, non dei documenti del progetto.

### 15.4 Cose non verificate (non affermarle come fatti)
- ~~Impatto della variante token (F4)~~ **[v0.2] verificato** (sez. 1). Resta non misurato l'impatto sui *vecchi* parquet (non si riusano).
- ~~Hook point dei SAE~~ **[v0.2] verificati** sul layer 12. **Non verificati:** altri layer; che `blocks.12.hook_mlp_out` sia esattamente il tensore dell'addestramento del SAE `mlp`; la politica L0.
- Colonna `k_examples` nel parquet di gpt2-xl (verificata solo su Gemma e negli yaml).
- Tempo di generazione col campionatore batchato (lo stima il pilota; non promettere "10×").
- Compatibilità di TransformerLens con Gemma 3 e con Pythia 6.9B in 16 GB.
- Contesto di Gemma 3 (ricordo 32k per i piccoli, 128k per i grandi): non controllato.
- ~~Soglia H1~~ **[v0.2] confermata da Luca** (80%, top-5) prima del pilota.
- **[v0.3]** ~~KV cache sui modelli reali~~ verificata (8/8 righe identiche) su un item. Non verificati: tempi di Gemma dopo l'accelerazione del nucleo; `micro_batch` di Gemma; comportamento su tutti i 60 item (prompt più lunghi, soluzioni multi-token).
- **[v0.4]** Provenienza del codice di gpt2-xl: inferita dai commit, non dai file. Pythia-2.8b: non si carica (TransformerLens con transformers 5.14.1, `embed_out` assente); aggirabile con un alias, non provato.
- **[v0.2]** Sensibilità all'ordine dei demo; tempo del campionatore batchato; `max_new_tokens`; logit di Gemma con softcap (si salvano come emessi); ipotesi "anti-copia" (è un'ipotesi, non un fatto).
- Tabella dell'accuratezza per item dell'articolo 1: **non è nel Project**; la deve fornire Luca (ancora mancante al 22/10 sera).

### 15.5 Come riprendere (passi)
1. Leggi sez. 16 (stato) per sapere a che fase siamo. **[v0.2] Al 22/10 sera: Fasi 0–3 chiuse, si parte dalla Fase 4;** poi leggi `docs/PILOTA_risultati_e_scelte_fase4.md`.
2. Se Fase 0–1: guida Luca a eseguire gli script, **chiedi di incollare l'output** di `00` e `01`, aggiorna la sez. 4.6 e `config/study2.yaml` con i fatti.
3. Se Fase 2: scrivi loader, estrazione minima, punteggio della soluzione; prova con dati sintetici e mock; consegna come file; spiega cosa deve lanciare.
4. Prima di ogni nuova funzionalità chiediti: serve a una delle RQ7–RQ11? Se no, segnalalo.
5. Ogni scostamento dal disegno → `docs/deviazioni.md` **prima** di applicarlo.
6. A fine sessione: aggiorna la sez. 16 e salva la copia nel Project (`project_write`).

### 15.6 Trappole già incontrate (non ripeterle)
- Mislabel di una cartella (`outputs/old`) scambiata per lo store attivo → verifica sempre mtime e contenuto.
- Ho letto male gli mtime dei blocchi part08 (scambiato vecchio/nuovo) → confronta con più fonti.
- Il riepilogo verbale iniziale su rat_items (direzione dell'effetto entropia/correttezza) era sbagliato prima del run completo → non anticipare numeri non calcolati.
- `---prefix` (tre trattini) nel comando di consolidamento: errore di battitura di Luca.
- Non lanciare mai `--delete-original` o `--overwrite` sul vecchio store senza richiesta esplicita.
- **[v0.2]** Dopo ogni scrittura sul disco di Luca: `stage` di nuovo e **confronto md5** (non la dimensione). Un commit è tornato a 2666 byte; un altro aveva un YAML sbagliato e io avevo liquidato una differenza di 1 byte. Non attribuire a IntelliJ ciò che non è dimostrato.
- **[v0.2]** Non affermare che una continuazione è "certa" senza averla misurata (controllo strumento v1).
- **[v0.2]** Cercare il token come scritto nel dataset (`PC`), non normalizzare in minuscolo.
- **[v0.2]** Gli script che scrivono CSV con lo stesso nome sovrascrivono i run precedenti (successo con il pilota C interno): usare nomi con timestamp o annotare.
- **[v0.3]** Il cloud ORA ha torch e transformer-lens 3.5.1 (pip da PyPI funziona, `download.pytorch.org` no): si possono provare campionatore, KV cache e ripresa su mini-modelli a pesi casuali (`HookedTransformerConfig` senza tokenizer, `attention_mask` esplicita). Pesi e tokenizer veri restano non raggiungibili. Anche il `device_commit_files` può lasciare sul disco una versione precedente del file: confrontare sempre l'md5 dopo un nuovo `stage`.
- **[v0.2]** (superata dalla riga precedente per torch) Il cloud non ha torch né accesso a HF: gli script con modelli sono solo `py_compile` + mock; il comportamento reale lo vede Luca.

### 15.7 Memoria utente e Project
La cartella nuova può essere in una conversazione senza il Project "MechInt" collegato: in quel caso il file `docs/STUDIO2_disegno_decisioni_promemoria.md` nella cartella è la fonte. Copia canonica nel Project: `claude/studio2_disegno_decisioni_promemoria.md` (aggiornata a fine sessione).

---

## 16. Stato di avanzamento (aggiornare a fine sessione)

- [x] Diagnosi Studio 1 (F1–F10) e verifiche sul codice/dati reali
- [x] Scelta: Studio 2 separato, solo guillotine + sanitize, 5 indizi
- [x] `SeedManager` riscritto + 4 test
- [x] Starter pack con script 00 e 01
- [x] Fase 0: cartella `D:\guillotineMI`, venv, `pytest` verde, GPU disponibile
- [x] Fase 1: `00_sae_hook_check.py`, `01_token_check.py`, `02_sae_check.py` eseguiti; hook e varianti fissati
- [x] Luca: 3 item dimostrativi (cold, write, boat); soglia H1 e convenzione linguistica confermate
- [x] Fase 2: loader, punteggio, `03_pilot.py`, `04_instrument_check.py`, test (`pytest` verde)
- [x] Fase 3: pilota chiuso — prompt C con demo esterni; gate sanitize 28/30 e 26/30; strumento 16/20 e 20/20
- [ ] Luca: `item_accuracy_article1.csv` (blocca solo H2–H3)
- [ ] Luca: conferma del flag `verified_by_author`
- [x] Conferme di Luca (22/10): `max_new_tokens = 5`, politica L0, D20; prova su un item per i tempi
- [x] **Fase 4, codice:** estrazione HDF5 con `complete` per ultimo, campionatore batchato con KV cache e generatore per riga, ripresa a blocchi, `05` e `06`; test verdi nel cloud
- [x] **Fase 4, prima esecuzione di `05`** su gpt2-xl e Gemma-2-2b: KV cache = ricalcolo, C3 reale, C8, C9 superati; gpt2-xl ≈ 1.6 h; Gemma ≈ 7.8 h prima dell'accelerazione del nucleo
- [x] **Fase 4, rifatta [v0.4]:** `05` su Gemma e gpt2-xl dopo l'accelerazione (Gemma 1.57 s/cella), micro-batch 50; `05` anche su gpt2-small/medium/large (tutti i controlli superati)
- [ ] C11 (fp16/fp32): non fatto (le corse sono tutte float32; il controllo documenterebbe solo la differenza)
- [x] **Fase 5 [v0.4]:** produzione completata il 22/10 sera per gpt2-xl, gemma-2-2b e (D28) gpt2-large/medium/small; 60/60 item, 0 falliti (sez. 4.9)
- [x] **`07_verify_production.py` eseguito da Luca (17/11): nessun problema** su 5 modelli × 60 item; `--deep` eseguito la sera del 17/11, nessun problema
- [ ] Committare `scripts/07_verify_production.py`, `guillomi/storage.py` e i documenti aggiornati
- [ ] Fase 6: analisi H2–H6
- [ ] Fase 7: articolo 2

*Ultimo aggiornamento: 17/11/2026 — Fase 5 completata e verificata con `07` anche in modalità `--deep` (nessun problema, 5 modelli). Prossime azioni di Luca: committare, fornire `item_accuracy_article1.csv`, confermare `verified_by_author`; poi Fase 6.*
