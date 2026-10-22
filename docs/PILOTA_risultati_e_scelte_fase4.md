# Studio 2 — Risultati del pilota e scelte per la Fase 4

> Versione: 22 ottobre 2026 (sera). Autori: Luca A. Bianchini, con Claude.
> Companion di `STUDIO2_disegno_decisioni_promemoria.md` (la fonte del disegno e delle decisioni) e di `deviazioni.md` (registro cronologico degli scostamenti). Qui ci sono i **numeri** e le **scelte operative** per partire con la Fase 4.
> Legenda: **[V]** verificato su output reale di Luca · **[D]** deciso da Luca · **[P]** proposta mia, da confermare · **[?]** non verificato.

**Cosa NON c'è in questo documento, di proposito:** accuratezza sulle guillotine, correlazione con l'accuratezza dell'articolo 1, qualunque risultato su H2–H6. Non sono stati calcolati. Il pilota ha usato gli stessi 60 item della produzione (non ne esiste un set separato), ma ha letto solo posizione del target nei logit della sanitize e masse di probabilità; le guillotine sono state guardate solo per massa spazzatura e numero di token.

---

## 1. Cosa è stato fatto (in ordine)

1. Controllo dei punti di aggancio dei SAE di Gemma Scope (`00_sae_hook_check.py`).
2. Controllo della tokenizzazione delle 33 soluzioni (30 + 3 demo) con le varianti di spazio e maiuscole (`01_token_check.py`).
3. Controllo dei SAE su Gemma: cosa significa "canonical", qualità di ricostruzione, tensore BOS, test C3 (`02_sae_check.py`), prima su 10 prompt del pilota, poi su 20 paragrafi di testo generico (`data/generic_text_check.txt`).
4. Pilota con 4 varianti (+ C1) su 27 + 27 item con demo provvisori interni.
5. Scissione di H1 e controllo dello strumento indipendente dal compito (`04_instrument_check.py`, v1 poi v2).
6. Correzione della variante primaria del token (`PC`).
7. Tre demo esterni (cold, write, boat) e pilota finale su 30 + 30 item.

Ogni passo che ha cambiato un criterio ha una riga in `deviazioni.md` scritta prima di applicarlo.

---

## 2. Risultati preliminari

### 2.1 Tokenizzazione delle soluzioni [V]

| Variante | gpt2 (token singolo / 33) | gemma-2-2b (token singolo / 33) |
|---|---|---|
| **spazio + grafia del dataset (primaria)** | **31** | **32** |
| spazio + minuscolo | 31 | 32 |
| spazio + iniziale maiuscola | 24 | 31 |
| nessuno spazio + minuscolo (Studio 1) | 22 | 28 |
| spazio + tutto maiuscolo | 5 | 23 |

- Confine contesto + soluzione: la tokenizzazione della concatenazione coincide con quella dei due pezzi **33/33** su entrambi i tokenizer, a condizione che il prompt non finisca con uno spazio (regola `prompt_ending_rule`).
- Item non a token singolo con la variante primaria: gpt2 `guillo_09`, `guillo_14` (tra cui `petrichor`, 3 token); Gemma `guillo_09`.
- Conseguenza per M2/M3: per quegli item vale solo il primo pezzo (limite dichiarato); M1 usa la sequenza intera. Si riporta la sensibilità senza questi item [D].

### 2.2 Punti di aggancio e SAE di Gemma Scope (layer 12, 16k) [V]

| SAE | Hook | d_in | L0 canonico | Var. spiegata (20 par. generici) | Var. spiegata (10 prompt pilota) |
|---|---|---|---|---|---|
| residuo | `blocks.12.hook_resid_post` | 2304 | 82 (misurato 84.1) | 0.813 | 0.770 |
| attn | `blocks.12.attn.hook_z` | 2048 | 85 (87.6) | 0.739 | 0.591 |
| mlp_out | `blocks.12.hook_mlp_out` | 2304 | 108 (118.3) | 0.625 | 0.576 |
| transcoder | `ln2.hook_normalized` → `hook_mlp_out` | 2304 | 6 (5.8) | 0.314 | 0.160 |

- Sweep sul residuo (10 prompt del pilota), L0 misurato → varianza spiegata: 23 → 0.682; 45 → 0.723; 92 → 0.770; 212 → 0.822; 583 → 0.904.
- BOS: norma sul residuo 1946 contro 150–160 (≈ 12–13×); BOS prepended in tutti i prompt. SAE addestrati con `prepend_bos=True`. **Decisione [D]:** si salva la posizione 0, si esclude dalle statistiche sulle feature.
- Warning TransformerLens: `center_unembed` non applicabile con il softcap di Gemma. I rank non cambiano; **si salvano i logit come emessi** (dopo softcap) [P → in config].
- **C3 [V, ma debole]:** differenza 0.0 su tutti e 4 gli SAE tra SAE in-forward e SAE su attivazione ricaricata in float32. È atteso (stesso tensore) e **non prova** che `hook_mlp_out` sia il tensore dell'addestramento. Per residuo e attn la ricostruzione ragionevole è un indizio indiretto a favore; per mlp_out (0.58–0.63) e transcoder (0.16–0.31) non lo è.

### 2.3 Pilota, passo 1: 27 + 27 item, demo interni (guillo_01–03) [V]

| Modello | Variante | Gate sanitize (top-5) | Massa spazzatura | Top-1 spazzatura | Token singolo | ms/fwd |
|---|---|---|---|---|---|---|
| gpt2-xl | A articolo alla lettera | 0/27 FAIL | 0.285 | 0.94 | 0.93 | 53 |
| gpt2-xl | B + `Answer:` | 26/27 PASS | 0.084 | 0.02 | 0.93 | 54 |
| gpt2-xl | C few-shot | 26/27 PASS | 0.008 | 0.00 | 0.93 | 56 |
| gpt2-xl | D lista nuda | 17/27 FAIL | 0.371 | 0.85 | 0.93 | 40 |
| gpt2-xl | C1 (1 demo, sensibilità) | 26/27 PASS | 0.018 | 0.00 | 0.93 | 50 |
| gemma-2-2b | A | 0/27 FAIL | 0.565 | 1.00 | 0.96 | 93 |
| gemma-2-2b | B | 18/27 FAIL | 0.458 | 0.96 | 0.96 | 101 |
| gemma-2-2b | C | 21/27 → 22/27 dopo la correzione di `PC` | 0.011 | 0.02 | 0.96 | 98 |
| gemma-2-2b | D | 12/27 FAIL | 0.646 | 0.89 | 0.96 | 80 |
| gemma-2-2b | C1 | 21/27 → 22/27 | 0.014 | 0.02 | 0.96 | 94 |

Lettura: i formati senza esempi risolti (A, D) producono masse enormi su token spazzatura e gate fallito; l'etichetta `Answer:` (B) basta a gpt2-xl ma non a Gemma; il few-shot (C) azzera la spazzatura per entrambi. Il lens all'ultimo layer coincide con l'output in tutti i casi.

Nota di onestà: in questo passo il gate di Gemma in C mancava la soglia per un solo item (21/27, servivano 22). La correzione di `PC` lo ha portato a 22/27. È una correzione giustificata dalla grafia del dataset, ma ha ribaltato un verdetto: lo dichiaro come rischio di ragionamento motivato (D16).

### 2.4 Perché `PC` [V]

`guillo_10` ha soluzione `PC`. Lo Studio 2 la cercava come `" pc"` (rank 22 su Gemma C), mentre il modello predice `" PC"` (rank 3). Le altre 29 soluzioni sono minuscole, quindi nessun altro item cambia. Prima lettura mia sbagliata (la avevo letta come una sostituzione): corretta dopo aver guardato `rank_space_upper`.

### 2.5 Controllo dello strumento, indipendente dal compito [V]

20 prompt banali (capitali, contrari, colori, ecc.), soglia top-5 ≥ 80%, dichiarata prima.

| Versione | gpt2-xl | gemma-2-2b | Nota |
|---|---|---|---|
| v1: frasi aperte (`The capital of France is`) | 14/20 FAIL | 17/20 PASS | Progetto sbagliato (mio): un modello base può iniziare con `a`/`the` (es. `Paris` rank 3) o con un avverbio (`first_month` rank 474 e 228). Il lens coincideva con l'output in 20/20 e nei top-3 compariva il token giusto. Resta agli atti |
| **v2: Q/A con due dimostrazioni banali (definitivo)** | **16/20 PASS** | **20/20 PASS** | Nessuna ulteriore modifica del controllo, qualunque esito |

Fallimenti v2 di gpt2-xl (rank > 5): `sun_west` (8), `baby_cat` (6), `earth_orbit` (19), `year_months` (49). **gpt2-xl passa esattamente a soglia.**

### 2.6 Pilota, passo 2 (definitivo): 30 + 30 item, demo esterni [V]

Demo (ordine fisso): `snow, ice, winter, freezer, wind → cold` (aggettivo); `pen, paper, letter, author, keyboard → write` (verbo); `keel, cleats, hull, rudder, cockpit → boat` (sostantivo).

| Modello | Gate sanitize | Massa spazzatura | Top-1 spazzatura | Token singolo | Lens = output |
|---|---|---|---|---|---|
| gpt2-xl | **28/30 (93%) PASS** | 0.010 | 0.00 | 0.93 | 60/60 |
| gemma-2-2b | **26/30 (87%) PASS** | 0.014 | 0.00 | 0.97 | 60/60 |

Fallimenti residui: `scraping` (gpt2-xl, rank 11); `petrichor` (gpt2-xl, multi-token); `pressure`, `surrogate`, `cross`, `scraping` (Gemma, sostituzione con un associato).

Confronto con il passo 1 **non diretto**: insiemi diversi (27 contro 30) e demo diversi.

### 2.7 L'ipotesi "anti-copia" [?]

La sanitize chiede di ripetere un indizio; i demo insegnano che la risposta non è mai un indizio. Un modello che ha capito il compito può quindi "fallire" la sanitize. A favore: i fallimenti di Gemma sono sostituzioni con associati. A sfavore o ambiguo: C1 (un solo demo) non cambia il gate di Gemma (21/27), ma con altri demo Gemma sale a 26/30. **Non è testata** in modo da isolarla; per questo la sanitize è diagnostica (H1b) e lo strumento si controlla a parte (H1a).

---

## 3. Scelte per la Fase 4

### 3.1 Già decise [D]

| Cosa | Valore |
|---|---|
| Item | 30 guillotine + 30 sanitize, 5 indizi, nessuno slicing |
| Modelli, precisione | gpt2-xl, gemma-2-2b, float32 (estrazione e campionamento) |
| Prompt | `C_fewshot` con demo cold / write / boat, ordine fisso |
| Variante primaria del target | `" word"` con la grafia del dataset; sensibilità: minuscolo, iniziale maiuscola, senza spazio, tutto maiuscolo |
| Multi-token | tenere tutti i 30, riportare anche l'analisi senza di essi |
| Griglia | A: 15 T × 10 top_p + T = 0 una volta = 151 celle × 100 iterazioni = 15.001 righe per item |
| Seed | funzione pura della chiave, 64 bit (`SeedManager`), un `torch.Generator` per riga |
| Generazione | lunghezza fissa, nessuno stop su EOS |
| Estrazione | tutti i layer, tutte le posizioni, float32; `keep_bos`; SAE applicati offline; logit ultima posizione a vocabolario intero (come emessi); log-prob della soluzione per tutte le varianti |
| Storage | HDF5 per (modello, variante, item) con attributo `complete` scritto per ultimo; Parquet per le generazioni; metadati obbligatori in ogni file |
| Pilota | dato di sviluppo; il controllo v2 non si modifica più |
| Verifica file | md5 dopo ogni scrittura sul disco di Luca |

**Aggiornamento (22/10, 15:26):** Luca ha confermato i punti 1–3 (`max_new_tokens = 5`, politica L0, D20) e la prova su un item per i tempi. Il codice è descritto nella sez. 4.8 del disegno. I punti 4–5 sono realizzati: funzione T/top_p unica con test; `mlp.hook_post` salvato.

### 3.2 Proposte (1–3 confermate)

1. **`max_new_tokens = 5`** (già in config come PENDING). La soluzione più lunga (`petrichor`) fa 3 token su gpt2; 5 lascia due token di margine per vedere se il modello continua. Alternativa: 4. Non cambia l'analisi analitica (M3), solo il costo e le colonne testuali.
2. **Politica L0 dei SAE.** Principale: SAE canonico (residuo L0 82). Robustezza: residuo L0 41 e 176. Non blocca l'estrazione (i SAE sono offline), ma va scritta nel disegno **prima** di guardare i dati di H5. Solo il residuo entra nella pre-registrazione (D20, [P]); attn, mlp_out e transcoder esplorativi.
3. **Ordine di lavoro in Fase 4** (una cosa alla volta):
   a. *Estrazione su un solo item* → controllo dimensione file, tempo, schema HDF5, C3 reale (due forward pass distinti: SAE sul file salvato contro SAE in diretta, su residuo e attn).
   b. *Campionatore su una sola cella* → confronto con la probabilità analitica (C8 su 10.000 campioni), C9 (stessa configurazione 100/100 identici; layout di batch diverso: si misura quanti cambiano), C11 (fp16 contro fp32, solo documentazione).
   c. *Tempi misurati* su una riga di item, poi stima dell'intera corsa (nessuna promessa del tipo "10×" prima della misura).
   d. *Corse complete*, gpt2-xl prima, poi Gemma, con ripresa sicura (`complete`).
4. **Funzione critica da testare:** la trasformazione T/top_p deve essere **una sola** (stessa funzione per M3 analitico e per il campionatore) e con test su casi piccoli noti (include top_p = 1.0, T = 0, pareggi). Il resto del codice non richiede test dedicati.
5. **mlp_out e transcoder:** nel dubbio sull'identità del tensore, salvare comunque `mlp.hook_post` (già in `also_store`) così l'uscita grezza dell'MLP si può ricalcolare offline. Non serve decidere ora.

### 3.3 Cosa serve da Luca per partire

- Conferma di `max_new_tokens` (o: "decidi tu e annotalo").
- Conferma della politica L0 e di D20 (può slittare a prima della Fase 6, ma meglio scriverla ora).
- Conferma del flag `verified_by_author` nei demo (l'ho impostato io; i legami li hai rivisti tu).
- `item_accuracy_article1.csv`: non blocca la Fase 4, blocca H2–H3.
- Commit e push della cartella `D:\guillotineMI` nel nuovo repo (`outputs/` e `logs/` sono nel `.gitignore`).

---

## 4. Rischi e limiti dichiarati

| # | Rischio | Gravità | Cosa si fa |
|---|---|---|---|
| 1 | gpt2-xl passa il controllo dello strumento esattamente a soglia (16/20) | Media | Si riporta così com'è; i casi con target oltre il rank 5 su gpt2-xl si leggono con cautela; nessuna modifica del controllo |
| 2 | La correzione di `PC` ha ribaltato un verdetto intermedio | Bassa, dichiarata | Il verdetto definitivo (26/30 su Gemma, soglia 24) non dipende da essa |
| 3 | Confonditore "anti-copia" nella sanitize | Media | Sanitize diagnostica; H1a separato |
| 4 | I demo li ho proposti io in parte e Luca ha cambiato una parola: scelta non indipendente; ordine dei demo non testato | Media | Limite dichiarato; eventuale secondo set di demo (richiesta 7 della sez. 10) dopo l'ondata 1 |
| 5 | Gli item del pilota sono gli item della produzione: abbiamo visto i rank della sanitize | Bassa | Registrato in `deviazioni.md`; accuratezza e H2–H6 non guardate |
| 6 | `mlp_out`/transcoder: identità del tensore e ricostruzione deboli | Media per RQ10 | Esplorativi; salvare `mlp.hook_post` |
| 7 | C3 attuale è un test banale | Media | Rifarlo in Fase 4 su un file di produzione (3.2.3a) |
| 8 | Softcap di Gemma: l'analitico M3 e il campionatore devono usare gli stessi logit | Media per H4 | Salvare i logit come emessi; test sulla funzione unica |
| 9 | Il campionatore batchato può non essere bit-identico con un layout di batch diverso | Media | C9: misurare, non assumere |
| 10 | Item multi-token (gpt2: 2 su 30; Gemma: 1 su 30): M2/M3 coprono il primo pezzo | Bassa | Analisi di sensibilità senza questi item [D] |
| 11 | Integrità dei file sul disco (un commit tornato indietro, uno con YAML errato) | Bassa | Verifica md5 (D22); sospetto su IntelliJ non dimostrato |
| 12 | Tempo di generazione sconosciuto (solo forward singolo misurato: ≈ 55 ms gpt2-xl, ≈ 100 ms Gemma) | Media | Misura in 3.2.3c prima delle corse complete |
| 13 | Ordine fisso degli indizi, n = 30, due soli modelli, SAE solo su Gemma, nessun intervento causale | Strutturale | Limiti dell'articolo 2 (sez. 14 del disegno) |

---

## 5. Dove sta cosa (sul disco di Luca, `D:\guillotineMI`)

- Config e dati: `config/study2.yaml`, `data/{guillotine,guillotine_sanitize,demo_items}.json`, `data/prompt_variants.yaml`, `data/instrument_control{,_qa}.json`, `data/generic_text_check.txt`.
- Codice: `guillomi/{items,prompts,scoring,solution_variants,seed_manager}.py`; `scripts/00`–`04`.
- Test: `tests/test_{seed_manager,scoring,prompts_items,solution_variants}.py`.
- Output (non versionati): `outputs/checks/` (token, SAE, strumento), `outputs/pilot/{gpt2-xl,gemma-2-2b}/` (CSV per variante, NPZ con residuo dell'ultima posizione e logit finali), `pilot_meta*.json` (testi esatti dei prompt, hash git, versioni).
- Il CSV del pilota C con demo interni è stato **sovrascritto** dal run definitivo: i suoi numeri sono nella tabella 2.3 e in `deviazioni.md`.
