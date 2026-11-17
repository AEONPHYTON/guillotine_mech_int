# Piano di analisi M3 — decisioni prese prima di vedere i dati

*17/11/2026, sera. Addendum dichiarato al disegno (vedi `docs/deviazioni.md`, riga del 17/11). Non modifica H1–H6.*

## 1. Scopo e stato delle informazioni

Descrivere, per i cinque modelli della produzione, **come la probabilità analitica del primo token della soluzione (M3) cambia lungo la griglia (T, top_p)** e quanto la risposta alla domanda «il modello trova la soluzione?» dipende dalle impostazioni di decodifica e dal numero di campioni. È la parte descrittiva di RQ9; nasce per un lavoro breve (preliminare, a tappe) sulla **affidabilità della misura di accuratezza**, non sull'interpretabilità.

Cosa è già stato visto prima di scrivere questo piano (dichiarato per onestà):

- i conteggi informativi di `07_verify_production.py` (rifiuti del test binomiale sampler-contro-analitico: sotto l'atteso, nessun evento impossibile);
- tre file di gpt2-small (`guillo_01`, `guillo_09`, `guillotine_sanitize__001`) usati per provare il codice. In essi: `guillo_01` ha la soluzione come token più probabile (il greedy la trova e p cala al crescere di T); `guillo_09` ha p ≤ 0.0005 ovunque.

Nessuna tabella dei cinque modelli è stata calcolata.

## 2. Statuto delle domande

| ID | Domanda | Statuto |
|---|---|---|
| D1 | Il campionatore riproduce la probabilità analitica? (H4) | **Confermativa**, già pre-registrata |
| D2 | Il verdetto «accuratezza» cambia secondo come si legge la griglia (greedy / campionamento puro / media sulla griglia / cella migliore)? | Descrittiva |
| D3 | Con 100 estrazioni per cella, quanta parte dello spazio (T, top_p) è invisibile? | Descrittiva (formula analitica, nessun rumore di campionamento) |
| D4 | Come variano entropia della cella e p lungo la griglia, nei due gruppi di item (greedy trova / non trova)? | **Esplorativa**, in parte meccanica |

Modelli: gpt2-xl e gemma-2-2b sono i **primari** (onda 1). La serie GPT-2 (small, medium, large) è la replica di scala, con la domanda dichiarata ora (regola D12): *il pattern cambia con la dimensione dentro la stessa famiglia?* Non si confrontano famiglie diverse su metriche per-token senza dichiararlo.

Non si toccano H2, H3, H5, H6: richiedono `item_accuracy_article1.csv` o altri passi, e restano al loro piano.

## 3. Misure e scelte fissate

- **M3** = `p_first_token_solution` della cella (primo token della variante primaria `space_as_written`), già scritta nei Parquet con la stessa `transform_logits` del campionatore. **Frequenza osservata** = `k/100` con `k` = `first_token_is_solution` sulle 100 estrazioni. Il verdetto greedy è la cella T = 0 (una riga).
- **Celle di riferimento:** campionamento puro = (T = 1.0, top_p = 1.0); T basso = (0.1, 1.0); T alto = (1.5, 1.0).
- **Soglie:** una soluzione è «sbloccata dalla decodifica» se il greedy fallisce e almeno una cella ha p ≥ 0.01; una cella è **invisibile** a n = 100 se p > 0 e (1−p)^100 > 0.05 (cioè p < ≈ 0.0295); n95 = ⌈ln 0.05 / ln(1−p)⌉.
- **Unità = item.** Gli intervalli non binomiali sono bootstrap sugli item (2.000 ricampionamenti, seme 42). Le celle non sono osservazioni indipendenti.
- **Soluzioni multi-token** (gpt2: `guillo_09`, `guillo_14`; gemma: `guillo_09`): M3 vale solo per il primo pezzo; si riporta ogni tabella anche senza questi item (decisione già presa il 22/10).
- **Sanitize:** solo come contrasto (compito di copia, non appaiato per difficoltà). Il lavoro si regge sulla guillotine.

## 4. Analisi, criteri e regole di lettura

**A1 — H4 (D1).** Copertura = quota di celle informative (0 < p < 1, T > 0) in cui l'intervallo di **Clopper-Pearson** al 95% della frequenza osservata contiene p, per modello, con IC bootstrap sugli item. *H4 non è sostenuta per un modello* se il **limite superiore** dell'IC della copertura è < 0.95, oppure se compare anche un solo evento impossibile (un successo dove p = 0, un fallimento dove p = 1). Con un campionatore corretto la copertura attesa è ≥ 0.95 (Clopper-Pearson è conservativo).

*Perché non Wilson.* Con n = 100 la copertura vera dell'intervallo di Wilson (calcolata per enumerazione) scende a 0.90–0.92 per p ≈ 0.001–0.01, quindi un campionatore corretto sembrerebbe «significativamente sotto il 95%». Clopper-Pearson non scende mai sotto il livello nominale:

| p | Wilson | Clopper-Pearson |
|---|---|---|
| 0.001 | 0.905 | 0.995 |
| 0.005 | 0.910 | 0.986 |
| 0.01 | 0.921 | 0.982 |
| 0.1 | 0.936 | 0.956 |
| 0.5 | 0.943 | 0.965 |

(La scelta è presa guardando solo p note, non le frequenze osservate. Il §3.3 del disegno nominava Wilson per le proporzioni in generale; per H4 si usa l'intervallo esatto, e lo si registra in `deviazioni.md`.)

**A2 — Tre letture della «accuratezza» (D2).** Per ogni (modello, item): verdetto greedy, p al campionamento puro, media di p sulle 150 celle, cella migliore e dove cade, `sbloccato`, direzione di p al crescere di T (confronto tra T = 0.1 e T = 1.5 a top_p = 1: `down`, `up`, `flat`). Per modello: numero di item risolti dal greedy, numero di sbloccati, medie con IC bootstrap. *Attese meccaniche (non ipotesi, servono a scoprire bug):* negli item in cui il greedy trova la soluzione la direzione è `down`; dove non la trova e p > 0 è prevalentemente `up`. Se non valgono, si controlla il codice prima di leggere altro.

**A3 — Budget di campioni (D3).** Per modello, quota di celle invisibili a n = 100 (con IC bootstrap), n95 mediano e 90° percentile. Sono quantità analitiche: non c'è inferenza.

**A4 — Entropia e p (D4, esplorativa).** Spearman *dentro* ogni item tra `entropy_cell` e p sulle 150 celle non greedy; mediana per modello, per categoria (guillotine = risultato, sanitize = contrasto) e per gruppo (greedy trova / non trova), IC bootstrap. Entropia e p sono entrambe funzioni di (T, top_p): negli item dove la soluzione non è il modo, un rho positivo è ciò che l'appiattimento della distribuzione produce per costruzione. Si presenta come tale: serve a rileggere il risultato dello studio 1 («le risposte corrette hanno entropia più alta»), non come scoperta sulla confidenza.

**A5 — Cosa hanno risposto (descrittiva, aggiunta il 17/11 sera, dopo la prima esecuzione di A1–A4).** Per ogni (modello, item): risposta greedy; le 3 risposte più frequenti a diverse temperature (top_p = 1, 100 estrazioni) e sull'intera griglia (15.000); frequenza della soluzione come *parola intera* e suo rango tra le risposte. «Risposta» = prima riga del testo generato. Nessun criterio né test: è una tabella da leggere. Serve anche a controllare M3 dal lato del testo (di norma la frequenza della parola intera non supera quella del primo token; può farlo se il modello scrive la parola con una grafia diversa, ad es. maiuscola).

**A6 — Budget ed esistenza (descrittiva; aggiunta il 17/11 sera).** *A6a (eseguita):* tabella per (modello, item) alla cella di campionamento puro (T = 1, top_p = 1) con p, successi osservati nelle 100 estrazioni e P(almeno un successo) = 1 − (1−p)^k per k = 100, 1.000, 10.000; riepilogo per modello con E_k = Σ(1−(1−p)^k), deviazione standard √Σq(1−q) e **tetto** (item con p > 0). «Successo» = primo token della soluzione: raggiungibilità per campionamento, non conoscenza. *A6b (da fare):* E_k sull'**intera griglia** (nessuna cella scelta a posteriori) per k ∈ {1, 3, 10, 30, 100, 300, 1.000, 10.000}, con confronto fra E_100 e il numero osservato. Le curve viste il 17/11 su tre celle scelte a mano (T = 1, top_p = 1; 0.7, 0.9; 0.3, 1.0) erano esplorative e non si citano come risultato.

*Predizione registrata prima di qualsiasi nuova generazione* (se si eseguisse un controllo a 10.000 estrazioni alla cella di campionamento puro, 30 item guillotine, solo primo token): numero atteso di item con almeno un successo = 27.9 (gpt2-small), 27.2 (gpt2-medium), 27.9 (gpt2-large), 28.5 (gpt2-xl), 28.1 (gemma-2-2b), con deviazione standard attesa dell'ordine di 1 item. Un valore osservato fuori da ±2 sd dal valore atteso indicherebbe un problema nel campionatore o nei logit salvati.

**A7 — Una sola cella, molte estrazioni (esplorativa; aggiunta il 17/11 sera, prima di generare).** Scopo: verificare *per misura* la predizione di A6 (raggiungibilità per campionamento) e vedere che cosa fanno le risposte quando le estrazioni non sono più 100. **Disegno:** gpt2-xl e gemma-2-2b (primari) e, estensione registrata il 17/11 sera prima di generare, gpt2-large, gpt2-medium e gpt2-small (replica di scala, domanda dichiarata: *la curva pass@k a 100.000 estrazioni cambia con la dimensione dentro la famiglia GPT-2?*), soli 30 item guillotine, solo la cella T = 1.0, top_p = 1.0, **100.000 estrazioni** (variante di prompt alias di `C_fewshot`, stesso testo, per non toccare né le sementi né i file della produzione). Le sementi sono per riga e dipendono dall'indice dell'estrazione, quindi le prime *k* estrazioni sono un campione iid valido: la valutazione si fa **a posteriori sui prefissi** k = 100, 1.000, 10.000, 20.000, … , 100.000 (checkpoint annidati; nessun salvataggio a blocchi). **Quantità:** (a) numero di item con almeno un successo (primo token) contro il valore atteso E_k di A6; (b) per ogni item, successi osservati contro Binomiale(k, p); (c) curva pass@k contro majority@k (risposta più frequente = proxy del greedy), con «risposta» = prima riga del testo; (d) numero di risposte distinte e rango della soluzione come parola intera in funzione di k. **Predizioni registrate prima di generare** (E_k ± sd, item con ≥ 1 successo): gpt2-small 27.9 ± 1.0 a 10.000, 30.0 ± 0.2 a 100.000; gpt2-medium 27.2 ± 1.0, 29.4 ± 0.6; gpt2-large 27.9 ± 0.7, 29.3 ± 0.6; gpt2-xl 28.5 ± 0.7, 29.3 ± 0.5; gemma-2-2b 28.1 ± 0.4, 28.9 ± 0.5. Da 10.000 a 100.000 il guadagno atteso è **< 1 item** per gpt2-xl, gpt2-large e gemma-2-2b, circa 2 per gpt2-small e gpt2-medium: il run lungo serve a quelle poche soluzioni con p ≈ 10⁻⁶ (gpt2-xl: una con p = 3.7·10⁻⁶; gemma-2-2b: due con p = 8·10⁻⁷ e 1.6·10⁻⁵), non a cambiare il quadro. **«Anomalo» è definito qui:** un item il cui numero di successi a 100.000 cade fuori dall'intervallo esatto binomiale al 99.9% (attesi ≈ 0.03 item anomali per modello per caso); un valore osservato del totale fuori da ±2 sd da E_k (per gpt2-small, sd = 0.2: in pratica un valore diverso da 30 o 29 merita un controllo) indica un problema del campionatore o dei logit. Qualsiasi altra regolarità (risposte ricorrenti, famiglie di errori) è **post hoc** e si etichetta come tale. **Attivazioni:** non si salvano durante il run (le estrazioni condividono lo stesso prompt; i token generati si possono rigenerare dalle sementi). Un eventuale insieme di contrasto (soluzione, risposta greedy, errori più frequenti, eco degli indizi) si decide dopo, con una domanda dichiarata.

## 5. Cosa non si fa

- Nessun p-value né test per cella; gli unici test sono quelli binomiali esatti dentro A1.
- Nessuna soglia, cella di riferimento o gruppo introdotti dopo aver visto i dati. Un'analisi in più si fa solo se registrata prima in `deviazioni.md`, e va etichettata come post hoc.
- Nessun confronto per-token tra famiglie di modelli con tokenizer diversi senza dichiararlo.
- Nessuna affermazione sulle capacità degli LLM: modelli piccoli, base, accuratezza vicina a zero.

## 6. Limiti da riportare nel lavoro

n = 30 item; primo token (non intera parola) per le soluzioni multi-token; un solo prompt (`C_fewshot`) con ordine fisso delle dimostrazioni (sensibilità non testata); modelli base piccoli, float32; sanitize non appaiato per difficoltà; M3 misura la probabilità del primo token, non l'esattezza della risposta intera; versione di `transformer_lens` «unknown» nei file e gpt2-xl con provenienza `cee4c349` (albero non committato).

## 7. Scaletta del lavoro (≈ 10 pagine)

1. Problema: una cifra di accuratezza non è una proprietà del modello. 2. Dati e metodo (griglia, probabilità analitica, verifica della produzione). 3. Validazione del campionatore (A1). 4. Tre letture dello stesso modello (A2). 5. Quello che 100 campioni non vedono (A3). 6. Entropia e p: cosa è meccanico (A4). 7. Limiti. 8. Cosa serve a chi valuta modelli (scheda di riporto: riportare T, top_p, n e la distribuzione, non una cifra).

## 8. Esecuzione

`notebooks/m3_analysis.ipynb` (usa `guillomi/m3_analysis.py`; test in `tests/test_m3_analysis.py`). Le tabelle vanno in `outputs/analysis/m3/`. Si esegue una volta sui dati completi; si leggono le tabelle; si decide la forma del lavoro **dopo**, con le regole di lettura qui sopra.
