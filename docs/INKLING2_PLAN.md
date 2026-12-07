# Plan: Unterstützung für Inkling 2 Mini

Stand: 2026-11-25 · Basis: Branch `qwen36-support` des Forks
`NeelM0906/turbo-fieldfare` (Upstream `drumih/turbo-fieldfare`).

## 1. Entscheidungen

| Thema | Entscheidung |
| --- | --- |
| Quelle | `mlx-community/Inkling-2-Mini-4bit`, gepinnte Revision `9c0e2960609ba7cb40daf92c6f7bf8ed56e1dd62` |
| Umfang | Nur Text. Vision-Tower (bf16, ~0,6 GB) und MTP/DSpark-Draft werden weder geladen noch heruntergeladen |
| CLI/Server | Bleiben unverändert: `--model <Verzeichnis>`, die Familie wird aus `manifest.json -> arch.family` erkannt (neuer Wert `inkling2`) |
| Mac-App | Modell-Picker in der Toolbar (Phase 0, vor der Inkling-Arbeit) |
| Git | Nur lokal. Branch `model-selection` für Phase 0, danach `inkling2-support`; kein Push |

## 2. Machbarkeit

**Ergebnis: machbar, aber deutlich aufwendiger als die Qwen-3.6-Portierung.**
Das Streaming-Prinzip von TurboFieldfare (residenter Kern, Experten von der
SSD) passt: Inkling ist ein MoE mit 128 Experten (top-8, kein Shared Expert),
der residente Textkern ist ~1,0 GB groß.

Referenzen:

- HF Transformers: `src/transformers/models/inkling2_loop/` (modeling + modular)
- mlx-lm PR #2086 (`mlx_lm/models/inkling2/{layers,model,kernels,checkpoint}.py`),
  mit dem der MLX-Checkpoint erzeugt wurde. Diese Referenz ist maßgeblich für
  Tensor-Namen und Numerik.

### 2.1 Checkpoint (mlx-community 4-bit, nur Text)

| Teil | Format | Größe |
| --- | --- | --- |
| Embedding, LM-Head (untied), alle Attention-Projektionen | MLX affine 4-bit, gs 64 | in ~1,0 GB resident |
| Router (`mlp.gate.weight` 128×2304, `e_score_correction_bias`) | F32 | |
| Message-Gates, Depth-Attention-Queries | BF16/F32, unquantisiert | |
| Experten Layer 0–19 | **NVFP4**: E2M1-Gewichte, E4M3-Skalen je 16, F32 `global_scale` je Experte | 4,48 MB/Experte |
| Experten Layer 20–23 | **MXFP8**: E4M3-Gewichte, E8M0-Skalen je 32 | 8,21 MB/Experte |
| Experten gesamt | | 15,67 GB |
| Download (ohne Vision) | | ~16,7 GB |

`gate_up_proj` hat **verschränkte Zeilen** (gerade = gate, ungerade = up).

### 2.2 Architektur und Abgleich mit dem Bestand

| Merkmal | Inkling 2 Mini | Im Runtime vorhanden? |
| --- | --- | --- |
| 24 Layer, hidden 2304, 24 Q-/8 KV-Heads, head_dim 128 | | ja (Parameter) |
| Lokal (20 Layer, SWA 1024) / global (5, 11, 17, 23) | | SWA/Full ja |
| **Loop**: Layer 6–17 laufen 3× (48 Layer-Durchläufe), je Durchlauf eigener KV-/Conv-State | | **nein** |
| **Message-Gates** (q/k/v/mlp, Rang 64) + `message_input` (Depth-Attention über die Bank des vorigen Durchlaufs) | | **nein** |
| **Block-Attention-Residuals**: alle 6 Layer ein Block-State; Eingaben von Attention und MLP sowie die finale Eingabe per Softmax-Depth-Attention mit gelernten Queries | | **nein** |
| Kein RoPE; **relative Positions-Bias** (`r_proj` → d_rel 16 → `rel_logits_proj` 16×1024) | | **nein** |
| L2-Clip auf q (skaliert), k, rel; V-RMSNorm ohne Gamma | | **nein** |
| Attention-Sinks (`sink_proj`, je Head ein Logit) | | **nein** (Gemma/Qwen ohne Sinks) |
| Sigmoid-Ausgangsgate (`gate_proj`) | | ähnlich (Qwen `attnOutputGate`) |
| Log-Scaling τ (global): `1 + 0.1·log(max((pos+1)/8192, 1))` | | **nein** |
| Short-Conv k=4 auf K/V (lokal statisch, global mit dynamischen Gewichten) und nach Attention/MLP | | teilweise (Qwen-GDN-Conv1d) |
| Router: Sigmoid + Korrektur-Bias, top-8, renormiert × 8.0 | | **nein** (Varianten vorhanden) |
| SwiGLU mit Softcap (gate 4.0, up 25.0) | | **nein** |
| Final-Logit-Softcap 30, `unpadded_vocab_size` 200058 von 201024 | | Softcap ja; Vocab-Maske nein |
| Experten-Quantisierung NVFP4/MXFP8 | | **nein** (nur affine int4/int8) |
| Expertengröße je Layer verschieden | | **nein** (`layout.json` hat ein globales `expertStride`) |
| Tokenizer: o200k-artiges BPE, eigene Rollen-Tokens (`<\|message_user\|>`, `<\|content_thinking\|>` …), Steuerung der Denktiefe | | **nein** (Dialekte `gemma`, `chatml`) |

### 2.3 Speicher und Leistung (Schätzung)

- Resident: ~1,0 GB Gewichte. KV: 40 SWA-Durchläufe × 1024 × 4 KB ≈ 160 MB
  fest, dazu 8 globale Durchläufe × 4 KB/Token (bei 4K Kontext ≈ 128 MB).
  Ein 8-GB-Mac reicht also vom Speicher her.
- Experten-I/O im schlechtesten Fall: 44 Durchläufe × 8 × 4,48 MB + 4 × 8 ×
  8,21 MB ≈ **1,84 GB pro Token** (Qwen 3.6: ~0,57 GB). Da die drei Durchläufe
  dieselben Layer-Gewichte nutzen, sind Cache-Treffer innerhalb eines Tokens
  wahrscheinlich, das muss aber gemessen werden. Die Dekodierung wird spürbar
  langsamer sein als bei Qwen und Gemma.
- Der GPU-Rechenaufwand pro Token steigt um den Faktor ~2 (48 statt 24
  Layer-Durchläufe).

### 2.4 Risiken

1. **Numerik der neuen Bausteine** (Depth-Attention, relative Bias, Sinks,
   L2-Clip, Conv-States über Loop-Durchläufe): Ohne Golden-Referenz ist das
   fehleranfällig. Gegenmaßnahme: Referenz-Logits und -Zwischenzustände mit
   mlx-lm PR #2086 auf einem Synthetic-Toy-Modell und auf einem kurzen
   Prompt des echten Modells erzeugen.
2. **FP4/FP8-Dequant-Kernels**: neue Metal-Pfade für Decode-GEMV und
   Prefill-Grouped-GEMM. Korrektheit gegen eine CPU-Referenz prüfen.
3. **Performance**: I/O-Volumen ~3× Qwen. Der Expert-Cache muss pro
   physischem Layer arbeiten (nicht pro Durchlauf), sonst gibt es keine
   Treffer zwischen den Durchläufen.
4. **`RealForwardRunner` ist monolithisch** (~2350 Zeilen mit Familienzweigen).
   Inkling weicht im Layer-Graph so stark ab, dass ein eigener Runner sinnvoller
   ist als weitere Verzweigungen.
5. Tokenizer: Kompatibilität des o200k-Pretokenizers mit `swift-transformers`
   ist zu prüfen.

## 3. Phasen

### Phase 0 – Modellwahl in der Mac-App (vor Inkling) – erledigt

Umgesetzt auf `model-selection` (siehe Commits `feat(app): select the model
from a toolbar picker` und die zugehörigen Tests).

Ziel: In der GUI lässt sich das Modell wählen; jedes Modell hat einen eigenen
Installationsstatus.

- Registry: `AppModelInstallDescriptor` erhält eine stabile `id`
  (`gemma4`, `qwen36`), eine Liste `all` und `descriptor(id:)`.
  `installDirectoryName` wird aus der `id` abgeleitet.
- `AppModel`: Die Auswahl wird zum veränderbaren Zustand
  (`selectedModelID`). Beim Wechsel wird das geladene Modell entladen (der
  Decode-Service wird beendet), Installer und Modellverzeichnis werden neu
  gesetzt und der Installationsstatus neu geprüft. Während einer Generierung
  oder eines Downloads ist der Wechsel gesperrt.
- Persistenz: in den App-Einstellungen; `TURBO_FIELDFARE_MODEL` und
  `defaults … model` werden weiter als Startwert gelesen.
- UI: Picker in der Toolbar neben dem Status-Badge, mit Name und Status je
  Modell (installiert / nicht installiert).
- Tests: Auswahl, Persistenz, Sperre während der Generierung, Pfadauflösung
  je Modell.
- CLI/Server bleiben unverändert (Familienerkennung über das Manifest).

### Phase 1 – Format und Installer (`inkling2`) – erledigt

Umgesetzt auf `inkling2-support`. Ergebnis des Dry-Runs gegen die gepinnte
Revision (`TurboFieldfareRepack --model inkling2 --dry-run`): 16,67 GB
Payload in 296 Range-Requests (seit dem Review ohne Vision-Bytes in
Lücken), 16,70 GB Gewichtsdateien, `layout.json`
4,4 MB; Layer 0–19 NVFP4 (Stride 4.489.216 B), Layer 20–23 MXFP8 (Stride
8.224.768 B). Abweichungen vom ursprünglichen Plan:

- Das Quantformat steht pro Layer (`layers[].quant`), nicht pro Sub-Tensor,
  denn innerhalb eines Layers ist es einheitlich. Der Planner leitet es aus
  dem Verhältnis von Gewichts- zu Skalenspalten ab, weil `config.json` es
  nicht beschreibt.
- Die Runtime liest Format und Strides pro Layer und streamt mit dem Stride
  des jeweiligen Layers. `RealForwardRunner` lehnt `inkling2` vorerst mit
  einer klaren Fehlermeldung ab.
- Die App kennt einen `inkling2`-Descriptor, bietet ihn aber erst ab Phase 5
  im Picker an.
- Neu: `--dry-run` im Repack-CLI.

- `ModelFamily.inkling2` (Runtime) und `RepackModelFamily.inkling2`.
- `ArchConfig.inkling2Mini` plus inkling-spezifische Erweiterung
  (`LoopConfig`, `localLayerIDs`, `dRel`, `relExtent`, Clip-Schwellen,
  Log-Scaling, Softcaps, `routeScale`, `unpaddedVocab`, `attnResBlockSize`).
  Werte gehen in `manifest.json -> arch`, `ManifestReader` validiert sie.
- `SupportedModelSource.inkling2` (Repo, Revision, SHA-256 des Index, Größen),
  `--model inkling2` im Repack-CLI.
- `RepackPlanner`: Tensor-Klassifikation für `model.language_model.*` und
  `lm_head.*`, Vision-Tensoren werden ausgeschlossen. Routed Experts aus
  gestapelten `[128, …]`-Tensoren (Gewichte, Skalen, `global_scale`) pro
  Experte zerlegen.
- **Layout v2**: `expertStride` je Layer (optional, abwärtskompatibel) und ein
  Quantisierungsmodus je Sub-Tensor (`affine4`, `nvfp4`, `mxfp8`) in
  `layout.json`. Reader und Streamer werden entsprechend angepasst.
- Tests: Planner/Installer gegen einen synthetischen Inkling-Snapshot (analog
  zu `QwenRepackPlannerTests`, `RemoteQwenInstallTests`).

### Phase 2 – Tokenizer und Chat-Dialekt – erledigt

Umgesetzt auf `inkling2-support`. Ergebnisse und Abweichungen:

- Das Template hat **keinen Generation-Prompt**: Der Prompt endet nach dem
  `<|end_message|>` der letzten Nachricht, und das Modell öffnet seinen Turn
  selbst mit `<|message_model|>`. Ein „Denken aus“ per Prompt (wie bei Qwen)
  gibt es nicht. Deshalb verfolgt `InklingChannelTracker` die Abschnitte der
  Ausgabe, und die Generierungsschleife gibt nur Antworttext weiter
  (Reasoning, Header und Tool-JSON bleiben unsichtbar).
- Text- und Tool-Chat rendert `InklingChatTemplate` in Swift statt über das
  Jinja von swift-transformers, weil das Template `{% generation %}`,
  Block-`set` und Python-`tojson`-Optionen nutzt. JSON wie Pythons
  `json.dumps(ensure_ascii=False)`, kompakt, Schlüssel sortiert (auch in
  verschachtelten Argumenten, die das Template unsortiert lässt).
- Stop-Tokens: `<|content_model_end_sampling|>`, `<|endoftext|>` sowie jeder
  vom Modell geöffnete User-, System- oder Tool-Turn. Kein BOS.
- Die Denktiefe gibt es als API (`ReasoningEffort`, Standard 0.9). Die
  Optionen in App, CLI und Server folgen in Phase 5, ebenso die Ausgabe des
  Reasoning-Texts (`reasoning_content`).
- Echter Tokenizer: swift-transformers unterstützt `ignore_merges` nicht.
  Der Opt-in-Test `InklingRealTokenizerTests`
  (`TURBO_FIELDFARE_INKLING_TOKENIZER_DIR`) fand auf einem gemischten Korpus
  plus README und Design-Doku keinen Pre-Token, der dadurch anders
  segmentiert wird; Roundtrip und Spezial-Tokens stimmen. Ein Vergleich
  gegen die Python-Referenz (`tokenizers`) steht noch aus, weil sie lokal
  nicht installiert ist.

- `ChatDialect.inkling`: Rollen-Tokens, `<|content_text|>`, `<|end_message|>`,
  EOS `<|content_model_end_sampling|>` (200006); System-Eintrag
  „Thinking effort level“ (Standard 0.9; als Option für App, CLI und Server).
- Decoder: Trennung von `<|content_thinking|>`-Abschnitten (Reasoning) und
  Antworttext; Tool-Calls über `<|content_invoke_tool_json|>` (JSON
  `{name, args}`) als `InklingToolCallParser`.
- Tool-Deklaration als System-Nachricht `tool_declare<|content_xml|>` mit
  sortiertem JSON.
- Tests: Template-Golden-Strings aus `chat_template.jinja`, Decoder- und
  Parser-Tests (analog zu den ChatML-Tests).

### Phase 3 – Kernels – Decode-Pfad erledigt

Umgesetzt auf `inkling2-support` als Modul `Metal/Inkling/inkling.metal` mit
dem Wrapper `InklingKernels`. Alle Punkte unten existieren für den
Decode-Pfad (ein Token) und sind gegen CPU-Referenzen getestet
(`InklingKernelTests`). Die FP8/FP4-Decodierung der Tests arbeitet direkt auf
den Bitfeldern und prüft so den Half-Trick aus MLX gegen. Dazu kommen das
Maskieren der aufgefüllten Vokabularzeilen, Residual-Addition und
FP32→FP16. Festgelegt bzw. gefunden:

- Numerik nach MLX: NVFP4-Zeilenergebnis × `global_scale / (448·6)`,
  E2M1-Nibbles mit dem niedrigen zuerst, E4M3- bzw. E8M0-Skalen.
- Präzision: Hidden-State, Residual sowie Conv-, Message- und
  Depth-Zustände in FP32; GEMV-Eingänge und KV-Cache in FP16. Der KV-Cache
  enthält bereits geclippte Keys und normierte Values.
- Metals `tanh` liefert für große Argumente NaN. Die Softcaps klemmen
  deshalb auf ±20 (wie `moe.metal`); aufgefallen ist das bei großen
  MXFP8-Testwerten.
- Die Slot-Zeigertabelle der Experten wird pro Dispatch per `setBytes`
  übergeben, damit mehrere Layer in einem Command-Buffer möglich sind.
- **Noch offen:** Prefill-Varianten (gruppierte Experten-GEMMs, Attention
  über einen Chunk). Sie folgen mit dem chunked Prefill in Phase 4; bis
  dahin kann der Runner Prompts Token für Token verarbeiten.

Ursprünglicher Plan:

1. Dequant-GEMV **NVFP4** (E2M1, E4M3-Skala/16, `global_scale`) und **MXFP8**
   (E4M3, E8M0-Skala/32), jeweils für gate_up (verschränkt) und down, decode
   und prefill (grouped).
2. Softcapped SwiGLU auf verschränkten gate/up-Zeilen.
3. Sigmoid-Router mit Korrektur-Bias, top-8, Renormierung × `routeScale`.
4. **Relative Attention** (decode und prefill): QK + Bias aus
   `rel @ rel_logits_proj` nach Distanz, Sliding Window, Sink-Logit pro Head,
   Ausgabe × sigmoid(gate).
5. L2-Clip (skaliert und unskaliert), V-RMSNorm ohne Gamma, τ-Skalierung.
6. Short-Conv k=4: statisch (depthwise, Residual, /√5) und dynamisch (Gewichte
   aus `weight_proj` pro KV-Head, /√9) mit Rolling-State.
7. **Depth-Attention** (Block-Residual, Message-Input): Softmax über
   Block-States mit 1 bzw. 3 bzw. 4 Queries.
8. **Message-Gate**: RMSNorm(h) ‖ RMSNorm(m) → down (64) → tanh-Gates →
   `(1−f)·h + g·m`.

### Phase 4 – `InklingForwardRunner` – Decode erledigt

Umgesetzt auf `inkling2-support`:

- `InklingForwardRunner` bildet den Layer-Graph von mlx-lm ab: Prelude,
  geloopter Core, wobei Durchläufe ab dem zweiten von der Prelude-Ausgabe
  neu starten und Messages aus einer Bank des Vordurchlaufs einmischen,
  dann Coda und `final_input`. Pro Layer-Durchlauf gibt es eigene KV-Caches
  (Ringpuffer für SWA) und vier Conv-States. Die Experten streamen pro
  physischem Layer, sodass sich die Durchläufe den Expert-Cache teilen.
- `makeForwardRunner` wählt den Runner nach Familie; CLI, Server und App
  nutzen ihn über das Protokoll `ForwardRunner`.
- Validierung: Ein Toy-Checkpoint mit allen Mechanismen (globaler Layer mit
  dynamischer Conv und τ > 1, Loop mit Message-Gates, Block-Residuals,
  überlaufender Ringpuffer, NVFP4 und MXFP8) wird vom echten
  `RepackPlanner` umgepackt. Der GPU-Runner stimmt über 7 Positionen und 3
  Seeds mit einer CPU-Referenz des kompletten Forwards überein: maximal
  0,4 % der Logit-Skala Abweichung, identische Experten in jedem
  Durchlauf. Prefill gefolgt von Decode ist bitgleich mit tokenweisem
  Decode.
- Befund: Bei knappen Router-Entscheidungen (Abstand ≈ 10⁻⁴) können GPU und
  CPU verschiedene Experten wählen. Der Test prüft deshalb den Mindestabstand
  der Testdaten (seit dem Review > 5·10⁻⁴) und vergleicht die Experten als
  Mengen, weil die Reihenfolge innerhalb der Top-k das Ergebnis nicht
  ändert.
- **Chunked Prefill (erledigt):** Ein Schritt verarbeitet bis zu
  `chunkTokens` Tokens (Standard 64); Decode ist der Fall mit einer Zeile.
  - Alle Inkling-Kernels arbeiten auf Zeilen: Convs laufen sequenziell über
    den Chunk mit Zustand, die Attention mit einer Threadgroup pro Kopf und
    Zeile, Router, Depth-Attention und Message-Gates pro Zeile.
  - Die Projektionen nutzen für Chunks das vorhandene `PrefillInt4QMM`.
  - Die Ringpuffer der Sliding-Layer haben `window + chunkTokens − 1`
    Zeilen, damit beim Schreiben eines Chunks kein Key verloren geht, den
    eine frühere Zeile noch braucht.
  - Experten werden gruppiert: Jeder Experte, der im Chunk vorkommt, wird
    einmal geladen und für alle Zeilen ausgewertet, die ihn gewählt haben.
    Das geschieht in Paketen von höchstens 8 Experten; nach jedem Paket
    wartet der Runner, weil das nächste Laden Cache-Slots wiederverwenden
    kann.
  - Getestet: Jede Zeilen-Variante entspricht ihrer Einzelzeilen-Form
    (`InklingChunkKernelTests`). Chunked Prefill mit 3 und mit 7 Tokens pro
    Chunk sowie der Decode danach stimmen mit der tokenweisen CPU-Referenz
    überein, mit identischen Experten.
- **Noch offen:** Überlappen von Experten-I/O und GPU, Prefetch für den
  nächsten Durchlauf, Laden der Experten-Pakete parallel zur Rechnung. Die
  Golden-Werte aus mlx-lm statt der eigenen CPU-Referenz folgen in Phase 6.

Ursprünglicher Plan:

- Eigener Runner, der `LogitProducer`/`ContinuableLogitProducer`/
  `ChunkedPrefillRunner` erfüllt und Streaming, Expert-Cache und
  Metal-Kontext mit dem Bestand teilt.
- Zustand pro Layer-Durchlauf (48): KV-Cache (Ringpuffer für SWA, linear für
  global), 4 Conv-States; Block-States pro Token (bis zu 4 Blöcke + Bank).
- Ablauf: Prelude 0–5 → 3 Durchläufe über 6–17 (ab Durchlauf 2 mit
  Message-Bank und Rücksetzen auf die Prelude-Ausgabe) → Coda 18–23 →
  `final_input` → Norm → LM-Head → Softcap → Vocab-Maske.
- Expert-Cache und Slot-Verwaltung auf den physischen Layer gemappt, damit
  die Durchläufe sich Treffer teilen; Prefetch der Experten des nächsten
  Durchlaufs.
- Erst Decode (Token für Token, korrekt), dann chunked Prefill.
- Tests: Toy-Modell mit Golden-Werten aus mlx-lm (kleine Dimensionen,
  zufällige Gewichte), Vergleich Decode vs. Prefill, Continuation.

### Review der Phasen 0–4 (Codex) – Befunde behoben

Codex (gpt-6.2-astra, high) hat die Commits `qwen36-support..3996895`
geprüft. Layer-Plan mit 48 Durchläufen und Ringpuffer-Kapazität stimmen mit
der Referenz. Alle elf Befunde sind behoben, jeweils mit Regressionstest:

1. Streaming-Detokenizer: UTF-8-Zeichen über Token-Grenzen werden nicht mehr
   zerstückelt.
2. Server-Prompt-Cache: Für Inkling werden nur token-exakte Präfixe
   wiederverwendet, kein semantischer Fallback auf einen nicht kanonischen
   Assistant-Turn.
3. Metal-Fehler: Jeder Command-Buffer wird geprüft; ein fehlgeschlagener
   Schritt markiert den Runner als inkonsistent, und Fortsetzen ist erst nach
   `reset()` möglich.
4. App: Entladen läuft seriell; die Modellwahl ist gesperrt, bis es fertig
   ist.
5. Sampling: Der Sampler wählt nur aus dem ungepaddeten Vokabular.
6. Die Chunk-Größe des Prefills folgt der Laufzeit-Konfiguration.
7. Installationsprüfung: Microscaled-Metadaten (Rollen, Größen, Offsets) und
   Layer-IDs werden validiert; Layer werden über ihre ID indiziert.
8. Template: Array-Content ergibt einen Abschnitt pro Textteil; späte
   System-Nachrichten stehen an ihrer Stelle wie im Jinja-Template.
9. Download: Range-Requests überbrücken keine Lücken mehr, in denen
   ausgeschlossene Vision-Tensoren liegen. Gemma 4 lädt dadurch etwa 420 MB
   weniger; die gepinnten Downloadgrößen aller drei Modelle sind
   aktualisiert.
10. Dry-run: Der angezeigte Platzbedarf stammt vom Repacker selbst
    (Ausgabe, ein Staging-Chunk von 64 MiB und Reserve).
11. Toy-Modell: Der Core umfasst wie in Produktion zwei Residual-Blöcke
    (spätere Durchläufe übernehmen einen Block in die Message-Bank), und mit
    12 Experten bei Top-4 braucht ein Chunk mehr als ein Fetch-Paket.

Zusätzlich getestet: Ein fehlgeschlagener Schritt blockiert Fortsetzen und
Prefill bis `reset()`, auch wenn der Cursor noch stimmt.

### Zweites Review (Codex) – Befunde behoben

Codex hat `qwen36-support..b482fba` erneut geprüft. Sieben der elf Fixes
waren vollständig. Die Lücken in den Fixes 1, 3, 4 und 7 sowie fünf neue
Bugs sind behoben, jeweils mit Regressionstest:

1. Detokenizer: Deltas werden über UTF-8-Bytes statt über Grapheme gebildet.
   Ein Skalar, der ein schon ausgegebenes Zeichen erweitert (`e` + U+0301,
   CR LF, Flaggen), geht nicht mehr verloren.
2. GPU-Fehler: `reset()` gibt den Runner erst frei, wenn das Nullen der
   Conv-States auf der GPU nachweislich fertig ist. `sampleOnce` wirft bei
   einem fehlgeschlagenen oder übersprungenen Sample, statt das vorige Token
   zu liefern. Fehlende Compute-Encoder in den Inkling-Kerneln lassen den
   Schritt scheitern.
3. App: Load und Unload laufen über eine FIFO-Sperre auf der
   Decode-Service-Leitung. Unload wartet auf die Antwort zu seiner eigenen
   Request-ID.
4. Expert-Layout: Beim Laden und in `verify-install` gilt dieselbe
   Geometrieprüfung (`MicroscaledExpertGeometry`): exakte Größen je Rolle,
   Ausrichtung, disjunkte Bereiche, kein Überlauf, 32-Bit-Offsets und die
   Expertenzahl gleich `numExperts`.
5. Tokenizer: Für Qwen und Inkling gibt es keinen stillen Rückfall auf den
   Gemma-Tokenizer mehr. Ein Tokenizer mit dem Dialekt einer anderen Familie
   wird abgewiesen (CLI, Server, App). Token-IDs außerhalb der
   Embedding-Tabelle lehnt der Runner vor jeder GPU-Arbeit ab.
6. Expert-Cache: Ein Fetch-Paket ist auch durch die Cache-Slots je Layer
   begrenzt. Der Chunked-Prefill-Test läuft zusätzlich mit zwei Slots, was
   Evictions zwischen den Paketen erzwingt.
7. Fortsetzen: Ein Download, der vor dem Fix für die Vision-Lücken pausiert
   wurde, lässt sich weiter fortsetzen. Der Repacker erkennt den alten Plan,
   prüft dessen fertige Bereiche und überträgt sie auf den neuen Plan.
8. Tool-Calls: Ein offener Tool-Call endet nur mit `<|end_message|>`. Jeder
   andere Strukturtoken bricht ab, bevor ein neuer Abschnitt Text streamen
   kann.

Auch die Risiken und der Nit aus dem Review sind behoben:

- Residente Tensoren: Der Runner bindet jeden Tensor mit einer Typprüfung
  (FP32, BF16 oder 4-Bit-affin `[out, in]`, dazu die Elementzahl, wo der
  Kernel sie festlegt). Ein anders konvertierter Checkpoint scheitert beim
  Laden, statt auf der GPU falsch gelesen zu werden.
- Tool-Argumente: Historische Tool-Calls tragen ihren JSON-Text mit. Das
  Inkling-Template sortiert nur die oberste Schlüsselebene und behält die
  Reihenfolge verschachtelter Objekte, wie `tojson` im gepinnten Jinja. Die
  Gleichheit von Calls ignoriert die Formatierung des Textes, damit der
  semantische Prompt-Cache-Abgleich unverändert bleibt.
- App: Das Verzeichnis des im Picker gewählten Modells muss genau dieses
  Modell enthalten. Ein explizit gewähltes Verzeichnis akzeptiert weiter
  jedes unterstützte Modell.
- Expert-Cache-Test: Mit zwei Slots wird jetzt geprüft, dass tatsächlich
  Experten verdrängt werden (Zähler `expertEvictionCount()`).
- CLI-Phasen (`TURBO_FIELDFARE_PHASES=1`): Die Zähler werden an der Grenze
  zwischen Prefill und Decode festgehalten, sodass nur Decode-Zeit gegen
  Decode-Zeit gerechnet wird.

### Drittes Review (Codex) – Bugs behoben

Codex hat `qwen36-support..4d0a95d` geprüft. In den normalen Gemma- und
Qwen-Pfaden fand es keine Regression. Alle gemeldeten Bugs sind behoben,
jeweils mit Test, wo sich der Fehler ohne GPU-Ausfall erzeugen lässt:

1. App: Der Start des Decode-Service gehört zur Load-Sperre, und der
   geladene Zustand wird darin veröffentlicht. Unload liest die Handles
   ebenfalls unter der Sperre und wartet auf seine `.unloaded`-Antwort. Ein
   abgebrochener Kaltstart lässt kein Modell mehr geladen zurück.
2. GPU: Alle Sampler-Stufen (Softcap/Softmax, Sample, die drei Top-64-Stufen)
   melden fehlende Encoder; `sampleOnce` wirft dann. Embedding, GEMV und QMM
   melden fehlende Encoder an den Inkling-Runner, dessen Command-Buffer und
   Blit-Encoder werfen statt abzustürzen.
3. Unicode: Zurückgehaltene U+FFFD werden als Skalare entfernt, nicht als
   Zeichen (U+0600 + U+FFFD).
4. Stop-Strings: Der Matcher arbeitet auf Unicode-Skalaren und findet auch
   eine Flagge, deren Hälften in getrennten Deltas ankommen.
5. Server: Der Detokenizer-Rest läuft durch den strukturierten Decoder und
   bleibt in einem Thought-Abschnitt oder Tool-Call verborgen.
6. Tokenizer: Der Cache ist nach Pfad und Datei-Identität geschlüsselt; ein
   ersetzter Sidecar wird neu geladen. Ein unlesbares Manifest ist ein
   Fehler statt eines Rückfalls auf den Gemma-Tokenizer, und die App prüft
   den Dialekt bei jedem Laden.
7. Experten: Jeder Experte besitzt genau einen Slot der Layer-Datei
   (Laufzeit und `verify-install`). Rollen, die das Format nicht hat, werden
   abgewiesen; globale Skalen werden nur für NVFP4 gelesen.
8. Metadaten: Zählwerte werden vor jeder Allokation begrenzt, doppelte
   Experten-IDs und Stride 0 abgewiesen, Größenprodukte überlaufgeprüft.
9. Residente Tensoren: Jede Elementzahl und jeder Bytebereich wird geprüft,
   bei 4-Bit-Projektionen auch Scale- und Bias-Länge. Embedding, LM-Head und
   finale Norm laufen über werfende Lookups.
10. Fortsetzen: Ein alter Checkpoint mit beschädigter Teilausgabe wird wie
    ein aktueller repariert statt abgewiesen.
11. Tool-Argumente: Zahlen behalten Pythons Unterscheidung von int und float
    (`1.0` bleibt `1.0`).

Nicht umgesetzt (Risiko und Nits): `verify-install` für ungleichmäßige
affine Layouts (die gepinnten Modelle sind gleichmäßig), `textParts` im
semantischen Prompt-Cache von Gemma/Qwen, die Modellanzeige bei selbst
gewähltem Verzeichnis und die Bezeichnungen der CLI-Phasen.

### Phase 5 – Produktintegration – erledigt

- App: Descriptor `inkling2` (Name „Inkling 2 Mini 4-bit“), Picker-Eintrag,
  Regler für die Denktiefe, Darstellung des Reasoning-Abschnitts.
- Server: Standard-Modell-ID `inkling-2-mini`, Dialekt, `reasoning_effort` aus
  dem Request, `reasoning_content` in der Antwort.
- CLI: Dialekt-Erkennung über das Manifest, optional `--reasoning-effort`.
- Doku: README, `SYSTEM_DESIGN.md`, `RUNTIME_CONTROLS.md`, Benchmarks.

Umgesetzt:

- Die Generierungsschleife liefert Denktext als eigenes `.reasoning`-Event,
  getrennt von Antworttext und Stop-Strings.
- App: Inkling 2 Mini steht im Picker. Der Inspector zeigt für ein
  installiertes Inkling-Modell „Thinking effort“ (Template-Stufen, Default
  `high`, pro Modellverzeichnis gespeichert). Der Denktext streamt live in
  einen einklappbaren Bereich über der Antwort; das Decode-Service-Protokoll
  trägt dafür `reasoningDelta` und `reasoningEffort`.
- Server: `reasoning_effort` (Stufe oder 0…0,99; bei Gemma und Qwen
  ignoriert); der Denktext kommt als `reasoning_content` in Message und
  Stream-Deltas. Modell-ID `inkling-2-mini`.
- CLI: `--reasoning-effort` für `--messages-file`; Denktext auf stderr.
- Doku: README, `OPENAI_SERVER.md`, `RUNTIME_CONTROLS.md`, `SYSTEM_DESIGN.md`.
  Benchmarks folgen in Phase 6.

### Phase 6 – Validierung und Performance

- Installation des echten Modells (~16,7 GB Download) nach Rückfrage.
- Logit-Vergleich mit mlx-lm (PR #2086) bei festen Prompts, greedy;
  Top-1-Übereinstimmung und KL-Abweichung.
- Benchmarks nach `docs/COMMUNITY_BENCHMARKS.md`; Tuning von Slot-Anzahl und
  Prefetch.

Stand (29./30.11.2026, Commit `a1225b0`, MacBook Pro M3 Max, 48 GB, macOS
26.7.3, Swift 6.4.2):

- Installation: `scratch/inkling2.gturbo` aus
  `mlx-community/Inkling-2-Mini-4bit` @ `9c0e2960`, verifiziert.
- Benchmark nach Protokoll (Abweichung: Modellverzeichnis): alle drei Fälle
  enden bei `maxTokens`, damit nach Protokoll ungültig. Decode 9,7–11,4 tok/s,
  Prefill ~56 tok/s bei 3.252 Prompt-Token. medium-review und long-synthesis
  liefern keine Antwort, weil das Denken das Budget von 1.024 Token verbraucht.
- Variante mit `--reasoning-effort none` (zweite Abweichung): nur
  short-explanation endet regulär (866 Token, 11,6 tok/s); medium-review denkt
  weiter alle 1.024 Token, long-synthesis bricht an der Kontextgrenze ab.
- Referenzvergleich mit mlx-lm PR #2086 (Commit `e2b5bbd3`, mlx 0.32.5) auf den
  Original-Gewichten derselben Revision, short-explanation, Effort `none`,
  greedy:
  - Gleiche Prompt-Länge (62 Token).
  - Die ersten 71 erzeugten Token sind identisch. Bei Token 72 liegen in
    mlx-lm drei Kandidaten innerhalb von 0,17 Nat (`pans` −1,04,
    `meadow` −1,16, `marsh` −1,21); TurboFieldfare wählt `marsh`.
    Das passt zu Rundungsunterschieden der Kernels. Eigene Logits an dieser
    Stelle sind nicht gemessen, weil die CLI sie nicht ausgibt.
  - mlx-lm denkt ebenfalls ausgiebig (474 Token Denken, 491 Token Antwort,
    reguläres Ende). Langes Denken auch bei Effort 0,0 ist damit
    Modellverhalten und kein Laufzeitfehler; das Template senkt das Denken
    nur, es schaltet es nicht ab.
- Benchmark mit größerem Budget (30.11.2026, `a36a79b`, gleiches
  Release-Binary; Abweichungen: Modellverzeichnis, `--max-new 4096`,
  `--max-context 8192`, sonst wie das Protokoll mit Effort-Default `high`):
  alle drei Fälle enden mit `endOfTurn`, die Antworten sind vollständig und
  ohne Wiederholungen. Damit ist das Ergebnis bis auf das Budget gültig.

  | Fall | Prompt | neu | davon Denken (ca.) | Prefill | tok/s |
  | --- | ---: | ---: | ---: | ---: | ---: |
  | short-explanation | 64 | 1.135 | 623 | 7,78 s | 11,452 |
  | medium-review | 466 | 2.712 | 2.058 | 12,97 s | 10,503 |
  | long-synthesis | 3.252 | 1.769 | 1.120 | 55,29 s | 9,576 |

  Mit 1.024 Token kann Inkling die Fälle medium-review und long-synthesis
  also nicht beenden; für Vergleiche mit Gemma und Qwen ist das größere Budget
  als Abweichung anzugeben.
- Tuning von Slots und RDADVISE (30.11.2026, `9d1ae4a`, gleiches
  Release-Binary): short-explanation, Seed 20260721, `--max-new 4096
  --max-context 8192`, Phasenausgabe (`TURBO_FIELDFARE_PHASES=1`) an. Jede
  Konfiguration lief zweimal, die zweite Runde in umgekehrter Reihenfolge;
  alle Läufe enden mit `endOfTurn` (1.135 Token) und liefern byte-identisch
  dieselbe Antwort.

  | Slots | tok/s (R1 / R2) | I/O-Wartezeit pro Token | Speicherspitze |
  | ---: | --- | ---: | ---: |
  | 8 | 10,47 / 10,56 | 36 ms | 1,91 GB |
  | 16 (Standard) | 11,21 / 11,31 | 30 ms | 2,90 GB |
  | 24 | 12,10 / 12,30 | 25 ms | 3,88 GB |
  | 32 | 12,85 / 12,88 | 20 ms | 4,87 GB |

  - Mehr Slots senken nur die I/O-Wartezeit; cb1 (~37 ms pro Token,
    Attention-Teil samt GPU-Wartezeit) und cb2 (~18 ms, Experten-Kernels)
    bleiben gleich. 32 Slots sind ~14 % schneller als 16 und kosten ~2 GB.
  - RDADVISE bei 32 Slots: `off`, `default`, `bounded` und `adaptive` liegen
    alle bei 12,68–13,00 tok/s mit gleicher I/O-Zeit. Ursache:
    `InklingForwardRunner` wertet RDADVISE nicht aus (`makeForwardRunner`
    gibt ihm die Laufzeit-Konfiguration nicht mit); `--rdadvise` hat bei
    Inkling keine Wirkung. Zudem liegt das 16-GB-Modell auf diesem 48-GB-Mac
    vollständig im Page-Cache (0 Plattenzugriffe), sodass Read-Advice hier
    ohnehin wenig bewirken könnte.
  - Entscheidung: Der Standardwert bleibt 16. 32 Slots belegen bei Inkling
    3,9 GB Puffer (16 Slots: 2,0 GB; Layer 0–19 mit 4,49 MB, Layer 20–23
    mit 8,2 MB pro Experte) und passen nicht zum 8-GB-Ziel. Auf Macs mit viel RAM sind
    32 Slots eine sinnvolle Einstellung.
  - Nicht gemessen: kalter Cache auf kleinen Macs (ein Cache-Purge ist für
    Tests nicht erlaubt); dort können Slots und RDADVISE anders wirken.
  - Weiteres Tempo läge im Code: Pro Token laufen 48 Visits strikt seriell
    (GPU-Teil, Warten, Experten laden, Warten). Eine Überlappung von
    Experten-I/O und GPU-Arbeit wäre der nächste Hebel.
- Überlappung von Experten-I/O und GPU (1.12.2026): `runExperts` plant pro
  Visit die Slots (`planRoutedExperts`) und schickt die Kernels der
  Cache-Treffer in einem eigenen Command Buffer an die GPU, bevor die
  Fehlgriffe per `pread` geladen werden. Danach folgen die Kernels der
  Fehlgriffe und die Reduktion. Die Kernels indizieren nach Zuordnung, daher
  ist das Ergebnis bitidentisch; der Toy-Test prüft zusätzlich, dass
  Überlappungen stattfinden (`overlappedFetches`). Mehr als
  `expertBatchLimit` verschiedene Experten (Prefill) nehmen weiter den alten
  Pfad.

  Messung im Wechsel (A = `1d9f97e`, B = mit Überlappung, je dreimal,
  gleiche Einstellungen wie beim Tuning). Alle 12 Läufe: Exit 0, `endOfTurn`,
  byte-identische Antwort. Fremde CPU-Last lag beim Start meist bei
  100–450 %, cb1 schwankte deshalb zwischen 43 und 83 s.

  | Variante | tok/s | cb2 (Experten-Kernels) | I/O-Wartezeit |
  | --- | --- | --- | --- |
  | A, 16 Slots | 7,20 / 7,88 / 8,79 | 31,9 / 29,6 / 27,2 s | 35–37 s |
  | B, 16 Slots | 9,14 / 9,51 / 9,45 | 19,8 / 19,1 / 19,8 s | 35–36 s |
  | A, 32 Slots | 12,09 / 9,81 / 11,88 | 20,8 / 27,1 / 21,3 s | 22–24 s |
  | B, 32 Slots | 10,53 / 12,95 / 11,85 | 19,9 / 18,4 / 17,9 s | 23–24 s |

  - cb2 ist bei B in jedem Paar kleiner und unter Last stabil; die
    I/O-Wartezeit bleibt gleich (die Überlappung versteckt GPU-Arbeit hinter
    dem Laden, nicht das Laden selbst).
  - Ruhigster Lauf: B mit 32 Slots 12,95 tok/s (cb2 17,9 s) gegenüber
    12,85–12,88 tok/s (cb2 20,5 s) der früheren ruhigen A-Reihe.

  Nachmessung auf ruhigem Rechner (1.12.2026, A = `1d9f97e`, B = `9004a76`,
  gleiche Einstellungen, 12 Läufe im Wechsel). Jeder Lauf startete erst, wenn
  die CPU in drei Proben im Abstand von 20 s zu mindestens 93 % frei war; die
  fremde CPU-Last lag im Mittel bei 11–79 % (unter einem von 16 Kernen). Alle
  Läufe: Exit 0, `endOfTurn`, 1.135 Token, byte-identische Antwort.

  | Variante | tok/s | Mittel | cb1 | cb2 | I/O-Wartezeit |
  | --- | --- | ---: | ---: | ---: | ---: |
  | A, 16 Slots | 11,28 / 11,17 / 11,15 | 11,20 | 42,4–43,0 s | 21,5 s | 34,0 s |
  | B, 16 Slots | 11,31 / 11,30 / 11,73 | 11,44 | 40,5–43,0 s | 18,2 s | 35,2 s |
  | A, 32 Slots | 12,72 / 12,68 / 12,74 | 12,71 | 42,6–42,7 s | 20,9 s | 22,7 s |
  | B, 32 Slots | 13,00 / 12,89 / 13,07 | 12,99 | 42,0–42,7 s | 18,0 s | 23,3 s |

  - Die Überlappung spart bei beiden Slot-Zahlen etwa 2 % Decode-Zeit
    (16 Slots: 101,4 → 99,2 s; 32 Slots: 89,3 → 87,4 s). Bei 16 Slots trägt
    der dritte B-Lauf (11,73 tok/s, auch mit kürzerem cb1) einen Teil davon;
    ohne ihn sind es knapp 1 %. Bei 32 Slots liegen alle drei B-Läufe über
    allen drei A-Läufen.
  - cb2 sinkt um 2,9–3,3 s (2,5–2,9 ms pro Token). Die I/O-Wartezeit steigt
    dafür um 0,6–1,2 s, vermutlich weil die gleichzeitig laufenden
    Experten-Kernels und die `pread`-Kopien um Speicherbandbreite
    konkurrieren. cb1 bleibt unverändert.
  - Größere Anteile: cb1 (~37 ms pro Token, viele kleine Kernels und ein
    Warten am Ende jedes Visits) und das Kopieren der Fehlgriffe aus dem
    Page-Cache in die Slots (20–30 ms).
- Schnellerer Attention-Teil (cb1, 1.12.2026, `0a5fa0b`): Eine vorübergehende
  GPU-Zeitmessung pro Encoder (wieder ausgebaut) ergab pro Visit etwa 640 µs
  für cb1, davon rund 405 µs GPU-Arbeit und rund 200 µs Abschicken und
  Aufwachen. Mehrere Decode-Kernels liefen mit einer einzigen Threadgroup,
  also auf einem GPU-Kern. Änderungen:
  - Message Gate: `inkling_message_gate_down` verteilt die Rang-Zeilen auf
    eigene Threadgroups und liest die Gewichte zusammenhängend;
    `inkling_message_gate_apply` nutzt eine Simdgroup pro Ausgabewert
    (80 → 21 µs pro Aufruf).
  - Depth Attention: zwei Dispatches (`inkling_depth_scores`,
    `inkling_depth_apply`) über viele Threadgroups statt einer
    (30 → 10 µs).
  - Attention: 16 statt 8 Simdgroups; beim Decode ab 256 Schlüsseln Split-K
    über bis zu 8 Threadgroups pro Kopf (`inkling_attention_partial`,
    `inkling_attention_combine`) mit Sink und Sigmoid-Gate im Combine
    (63 → 43 µs bei kurzem Kontext, mehr bei langem).
  - Spezialisierte GEMVs für die Inkling-Formen und ein gemeinsamer Encoder
    pro Command Buffer.
  - Kein `drain()` mehr nach den Experten-Kernels: Der nächste Visit reiht
    seinen cb1 auf derselben Queue dahinter ein, die CPU wartet pro Visit
    nur noch einmal. Die Slot-Caches einer Schicht werden erst beim nächsten
    Visit dieser Schicht neu befüllt, also nach diesem Warten.
  - Aktives Abfragen eines `MTLSharedEvent` statt `waitUntilCompleted` war
    langsamer (12,2–12,8 statt 15,3 tok/s) und wurde verworfen.

  Folgen: Bis 255 Schlüssel bleibt die Ausgabe bitidentisch. Ab 256
  Schlüsseln ändert Split-K die Summationsreihenfolge; der Lauf mit Seed
  liefert dann eine andere, inhaltlich stimmige Antwort (1.206 statt 1.135
  Token). Die Phasenzähler bedeuten jetzt anderes: „cb1“ enthält auch das
  Warten auf die Experten-Kernels des vorigen Visits, „cb2“ nur noch das
  Kodieren. Neue Testfälle in `relativeAttentionDecode` prüfen Split-K mit 7
  und 4 Teilen gegen die CPU-Referenz.

  Messung auf ruhigem Rechner (1.12.2026, A = `fbff8bc`, B = `0a5fa0b`,
  gleiche Einstellungen und Wartebedingung wie oben, 12 Läufe im Wechsel;
  M3 Max 48 GB, macOS 26.7.3, Swift 6.4.2). Fremde CPU-Last im Mittel
  24–92 %. Alle Läufe: Exit 0, `endOfTurn`; jede Variante liefert in allen
  drei Läufen dieselbe Antwort (A 1.135, B 1.206 Token).

  | Variante | tok/s | Mittel | ms/Token | I/O | cb1 | cb2 | Spitzenspeicher |
  | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
  | A, 16 Slots | 11,49 / 11,55 / 11,40 | 11,48 | 87,1 | 30,3 | 37,3 | 16,4 | 2,9 GB |
  | B, 16 Slots | 15,65 / 15,76 / 15,66 | 15,69 | 63,7 | 30,3 | 29,4 | 0,8 | 2,9 GB |
  | A, 32 Slots | 13,04 / 13,05 / 12,92 | 13,00 | 76,9 | 20,1 | 37,5 | 16,1 | 4,9 GB |
  | B, 32 Slots | 19,11 / 18,91 / 18,93 | 18,98 | 52,7 | 20,0 | 28,9 | 0,6 | 4,9 GB |

  (I/O, cb1 und cb2 in ms pro Token.)
  - B ist bei 16 Slots 37 % und bei 32 Slots 46 % schneller; die Streuung
    liegt bei ±0,1 tok/s. Die Läufe erzeugen verschieden viele Token, daher
    zählt die Rate pro Token, nicht die Gesamtzeit.
  - Die I/O-Wartezeit bleibt gleich. cb1 und cb2 zusammen sinken von
    ~53 auf ~30 ms pro Token.
  - Verbleibende Anteile bei 32 Slots (~53 ms pro Token): Kopieren der
    Fehlgriffe in die Slots (~20 ms), Experten-Kernels (~12 ms, vermutlich
    nahe an der Speicherbandbreite), übrige GPU-Arbeit von cb1 (~12 ms) und
    Aufwachen nach dem Warten (~4 ms).
- Experten-Fehlgriffe in Stücken lesen (1.12.2026, `2720d83`): Eine
  Aufzeichnung der Experten-Auswahl eines vollen Laufs (1.206 Token), offline
  nachgespielt, ergibt bei 16 Slots 125 Fehlgriffe pro Token mit LFU
  (LRU 133, Belady-Optimum 88); bei 32 Slots 61 (Optimum 34). Eine bessere
  Verdrängung brächte also höchstens ~30 %. Ein Visit verfehlt aber im Mittel
  nur 2–3 Experten, und jeder wurde mit einem `pread` gelesen: Die Kopie aus
  dem Page-Cache lief auf 2–3 Threads. Ein C-Mikrobenchmark (2–5 Experten
  aus dem Page-Cache) erreichte am Stück 30–36 GB/s, in 4–8 Stücken
  ~45 GB/s.
  - `PreadExpertStreamer` hat den Parameter `missReadChunkBytes` (auf Seiten
    aufgerundet; ohne Wert wie bisher ein `pread` pro Experte).
    `executeExpertCachePlan` verteilt alle Stücke aller Fehlgriffe über
    `concurrentPerform`. Nur Inkling setzt 512 KiB
    (`Model.inklingMissReadChunkBytes`); Gemma und Qwen lesen unverändert,
    weil sie hier nicht installiert sind und nicht gemessen wurden.
  - Teilzahl, je ein Lauf mit 16 Slots: am Stück 37,5 s I/O / 15,1 tok/s;
    2 Stücke 24,2 s / 17,8; 4 Stücke 21,0–21,3 s / 18,3–18,4; 8 Stücke
    20,2 s / 18,8; 16 Stücke 19,9 s / 18,8. Kopieren ohne Wechsel auf eine
    globale Queue (`DIAG_SYNC_IO`, wieder ausgebaut) war neutral.
  - Neue Tests (`PreadExpertStreamerTests+ChunkedReads`) prüfen mit
    positionsabhängigen Bytes, dass jedes Stück an der richtigen Stelle
    landet (1, 2, 4, 5 und 64 Seiten pro Stück bei 5 Seiten pro Experte).

  Messung auf ruhigem Rechner (1.12.2026, A = `084fb17`, B = `2720d83`,
  gleiche Einstellungen und Wartebedingung, 12 Läufe im Wechsel; M3 Max
  48 GB, macOS 26.7.3, Swift 6.4.2). Fremde CPU-Last im Mittel 8–84 %. Alle
  Läufe: Exit 0, `endOfTurn`, 1.206 Token, byte-identisch mit der Antwort von
  `0a5fa0b`.

  | Variante | tok/s | Mittel | ms/Token | I/O | cb1 | Systemzeit | Spitzenspeicher |
  | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
  | A, 16 Slots | 15,57 / 15,55 / 15,84 | 15,65 | 63,9 | 30,7 | 29,2 | 117 s | 2,9 GB |
  | B, 16 Slots | 19,48 / 18,97 / 20,18 | 19,54 | 51,2 | 16,6 | 30,3 | 238 s | 2,9 GB |
  | A, 32 Slots | 18,74 / 19,10 / 18,88 | 18,91 | 52,9 | 20,5 | 28,7 | 62 s | 4,9 GB |
  | B, 32 Slots | 22,80 / 24,14 / 23,72 | 23,55 | 42,5 | 9,5 | 28,9 | 121 s | 4,9 GB |

  (I/O und cb1 in ms pro Token; Systemzeit über den ganzen Prozess.)
  - B ist bei beiden Slot-Zahlen ~25 % schneller; die I/O-Wartezeit halbiert
    sich ungefähr. Alle B-Läufe liegen über allen A-Läufen.
  - Die Systemzeit verdoppelt sich: Mehr Threads kopieren gleichzeitig im
    Kernel. Bei gleicher Arbeit kostet das mehr CPU-Zeit und
    vermutlich etwas Energie.
  - Nicht gemessen: kalter Cache, also echtes Lesen von der SSD (kleine
    Macs). Frühere Versuche mit geteilten Lesezugriffen bei Gemma
    ([IO-04](experiments/summaries/01-model-install-and-expert-io.md#io-04))
    waren dort neutral.
  - Jetzt größter Anteil: cb1 mit ~29 ms pro Token (enthält das Warten auf
    die Experten-Kernels, ~12 ms).
- Nebenläufige cb1-Dispatches (1.12.2026, `87cdbd2`): Eine vorübergehende
  GPU-Zeitmessung pro Command Buffer (wieder ausgebaut; 32 Slots, 1.206
  Token) ergab pro Token 13,9 ms GPU-Zeit für cb1, 9,6 ms für die
  Experten-Kernels (Treffer- und Fehlgriff-Gruppen) und ~2 ms für den Rest.
  Die GPU war nur gut die Hälfte der Decode-Zeit beschäftigt. Ein Core-Visit
  besteht aus rund 40 Dispatches in einem seriellen Encoder (~7 µs pro
  Dispatch bei ~10 MB Gewichten pro Visit), cb1 ist also latenzgebunden.
  Ein Versuchslauf mit nebenläufigem Encoder ganz ohne Barrieren (falsches
  Ergebnis, nur als Obergrenze) senkte cb1 von 272 auf 125 µs pro Visit.
  - `InklingKernels.beginSharedEncoder(_:concurrent:)` öffnet beim Decode
    einen nebenläufigen Encoder. Nach jedem Encode-Aufruf folgt eine
    Barriere (`memoryBarrier(scope: .buffers)`), Aufrufe mit zwei
    abhängigen Dispatches (Router, Depth Attention, Split-K, Message Gate)
    setzen eine innere Barriere. Innerhalb von `concurrently { … }` entfallen
    die Barrieren, am Ende steht eine.
  - Gruppen in cb1: die drei Message-Gates der Attention-Eingänge (je in den
    Phasen Down, Apply und Norm), die q/k/v/r/gate/sink- und
    Dynamic-Conv-Projektionen, die k/v-Faltungen mit den q/rel-L2-Clips,
    KV-Store mit Relative Bias. Die Gates haben dafür getrennte
    Zustandsbereiche, die Value-Faltung einen eigenen `dynOutV`-Puffer. Die
    Kernels selbst sind unverändert, die Ausgabe ist bitidentisch.
  - Einzellauf mit Diagnose: cb1-GPU-Zeit 16,7 → 13,9 s über 1.206 Token.

  Messung auf ruhigem Rechner (1.–2.12.2026, A = `f6ea638`, B = `87cdbd2`,
  gleiche Einstellungen und Wartebedingung, 12 Läufe im Wechsel; M3 Max
  48 GB, macOS 26.7.3, Swift 6.4.2). Der erste A-Lauf mit 16 Slots war
  gestört (5,84 tok/s, cb1 170 s, fremde Last bis 536 %, vermutlich ein
  anderer GPU-Nutzer) und wurde einmal wiederholt; die gestörten Dateien
  liegen unter `scratch/tuning/disturbed/`. Fremde CPU-Last der gewerteten
  Läufe im Mittel 15–129 %. Alle Läufe: Exit 0, `endOfTurn`, 1.206 Token,
  byte-identisch mit der Antwort von `0a5fa0b`.

  | Variante | tok/s | Mittel | ms/Token | I/O | cb1 | Spitzenspeicher |
  | --- | --- | ---: | ---: | ---: | ---: | ---: |
  | A, 16 Slots | 18,83 / 19,26 / 19,36 (Wdh.) | 19,15 | 52,2 | 16,7 | 30,9 | 2,9 GB |
  | B, 16 Slots | 19,99 / 19,96 / 20,05 | 20,00 | 50,0 | 16,8 | 28,8 | 2,9 GB |
  | A, 32 Slots | 23,16 / 23,66 / 23,40 | 23,41 | 42,7 | 9,1 | 29,4 | 4,9 GB |
  | B, 32 Slots | 24,76 / 24,98 / 25,03 | 24,92 | 40,1 | 8,9 | 27,1 | 4,9 GB |

  (I/O und cb1 in ms pro Token.)
  - B ist bei 16 Slots 4,4 % und bei 32 Slots 6,4 % schneller; cb1 sinkt um
    2,1–2,3 ms pro Token, I/O und Systemzeit bleiben gleich. Alle B-Läufe
    liegen über allen gewerteten A-Läufen.
  - A mit 16 Slots lag hier im Mittel bei 19,15 tok/s, in der vorigen Reihe
    (dort als B) bei 19,54: Schwankung zwischen Messreihen.
  - Bis zur Obergrenze ohne Barrieren bleibt etwa die Hälfte; der Rest von
    cb1 ist eine Kette abhängiger Schritte (Norm, Depth Attention,
    Attention, o-Projektion, Faltung, Norm, Depth Attention, Gate, Router).
- Review der Performance-Commits (Codex, 2.12.2026, `0a5fa0b..0ef27f7`,
  nur Lesen): kein neuer Fehler im normalen Ablauf. Geprüft und als korrekt
  bestätigt: disjunkte Schreibbereiche in allen `concurrently`-Gruppen,
  innere Barrieren der Encode-Aufrufe mit zwei Dispatches, Schutz der
  Cache-Slots ohne Warten nach den Experten (jeder Visit wartet vor dem
  Planen; die Planung reserviert Treffer-Slots vor den Fehlgriffen; Batches
  über `expertBatchLimit` warten weiter), Split-K an den Rändern (ungerade
  Aufteilung, Sliding Window, Sink und Gate je einmal, Rückfall bei weniger
  als zwei Teilen und bei `rows > 1`), Offsets und Grenzen der Stück-Lesungen,
  Lebensdauer des gemeinsamen Encoders. Befunde und Behebung:
  - Bug (bestand schon vorher, wiegt jetzt schwerer): `drain()` leerte die
    Liste offener Command Buffer und brach beim ersten Fehler ab, ohne auf
    die übrigen zu warten. Jetzt wartet es auf alle und wirft danach den
    ersten Fehler.
  - Testlücke: Split-K lief in den Kernel-Tests nur mit eigenen Encodern.
    `relativeAttentionDecode` prüft jetzt jeden Fall zusätzlich auf einem
    nebenläufigen gemeinsamen Encoder.
- Qualitätsabgleich unter Teacher Forcing (2.12.2026, `0ef27f7` plus
  Bewertungsmodus): `TurboFieldfareCLI --score-tokens <ids.json>
  --logits-out <datei>` gibt jede Token-Id der Reihe nach durch den
  Decode-Pfad und schreibt danach die FP16-Logits (ohne Softcap).
  `Scripts/quality/mlx_score.py` erzeugt die Logits von mlx-lm PR #2086
  (Commit `e2b5bbd3`, mlx 0.32.5) auf dem MLX-Checkpoint derselben Revision
  in einem Durchlauf, wahlweise mit FP32-Aktivierungen (`float32`: Norm-,
  Skalen- und Bias-Parameter in FP32, die gepackten 4-Bit-Gewichte
  unverändert). `Scripts/quality/compare_logits.py` berechnet KL, Top-1 und
  Top-5. Folge: die greedy-Antwort von mlx-lm auf short-explanation mit
  Effort `none` (62 Prompt- und 971 Antwort-Token, siehe oben).

  | Vergleich gegen mlx-lm FP32 | KL Mittel | KL Median | KL p99 | Top-1 | Top-5 |
  | --- | ---: | ---: | ---: | ---: | ---: |
  | TurboFieldfare, Antwort (971) | 0,00094 | 0,00025 | 0,0095 | 98,35 % | 97,90 % |
  | mlx-lm BF16, Antwort (971) | 0,00249 | 0,00083 | 0,0253 | 97,94 % | 96,87 % |
  | TurboFieldfare, Prompt (61) | 0,01197 | 0,00031 | 0,2095 | 95,08 % | 97,70 % |
  | mlx-lm BF16, Prompt (61) | 0,01799 | 0,00344 | 0,1686 | 96,72 % | 94,75 % |

  (KL in Nat, KL(Referenz ‖ Vergleich); Top-5 als mittlere Überlappung der
  fünf besten Token.)
  - TurboFieldfare liegt näher an der FP32-Rechnung als mlx-lm in BF16; die
    direkte KL zwischen TurboFieldfare und mlx-lm BF16 beträgt im
    Antwortteil 0,0029 (Top-1 98,04 %). Die mittlere NLL der Antwort-Token
    ist praktisch gleich (FP32 0,4760, TurboFieldfare 0,4768, BF16 0,4752).
  - Alle 19 Top-1-Abweichungen gegen FP32 liegen an knappen Stellen: Der
    Abstand zwischen bestem und zweitbestem Token beträgt dort höchstens
    0,126 Nat (6,6 % aller Positionen sind so knapp). Bis auf eine
    Prompt-Position wählt TurboFieldfare dort das zweitbeste Token.
  - Keine Verschlechterung mit der Länge: Positionen 61–255, 255–512 und
    512–1.032 liegen bei 0,00083 / 0,00106 / 0,00093 (Split-K ab 256
    Schlüsseln).
  - Erweiterung (3.12.2026): `--score-prefill` gibt die Ids stattdessen in
    Chunks zu 128 Zeilen durch den Prefill-Pfad (QMM, gruppierte Experten,
    mehrzeilige Attention und Convs) und schreibt die Logits jeder Zeile;
    ein Toy-Test vergleicht jede Zeile mit der CPU-Referenz. Drei weitere
    greedy-Antworten von mlx-lm aus `docs/benchmark-prompts/real-generation-v1`
    (`Scripts/quality/mlx_reference.py`), 32 Slots, KL der Antwort-Token
    gegen mlx-lm FP32:

    | Fall (Prompt / Antwort) | TFF Decode | TFF Prefill | mlx-lm BF16 |
    | --- | ---: | ---: | ---: |
    | short-explanation, `none` (62 / 971) | 0,00094 | 0,00081 | 0,00249 |
    | medium-review, `none` (464 / 1.500, abgeschnitten) | 0,00126 | 0,00151 | 0,00297 |
    | long-synthesis, `none` (3.250 / 800, abgeschnitten) | 0,00237 | 0,00299 | 0,00368 |
    | short-explanation, `high` (64 / 2.160 mit Denkteil) | 0,00036 | 0,00048 | 0,00177 |

    Top-1 im Antwortteil liegt für beide Pfade bei 98,3–99,4 % (BF16:
    96,9–99,0 %), die mittlere NLL der Antwort-Token von TFF weicht höchstens um
    0,0021 Nat von FP32 ab. TurboFieldfare liegt in jedem Fall und in beiden
    Pfaden näher an der FP32-Rechnung als mlx-lm in BF16.
    Die BF16-Logits der drei neuen Fälle waren als FP16 gespeichert. mlx-lm
    gibt die Logits nach dem Softcap aber in FP32 zurück, die Speicherung
    rundet also. Nachgemessen am ersten Fall: Die Rundung verschiebt die
    Verteilung im Mittel um 4·10⁻⁶ Nat (höchstens 2·10⁻⁵), die KL gegen FP32
    bleibt auf vier Stellen gleich (0,002493). `mlx_score.py` speichert seit
    der Codex-Review wieder in FP32.
  - Prompt-Positionen langer Prompts sind dagegen numerisch instabil: Bei
    long-synthesis liegt die KL über die Prompt-Positionen bei 0,45 (mlx-lm
    BF16), 0,30 (TFF Decode) und 0,37 (TFF Prefill) gegen FP32, und auch TFF
    Prefill gegen BF16 bei 0,48. Zwei FP32-Läufe von mlx-lm, die sich nur in
    der Chunk-Größe (256 gegen 64) unterscheiden, weichen dort schon um
    bis zu 3,3 Nat ab (Mittel 0,0087), im Antwortteil dagegen nur um 0,00004.
    An einzelnen Stellen im Nutzertext sagt selbst FP32 unsinnige Token
    voraus (etwa `<|content_thinking|>`). Die Ausgaben an Nutzertext-
    Positionen sind damit kein Maßstab; sie gehen in keine Generierung ein,
    und die Antwort, die über den KV-Cache vom ganzen Prompt abhängt, stimmt
    eng überein.
  - Nicht abgedeckt: kalter Page-Cache, andere Effort-Stufen als `none` und
    `high`, Kontexte über 4.050 Token.
- Codex-Review des Bewertungsmodus (7.12.2026, `853b369..96ad8de`): kein
  Befund im normalen Decode- und Prefill-Kopf. Behoben:
  - Gemma 4 und Qwen 3.6 schrieben im Bewertungsmodus keine Logits (der
    fusionierte Greedy-Kopf); die CLI erzwingt jetzt den vollen Logit-Kopf.
  - Token-Ids werden vor dem Lauf gegen das Vokabular geprüft.
  - `--score-prefill` hält nur noch einen Chunk Logits im Speicher und
    schreibt Chunk für Chunk; die Ausgabe entsteht als `.partial` und wird
    erst nach vollständigem Lauf umbenannt; alle Prüfungen laufen davor.
  - `compare_logits.py` prüft Zeilenzahl und Zeilenbreite der Rohdatei statt
    sie zu raten und übersteht leere Bereiche; `mlx_score.py` speichert in
    FP32 und lehnt leere Eingaben ab.
- Tempo gegenüber mlx-lm (2.12.2026, `89c2722`, gleicher Fall:
  short-explanation, Effort `none`, greedy, je zwei Läufe nacheinander, nicht
  im Wechsel; CPU beim Start ~84 % frei):

  | Laufzeit | Decode | Spitzenspeicher |
  | --- | --- | ---: |
  | mlx-lm PR #2086 (`stream_generate`) | 33,5 / 29,5 tok/s | 17,5 GB |
  | TurboFieldfare, 32 Slots | 26,4 / 26,3 tok/s | 4,9 GB |
  | TurboFieldfare, 16 Slots | 21,2 / 21,6 tok/s | 2,9 GB |

  - mlx-lm erzeugt 971 Token, TurboFieldfare 983 (die Antworten trennen sich
    an einer knappen Stelle, siehe oben). Alle Läufe enden regulär.
  - TurboFieldfare erreicht damit 80–90 % des Tempos von mlx-lm bei einem
    Viertel bis einem Sechstel des Speichers. mlx-lm hält alle 16 GB
    Gewichte resident und läuft auf Macs mit 8 oder 16 GB nicht.
  - Beide profitieren hier davon, dass das Modell vollständig im Page-Cache
    liegt; bei TurboFieldfare kopieren die Fehlgriffe dann nur aus dem
    Speicher.
  - Die Prefill-Zeit der CLI (~7,8 s für 62 Token) enthält die
    SHA-256-Prüfung der Layer-Dateien beim ersten Zugriff und ist kein
    Prefill-Tempo.
- NVFP4-Expert-Kernels für Decode (7.12.2026, Basis `0235161`):
  - NVFP4-Zeilen sind kurz (gate/up 144 Chunks zu 16 Werten, down 72).
    Eine SIMD-Gruppe pro Zeile ließ die meisten Lanes leer laufen.
    `inkling_expert_gate_up_grouped_nvfp4_l16` gibt jedem gate/up-Paar
    16 Lanes, `inkling_expert_down_grouped_nvfp4_quad` jeder down-Zeile
    8 Lanes. MXFP8 bleibt unverändert, es lag schon bei ~346 GB/s.
  - Eine Dekodierung von E2M1 über Bitoperationen statt Tabelle war
    langsamer (down 42 statt 37 µs) und wurde verworfen.
  - Mikrobenchmark `InklingExpertKernelBenchmark` (nur mit
    `TURBO_FIELDFARE_INKLING_EXPERT_BENCH=1`). Gemessen wurde die GPU-Zeit
    pro Besuch mit 8 Experten aus einem Pool größer als der Systemcache,
    jeweils als Median über 8 Runden:

    | NVFP4 pro Besuch | vorher | nachher |
    | --- | ---: | ---: |
    | down | 50–51 µs (238 GB/s) | 37–39 µs (~315 GB/s) |
    | gate/up + down + Reduktion | 124–125 µs | 107–111 µs |
    | 1 Experte (typischer Fehlgriff bei 32 Slots) | 26 µs | 26–28 µs |

    Bei 44 NVFP4-Besuchen pro Token macht das rechnerisch 0,6–0,8 ms pro
    Token.
  - Decode-A/B: Fall short-explanation mit Seed 20260721 und RDADVISE aus.
    A und B liefen im Wechsel, je drei Läufe pro Variante und Slot-Zahl, nur
    nach drei Proben mit mindestens 93 % freier CPU:

    | Slots | cb1 pro Token A / B | Decode A / B (Median) |
    | ---: | ---: | ---: |
    | 16 | 30,3 / 29,0 ms | 13,4 / 15,8 tok/s |
    | 32 | 28,4 / 27,8 ms | 19,3 / 19,1 tok/s |

    - Die GPU-Arbeit pro Token sinkt um 0,6–1,3 ms, das passt zum
      Mikrobenchmark.
    - Im Decode-Tempo ist der Unterschied nicht messbar: Während der Messung
      liefen ein Arq-Backup, `mediaanalysisd` und `CGPDFService`, und die
      Wartezeit auf Experten-I/O schwankte von Lauf zu Lauf um bis zu 40 %.
      Alle Raten liegen deshalb unter denen vom 2.12.
    - Innerhalb einer Variante sind die Antworten über alle Läufe und
      Slot-Zahlen identisch. A (1.206 Token) und B (1.295 Token) trennen
      sich, weil sich die Summationsreihenfolge geändert hat.
    - Der Vergleich gegen die Per-Token-Kernels (`groupedExpertsEqualPerTokenExperts`)
      deckt jetzt auch eine breite Form mit mehreren, ungleichen Durchläufen
      pro Lane ab. Die Abweichung bleibt dort unter 1e-4 relativ.
  - Teacher Forcing (7.12.2026): Fall short-explanation mit Effort `none`,
    62 + 971 Ids. Referenz ist mlx-lm FP32, neu erzeugt und unverändert
    zum 2.12. A ist `0235161`, B ist `2df84a3`. Die Werte gelten für den
    Antwortteil:

    | Pfad | KL Mittel | KL Median | Top-1 | NLL (FP32 0,4760) |
    | --- | ---: | ---: | ---: | ---: |
    | Decode A | 0,00094 | 0,00025 | 98,35 % | 0,4768 |
    | Decode B | 0,00091 | 0,00025 | 98,66 % | 0,4771 |
    | Prefill A | 0,00081 | 0,00021 | 98,76 % | 0,4758 |
    | Prefill B | 0,00150 | 0,00038 | 98,76 % | 0,4771 |

    - Decode A reproduziert den Wert vom 2.12. genau, die Referenz ist also
      dieselbe.
    - Die Varianten untereinander liegen so weit auseinander wie jede von
      FP32, gemessen als KL im Antwortteil:

      | Paar | KL im Antwortteil |
      | --- | ---: |
      | Decode A gegen B | 0,00090 |
      | Prefill A gegen B | 0,00135 |
      | Decode gegen Prefill, A | 0,00101 |
      | Decode gegen Prefill, B | 0,00129 |

    - Die neuen Kernels rechnen dasselbe in FP32, nur in anderer
      Summationsreihenfolge. Über die FP16-Aktivierungen und 24 Layer
      wächst das zu einer Streuung von etwa 0,001 Nat an. Zum Vergleich:
      mlx-lm in FP32 streut bei anderer Chunk-Größe im Antwortteil nur um
      0,00004.
    - Der höhere Prefill-Wert von B liegt damit in der Streuung. Ein
      systematischer Verlust ist nicht erkennbar: Top-1 bleibt gleich, und
      die NLL weicht um höchstens 0,0011 von FP32 ab.
    - Zweiter Fall: medium-review mit Effort `none`, 464 Prompt-Ids und
      1.500 Antwort-Ids, abgeschnitten. Die mlx-Referenz ist neu erzeugt.
      Die Werte gelten für den Antwortteil:

      | Pfad | KL Mittel | KL Median | Top-1 | NLL (FP32 0,4311) |
      | --- | ---: | ---: | ---: | ---: |
      | Decode A | 0,00126 | 0,00033 | 98,73 % | 0,4307 |
      | Decode B | 0,00123 | 0,00033 | 98,73 % | 0,4308 |
      | Prefill A | 0,00151 | 0,00041 | 98,27 % | 0,4311 |
      | Prefill B | 0,00138 | 0,00036 | 98,07 % | 0,4317 |

      - Decode A und Prefill A treffen die Werte vom 3.12. genau.
      - Hier liegt Prefill B näher an FP32 als Prefill A. Damit ist der
        erste Fall bestätigt: Die neuen Kernels ändern die Qualität nicht
        messbar.
      - Die Varianten untereinander liegen wieder bei 0,0011–0,0016 KL im
        Antwortteil.

## 4. Reihenfolge und Commits

Jede Phase auf `inkling2-support` mit kleinen, in sich testbaren Commits
(Format → Installer → Tokenizer → je Kernel → Runner → Produkt → Doku).
Phase 0 läuft vorab auf `model-selection` und wird anschließend die Basis für
`inkling2-support`.
