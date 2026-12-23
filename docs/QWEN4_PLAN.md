# Plan: Unterstützung für Qwen4-35B-A3B

Stand: 2026-12-07 · Basis: Branch `inkling2-support` (Commit `9f525db`).
Status: Phasen 0–3 sind erledigt (2026-12-08), Phasen 4 bis 6 am 2026-12-09
(offene Punkte am Ende von Phase 6).

## 1. Entscheidungen (Vorschlag)

| Thema | Vorschlag |
| --- | --- |
| Quelle | `mlx-community/Qwen4-35B-A3B-4bit-text`, Revision `a273992c21ffb7ce7fdfd67c360a6497d5bb364f`, SHA-256 des Index `189aef351de2337359ca5f46db86de309162ced960caa1d306a557ce14d20ac2` |
| Umfang | Nur Text; Bilder folgten in [QWEN4_VISION_PLAN.md](QWEN4_VISION_PLAN.md). Das Pack enthält weder Vision-Tower noch MTP-Layer. Spekulatives Dekodieren mit MTP oder DFlash ist nicht Teil des Plans |
| Familie | Neuer Wert `qwen4` in `manifest.json -> arch.family`. CLI und Server bleiben unverändert (`--model <Verzeichnis>`) |
| Mac-App | Ein weiterer Descriptor `qwen4` im vorhandenen Modell-Picker |
| Numerik-Referenz | Transformers `models/qwen4_moe` (PR #51678, gemergt am 2026-12-03, Merge-Commit `e5f7ee3`); es erbt von `qwen4_exp` |
| Checkpoint-Referenz | mlx-lm `mlx_lm/models/qwen4_exp/` auf `main` (`checkpoint.py` beschreibt die Konventionen des MLX-Packs). mlx-lm PR #2140 („Add Qwen4 MoE“) war am 2026-12-05 noch ein Draft |
| Git | Nur lokal, eigener Branch `qwen4-support`; kein Push |

## 2. Machbarkeit

**Ergebnis: machbar, und näher am Bestand als Inkling 2.** Das Grundgerüst ist
mit Qwen 3.6 identisch: 40 Layer im Muster 3× Gated DeltaNet + 1× Full
Attention, hidden 2048, 16 Q- und 2 KV-Köpfe mit head_dim 256, partielles
RoPE (Faktor 0,25), 256 Experten top-8 mit Softmax-Router und Renormierung,
ein Shared Expert mit 512 und Sigmoid-Gate, Vokabular 248 320. Die
GDN-Tensoren heißen gleich, und die Experten haben dasselbe Format und
dieselbe Größe wie bei Qwen 3.6.

Neu sind vier Bausteine: **Hyper-Connections** statt der Layernorms,
eine **N-Gramm-Embedding-Tabelle (PLE)** mit 11,5 GB, ein **QSA-Indexer**
für Sparse Attention ab 2048 Tokens Kontext und ein **neues Chat-Template**.
Neue Quantformate oder Loop-Strukturen wie bei Inkling gibt es nicht.

### 2.1 Checkpoint (aus den Safetensors-Headern der gepinnten Revision)

| Teil | Format | Größe |
| --- | --- | ---: |
| Routed Experts, 40 × 256, `switch_mlp.{gate,up,down}_proj` | MLX affine 4-bit, gs 64; **1.769.472 B je Experte** wie bei Qwen 3.6 | 18,12 GB |
| N-Gramm-Tabellen, nur Layer 1: `ple.ple_embedding.ngram_embedding.{0..15}` | affine 4-bit, gs 64; 16 Tabellen × ~10,0 Mio. Zeilen × 128; Zeilenzahl je Tabelle eine eigene Primzahl (10.000.019 … 10.000.339) | 11,52 GB |
| Embedding, LM-Head (untied) | affine 4-bit | 0,57 GB |
| Hyper-Connections: je Layer `attn_`/`mlp_hyper_connection`, dazu `model.hyper_connection_mixer` | affine 4-bit, `hc_norm` BF16 | ~0,19 GB |
| Attention, GDN, Shared Expert, Indexer, PLE-Projektionen | affine 4-bit | Rest von 1,62 GB |
| Router `mlp.gate.weight` [256, 2048] | **BF16, unquantisiert** (bei Qwen 3.6: 8-bit) | 1 MB/Layer |
| Gesamt | 2.271 Tensoren in 7 Shards | **31,26 GB** |

Konventionen des Packs laut mlx-lm `checkpoint.py`:

- `block_inject_weight` (8192 → 4) ist bereits in `input_mix_weight_down` eingefaltet: 260 = 256 Low-Rank-Zeilen + 4 Inject-Zeilen (Zeilen 256–259; in Phase 0 bestätigt).
- Die Norm-Gewichte `q_norm`, `k_norm`, `hc_norm`, `norm_key`, `norm_query`, `norm_conv` und die Indexer-Layernorms sind schon als `1 + w` gespeichert. `linear_attn.norm` ist keine solche Norm (in Phase 0 bestätigt).
- Die PLE liegt auf `model.layers.1`. Die Config sagt `ple_layer_ids: [2]`, die Ids sind aber 1-basiert (`layer_idx + 1 in ple_layer_ids`). Das ist also kein Fehler, anders als im mlx-serve-Issue vermutet.

### 2.2 Architektur und Abgleich mit dem Bestand

| Merkmal | Qwen4-35B-A3B | Im Runtime vorhanden? |
| --- | --- | --- |
| Layer-Muster, Dimensionen, partielles RoPE (Text: alle M-RoPE-Sections gleich) | wie Qwen 3.6 | ja |
| Gated DeltaNet (Conv k=4, Delta-Regel, FP32-State) | wie Qwen 3.6, **aber Ausgangs-Gate `sigmoid(z)` statt `silu(z)`** (`output_gate_type`) | fast: eine Kernel-Variante |
| Full Attention mit Sigmoid-Ausgangsgate, q/k-Norm | wie Qwen 3.6 | ja |
| MoE: Softmax-Router top-8, renormiert; Shared Expert × sigmoid(gate) | wie Qwen 3.6; Router BF16 statt 8-bit | fast: Router-GEMV in FP16/FP32 |
| `input_layernorm`, `post_attention_layernorm`, `model.norm` | **entfallen** | — |
| **Hyper-Connections**: 4 Residual-Streams (Zustand 4 × 2048), Mischung vor jedem Attention- und MLP-Block, finaler Mixer | | **nein** |
| **PLE**: gehashte 2- und 3-Gramme, 16 Tabellen, Gate gegen die Streams, dilatierte Depthwise-Conv | | **nein** |
| **QSA-Indexer** auf den 10 Attention-Layern | | **nein** |
| Chat-Template: ChatML mit Pflicht-System-Zeile zur Denktiefe, Rolle `tool`, `{% generation %}` | | teilweise (`chatml`) |

### 2.3 Rechenvorschriften der neuen Bausteine

Aus `modeling_qwen4_moe.py`. RMSNorm hier immer mit Skala `1 + w`; „gruppiert“
heißt, dass die Norm je 2048er-Gruppe, also je Stream, getrennt läuft.

**Hyper-Connection (`GatedResidual`)**, Eingang `H` mit 4 × 2048 Werten:

```
Hn   = RMSNorm_gruppiert(H)                       # hc_norm
a    = silu(W_down · Hn / 4)                      # 8192 → 256
m    = sigmoid(W_up · a)                          # 256 → 8192, je Stream s: m_s
x    = mean_s(m_s ⊙ Hn_s)                         # 2048, Eingang des Blocks
inj  = 2 · sigmoid(W_inject · Hn / 4)             # 8192 → 4 (Zeilen 256..259 von W_down)
H'   = H + inj_s · Block(x)    für jeden Stream s
```

Am Anfang ist `H = [e, e, e, e]` für das Token-Embedding `e`. Am Ende liefert
der Mixer (ohne Inject) `x` direkt an den LM-Head; eine finale Norm gibt es
nicht.

**Layer-Ablauf:** `H += PLE(H, ids)` (nur Layer 1) → HC → Attention bzw. GDN →
Inject → HC → MoE → Inject.

**N-Gramm-Hash** für das Token an Position t, mit `seed = 1234`, PLE-Index 0
und 64-Bit-Arithmetik mit Überlauf:

- Kontext: die zwei vorigen Tokens. Vor dem Anfang und hinter jedem EOS der
  Text-Config wird EOS eingesetzt. Das ist 248044 `<|endoftext|>`, nicht das
  Turn-Ende `<|im_end|>` (248046), das also keinen neuen Abschnitt beginnt.
- Multiplikatoren `m_i = 2·(splitmix64(seed + γ·(i+1)) mod half) + 1` mit
  `half = ((2^63−1) div 248320) div 2`, i = 0..2.
- 2-Gramm: `h = t0·m0 xor t1·m1`; 3-Gramm: zusätzlich `xor t2·m2`.
- Je 8 Köpfe pro n-Gramm-Länge: Zeile `h mod P_k` in Tabelle k, wobei `P_k`
  die k-te Primzahl nach 10⁷ ist.
- Ergebnis: 16 Zeilen à 128 Werte, aneinandergehängt zu `E` (2048).

**PLE-Layer:**

```
K    = RMSNorm_gruppiert(W_key · E)                     # 2048 → 8192
V    = W_value · E                                      # 2048 → 2048
Q    = RMSNorm_gruppiert(H)
g_s  = <K_s, Q_s> / sqrt(2048);  g_s = sign(g_s)·sqrt(max(|g_s|, 1e-6))
G_s  = sigmoid(g_s) · V                                 # 4 × 2048
out  = G + silu(DepthwiseConv_k4_d3(RMSNorm_gruppiert(G)))
```

Die Conv ist um 3 dilatiert und braucht deshalb einen Zustand von 9 Zeilen
à 8192 Werten.

**QSA-Indexer** (je Attention-Layer):

- `index_qk_proj`: 2048 → 4 Query-Köpfe à 128 + 1 Key à 128. Query mit
  RMSNorm und RoPE (auf den ersten 64 Dimensionen) an der eigenen Position.
- Die rohen Keys werden je Token gespeichert. Je 4 sichtbare Tokens bilden
  einen Block: Mittelwert der Keys, RMSNorm, RoPE an der Startposition des
  Blocks.
- Score je Block: `Σ_Köpfe relu(q·k) / sqrt(128)`. Ausgewählt werden die
  besten 512 Blöcke (= 2048 Tokens) plus der unvollständige Rest (bis
  3 Tokens). Die Attention sieht nur diese Tokens.
- **Folgerung:** Solange höchstens 2051 Tokens sichtbar sind, wird jeder
  Block gewählt, und die Attention ist exakt dicht. Bis 2048 Tokens Kontext
  kann der Runner den Indexer also weglassen, ohne vom Modell abzuweichen.

### 2.4 Speicher und Leistung (Schätzung)

- **Resident:** ~1,62 GB Gewichte (Qwen 3.6: 1,39 GB). KV-Cache wie Qwen 3.6
  (84 MB bei 4K), GDN-State 64 MB. Neu: Index-Keys 10 Layer × 256 B je Token
  (10 MB bei 4K), PLE-Conv-State 9 × 8192 Werte. Der Hidden-State ist viermal
  so groß, das ist aber vernachlässigbar.
- **Platte:** ~31,3 GB installiert plus 1 GB Reserve (Qwen 3.6: 19,5 GB).
- **Experten-I/O:** unverändert gegenüber Qwen 3.6, im schlechtesten Fall
  40 × 8 × 1,77 MB ≈ 0,57 GB pro Token.
- **PLE-I/O:** 16 zufällige Zeilen pro Token. Nach dem Umpacken ist eine Zeile
  ein Datensatz von 72 B (64 B Gewichte, 4 B Skalen, 4 B Biases). Bei 16-KB-Seiten
  sind das höchstens 256 KB Seiten-I/O pro Token, also unter 0,1 % des
  Experten-I/O. Kritisch ist die Latenz von 16 Einzel-Reads, nicht das
  Volumen. Sie lassen sich gleich nach dem Sampling starten und laufen dann
  parallel zu Layer 0.
- **Rechnen:** Die Hyper-Connections kosten je Layer zwei Low-Rank-Paare
  (8192 → 260 → 8192), zusammen etwa 0,19 GB zusätzliche Gewichtsleseleistung
  pro Token. Die Dekodierung dürfte etwas langsamer sein als bei Qwen 3.6. Das
  ist eine Schätzung, keine Messung.
- **Page-Cache:** Die 11,5 GB große Tabelle konkurriert mit den Experten um den
  Page-Cache. Häufige N-Gramme sollten im Cache bleiben. Das muss gemessen
  werden.

### 2.5 Risiken

1. **Hash-Bitgenauigkeit:** Ein Fehler im N-Gramm-Hash (Überlauf, EOS-Regel,
   Primzahlen) liefert falsche, aber plausible Zeilen. Das Modell läuft dann
   weiter, nur schlechter. Gegenmaßnahme: Golden-Ids aus der Python-Referenz
   für einen festen Token-Strom.
2. **Packkonventionen:** `1 + w` bei den Normen und die Reihenfolge der
   Zeilen von Inject und Down müssen stimmen. Ein Fehler hier wirkt sich in
   allen 80 Hyper-Connections aus. In Phase 0 gegen das Original geprüft;
   ein Test im Repacker sollte die Konvention trotzdem festhalten.
3. **Numerik der Hyper-Connections in FP16:** Die Streams summieren 40 Layer
   lang auf. Wie bei Inkling sollten Hidden-State und Residual in FP32 bleiben.
4. **Golden-Werte vom echten Modell:** mlx-lm braucht für das 31-GB-Pack
   mehr Speicher, als ein 24-GB-Mac hat. Auf dieser Maschine gehen Goldens nur
   für ein Toy-Modell (Transformers auf der CPU) und eventuell für wenige Tokens
   mit gestreamten Gewichten. Laut AGENTS.md darf mlx-lm nicht neben einem
   Modellprozess laufen.
5. **Lange Kontexte:** Der Indexer braucht pro Decode-Schritt einen Top-k über
   bis zu Kontext/4 Blöcke je Layer. Bei 4K sind das 1024 Blöcke, das ist
   unkritisch. Bei großen Kontexten muss es gemessen werden.
6. **`RealForwardRunner` ist monolithisch** (~2350 Zeilen). Die
   Hyper-Connections ändern den Residual-Pfad jedes Layers. Weitere
   Familienzweige würden ihn noch unübersichtlicher machen (siehe Phase 4).

## 3. Phasen

### Phase 0 – Vorarbeiten (klein) – erledigt

Geprüft am 2026-12-08 mit Range-Reads einzelner Tensoren, ohne Volldownload:
gepinntes Pack (`a273992c`) gegen das BF16-Original `Qwen/Qwen4-35B-A3B`
(Revision `c93e56b88723044caa5fb44d752795e41f7a0cc8`). Die 4-Bit-Werte wurden
in Python dequantisiert (MLX affine, `scale·q + bias`, Nibbles mit dem
niedrigen zuerst).

- **Normen `1 + w`: bestätigt.** `hc_norm` (Layer und Mixer), `q_norm`,
  `k_norm`, die Indexer-Layernorms und `norm_key`, `norm_query`, `norm_conv`
  der PLE sind im Pack genau Original + 1 (Abweichung nur BF16-Rundung,
  Kosinus 0,999998). `linear_attn.norm` ist unverändert übernommen. Der
  Runtime multipliziert also direkt mit dem gespeicherten Gewicht; der
  Repacker addiert nichts.
- **Inject-Zeilen: bestätigt.** In `input_mix_weight_down` [260, 8192] sind
  die Zeilen 0–255 die Low-Rank-Projektion und die Zeilen 256–259 der
  `block_inject_weight` (Kosinus ≥ 0,991 gegen das Original, Abweichung im
  Rahmen der 4-Bit-Quantisierung; Zeile 256 gegen Down-Zeile 0: Kosinus 0,17).
  Der Runtime liest beide aus einem GEMV und trennt danach.
- **Hash-Multiplikatoren: bitgleich.** Das Original enthält
  `ple_embedding.layer_multipliers` = `[23703573157769, 20109073645365,
  8052911324071]`. Die Formel aus §2.3 mit `seed = 1234` liefert genau diese
  Werte.
- **N-Gramm-Tabellen: Split bestätigt.** Das Original speichert eine
  zusammenhängende Tabelle in 128 gleich großen Shards (je 1.250.028 Zeilen à
  128, BF16). Tabelle k im Pack beginnt bei der Summe der Primzahlen der
  Tabellen davor. Stichproben (Tabelle 0 Zeilen 0 und 12345, Tabelle 1 Zeile 0,
  letzte Zeile von Tabelle 15) stimmen mit Kosinus ≥ 0,9956 überein.
- **EOS für den Hash: 248044 `<|endoftext|>` in beiden Referenzen.**
  Transformers und mlx-lm lesen `text_config.eos_token_id`; im Pack wie im
  Original ist das 248044. `<|im_end|>` (248046) beginnt keinen neuen
  Abschnitt.
- **Tokenizer gegenüber Qwen 3.6:**
  - Vokabular (248.044 Einträge), Merges (247.587, nur anders serialisiert),
    Pre-Tokenizer, Post-Processor und Decoder sind identisch, ebenso die 33
    Added Tokens mit ihren Ids.
  - **Kein NFC-Normalizer mehr** (Qwen 3.6: `NFC`). Text, der nicht in NFC
    vorliegt, wird also anders tokenisiert.
  - **`ignore_merges: true`** (Qwen 3.6: `false`). swift-transformers
    unterstützt das nicht; für Inkling fand der Opt-in-Test keinen
    Unterschied. Für Qwen4 braucht es einen eigenen Vergleich gegen die
    Python-Referenz.
  - `<think>`, `</think>`, `<tool_call>`, `</tool_call>`, `<tool_response>`
    und `</tool_response>` sind jetzt **Spezial-Tokens**. `Tokenizer.decode`
    entfernt Spezial-Tokens standardmäßig (`skipSpecialTokens: true`). Der
    Decoder für Reasoning und Tool-Calls muss diese Tokens deshalb über ihre
    Ids erkennen oder ohne Überspringen dekodieren (Phase 2).
- **Speicherplatz:** Auf dem Datenvolume dieses Macs waren beim Prüfen nur
  13 GB frei. Die Installation braucht ~31,3 GB plus 1 GB Reserve. Vor
  Phase 1 mit echtem Download muss also Platz geschaffen werden.

**Referenzumgebung (2026-12-08):** Python 3.12, PyTorch 2.15.0, Transformers
5.26.0.dev0 vom Merge-Commit `e5f7ee3`, als venv im Scratch-Verzeichnis der
Sitzung (~0,8 GB). Ergebnisse:

- **Toy-Modell mit allen Mechanismen:** 4 Layer (3 GDN, 1 Attention mit
  Indexer), hidden 64, 4 Hyper-Connection-Streams mit Rang 16, PLE auf
  Layer 1 mit 4 Tabellen (Primzahlen 101, 103, 107, 109), Indexer mit Budget
  8 und Blöcken à 4, 8 Experten top-2, Sigmoid-Gate im GDN, Norm-Gewichte
  zufällig um 0 (damit `1 + w` greift). 30 Tokens mit zwei EOS in der Mitte.
  Gespeichert sind Config, Gewichte (1,8 MB), Eingabe, Hash-Ids und Logits.
- **Cache-Pfad der Referenz:** Prefill mit 13 Tokens und danach tokenweises
  Decode stimmt mit dem vollen Forward überein (maximal 3,8·10⁻⁷ bei
  Logits um 1). Die Goldens gelten also für beide Pfade.
- **Indexer greift genau wie in §2.3 beschrieben:** Gegen dieselben Gewichte
  mit unbegrenztem Budget sind die Logits bis Position 10 gleich (höchstens
  11 = 8 + 3 sichtbare Tokens) und weichen ab Position 11 um 0,2–0,5 ab.
- **Hash:** Eine unabhängige Implementierung der Formel aus §2.3 in reinem
  Python (64-Bit mit Vorzeichen, Überlauf, EOS-Regel) trifft die Referenz
  bitgenau, im Toy-Modell und für die echte Config. Für die echte Config gibt
  es Goldens zu drei Fällen: ein gerenderter Chat (69 Tokens), „The capital
  of France is“ und ein Text mit `<|endoftext|>` in der Mitte. Sie enthalten
  die Zeilen-Ids je Tabelle und global.
- **Tokenizer:** Auf 214 Texten (alle Markdown- und Swift-Dateien dieses
  Repos ohne `scratch/`, plus Mehrsprachiges, Emoji, Code, URLs; 423.401
  Tokens) ändert
  `ignore_merges` nichts. Dass swift-transformers das Flag ignoriert, ist
  also unkritisch. Gegenüber dem Qwen-3.6-Tokenizer unterscheiden sich nur
  Texte in NFD-Form (z. B. `e` + kombinierender Akzent). Sie zerfallen ohne
  NFC in mehr Tokens. Für die Bitgleichheit muss die Runtime den Text wie die
  Referenz **nicht** normalisieren.
- **Chat-Template:** Der von Transformers gerenderte Prompt bestätigt das Format
  aus Phase 2: `<|im_start|>system\nReasoning effort is set to high.<|im_end|>`,
  danach die eigene System-Nachricht als zweiter System-Turn, frühere
  Assistant-Turns als `<think>…</think>Antwort` und als Generation-Prompt
  `<|im_start|>assistant\n<think>`.

Die Skripte liegen in [`Scripts/qwen4`](../Scripts/qwen4/README.md), mit
Anleitung für die Referenzumgebung. Darunter ist `ngram_hash.py`, die
unabhängige Hash-Implementierung als Vorlage für den Swift-Port. Die Goldens
liegen in
[`Tests/TurboFieldfare/Core/Tokenization/Fixtures/Qwen4`](../Tests/TurboFieldfare/Core/Tokenization/Fixtures/Qwen4/README.md)
und werden als Ressourcen des Test-Targets mitkopiert. Die Toy-Gewichte
(1,8 MB) sind wegen `*.safetensors` in `.gitignore` nicht versioniert. Eine
Kopie liegt lokal in `scratch/qwen4-toy/`; `toy_reference.py` erzeugt sie
reproduzierbar neu.

### Phase 1 – Format und Installer (`qwen4`, mittel) – erledigt

Umgesetzt am 2026-12-08 auf Basis von `45593a3` (M3 Max, 48 GB, macOS 26.7.3,
Swift 6.4.2). Abweichungen vom Plan unten:

- **`ple.bin` ohne verschränkte Datensätze.** Jede Tabelle liegt als drei
  seitenausgerichtete Bereiche in der Datei: Gewichte [rows, 64 B], dann
  Skalen und Biases [rows, 4 B] (BF16). So bleibt die Installation eine reine
  Range-Kopie mit Resume und Prüfsummen wie bei den Experten. Eine Zeile
  braucht damit drei Reads (64 + 4 + 4 B) statt einem. Ob sich ein Umsortieren
  in 72-B-Datensätze lohnt, wird in Phase 4 an der gemessenen Latenz
  entschieden; es wäre ein zusätzlicher Schritt nach dem Download.
- **Offsets im Manifest statt in `layout.json`:** `manifest.json -> ple` nennt
  Datei, Layer, Größe und je Tabelle Zeilen, Spalten, Bits, Gruppengröße sowie
  Offset und Größe der drei Bereiche. `layout.json` bleibt das unveränderte
  Experten-Layout.
- **Router bleibt BF16** (`quant.router`: Schema `none`, 16 Bit), ohne
  Umwandlung nach FP16 oder FP32. Ob der Kernel BF16 direkt liest oder der
  Loader umwandelt, entscheidet Phase 3.
- `Qwen4Config` (Runtime) und `Qwen4ArchInfo` (Installer) beschreiben die
  Erweiterung unabhängig mit denselben Schlüsseln; `manifest.json -> arch.qwen4`
  wird beim Laden gegen `ArchConfig.qwen4_35B_A3B` geprüft. Der Runtime
  validiert außerdem Quantisierung und `ple` (Tabellenzahl, Primzahlen, Breite,
  Bereichsgrößen, keine Überlappung, Lage innerhalb von `ple.bin`).
- Der `RealForwardRunner` lehnt `qwen4` mit `unsupportedFamily` ab, bis Phase 4
  den eigenen Runner bringt. Die App kennt den Installer-Deskriptor, bietet
  Qwen4 aber erst ab Phase 5 im Picker an. Der Tokenizer-Dialekt ist bis
  Phase 2 vorläufig `chatml`.

`--dry-run` gegen das gepinnte Pack (`TurboFieldfareRepack --model qwen4
--output scratch/qwen4.gturbo --dry-run`):

| | |
|---|---|
| Payload | 31.261.491.440 B in 487 Range-Requests |
| Ausgabe | 31.262.022.912 B |
| davon `ple.bin` | 11.520.638.976 B |
| `layout.json` | 22.493.846 B |
| Experten | affine 4-bit, Stride 1.769.472 B |
| Platzbedarf | 32,4 GB; frei waren 16,66 GB (zu wenig, kein echter Download) |

Tests: `Qwen4RepackPlannerTests` (Config-Parsing und Baseline-Abgleich,
Hash-Konstanten, Reihenfolge der residenten Tensoren, `ple.bin`-Layout,
fehlende Tabelle, falsche Zeilenzahl, Manifest), `RemoteQwen4InstallTests`
(vollständige Installation mit byte-genauem Vergleich aller PLE-Bereiche,
Abbruch und Resume, Prüfung mit `verify-install`) und `Qwen4FormatTests`
(Installer-Manifest gegen Runtime-Baseline, sieben Arten defekter Manifeste)
gegen einen synthetischen Snapshot (`SyntheticQwen4Snapshot`). Alle laufen
mit `Scripts/test.sh` grün. In der vollen Suite schlug nur
`AppModelTests.changingModelPathInvalidatesLoadedStateAndDiagnostics` fehl:
Die App meldet „Not enough storage“, weil auf dem Volume nur 14 GiB frei
waren. Der Test hängt vom freien Platz ab, nicht von dieser Änderung.

Ursprünglicher Plan:

- `ModelFamily.qwen4` (Runtime) und `RepackModelFamily.qwen4`;
  `ArchConfig.qwen4_35B_A3B` mit den Erweiterungen `hcCount`, `hcLowrank`,
  `pleLayer`, N-Gramm-Parameter (Größe, Köpfe, Primzahlen, Multiplikatoren,
  Seed), Indexer-Parameter und `gdnGateActivation`. `ArchInfo.loadQwen4` für
  `model_type == "qwen4_moe"` mit Abgleich gegen die Baseline.
- `SupportedModelSource.qwen4` mit Repo, Revision, Index-SHA und den Größen aus
  `--dry-run`. `--model qwen4` im Repack-CLI.
- `RepackPlanner`:
  - Experten wie bei Qwen 3.6. Der Stride ist identisch, das Layout ändert sich
    nicht.
  - Hyper-Connection-, Indexer- und PLE-Projektionen resident.
  - Router BF16 → FP16 oder FP32 resident.
  - **Neue Datei `ple.bin`:** 16 Tabellen, Zeilen als verschränkte
    72-B-Datensätze (Gewichte, Skala, Bias). Dazu Offsets und Zeilenzahlen in
    `layout.json`. So braucht eine Zeile genau einen Read statt drei.
- Tests: Planner und Installer gegen einen synthetischen Qwen4-Snapshot, analog
  zu `QwenRepackPlannerTests` und `RemoteQwenInstallTests`.

### Phase 2 – Tokenizer und Chat-Dialekt (mittel) – erledigt

Umgesetzt am 2026-12-08 auf Basis von `cc4d0bd` (M3 Max, 48 GB, macOS 26.7.3,
Swift 6.4.2):

- **`ChatDialect.qwen4` wird nicht erkannt, sondern von der Modellfamilie
  übernommen.** Der Qwen4-Tokenizer hat dieselben Spezial-Tokens wie der von
  Qwen 3.6, also erkennt `GFTokenizer` ihn als `chatml`.
  `load(forModelDirectory:)` macht daraus für ein `qwen4`-Manifest den Dialekt
  `qwen4` (`adapted(to:)`). Stop-Tokens (`<|im_end|>`, `<|endoftext|>`) und
  die übrigen Ids bleiben die von ChatML; ein BOS wird nicht vorangestellt.
- **Template in Swift** (`Qwen4ChatTemplate`): Denktiefe als erste
  System-Zeile, Tools im selben Turn, `developer` als `system`, Rolle `tool`,
  Tool-Ergebnisse nach `tool_call_id` sortiert (nur wenn alle Ids einer Folge
  aufgelöst sind), früheres Reasoning bleibt erhalten (`preserve_thinking`),
  Generation-Prompt `<|im_start|>assistant\n<think>`, bei `off` mit
  `</think>`. JSON wie Pythons `tojson` (`", "`, `": "`, Nicht-ASCII
  wörtlich). Einzige Abweichung, weil `JSONValue` keine Schlüsselreihenfolge
  kennt: Die Tool-Deklaration ist `type`, `function` mit `name`,
  `description`, `parameters`, darin sortierte Schlüssel. Argumente früherer
  Tool-Calls behalten die Reihenfolge ihres JSON-Texts.
- **Denktiefe:** `ReasoningEffort` wird nach seinem Wert auf die vier Stufen
  abgebildet: 0 → `off`, unter 0,5 → `low` (`minimal`, `low`), unter 0,95 →
  `high` (`medium`, `high`, Standard), darüber `xhigh` (`xhigh`, `max`). CLI
  (`--reasoning-effort`), Server (`reasoning_effort`) und die App (Picker,
  jetzt auch für Qwen4) nutzen die vorhandene Option.
- **Ausgabe:** Weil der Prompt mit `<think>` endet, beginnt der Turn im
  Reasoning. `AssistantTextStream` leitet den Text bis `</think>` in den
  Reasoning-Strom, den CLI, App und Server schon für Inkling anzeigen bzw. als
  `reasoning_content` senden. Tool-Calls dekodiert derselbe Parser wie bei
  Qwen 3.6. Der Server übernimmt `reasoning_content` früherer
  Assistant-Nachrichten in den Prompt.
- **Prompt-Cache des Servers:** Für Qwen4 wie für Inkling nur der
  token-genaue Präfix, keine semantische Fortsetzung. Der KV-Verlauf enthält
  das generierte Reasoning, das der Client vielleicht nicht zurückschickt und
  das Template trimmt. Bessere Wiederverwendung gehört zu Phase 6.

Tests:

- `Qwen4TemplateTests`: acht Golden-Prompts, die Transformers aus dem
  `chat_template.jinja` des Packs rendert
  (`Scripts/qwen4/chat_template_golden.py`, Fixture
  `chat-template-golden.json`), stimmen Byte für Byte. Dazu Stufen-Abbildung,
  Dialekt-Übernahme, Fortsetzung, Reasoning-Strom und Tool-Call nach dem Denken
  auf dem ChatML-Fixture-Tokenizer.
- `Qwen4RealTokenizerTests` (Opt-in über
  `TURBO_FIELDFARE_QWEN4_TOKENIZER_DIR`): Mit dem echten Tokenizer ergibt
  `encode` für die drei Texte der Hash-Goldens aus Phase 0 (darunter der
  gerenderte Chat mit 69 Tokens) genau die Ids von Transformers. `<think>` und
  die Tool-Tags sind Spezial-Tokens.
- Volle Suite mit `Scripts/test.sh`: alle Tests grün (der Speicher-Test aus
  Phase 1 auch, da jetzt 73 GiB frei sind).

Ursprünglicher Plan:

- `ChatDialect.qwen4` (oder eine Variante von `chatml`):
  - Die erste System-Nachricht ist immer `Reasoning effort is set to <x>.`
    mit `xhigh`, `high`, `low` oder `off`; Standard ist `high`. Tools werden in
    derselben Nachricht angehängt. Eine System-Nachricht des Nutzers folgt als
    eigener `<|im_start|>system`-Turn.
  - Der Generation-Prompt ist `<|im_start|>assistant\n<think>`. Bei `off` folgt
    direkt `</think>`.
  - Tool-Ergebnisse stehen als Rolle `tool` (`<|im_start|>tool\n…\n<|im_end|>`),
    nicht mehr als `<tool_response>` im User-Turn. Sie werden nach
    `tool_call_id` sortiert.
  - `preserve_thinking` ist standardmäßig `true`: Das Reasoning früherer Turns
    bleibt im Verlauf. Das ist anders als bei Qwen 3.6 und wichtig für den
    Prompt-Cache des Servers.
- Das Template nutzt `{% generation %}`. Wie bei Inkling wird es deshalb in Swift
  gerendert und gegen Golden-Strings aus `chat_template.jinja` getestet.
- Das Tool-Call-Format (`<tool_call><function=…><parameter=…>`) ist dasselbe
  wie bei Qwen 3.6, der Parser lässt sich wiederverwenden.
- Stop-Token `<|im_end|>`, kein BOS.
- Denktiefe als Option in App, CLI und Server; `reasoning_effort` aus der
  OpenAI-API auf die vier Stufen abbilden.

### Phase 3 – Kernels (groß) – erledigt

Ergebnis (2026-12-08):

- Neues Shader-Modul `Metal/Qwen4/qwen4.metal` (in `MetalContext`
  registriert) mit `Kernels/Qwen4/Qwen4Kernels.swift`. Alle Kernels nehmen
  `rows` Zeilen, Decode und Prefill teilen sie. Die Aufrufe kodieren auf den
  Encoder des Aufrufers; auf einem konkurrierenden Encoder setzt der Runner
  die Barrieren.
- Gruppierte RMSNorm (`qwen4_group_rms_norm_f32`/`_half`, Gewicht `1 + w`
  direkt, Zeilen-Stride für den Residual). Die gruppierten Norms in PLE
  (`norm_key`, `norm_query`, `norm_conv`) nutzen sie ebenfalls.
- Hyper-Connections als vier kleine Kernels: `expand` (H = [e, e, e, e]),
  `activate` (silu bzw. `2·sigmoid` aus dem Down-GEMV; ohne Inject für den
  finalen Mixer), `mix` (Mittel über die Streams) und `inject` (FP32).
  Die Low-Rank-GEMVs laufen über die vorhandene INT4-GEMV. Die Fusion pro
  Hyper-Connection bleibt eine Optimierung für Phase 6.
- GDN: `gdn_gated_norm_sigmoid` als Variante von `gdn_gated_norm`
  (`GDN.encodeGatedNorm(sigmoidGate:)`), der bisherige Kernel ist unverändert.
- Router: Der Kernel liest BF16 direkt (`qwen4_router_bf16`, FP32-Logits),
  der Loader wandelt nichts um. Ein eigener Top-k für mehrere Zeilen
  (`qwen4_router_topk`, k ≤ 8) normiert per Softmax über die gewählten
  Logits; das ist gleich Softmax, Top-k und Renormierung.
- PLE: `Qwen4NGramHasher` (CPU, merkt sich die letzten zwei Tokens) ist
  bitgenau gegen `ngram-hash-golden.json`, auch beim Wechsel von Chunk auf
  Einzeltoken. `qwen4_ple_dequant` liest 72-B-Datensätze (64 B Nibbles,
  dann 2 Scales und 2 Biases BF16) aus dem Staging-Puffer; der Streamer in
  Phase 4 setzt die drei Reads pro Zeile dort zusammen. `qwen4_ple_gate`
  rechnet das Gate je Stream, `qwen4_ple_conv` die dilatierte
  Depthwise-Conv (Kernel 4, Dilatation 3, FP32-Zustand aus 9 Zeilen) samt
  `H += G + silu(conv)`.
- Indexer: `qwen4_indexer_query` (Norm und RoPE der Query-Köpfe, roher Key
  in den Cache), `qwen4_indexer_block_keys` (Mittel als FP16, Norm, RoPE an
  der Startposition des Blocks; nur neu vollständige Blöcke),
  `qwen4_indexer_scores`, `qwen4_indexer_select` (Top-512 per Bisektion auf
  den Bitmustern der Scores, gleiche Scores zugunsten des kleineren Blocks,
  aufsteigende Tokenliste plus unvollständiger Rest) und `qwen4_gather_kv`.
  Die Anzahl ist auf der CPU bekannt
  (`Qwen4Kernels.selectedTokenCount`), so dass die vorhandene dichte
  Attention über die kompakten K/V-Zeilen läuft. Ein eigener
  Indexlisten-Attention-Kernel ist nicht nötig.
- Tests: `Tests/TurboFieldfare/Core/Kernels/Qwen4/Qwen4KernelTests.swift`
  (15 Tests in 2 Suites, CPU-Referenzen mit Zufallsdaten, Mehrzeilen- und
  Einzelzeilen-Pfade, Conv-Zustand über Chunks von 5, 1, 1 und 4 Zeilen,
  Gleichstände in Router und Auswahl).

Abweichungen und Offenes:

- Gleichstände: Transformers' `topk` legt die Reihenfolge bei gleichen Werten
  nicht fest; die Kernels nehmen den kleineren Index (−0 und +0 gelten als
  gleich). Bei echten Daten ist das praktisch ohne Wirkung.
- Prefill über 2051 Token: Die Referenz wählt die Blöcke je Query-Zeile.
  Die Kernels können das (Scores und Auswahl pro Zeile), aber der Runner
  bräuchte dann pro Zeile eine eigene Gather- und Attention-Runde. Für M1
  (≤ 2048 Token, dicht) ist das nicht nötig; ein Batch-Kernel dafür wird in
  Phase 4 (M2) entschieden.
- Das Pooling der Block-Keys rundet das Mittel auf FP16 wie die Referenz
  (Cast zurück auf den Aktivierungstyp); in der Referenz ist das BF16. Die
  Abweichung liegt im Rauschen der FP16-Aktivierungen und wird in Phase 6
  gegen die Toy-Logits geprüft.

Ursprünglicher Plan, für Decode (eine Zeile) und Prefill (Chunk), jeweils
gegen CPU-Referenzen getestet:

1. Gruppierte RMSNorm über 4 × 2048 mit `1 + w`.
2. Hyper-Connection-Mix: Low-Rank-GEMV (int4 vorhanden), silu und sigmoid,
   Mittel über die Streams; Inject mit `2·sigmoid(·/4)` und Residual-Update in
   FP32. Ziel ist eine Fusion pro Hyper-Connection.
3. GDN mit Sigmoid-Gate: Variante des vorhandenen `RMSNormGated`.
4. Router-GEMV für FP16/FP32-Gewichte. Top-k und Renormierung sind vorhanden.
5. PLE: N-Gramm-Hash auf der CPU (trivial, liefert direkt die Zeilen-Ids für
   den Streamer). Dequant der 16 Zeilen, `key_proj` und `value_proj`,
   Gate je Stream, dilatierte Depthwise-Conv mit Zustand.
6. Indexer: Projektion, Norm, partielles RoPE, Block-Pooling mit
   Pending-Ring für unvollständige Blöcke, Scores, Top-k über die Blöcke und
   Attention über eine Indexliste (Variante der vorhandenen Attention).

### Phase 4 – `Qwen4ForwardRunner` (groß) – erledigt

Ergebnis M1 (2026-12-09):

- `Runtime/Inference/Qwen4ForwardRunner.swift` ist ein eigener Runner;
  `makeForwardRunner` wählt ihn für `qwen4`. Er nutzt die vorhandenen
  Kernels für INT4-GEMV, Embedding, GDN (mit `sigmoidGate`), Attention,
  RoPE, Shared Expert und gestreamte Routed Experts sowie `KVCacheManager`
  und `GDNStateManager`, dazu die Qwen4-Kernels aus Phase 3.
- Ein Schritt rechnet Embedding, `expand`, pro Layer PLE (nur Layer 1),
  Hyper-Connection, GDN bzw. Gated Attention, Inject, Hyper-Connection,
  BF16-Router mit Top-8, Shared Expert mit Sigmoid-Gate, Routed Experts,
  Inject, und am Ende Mixer und `lm_head`. Die Gewichte prüft der Runner
  beim Start gegen Typ und Form (wie Inkling).
- PLE: Der Hasher liefert die 4 bzw. 16 Zeilen-Ids; der Runner liest sie
  mit `pread` aus `ple.bin` in einen Staging-Puffer. Der Conv-Zustand hält
  9 Zeilen; `reset()` löscht ihn mit KV-Cache, GDN-State und Hash-Historie.
- Kontext: `maxContext` ist auf `indexerBudget` (2048) begrenzt; darüber
  wäre dichte Attention nicht mehr exakt. Ein Fehler im Schritt markiert
  den Runner als inkonsistent, bis `reset()` läuft.
- Test `Qwen4RunnerTests`: `Qwen4Toy` schreibt einen MLX-Snapshot
  (4-Bit-affin, Pack-Namen) und packt ihn mit dem echten Planer, also auch
  `ple.bin`. `Qwen4Reference` ist ein tokenweiser CPU-Durchlauf nach
  `qwen4_exp`. Über 9 Positionen mit Wiederholungen (Hash und PLE-Conv) und
  2 Seeds: gleiche Expertenwahl, gleicher Argmax, höchstens 7·10⁻⁴ relative
  Abweichung der Logits. Ein zweiter Test prüft, dass nach `reset()` die
  Logits bitgleich wiederkommen.
- Anker: `Scripts/qwen4/compare_toy_mlx.py` lässt mlx-lm `qwen4_exp` (FP32)
  auf demselben Snapshot laufen (Dump über `QWEN4_TOY_DUMP`). CPU-Referenz
  gegen mlx-lm: höchstens 7,8·10⁻⁴ relativ, Argmax an allen Positionen
  gleich. Damit sind auch die Hash-Konstanten des Installers (Seed 1234)
  und die Conv-Lage bestätigt.

Chunked Prefill (2026-12-09):

- Der Runner ist ein `ChunkedPrefillRunner`; ein Schritt nimmt eine
  Decode-Zeile oder einen Chunk bis `chunkCapacity` (Standard 128) Zeilen.
  Die Qwen4-Kernels laufen mit `rows`; die Projektionen nutzen bei mehr als
  einer Zeile die Prefill-QMM statt der GEMV.
- GDN, Attention und Experten nutzen die Prefill-Kernels des Qwen-3.6-Pfads:
  Conv-Prefill mit Tail-Update und Delta-Prefill; QKV-Epilog mit Norm und
  partiellem RoPE, Kopie in den KV-Cache und kausale Prefill-Attention;
  Shared Expert als Block, das Sigmoid-Gate je Zeile; die Routed Experts
  gruppiert in Expert-Tiles (`PrefillGroupedRoutedMoE`) und token-major
  reduziert.
- Die PLE-Zeilen eines Chunks werden gesammelt gelesen (pro Zeile und
  Tabelle drei `pread`); die PLE-Conv läuft mit Zustand über alle Zeilen.
- Logits rechnet nur der letzte Chunk, und nur für seine letzte Zeile
  (Mixer und `lm_head` auf einer Zeile).
- Test `chunkedPrefillThenDecodeMatchesCPUReference`: 9 Prompt-Token in
  Chunks von 3, 4 (der letzte Chunk hat eine Zeile) und 16, dazu Chunks
  von 16 mit nur 8 Cache-Slots (mehrere Tiles), danach 3 Decode-Schritte. Logits
  höchstens 8,4·10⁻⁴ relativ von der CPU-Referenz, gleiche Experten und
  gleicher Argmax.

Ergebnis M2 (2026-12-09):

- Der Kontext ist nicht mehr auf das Budget begrenzt; `maxContext` gibt der
  Aufrufer vor (KV-Cache, Index-Keys und Block-Keys werden dafür angelegt).
- Jeder Schritt rechnet auf den Attention-Layern `index_qk_proj`, speichert
  die rohen Index-Keys (`qwen4_indexer_query`) und poolt jeden fertig
  gewordenen Block (`qwen4_indexer_block_keys`, RoPE an Position `n · r`
  über die Rotary-Breite der Attention-Heads).
- Eine Zeile mit höchstens `budget / r` vollen Blöcken rechnet dicht; der
  Indexer würde ohnehin alle Tokens behalten. Jede spätere Zeile bekommt
  Scores, Top-k-Auswahl plus eigenen Teilblock, Gather aus dem KV-Cache und
  Decode-Attention über die Auswahl. Im Prefill überschreibt das die
  betroffenen Zeilen der kausalen Prefill-Attention, eine Zeile nach der
  anderen (die Entscheidung aus Phase 3 zum Batch-Kernel ist damit gefallen:
  vorerst keiner).
- CPU-Referenz mit Indexer nach mlx-lm `QSAIndexer`. Test
  `indexerPastTheBudgetMatchesCPUReference` über 110 Token (Budget 64,
  Ratio 4, also ab Position 67 sparse auf beiden Attention-Layern):
  reiner Decode sowie Prefill von 90 Token in Chunks von 16 und 128, dann
  Decode. Die GPU-Auswahl stimmt an jeder sparse Position exakt mit der
  Referenz überein, die Logits liegen höchstens 2,4·10⁻³ relativ daneben.
- Anker: mlx-lm (FP32) gegen die CPU-Referenz über dieselben 110 Token:
  gleicher Argmax überall, höchstens 2,5·10⁻³ relativ (ab Position 67
  höchstens 9·10⁻⁴). Zum Vergleich weicht mlx-lm mit abgeschaltetem Indexer
  dort bis 2,9·10⁻², die Auswahl ist also wirksam und richtig.
- Gleichstände: Blöcke, bei denen ReLU alle Heads auf 0 setzt, haben den Score
  exakt 0. GPU und Referenz nehmen dann den kleineren Block. mlx-lm
  (`argpartition`) legt das nicht fest; im Test trat dadurch kein
  Unterschied auf.
- Testdaten: An einer Position liegen der 8. und der 9. Experte nur
  10⁻⁴ auseinander, dort kann die Wahl zwischen FP-Pfaden kippen. Der Test
  vergleicht Experten deshalb nur bei einer Router-Margin über 10⁻³, die
  Logits dagegen überall.

Abweichungen gegenüber dem Plan:

- Die Expert-Tiles laufen nacheinander: Die Reads des nächsten Tiles
  überlappen nicht mit der Rechnung des vorigen (anders als im
  Qwen-3.6-Pfad).
- Die PLE-Reads laufen vor Layer 0 synchron, nicht parallel zu Layer 0.
- Pro Layer wartet die CPU einmal auf den Router (die Expert-Ids braucht
  der Streamer), wie im vorhandenen Qwen-Decode.
- Der mlx-lm-Port legt PLE-Zustand nur auf GDN-Layern an; das Toy hat
  deshalb wie das echte Modell GDN auf Layer 1 und Attention auf 2 und 3.
- Sparse Zeilen im Prefill laufen einzeln (Scores, Auswahl, Gather,
  Attention je Zeile).
- Mit dem echten Modell ist der Runner noch nicht gelaufen.

Plan:


- Empfehlung: ein eigener Runner wie bei Inkling, der die Kernels für GDN,
  Attention und MoE, den Expert-Streamer, den KV-Cache und `GDNStateManager`
  aus dem Bestand nutzt. Die Hyper-Connections ziehen sich durch jeden Layer,
  ein weiterer Familienzweig in `RealForwardRunner` wäre schwer wartbar.
- Zustand: KV-Cache (10 Layer), GDN-State (30 Layer), Index-Keys (10 Layer),
  PLE-Conv-State und die letzten zwei Token-Ids für den Hash.
- PLE-Streaming: Nach dem Sampling werden die 16 Zeilen-Ids berechnet und mit
  `pread` in einen Staging-Puffer gelesen. Die Reads laufen parallel zu
  Layer 0, gebraucht werden die Zeilen erst in Layer 1.
- **Meilenstein M1:** Dichte Attention, Kontext auf 2048 begrenzt. Das ist
  exakt (§2.3) und reicht für die ersten Ende-zu-Ende-Tests.
- **Meilenstein M2:** Der Indexer ist aktiv, der volle Kontext erlaubt
  (App-Standard 4K, mehr nach Messung).
- Chunked Prefill wie bei Inkling. Die PLE-Zeilen eines Chunks werden
  gesammelt gelesen.

### Phase 5 – Produktintegration (mittel) – erledigt

- App: `qwen4` im Picker, Installationsstatus, Denktiefe als Einstellung.
- **Denktiefe je Modell (für später vorgemerkt, 2026-12-08):** Die Auswahl
  wird abhängig vom geladenen Modell dynamisch benannt und bietet nur dessen
  Stufen an: Qwen4 `off`, `low`, `high`, `xhigh`; Inkling seine Stufen bzw.
  Werte. Heute zeigen App, CLI-Hilfe und Server-Validierung für alle Modelle
  die Inkling-Namen (`none` … `max`), und Qwen4 bildet sie auf seine vier
  Stufen ab (Phase 2). Betrifft den Picker in der App, `--reasoning-effort`
  und `reasoning_effort` im Server.
- CLI und Server: Familienerkennung über das Manifest, `reasoning_effort`,
  `reasoning_content` in der Ausgabe; Prompt-Cache mit `preserve_thinking`.
- Dokumentation: README, `RUNTIME_CONTROLS.md`, `OPENAI_SERVER.md`.

Ergebnis (2026-12-09):

- Vieles stand schon aus Phase 2: Familienerkennung über das Manifest,
  Dialekt `qwen4`, `reasoning_content` in Antwort und Stream, Modell-ID
  `qwen4-35b-a3b`, Rendern von zurückgeschicktem `reasoning_content`
  (`preserve_thinking`). Der Prompt-Cache nutzt bei Qwen4 wie bei Inkling nur
  einen token-genauen Präfix.
- `makeForwardRunner` gibt die Prefill-Chunk-Größe an den Qwen4-Runner
  weiter; die Expert-Slots kamen schon über `Model.load`.
- App: `qwen4` steht im Picker (nach Inkling).
- Denktiefe je Modell (`ReasoningEffortLevels.swift`): Jeder Dialekt nennt
  seine eigenen Stufen, Inkling `none` … `max` (dazu Zahlen), Qwen4 `off`,
  `low`, `high`, `xhigh`; Gemma und Qwen 3.6 keine.
  - App: Der Picker zeigt die Stufen des installierten Modells. Die Wahl ist
    für alle Modelle ein Wert; fehlt einem Modell die Stufe, gilt dessen
    Default (`high`), ohne die gespeicherte Wahl zu überschreiben.
  - CLI: `--reasoning-effort` nimmt nur Stufen des geladenen Modells an
    (Fehler mit Exit 2 und der Liste der Stufen); Gemma und Qwen 3.6
    ignorieren den Wert wie bisher.
  - Server (Entscheidung 2026-12-09): nimmt die eigenen Stufen und zusätzlich
    die von OpenAI-Clients gesendeten Namen und Zahlen an; Qwen4 bildet sie
    wie bisher über den Wert ab.
- Doku: README (Abschnitt Qwen4 35B-A3B), `RUNTIME_CONTROLS.md`,
  `OPENAI_SERVER.md`.
- Erster Lauf mit dem echten Modell (Commit `89ba8a3` plus Phase-5-Änderungen,
  M3 Max 48 GB, macOS 26.7.3, Swift 6.4.2, Release-Build, 16 Expert-Slots).
  Installation: Der Download blieb bei 467 von 487 Teilstücken (96 %) etwa
  vier Stunden ohne Fortschritt hängen; Abbruch und `--resume` liefen durch.
  Ursache war der Ruhezustand: Laut `pmset -g log` wurde um 16:14:26 der
  Deckel geschlossen. Der Installer hat einen Timeout von 300 s je Anfrage;
  ein Fehler ist nicht belegt.
  - „What is the capital of France? Answer in one sentence.“, `low`,
    Temperatur 0: Denktext auf stderr, Antwort „The capital of France is
    Paris.“, Exit 0, `[stop=endOfTurn prefill=34tok/9.78s new=24tok
    decode=1.39s tok/s=17.260]`.
  - Dieselbe Frage mit `off`: dieselbe Antwort ohne Denktext,
    `prefill=35tok/9.47s new=8tok tok/s=17.893`. `medium` lehnt die CLI mit
    Exit 2 ab.
  - Hash-Tabellen-Erklärung (~150 Wörter), `high`, Seed 7: zusammenhängende,
    sachlich richtige Antwort, `[stop=endOfTurn prefill=38tok/9.87s
    new=505tok decode=23.72s tok/s=21.291]`.
  - Auffällig für Phase 6: Der Prefill von 35 Token dauert fast 10 s.

### Phase 6 – Validierung und Performance – erledigt bis auf offene Punkte

- Toy-Modell: GPU-Runner gegen die Transformers-Referenz (Logits,
  Router-Auswahl, Index-Auswahl) über mehrere Seeds. Prefill gefolgt von
  Decode muss mit tokenweisem Decode übereinstimmen.
- Echtes Modell: Hash-Goldens; Teacher Forcing auf kurzen Prompts, soweit
  Referenzwerte verfügbar sind (Risiko 4); Plausibilität der Ausgaben über
  2048 Tokens hinaus (M2).
- Benchmark streng nach [COMMUNITY_BENCHMARKS.md](COMMUNITY_BENCHMARKS.md),
  dazu eine Messung bei emulierten 8 GB wie in
  [QWEN36_PERFORMANCE.md](QWEN36_PERFORMANCE.md). Besonders zu beobachten:
  Latenz der PLE-Reads und Page-Cache-Konkurrenz durch die Tabelle.

Ergebnis (2026-12-09). Alle Messungen: Commit `583595e` plus die Änderungen
dieser Phase, M3 Max 48 GB, macOS 26.7.3, Swift 6.4.2, Release-Build,
16 Expert-Slots, Netzbetrieb, ein Mac.

**Fehler gefunden und behoben:** `TurboFieldfareServer` startete mit Qwen4
nicht („tokenizer uses the chatml chat format“), weil er den Tokenizer ohne
Anpassung an die Familie lud. Er nutzt jetzt wie CLI und App
`GFTokenizer.load(forModelDirectory:)`. Danach mit dem echten Modell geprüft:
Antwort, `reasoning_content`, Streaming, Tool-Aufruf samt Ergebnis, Fehler 400
bei unbekannter Stufe. Der Prompt-Cache greift (58 von 73 Token), wenn der
Client `reasoning_content` zurückschickt, sonst nicht.

**Logits auf dem echten Modell.** `Scripts/qwen4/score_gturbo_mlx.py` speist
mlx-lm aus der `.gturbo`-Installation (Spitze 23 GB, kein zweiter Download).
Risiko 4 entfällt damit auf einem 48-GB-Mac. Mittlere KL-Divergenz zu mlx-lm
mit FP32-Aktivierungen, Teacher Forcing:

| Text | Decode | Prefill (Chunk 128) | mlx-lm BF16 |
| --- | ---: | ---: | ---: |
| medium-review mit Denktext, 1.460 Token | 0,0417 | 0,0382 | 0,0543 |
| davon generierter Teil | 0,0097 | 0,0095 | 0,0156 |
| long-synthesis, 3.483 Token | 0,2311 | 0,2252 | 0,2823 |
| davon generierter Teil (ab Position 2.951) | 0,0161 | 0,0161 | 0,0236 |
| Text ohne Chat-Rahmen, Position 20–2.050 | 0,0187 | 0,0178 | 0,0221 |
| derselbe Text, Position 2.051–3.598 | 0,0099 | 0,0095 | 0,0126 |

- Beide Pfade liegen im Mittel überall näher an FP32 als mlx-lm in BF16.
  Einzelne Positionen in Nutzernachrichten weichen stark ab (bis KL 18), bei
  BF16 ebenso (bis 10,9). Dort sagt das Modell selbst mit FP32 kaum den
  wirklichen Text voraus. Qwen 3.6 ist dort auch schwach.
- Auf 580 Token reinem Text sagt Qwen4 besser voraus als Qwen 3.6 (mittlere
  NLL 1,33 gegen 1,41).
- **Installierte Bytes:** Der Vergleich oben liest auf beiden Seiten dieselben
  umgepackten Bytes und sieht deshalb keine Installer-Fehler. Darum 216
  Stichproben per Range-Request gegen das gepinnte Pack (alle 16
  N-Gramm-Tabellen mit erster, letzter und einer zufälligen Zeile, dazu acht
  Experten): alle gleich.

**Indexer auf dem echten Modell.** Logits eignen sich hier nicht als Nachweis:
mlx-lm ohne Indexer weicht ab Position 2.051 weniger ab (KL 0,008) als BF16
(0,013). Deshalb direkt die gewählten Blöcke (13 Zeilen zwischen Position
2.175 und 3.599, 10 Layer; `Qwen4RealModelSelection`, `compare_selection.py`):
99,05 % stimmen mit FP32 überein, schlechtester Einzelwert 96,5 %. mlx-lm in
BF16 erreicht 98,76 % und 96,1 %, Zufall wären 71,6 %.

**Benchmark** nach [COMMUNITY_BENCHMARKS.md](COMMUNITY_BENCHMARKS.md), je ein
Aufwärm- und ein Messlauf. Abweichungen: `--reasoning-effort off`, Aufruf über
`/usr/bin/time -l`, nicht committete Änderungen. Mit `high` und `low` endet
medium-review bei 1.024 Token noch im Denktext, mit `low` auch long-synthesis
mitten in der Antwort; diese Läufe sind nach dem Protokoll ungültig.

| Fall | Prompt / erzeugt | Decode | Decode, knapper Speicher | Speicher (Spitze) |
| --- | --- | ---: | ---: | ---: |
| short-explanation | 74 / 582 | 23,84 tok/s | 13,91 tok/s | 1.535 MiB |
| medium-review | 438 / 624 | 23,45 tok/s | 12,68 tok/s | 1.535 MiB |
| long-synthesis | 2.951 / 533 | 18,46 tok/s | 11,12 tok/s | 1.541 MiB |

- Alle Läufe enden mit `endOfTurn`; die Texte sind mit knappem Speicher
  byte-identisch.
- **Knapper Speicher** statt der geplanten 8-GB-Emulation: 28,5 GiB waren
  fest belegt, sodass für Modell und Page-Cache rund 4–6 GiB blieben. 40 GB
  zu belegen hätte die übrigen Programme in den Swap gedrängt. Der Swap wuchs
  um 0,56 GB. Es ist kein Ersatz für eine Messung auf einem 8-GB-Mac.
- Decode fällt dann um 40–46 %. Mit 48 GB kommt also ein großer Teil der
  Experten aus dem Page-Cache, anders als bei Qwen 3.6 auf dem 24-GB-M5.
- Der Aufwärmlauf von long-synthesis lag mit 20,02 tok/s höher als der
  Messlauf; die Werte streuen um etwa 8 %.

**Prefill.** Die fast 10 s für 35 Token sind überwiegend die SHA-256-Prüfung
der Layer-Dateien beim ersten Zugriff (`Model.ensureLayerOpened`, 18,1 GB). Das
betrifft alle Familien und ist Absicht. Aus den Differenzen der
Benchmark-Fälle ergeben sich etwa 65–70 tok/s Prefill, mit knappem Speicher
etwa 30 tok/s.

**PLE-Reads** (Mikrobenchmark mit zufälligen Zeilen, 48 `pread` nacheinander je
Token): etwa 5 ms je Token beim ersten Lesen, 0,02 ms aus dem Page-Cache. Bei
rund 42 ms je Token kostet ein völlig ungecachter Token also etwa 12 %. Die
Reads laufen heute vor Layer 0 und nicht parallel dazu, wie in 2.4 vorgesehen.
Wie oft Zeilen im echten Betrieb fehlen, ist nicht gemessen.

**Mac-App mit dem echten Modell** (2026-12-09, Commit `fc2b689`, Release-Build
in einem temporären `.app`-Bundle, 4K Kontext, 16 Slots): Laden, die vier
Denkstufen, getrennter Denktext, Abbruch mitten im Denken, Antworten über 2.048
Token hinaus und Entladen funktionieren; 21,6–24,1 tok/s bei 1,5 GB. Nicht
geprüft: Installation und Modellwechsel in der App, lange Prompts. Die App
speichert Einstellungen erst bei „Generate“ (alle Modelle).

**Lange Texte.** Eine lange deutsche Aufgabe (12 Kapitel) ergab in der App
Wiederholungen und in der CLI einmal einen englischen Satz. Beides ist kein
nachweisbarer Laufzeitfehler:

- Frei erzeugt mit denselben Sampling-Werten (Seeds 1 und 2) wiederholt sich
  mlx-lm in FP32 mit `low` selbst (38 % und 15 % wiederholte 8-Wort-Folgen), die
  CLI in ihren vier Läufen kaum (höchstens 0,1 %). Für einen Vergleich der
  Häufigkeit sind das zu wenige Läufe.
- Mit `low` füllten alle fünf Läufe (App, CLI, mlx-lm) den 4K-Kontext, ohne
  fertig zu werden. Für lange Aufgaben `off` oder mehr Kontext wählen.
- Der englische Satz beginnt mit „However“; FP32 gibt dem Wort dort 8 %. Auf den
  2.084 erzeugten Token ist die mittlere KL zu FP32 0,037 (mlx-lm BF16 0,052).
- Für solche Prüfungen die erzeugten Token-IDs verwenden: Der neu tokenisierte
  Text ergab andere IDs und für „However“ nur 0,07 %.

**Offen:** echter 8-GB-Mac, PLE-Reads parallel
zu Layer 0. `changingModelPathInvalidatesLoadedStateAndDiagnostics` hängt von der
gespeicherten Modellwahl der App und vom freien Plattenplatz ab und schlägt bei
weniger Platz fehl, als das gewählte Modell braucht. Das Toy-Modell
wurde gegen CPU-Referenz und mlx-lm geprüft, nicht direkt gegen Transformers.

## 4. Reihenfolge

Phase 0 → 1 → 2 (parallel zu 3 möglich) → 3 → 4 (M1, dann M2) → 5 → 6.
Gegenüber Inkling entfallen die neuen Quantformate (NVFP4/MXFP8), Layout-Strides
je Layer, Loop, Depth-Attention und relative Attention. Den größten Teil der
Arbeit machen Phase 3 und 4 aus, und dort vor allem Hyper-Connections, PLE und
Indexer.

## 5. Offene Fragen

- **EOS für den Hash:** Die Text-Config nennt 248044 `<|endoftext|>`, die
  Top-Level-Config `[248046, 248044]`. Der Hash in Transformers nutzt die
  Text-Config (248044); mlx-lm ebenso (in Phase 0 bestätigt, erledigt).
- Ist ein Kontext über 4K für TurboFieldfare überhaupt sinnvoll (Prefill-Zeit,
  Index-Top-k)? Davon hängt ab, wie viel Aufwand M2 verdient.
- Sollen die Downloads (31 GB) und der Platzbedarf in der App
  deutlicher angezeigt werden als bisher?

## 6. Quellen

- Offizielle Config: <https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/config.json>
- MLX-Pack: <https://huggingface.co/mlx-community/Qwen4-35B-A3B-4bit-text>
  (Header, Index und Template der gepinnten Revision ausgewertet)
- Transformers PR #51678: <https://github.com/huggingface/transformers/pull/51678>
- mlx-lm `qwen4_exp`: <https://github.com/ml-explore/mlx-lm/tree/main/mlx_lm/models/qwen4_exp>,
  PR #2140: <https://github.com/ml-explore/mlx-lm/pull/2140>
- Erfahrungsberichte anderer Engines (nicht maßgeblich):
  <https://github.com/ddalcu/mlx-serve/issues/1457>,
  <https://github.com/FlashML-org/FreeToken/issues/979>,
  <https://github.com/jesdga95/basalt/blob/main/docs/models/qwen4-35b-a3b.md>
