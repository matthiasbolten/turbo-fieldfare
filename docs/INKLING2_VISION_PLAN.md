# Plan: Bildeingabe für Inkling 2 Mini

Stand: 2026-12-10 · Basis: Branch `qwen4-support` (`57f5084`) und
`upstream/main` (`f24e598`, lokaler Stand vom 7.12.). Die Phasen 0 bis 3
sind umgesetzt, die Phasen 4 und 5 sind offen.
Ergänzt [INKLING2_PLAN.md](INKLING2_PLAN.md), der nur Text abdeckt.

## 1. Entscheidungen

Alle Punkte sind bestätigt (zuletzt die Bildgröße am 11.12.).

| Thema | Vorschlag |
| --- | --- |
| Umfang | Standbilder in User-Nachrichten, ein oder mehrere pro Prompt. Kein Video. Bilder in Tool-Ergebnissen erlaubt das Template, der Server aus Upstream aber nicht; sie kommen später |
| Grundlage | Erst `upstream/main` mergen, dann die Bildunterstützung von Gemma (`fd3c0b8`) für eine zweite Modellfamilie öffnen (Merge erledigt) |
| Gewichte | Eigenes Begleit-Pack `inkling2.vision.gturbo` neben dem Textmodell, wie bei Gemma. Das installierte Textpaket bleibt unverändert |
| Quelle | Gleiche gepinnte Revision wie das Textmodell (`mlx-community/Inkling-2-Mini-4bit`, `9c0e2960…`) |
| Tower | Eigener Encoder `InklingVisionEncoder` statt Verzweigungen in `VisionRuntime` |
| Bildgröße | Standardgrenze 1.024 Bild-Token pro Bild, größere Bilder werden verkleinert (entschieden 11.12., siehe 2.4) |
| Hardware | M2 oder neuer, wie beim Gemma-Tower (`supportsFamily(.apple8)`) |
| Git | Nur lokal: Branch `upstream-merge`, danach `inkling2-vision`; kein Push |

## 2. Befunde

Maßgebliche Referenz ist mlx-lm PR #2086 (`e2b5bbd3`,
`mlx_lm/models/inkling2/{vision,processor,model}.py`), lokal unter
`scratch/mlx-lm-src`. Gegenprobe ist HF Transformers (`inkling2`,
`inkling2_loop`).

### 2.1 Gewichte

422 Tensoren unter `model.vision_tower.*`, alle BF16, 636.512.256 Bytes,
vollständig im vierten Shard. Der Shard liegt schon unter
`scratch/inkling2-mlx`.

| Teil | Form |
| --- | --- |
| `embeddings.patch_embedding` | 1200 → 1024, ohne Bias |
| `embeddings.position_embedding` | 32 × 32 Raster, Breite 1024 |
| `embeddings.class_embedding`, `cls_position_embedding` | je 1024 |
| `pre_layernorm` | Gewicht und Bias |
| 23 Layer zu je 18 Tensoren | 25,2 MB pro Layer |
| `merger.linear_1`, `linear_2` | 4096 → 4096 → 2304, ohne Bias |

### 2.2 Ablauf des Towers

1. **Patches:** 20 × 20 × 3 Werte in der Reihenfolge Zeile, Spalte, Kanal.
   Die Patches sind nach 2×2-Blöcken sortiert: Blöcke zeilenweise, darin die
   vier Patches.
2. **Einbettung:** lineare Projektion plus Positionsraster, bilinear auf die
   Bildgröße interpoliert (halbe Pixelzentren, Indizes am Rand geklemmt).
   Davor steht ein CLS-Token. Danach `pre_layernorm`.
3. **23 Layer:** LayerNorm (eps 1e-5) → Attention mit 16 Heads zu je 64 →
   `lambda_1` → Residual; LayerNorm → MLP 1024 → 4096 → 1024 mit exaktem GELU
   → `lambda_2` → Residual. Q, K, V, Ausgabe und MLP haben einen Bias.
4. **2D-RoPE** (theta 10000) auf Q und K: erste Hälfte des Heads Spalte, zweite
   Hälfte Zeile, benachbarte Werte bilden ein Paar. CLS hat Position (0, 0),
   Patches beginnen bei (1, 1).
5. **Merger:** CLS entfällt, je vier Patches werden verkettet →
   `linear_1` → GELU → `linear_2`. Ergebnis ist ein Vektor der Breite 2304 pro
   Block von 40 × 40 Pixeln.

### 2.3 Einbindung ins Textmodell

- Jedes Bild wird eine eigene Nachricht:
  `<|message_user|><|content_image|><|unused_200054|>…<|end_message|>`. Token
  200054 steht einmal pro Bild-Vektor; Marker für Anfang und Ende gibt es nicht.
- Die Bild-Vektoren ersetzen die Embeddings **nach** `embed_norm`. Im
  `InklingForwardRunner` müssen sie also in den FP32-Puffer `hidden`, nicht in
  `embHalf`. Davor eingesetzt würden sie fälschlich normiert.
- Positionen und Maske bleiben wie bei Text: kausal und eindimensional. Ein Bild
  darf deshalb über Chunk-Grenzen gehen. Gemma braucht dagegen einen Chunk pro
  Bild und bidirektionale Attention.
- KV-Cache, Conv-States, Loop und Experten-Streaming ändern sich nicht.

### 2.4 Bildgröße

Die Referenz verkleinert nie. Sie füllt rechts und unten auf ein Vielfaches von
40 Pixeln auf (Wert −1 auf der Skala 0–255) und normiert mit 0,5/0,5.
Die Token-Zahl ist `ceil(H/40) · ceil(W/40)`. Berechneter Aufwand im Tower:

| Bild | Bild-Token | Patches + CLS | Lineare Teile | Attention |
| --- | ---: | ---: | ---: | ---: |
| 640 × 480 | 192 | 769 | 0,22 TMAC | 0,03 TMAC |
| 1280 × 960 | 768 | 3.073 | 0,89 TMAC | 0,44 TMAC |
| 1280 × 1280 | 1.024 | 4.097 | 1,19 TMAC | 0,79 TMAC |
| 2000 × 1500 | 1.900 | 7.601 | 2,20 TMAC | 2,72 TMAC |
| 4000 × 3000 | 7.500 | 30.001 | 8,68 TMAC | 42,4 TMAC |

Ein Handyfoto in voller Größe passt nicht in einen 4K-Kontext, und die Attention
wächst quadratisch. Dazu kommt der Prefill: Der letzte lange Lauf brauchte
55,3 s für 3.252 Token (M3 Max, 30.11., einschließlich der SHA-256-Prüfung beim
ersten Zugriff). Damit kosten 1.024 Bild-Token grob 17 s.

Deshalb die Grenze von 1.024 Token (entschieden am 11.12.). Sie weicht von der
Referenz ab, aber nur bei Bildern darüber: Die verkleinern wir, statt sie
abzulehnen. Der Wert ist eine Annahme und wird in Phase 5 an Screenshots mit
kleiner Schrift überprüft.

### 2.5 Was aus Upstream nutzbar ist

| Baustein | Nutzbar? | Anpassung |
| --- | --- | --- |
| `VisionImageSource`, `ImageMetadataReader`, `VisionResize` | ja | – |
| `VisionWeightStore`, Pack-Format, Sperren, Prüfung | weitgehend | `artifactKind` ist fest `gemma4_vision_companion`; `processor_config.json` ist Pflicht, fehlt aber im Inkling-Repo |
| `RemoteVisionPackInstaller`, `VisionPackWriter` | weitgehend | `planVisionCompanion` verlangt genau 358 Tensoren und 1.140.925.536 Bytes |
| `VisionLinearBF16` | ja | Bias als eigener Schritt |
| `VisionAttention` | nein | fest auf Head-Dimension 72/80 und 2.520 Patches; das Verfahren (gekachelt, Online-Softmax) ist übertragbar |
| `VisionPrimitives`, `VisionRuntime` | nein | RMSNorm, GeGLU, Pooling und Gemma-Maße |
| `Gemma4ImagePreprocessor` | teilweise | andere Geometrie; Alpha auf Weiß statt auf grauem Schachbrett |
| `MultimodalPrefillInput` | ja | prüft gegen `VisionConfig()` (280 Token, Breite 2816) |
| `MultimodalPromptRenderer`, `MultimodalConversation` | teilweise | Gemma-Token-IDs und Gemma-Vorverarbeitung |
| `prepareExpertResidencyForVision` | voraussichtlich | `InklingForwardRunner` holt Experten ebenfalls über `Model`; ob das Freigeben zwischen zwei Schritten sicher ist, wird geprüft |
| Prompt-Cache des Servers mit Bild-Hashes | teilweise | Bei Bildern sperrt Upstream den token-exakten Weg, für Inkling ist aber nur dieser erlaubt. Ohne Anpassung gäbe es nach einem Bild nie einen Treffer |
| App, CLI `--image`, Server `image_url` | ja | Freischaltung je Modellfamilie |

## 3. Phasen

### Phase 0 – Upstream mergen

Eigener Branch `upstream-merge`. Seit der gemeinsamen Basis `f8abc44` hat
Upstream 43 Commits, unser Branch 92. Ein Probe-Merge meldet 44
Konfliktdateien. Die größten sind `RealForwardRunner`, CLI `Run`/`Args`,
`AppModel`, `Model` und `OpenAIModels`.

Inhaltlich heikel, weil beide Seiten dasselbe gelöst haben:

- **Formatvertrag:** Upstream hat `.gturbo` v1 in das Modul
  `TurboFieldfareFormat` gezogen. Unsere Erweiterungen (Familie, Strides und
  Quantformat pro Layer, `ple`) müssen dort hinein.
- **Detokenizer und Tool-Calls:** beide Seiten haben eigene Umbauten.
- **App:** wählbare Modellorte und Gesprächsverlauf (Upstream) treffen auf
  Modell-Picker und Denktiefe (hier).

Ein Cherry-Pick nur von `fd3c0b8` ist die Alternative. Der Commit ändert 206
Dateien und setzt auf dem Formatmodul auf; die Konflikte kämen beim nächsten
Merge erneut. Ich empfehle den vollständigen Merge.

**Fertig, wenn:**

- `Scripts/test.sh` läuft durch.
- Die vorhandenen Pakete `inkling2`, `qwen36` und `qwen4` laden ohne
  Neuinstallation.
- Ein fester Greedy-Prompt liefert je Modell dieselben Token wie vor dem Merge.
  Für Gemma fehlt lokal ein installiertes Modell; dieser Test braucht ~14 GB
  Download und eine Rückfrage.

**Stand 2026-12-10:** auf `upstream-merge` zusammengeführt (M3 Max, 48 GB,
macOS 26.7.3, Swift 6.4.2).

- `inkling2`, `qwen36` und `qwen4` laden ohne Neuinstallation. 14 Läufe vor und
  nach dem Merge (Greedy-Text, Logits aus Decode, bei Inkling und Qwen4 auch aus
  Prefill) sind bytegleich.
- `Scripts/test.sh` endet noch mit Exit 1: Drei Tests aus Upstream
  (`ConversationContextPresentationTests`, `ConversationSidebarPresentationTests`)
  erwarten „1,234“ und scheitern am deutschen Zahlenformat des Macs. Alle
  übrigen laufen durch.
- Gemma 4 (nachträglich installiert): Logits aus Decode und der kurze Chat-Prompt
  sind bytegleich, der Rohprompt und der lange Prompt weichen ab. Ursache ist
  `ec8ad21`: Der TensorOps-Prefill für volle Attention läuft jetzt auch auf dem
  M3 statt nur auf Apple10. Mit der alten Bedingung sind alle vier Läufe
  bytegleich. In beiden abweichenden Fällen stimmt der neue Text mit
  `--prefill off` überein, der alte nicht.
- Gemma-Bildeingabe mit echtem Bildpaket: CLI (ein und zwei Bilder), Server und
  Decode-Service der App beschreiben die Testbilder richtig, auch bei Nachfragen
  und einem zweiten Bild im selben Gespräch. Ein defektes Bild und Bilder an
  Qwen 3.6 (CLI) und Qwen4 (Server) werden abgelehnt.
- Expert prefetch ändert die Gemma-Ausgabe nicht, ist auf diesem Mac aber
  deutlich langsamer: 17–24 statt 32 tok/s beim kurzen Prompt (je vier Läufe).
  Die Mehrzeit liegt in den GPU-Wartezeiten, nicht im Lesen. Die Prefetch-Zeilen
  im Runner sind gleich wie in Upstream; die Ursache ist offen.
- App-Oberfläche mit Gemma, Inkling und Qwen4 durchgeklickt: Modellwechsel,
  Modellorte, Laden und Abbrechen, Denktiefe, Stopp, Verlauf fortsetzen (auch mit
  Bild nach einem Neustart) funktionieren. Ein angehängtes Bild verschwindet beim
  Wechsel zu einem Modell ohne Bildeingabe. Korrigiert: zu lange Modellnamen in der
  Statuszeile und der Hinweis auf ein Bildpaket bei Qwen und Inkling im Dialog
  „Choose a model“ (nach der Korrektur nur per Test geprüft, nicht in der App).
- Bekannt, nicht geändert: „Re-read Into a New Chat“ (Upstream) übernimmt nur den
  Text eines Chats und lässt Bilder ohne Hinweis weg. Für Phase 4 beachten.

### Phase 1 – Referenzwerte

Skript `Scripts/inkling2/vision_reference.py` (mlx-lm, FP32 und BF16):

- Toy-Tower mit zufälligen Gewichten, kleinen Maßen und einem nicht
  quadratischen Raster: Ausgabe nach Einbettung, jedem Layer und Merger. Klein
  genug zum Einchecken.
- Echter Tower mit zwei Bildern (klein quadratisch, Querformat mit Auffüllung):
  Zwischenwerte nach Layer 0, 11, 22 und Merger. Bleibt unter `scratch/`.
- Vorverarbeitung: Patches für Bilder mit Auffüllung und mit Transparenz.
- Gerenderte Prompts mit 0, 1 und 2 Bildern samt Token-IDs.

**Fertig, wenn** die Skripte reproduzierbar laufen und der Abstand zwischen
BF16 und FP32 bekannt ist. Er ist der Maßstab für Phase 2.

**Stand (erledigt):** Skripte in [`Scripts/inkling2`](../Scripts/inkling2/README.md),
Referenz mlx-lm `e2b5bbd` mit mlx 0.32.5. Goldens in
[`Tests/…/Vision/Fixtures/Inkling2`](../Tests/TurboFieldfare/Core/Runtime/Vision/Fixtures/Inkling2/README.md),
als Testressource in `Package.swift` eingetragen.

- Toy-Tower (`toy-golden.json`, 130 KB): Breite 128, 2 Layer, 2 Köpfe, Patch 4,
  Positionsraster 5, Merger auf 48. Zwei Raster mit 2×3 und 3×1 Blöcken, also
  einmal gestreckte und einmal gestauchte Positionseinbettung. Werte nach
  Einbettung, `pre_layernorm`, jedem Layer und Merger in FP32. Die Gewichte
  sind kein Zufall aus einem Seed, sondern ein Hash aus Name und Index
  (`hashed_tensor`, BF16-genau), damit Swift sie ohne Datei nachbauen kann.
- Unabhängige Gegenrechnung `vision_numpy_check.py`: NumPy in FP64 nach der
  Beschreibung in 2.2, ohne MLX und ohne GPU (die Hash-Helfer liegen in
  `vision_hash.py`). Nicht endliche Werte gelten als Fehler. Größte relative Abweichung zum Golden
  4,6·10⁻⁷. Vertauschte RoPE-Hälften, falsche Patch-Reihenfolge im Block oder
  Positionsinterpolation ohne Halbpixel-Versatz fallen mit 0,1 bis 1,9 auf.
- Vorverarbeitung (`preprocess-golden.json`): ein kleines RGBA-Bild mit
  Alpha-Verlauf (45×30, eingecheckt, Pixel vollständig im Golden) sowie
  `natural-alpha`, `natural-square` und `natural-grayscale` aus dem Gemma-Korpus
  (Hashes und Stichproben). Auffüllwert nach Normierung −1,00784.
- Prompts (`prompts-golden.json`): ohne Bild, ein Bild nach und vor dem Text,
  zwei Bilder, Folgefrage mit zweitem Bild. Gerendert, expandiert, Token-IDs und
  Positionen der Bild-Token. Jedes Bild steht als eigene Nachricht
  `<|message_user|><|content_image|>…<|end_message|>`, auch mitten im Text.
- Echter Tower auf drei Ausschnitten von `nasa-pia21216.jpg` (200×200 →
  25 Token, 330×170 aufgefüllt → 45 Token, 640×480 → 192 Token), einmal wie
  geladen in BF16, einmal mit FP32-Gewichten. Ergebnisse unter
  `scratch/inkling2-vision-ref/`. Lädt nur die 422 Tower-Tensoren aus Shard 4,
  läuft in unter 2 s.
- Alle vier Teile laufen bitgenau reproduzierbar (zweiter Lauf, Dateien
  identisch).

Abstand BF16 (mlx-lm) zu FP32: relativer RMS-Fehler über alle Werte, dazu
am Merger der kleinste Kosinus einer Zeile und der größte relative Fehler
einer Zeile, `|bf16 − fp32| / |fp32|` je Bild-Token:

| Ausschnitt | Layer 0 | Layer 11 | Layer 22 | Merger | Merger min. Kosinus | Merger max. Zeilenfehler |
| --- | --- | --- | --- | --- | --- | --- |
| 200×200 | 0,0080 | 0,0119 | 0,0251 | 0,0332 | 0,9943 | 0,107 |
| 330×170 | 0,0076 | 0,0148 | 0,0321 | 0,0371 | 0,9956 | 0,094 |
| 640×480 | 0,0082 | 0,0152 | 0,0359 | 0,0325 | 0,9927 | 0,121 |

**Maßstab für Phase 2:** Am Merger gegen FP32 gemessen, auf denselben drei
Ausschnitten. Jede Grenze ist etwa das Doppelte des schlechtesten Werts von
mlx-lm über alle drei Ausschnitte, nicht je Ausschnitt. Für den 330×170-Ausschnitt
lässt die Zeilengrenze also bis zum 2,6-Fachen seines eigenen Werts zu. Alle
drei Grenzen gelten zugleich:

- relativer RMS-Fehler ≤ 0,075,
- kleinster Zeilenkosinus ≥ 0,985,
- größter Zeilenfehler ≤ 0,24.

Die Zeilengrenze ist nötig, weil RMS und Kosinus einen einzelnen falschen
Token übersehen (Hinweis aus dem Codex-Review). Eine verdoppelte Zeile im
640×480-Ausschnitt ergibt RMS 0,058 und Kosinus 0,9927 und bestünde die
ersten beiden Grenzen; ihr Zeilenfehler ist 0,97. Schon eine um 30 %
verlängerte Zeile fällt mit 0,30 durch. Ein einzelner Token darf damit
absichtlich bis knapp 24 % falsch sein. Die Grenzen dienen als
Regressionsschwelle für diese Ausschnitte und belegen keine ausreichende
Genauigkeit für beliebige Bilder.

Nach Layer 22 liegen einzelne Zeilen nur bei Kosinus 0,96 bis 0,97 und
Zeilenfehler bis 0,27, ohne auffällige Norm. Der Merger glättet das wieder.
Die Zwischenwerte eignen sich deshalb zur Fehlersuche, nicht als harte
Schwelle.

### Phase 2 – Pack und Encoder

**Pack:**

- Zweiter `artifactKind` `inkling2_vision_companion`; das Gemma-Format bleibt
  bytegleich.
- Erwartete Tensorzahl, Bytes und Ausführungsreihenfolge je Familie statt fest
  im Planner.
- Der Installer erzeugt `processor_config.json` aus `vision_config` und den
  Konstanten der Referenz (Patchgröße, Merge, Mittelwert, Auffüllwert,
  Token-ID).
- Installation aus der Ferne und aus `scratch/inkling2-mlx`, damit für Tests
  nichts erneut geladen wird.

**Kernels** (`Metal/Vision/inkling_vision.metal`), jeweils mit CPU-Referenztest:

1. LayerNorm mit Gewicht und Bias
2. Bias-Addition und exaktes GELU in FP32 (Metal hat kein `erf`, also eine
   Näherung mit geprüfter Fehlergrenze)
3. Residual mit `lambda`
4. Positionsinterpolation
5. 2D-RoPE auf Q und K
6. Gekachelte Attention mit Head-Dimension 64 und variabler Länge

**Encoder:** `InklingVisionEncoder` liefert `VisionFeatures` mit Breite 2304. Der
Arbeitsspeicher richtet sich nach der tatsächlichen Patch-Zahl; die volle
Attention-Matrix wird nie angelegt.

**Fertig, wenn** der Toy-Tower in jedem Layer mit der Referenz übereinstimmt und
der echte Tower am Merger höchstens doppelt so weit von FP32 abweicht wie
mlx-lm in BF16.

**Stand (erledigt):**

- **Genauigkeit:** Der Residualstrom bleibt in FP32. BF16 sind nur die
  Eingänge der Matrixmultiplikationen, wie die Gewichte. LayerNorm, Bias,
  RoPE, Softmax und GELU rechnen in FP32. mlx-lm rundet dagegen jede
  Zwischenstufe auf BF16.
- **Kernels** in `Metal/Vision/inkling_vision.metal`, als eigene Bibliothek mit
  `MTLMathMode.safe`. Die gemeinsame Shader-Bibliothek und die Gemma-Kernels
  bleiben unverändert.
  - Patchbildung, Einbettung mit interpolierter Positionstabelle, LayerNorm,
    Q/K/V-Bias mit 2D-RoPE, Residual mit `lambda`, Bias mit GELU.
  - Attention mit Online-Softmax in Kacheln zu 32 Schlüsseln, Head-Dimension
    64, beliebige Länge; die Score-Matrix wird nie angelegt.
  - BF16-GEMM mit FP32-Ausgabe: die Kachelung von Gemmas
    `mpp_vision_linear_bf16`, nur ohne Rundung beim Speichern.
  - `erf` nach N. Juffa (absoluter Fehler 2·10⁻⁸). Gegen Double geprüft: Die
    GELU weicht höchstens um 4 ulp des Ergebnisses plus 4 ulp von `1 + erf`
    mal |x|/2 ab; Letzteres ist die Auslöschung, die jede FP32-GELU hat.
- **Encoder** `InklingVisionEncoder` (`Runtime/Vision/Inkling`) liefert FP32 mit
  Breite 2304, eine Zeile je 2×2-Block. Die Puffer richten sich nach der
  Patch-Zahl. Noch wartet jeder Layer auf die GPU; Pipelining wie bei Gemma
  ist bewusst nicht Teil dieser Phase.
- **Tests** (`InklingVisionEncoderTests`): jeder Kernel gegen eine
  CPU-Rechnung in Double, dazu der Toy-Tower gegen den Golden aus Phase 1 in
  jedem Zustand. Rel. RMS-Fehler nach Einbettung und `pre_layernorm`
  höchstens 6·10⁻⁸, nach den Layern 1,3–1,9·10⁻³, am Merger 3,0–3,2·10⁻³;
  das ist die BF16-Rundung der GEMM-Eingänge. Eingebaute Fehler (Zeile und
  Spalte in RoPE vertauscht, Interpolation ohne Halbpixel-Versatz) lassen
  jeweils den Kernel-Test und den Toy-Test fehlschlagen.
- **Echter Tower** (`InklingVisionRealTowerTests`, läuft nur mit
  `scratch/inkling2-mlx` und `scratch/inkling2-vision-ref`): Er liegt in jedem
  Zwischenstand näher an FP32 als mlx-lm in BF16 und hält die drei Grenzen
  deutlich ein.

| Ausschnitt | Merger rel. RMS | min. Kosinus | max. Zeilenfehler | mlx-lm BF16 zum Vergleich |
| --- | --- | --- | --- | --- |
| 200×200 | 0,0130 | 0,99968 | 0,025 | 0,0332 / 0,99433 / 0,107 |
| 330×170 | 0,0156 | 0,99872 | 0,051 | 0,0371 / 0,99562 / 0,094 |
| 640×480 | 0,0195 | 0,99631 | 0,086 | 0,0325 / 0,99269 / 0,121 |

  GPU-Zeit mit Warten nach jedem Layer: 51, 42 und 182 ms (M3 Max). Das ist
  keine Leistungsmessung.
- **Pack:** zweiter `artifactKind` `inkling2_vision_companion`. Das Gemma-Format
  ist bytegleich, und das installierte Gemma-Pack verifiziert weiter.
  - Der Planner erwartet je Familie Tensorzahl, Bytes und Reihenfolge. Für
    Inkling sind das 422 BF16-Tensoren mit 636.512.256 Bytes, in der Reihenfolge
    Einbettung, `pre_layernorm`, Layer 0–22, Merger.
  - `processor_config.json` (948 Bytes, kanonisches JSON) entsteht aus
    `vision_config` und den Konstanten der Referenz. Weicht ein Feld von der
    gepinnten Revision ab, bricht die Installation ab.
  - Die Familie entscheidet das Textmodell: `VisionCompanionKind` liest
    `arch.family`. Für Qwen gibt es eine klare Fehlermeldung.
  - Neu ist `--vision-source <Verzeichnis>` für eine lokale Kopie der
    gepinnten Revision. Daraus ist `scratch/inkling2.vision.gturbo` entstanden
    (640.385.024 Bytes, in unter 1 s), und `--verify-vision-install` bestätigt
    es.
- **Fail-closed:** Store und Verifier prüfen den `artifactKind` gegen die
  Textfamilie und gegen den Beleg. Gemmas Laufzeit lehnt das Inkling-Pack mit
  `wrongModelFamily` ab, `InklingVisionPack` lehnt Gemmas Textmodell und
  Gemmas Pack ab. Die Pack-Gewichte liefern bitgleich dasselbe Ergebnis wie
  der Checkpoint (`InklingVisionPackTests`).
- **Offen:**
  - Die Installation per Download ist für Inkling angepasst, aber nicht
    gelaufen, weil sie den Shard erneut laden würde.
  - Der Installer-Client der App bietet weiterhin nur Gemma an (Phase 4).
  - Der Encoder ist noch nicht an Vorverarbeitung und Prefill angeschlossen
    (Phase 3).

### Phase 3 – Vorverarbeitung, Template und Prefill

- `InklingImagePreprocessor`: Transparenz auf das graue Schachbrett (204/153,
  Kacheln zu 8 Pixeln), Verkleinern nur über der Token-Grenze, Auffüllen,
  Normieren, Patches in Blockreihenfolge. Anders als die Referenz beachtet er
  die EXIF-Ausrichtung und wandelt nach sRGB. Parity-Tests nutzen deshalb
  sRGB-Bilder ohne EXIF-Drehung.
- `InklingChatTemplate` rendert Bildteile an ihrer Stelle zwischen den
  Textteilen. Vom Nutzer getippte Platzhalter (`<|unused_200054|>`) dürfen kein
  Bild-Token werden.
- `VisionConfig()` in `MultimodalPrefillInput` und `VisionImageTokenBudget` durch
  Werte der geladenen Familie ersetzen (Token-Grenze, Breite, Marker pro Bild).
- `InklingForwardRunner` erfüllt `MultimodalPrefillRunner`: Nach `embed_norm`
  werden die Zeilen eines Chunks, die auf ein Bild fallen, in `hidden`
  überschrieben. Fehler und `reset()` verhalten sich wie bei Text.

**Fertig, wenn:**

- die Prompts byte- und token-gleich zur Referenz sind,
- das Toy-Textmodell mit eingesetzten Vektoren mit der CPU-Referenz
  übereinstimmt, auch wenn ein Bild über eine Chunk-Grenze geht,
- Prompts ohne Bild bitgleiche Logits wie vorher liefern.

**Stand (erledigt):**

- **Vorverarbeitung** `InklingImagePreprocessor` und `InklingImageGeometry`
  (`Runtime/Vision/Inkling`):
  - Gedreht und zusammengesetzt wird selbst; ImageIO liefert nur die Pixel.
    Grund: ImageIO gibt Vorschaubilder mit vormultipliziertem Alpha heraus,
    aus dem sich die geraden 8-Bit-Farben der Referenz nicht zurückgewinnen
    lassen. Deshalb wird das volle Bild in Streifen auf eine
    FP32-Fläche gezeichnet, die geraden Werte exakt zurückgerechnet, die
    EXIF-Ausrichtung angewandt und mit der Ganzzahlformel der Referenz aufs
    Schachbrett gesetzt.
  - Zurückgerechnet wird wie Pillows `convert("RGBA")`: geteilt wird durch
    das ungerundete Alpha. 16-Bit-Kanäle behalten ihr oberes Byte, Farbe und
    Alpha getrennt. Vormultiplizierte 8-Bit-Quellen (TIFF mit assoziiertem
    Alpha) werden abgeschnitten geteilt, `min(255, c·255 / a)`.
  - Eine bewusste Abweichung: 16-Bit-Graustufen behalten ebenfalls ihr oberes
    Byte. Pillow begrenzt sie stattdessen auf 255, wodurch solche Bilder fast
    ganz weiß würden.
  - Über 1.024 Bild-Tokens wird das Bild verkleinert. Die Größe bestimmt eine
    Bisektion: das größte Seitenverhältnis-treue Maß, dessen Block-Raster
    passt. Ein 4000×3000-Foto wird so 1441×1080, also 37×27 = 999 Tokens.
  - Tests gegen `preprocess-golden.json`: Die zusammengesetzten RGB-Bytes und
    die normierten Pixel sind für alle sechs Bilder SHA-256-gleich, auch für
    die mit Transparenz, ein 16-Bit-PNG mit Zwischenwerten im Alpha, ein TIFF
    mit vormultipliziertem Alpha und das Graustufenbild. Alle acht
    EXIF-Ausrichtungen liefern dieselben Pixel wie ImageIOs eigene Drehung.
- **Prompt:** `InklingChatTemplate` rendert mit `imageParts` jedes Bild als
  eigenen Abschnitt. `InklingMultimodalPromptRenderer` erweitert den
  Platzhalter auf die Token-Zahl des Bildes.
  - Für alle sechs Fälle in `prompts-golden.json` ist der Text byte-gleich,
    mit dem echten Tokenizer auch die Token-IDs und Bildpositionen. Der
    sechste Fall enthält Tool-Aufrufe: Ein leerer Textteil neben einem Aufruf
    behält seinen Abschnitt, ein leerer String nicht.
  - Inhalt wird als Array-Inhalt des Templates gerendert. Ein leerer String
    neben Tool-Aufrufen muss deshalb als Inhalt ohne Teile ankommen.
  - Getippte Platzhalter, Bilder außerhalb von Nutzer-Nachrichten, fehlende,
    doppelte und überzählige Bilder werden abgelehnt.
- **Features je Familie:** `VisionFeatureLayout` legt Breite, Datentyp und
  Token-Grenze fest: Gemma 2816 in FP16 und 280 Tokens, Inkling 2304 in FP32
  und 1.024 Tokens. Danach richten sich `MultimodalPrefillInput` und
  `VisionImageTokenBudget`; ein Inkling-Bild kostet 3 Tokens zusätzlich.
  Gemmas Runner lehnt Inkling-Features ab und umgekehrt.
- **Prefill:** `InklingForwardRunner` erfüllt `MultimodalPrefillRunner`.
  - Die Bildzeilen werden im selben Command Buffer nach `embed_norm` per Blit
    in `hidden` kopiert. Die Attention bleibt kausal, und ein Bild darf über
    eine Chunk-Grenze gehen.
  - Anders als die Referenz runden wir die Bildzeilen nicht auf BF16. Sie
    bleiben FP32 wie die Text-Embeddings des Runners.
- **Tests am Toy-Modell** (`InklingRunnerImageTests`):
  - Mit eingesetzten Zeilen stimmen Prefill und folgender Decode mit der
    CPU-Referenz überein, bei Chunk-Größe 3 (das Bild liegt über zwei Chunks)
    und 7.
  - Ohne Bild sind die Logits bitgleich mit dem Text-Prefill.
  - Fremde Features werden abgelehnt.
  - Gegenprobe: Mit falschem Zeilen-Offset schlägt der Chunk-3-Fall fehl.
- **Echtes Modell** (`InklingImageSmokeTests`, nur mit
  `TURBO_FIELDFARE_INKLING_IMAGE_SMOKE=1`): `natural-square.png`, ein
  Ausschnitt einer Marsoberfläche.
  - Beschreibung von Inkling: „A reddish-brown, rocky terrain is
    crisscrossed by raised ridges and winding canyon-like channels, giving it
    a rugged, topographic appearance.“ In den Überlegungen nennt es das
    Gelände „Mars-like“.
  - 289 Bild-Tokens, Prompt 313 Tokens. Tower 326 ms, Prefill 12,1 s im
    Debug-Build. Das ist keine Leistungsmessung.
- **Codex-Review:** drei kleine Befunde, alle behoben und mit Gegenprobe
  getestet: Alpha von 16-Bit-Bildern, vormultiplizierte TIFFs, der leere
  Assistenten-Textteil neben Tool-Aufrufen.
- **Offen für Phase 4:** CLI, Server und App rufen den neuen Weg noch nicht
  auf. Gespeicherte Gespräche (Bild-Replay), der Prompt-Cache mit
  Bild-Hashes und die Freigabe des Expert-Caches vor dem Encoder fehlen
  ebenfalls noch.

### Phase 4 – CLI, Server und App

- **CLI:** `--image` (mehrfach) und Bilder in `--messages-file`, dazu
  `--vision-output` für `--model inkling2` im Installer.
- **Server:** `image_url` als Data-URL, Prüfung der Token-Zahl vor dem
  Dekodieren, `capabilities` je geladenem Modell. Ein leerer String als
  Inhalt einer Assistenten-Nachricht mit Tool-Aufrufen wird für Inkling zu
  Inhalt ohne Teile; heute macht der Server daraus einen leeren Textteil.
- **Prompt-Cache:** Für Inkling gilt ein Präfix als gleich, wenn Token-IDs und
  Bild-Hashes übereinstimmen. Die IDs allein reichen nicht, weil gleich große
  Bilder dieselben Token ergeben. So kostet eine Folgefrage weder Encoder noch
  Bild-Prefill erneut.
- **App:** Abschnitt „Image Support“ je Modell, Anhängen nur mit installiertem
  Pack, Anzeige der Token-Kosten.
- **Speicher:** Standard ist Laden bei Bedarf; der Expert-Cache wird vor dem
  Encoder freigegeben.
- **Doku:** README, `SYSTEM_DESIGN.md`, `OPENAI_SERVER.md`,
  `RUNTIME_CONTROLS.md`.

**Fertig, wenn** je ein Lauf mit einem Bild, zwei Bildern und einer Folgefrage
über alle drei Wege funktioniert und Qwen-Modelle Bilder mit einer klaren
Meldung ablehnen.

**Stand (erledigt, 13.12., M3 Max 48 GB, Release-Build):**

- **Gemeinsame Schicht:** `VisionTower` (`Runtime/Vision/VisionTower.swift`)
  verbirgt die Familie; `openVisionTower` öffnet Gemmas oder Inklings Tower,
  `MultimodalPrompt.render` wählt den Renderer. `InklingVisionRuntime` gibt
  vor dem Encoder den Expert-Cache frei und lässt den Pack bei
  `on-demand` nach jedem Bild wieder los.
- **Folgerunden:** `InklingMultimodalPromptRenderer.continuation` liefert eine
  Bild-Runde als Fortsetzung auf den KV; ein Test zeigt, dass KV plus
  Fortsetzung genau das volle Rendern ergeben. Da Inklings KV nicht
  zurückgespult werden kann, behält `MultimodalConversation` die Features
  früherer Bilder und setzt sie beim Neu-Einspielen wieder ein. Vorher gingen
  sie dabei stillschweigend verloren.
- **CLI:** `--image` und `image_file` laufen für Inkling. Ein Bild, zwei
  Bilder und eine Folgefrage mit Bild im Verlauf beschreiben die Bilder
  richtig. Gemma unverändert. Qwen 3.6 und Qwen4 brechen vor dem Laden ab:
  „image input is only available for Gemma 4 and Inkling 2“.
- **Server:** `image_url` für Inkling, Token-Prüfung je Familie
  (Inkling: bis 1.024 + 3), `capabilities` `["text", "image"]`. Qwen 3.6
  meldet `["text"]` und lehnt Bilder mit HTTP 400 `vision_unavailable` ab.
  Ein leerer String neben Tool-Aufrufen wird für Inkling zu „keine Teile“.
- **Prompt-Cache:** `ServerPromptCache.matchImagePrefix` vergleicht Token-Präfix
  und die SHA-256 jedes Bildes im Präfix; nur Bilder danach werden kodiert.
  Getestet ohne Modell. **Live greift er bei Inkling noch nicht:** Der KV
  enthält den Denkteil jeder Antwort, den das Template beim Neu-Rendern
  weglässt, also ist der neue Prompt nie ein Token-Präfix des KV
  (`history-diverged`, auch mit `reasoning_effort: none`). Das gilt genauso
  für Text und ist die bestehende Regel für Inkling und Qwen4. Gemma prüft
  die Hashes live: Ein gleich großes, anderes Bild ergibt `images-diverged`,
  die echte Folgefrage nutzt 580 Tokens aus dem Cache.
- **App:** „Inkling 2 Image Support“ als eigener Pack, Anhängen nur mit
  Pack, Kapazität je Familie. Gespeicherte Bilder werden mit Inklings
  Vorverarbeitung abgelegt (960×640 → 384 Tokens). Ein Bild (liest
  „ZEBRA 4827“), zwei Bilder im selben Chat, eine Text-Folgefrage und das
  Fortsetzen des gespeicherten Chats nach „New Chat“ (Neu-Einspielen mit
  Bildern) liefern richtige Antworten. Bei Qwen fehlen „Add images“ und
  „Image Support“.
- **Tests:** volle Suite bis auf sieben Prüfungen in drei Präsentations-Tests,
  die am deutschen Gebietsschema scheitern (`1.234` statt `1,234`); die
  Dateien sind unverändert. `ExistingModelSelectionTests` erwartet jetzt
  Gemma und Inkling. Das Tokenizer-Fixture für Inkling hat den Platzhalter
  `<|unused_200054|>` dazubekommen.
- **Offen:** „Re-read Into a New Chat“ lässt Bilder weiterhin weg (Upstream).
  Den Cache für Inkling nutzbar zu machen, braucht eine Entscheidung zum
  Denkteil (siehe oben).

### Phase 5 – Validierung und Messung

- Logit-Vergleich mit mlx-lm auf 5 Bildern (Foto, Screenshot mit kleiner
  Schrift, Diagramm, Panorama, PNG mit Transparenz): KL und Top-1, gemessen am
  Abstand der Textfälle.
- Token-Grenze 1.024 gegen 2.048 an Screenshots: Wird der Text noch richtig
  gelesen?
- Encoder-Zeit, Prefill-Zeit und Speicherspitze für 192, 768 und 1.024
  Bild-Token, mit 16 und 32 Slots.
- Der Encoder wird erst optimiert, wenn er gegenüber dem Prefill ins Gewicht
  fällt.

Vor jedem Modelllauf gelten die Prüfungen aus `AGENTS.md`.

## 4. Risiken

1. **Der Merge ist der unsicherste Teil.** Er betrifft alle vier Modelle und hat
   mit Bildern wenig zu tun. Deshalb eigener Branch und eigene Abnahme.
2. **Stille Numerikfehler:** Vertauschte Achsen bei RoPE oder Patch-Reihenfolge
   ergeben plausible, aber schlechte Antworten. Dagegen helfen Zwischenwerte je
   Layer und nicht quadratische Testbilder.
3. **Prefill-Zeit:** Bilder sind für Inkling lange Prompts. Der Prefill dürfte
   die Wartezeit stärker bestimmen als der Encoder; gemessen ist das noch nicht.
4. **Speicher auf 8 GB:** Zum Tower (0,64 GB) kommen Arbeitspuffer und dekodiertes
   Bild. Auf dem M3 Max mit 48 GB lässt sich das nur über die Speicherspitze
   abschätzen.
5. **Referenz ist ein offener PR:** Commit `e2b5bbd3` bleibt gepinnt.

## 5. Aufwand und Reihenfolge

| Phase | Aufwand | Hängt ab von |
| --- | --- | --- |
| 0 Merge | groß | – |
| 1 Referenzwerte | klein | – |
| 2 Pack und Encoder | groß | 0, 1 |
| 3 Vorverarbeitung, Template, Prefill | mittel | 0, 1 |
| 4 CLI, Server, App | mittel | 2, 3 |
| 5 Validierung | mittel | 4 |

Phase 1 kann parallel zum Merge laufen. Nach Phase 3 ist Bildeingabe in einem
Test durchgängig möglich; das ist der sinnvolle Punkt für ein Review.

LayerNorm, GELU, Positionsinterpolation und 2×2-Merger braucht später auch der
Vision-Encoder von Qwen 3.6. Die Kernels nehmen ihre Maße deshalb als Parameter.
Weitere Vorarbeit für Qwen ist nicht Teil dieses Plans.

## 6. Offene Entscheidungen

Keine. Entschieden sind:

1. Vollständiger Upstream-Merge statt nur des Vision-Commits (Phase 0, `8e0938d`).
2. Standardgrenze von 1.024 Bild-Token; größere Bilder werden verkleinert, nicht
   abgelehnt (11.12.).
3. Gemma ist für den Regressionstest installiert, Textmodell und Bild-Pack.
