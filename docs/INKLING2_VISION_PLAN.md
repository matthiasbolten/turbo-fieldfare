# Plan: Bildeingabe für Inkling 2 Mini

Stand: 2026-12-10 · Basis: Branch `qwen4-support` (`57f5084`) und
`upstream/main` (`f24e598`, lokaler Stand vom 7.12.). Phase 0 ist umgesetzt,
die Phasen 1–5 sind offen.
Ergänzt [INKLING2_PLAN.md](INKLING2_PLAN.md), der nur Text abdeckt.

## 1. Entscheidungen

Vorschläge; die mit **(offen)** markierten brauchen eine Bestätigung.

| Thema | Vorschlag |
| --- | --- |
| Umfang | Standbilder in User-Nachrichten, ein oder mehrere pro Prompt. Kein Video. Bilder in Tool-Ergebnissen erlaubt das Template, der Server aus Upstream aber nicht; sie kommen später |
| Grundlage | Erst `upstream/main` mergen, dann die Bildunterstützung von Gemma (`fd3c0b8`) für eine zweite Modellfamilie öffnen (Merge erledigt) |
| Gewichte | Eigenes Begleit-Pack `inkling2.vision.gturbo` neben dem Textmodell, wie bei Gemma. Das installierte Textpaket bleibt unverändert |
| Quelle | Gleiche gepinnte Revision wie das Textmodell (`mlx-community/Inkling-2-Mini-4bit`, `9c0e2960…`) |
| Tower | Eigener Encoder `InklingVisionEncoder` statt Verzweigungen in `VisionRuntime` |
| Bildgröße | Standardgrenze 1.024 Bild-Token pro Bild, größere Bilder werden verkleinert **(offen, siehe 2.4)** |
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

Deshalb die Grenze von 1.024 Token. Sie weicht von der Referenz ab, aber nur bei
Bildern darüber. Der Wert ist eine Annahme und wird in Phase 5 an Screenshots
mit kleiner Schrift überprüft.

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

### Phase 4 – CLI, Server und App

- **CLI:** `--image` (mehrfach) und Bilder in `--messages-file`, dazu
  `--vision-output` für `--model inkling2` im Installer.
- **Server:** `image_url` als Data-URL, Prüfung der Token-Zahl vor dem
  Dekodieren, `capabilities` je geladenem Modell.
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

1. Vollständiger Upstream-Merge (empfohlen) oder nur der Vision-Commit?
2. Standardgrenze von 1.024 Bild-Token, oder Bilder wie in der Referenz nie
   verkleinern und zu große ablehnen?
3. Gemma für den Regressionstest nach dem Merge installieren (~14 GB)?
