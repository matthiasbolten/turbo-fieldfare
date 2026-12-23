# Plan: Bildeingabe für Qwen 3.6 (und danach Qwen4)

Stand: 2026-12-20 · Basis: Branch `inkling2-vision` (`2fe5b6e`). Nach zwei
Codex-Reviews überarbeitet. Phasen 0 bis 2 sind abgeschlossen und nach
Reviews nachgebessert, Phase 3 ist umgesetzt; Runner und Oberflächen
(Phasen 4 und 5) stehen noch aus.
Ergänzt [INKLING2_VISION_PLAN.md](INKLING2_VISION_PLAN.md); die dort
beschriebene Bildverarbeitung wird auf eine dritte Modellfamilie erweitert.

## 1. Entscheidungen

Bestätigt sind die Reihenfolge (erst Qwen 3.6) und am 16.12. Bildgrenze,
Downloads, Referenz und Branch (Abschnitt 6); der Rest sind Vorschläge.

| Thema | Vorschlag |
| --- | --- |
| Reihenfolge | Erst Qwen 3.6, dann Qwen4 in einem eigenen Plan (Abschnitt 7) |
| Umfang | Standbilder in Benutzernachrichten, ein oder mehrere pro Prompt. Kein Video, keine Bilder in Werkzeugergebnissen, wie bei Inkling |
| Gewichte | Eigenes Begleit-Pack `qwen36.vision.gturbo` neben dem Textmodell. Das installierte Textpaket bleibt unverändert |
| Quelle | Dieselbe festgelegte Revision wie das Textmodell (`mlx-community/Qwen3.6-35B-A3B-4bit`, `38740b84…`); der Tower liegt dort schon und wird heute übersprungen |
| Pack-Inhalt | Die 333 Tower-Tensoren unverändert aus der Quelle. Das Conv3d-Patch-Embed wird erst beim Öffnen gefaltet (Abschnitt 2.2) |
| Tower | Eigener Encoder `QwenVisionEncoder` mit eigenen Kernels, wo Qwen von Inkling abweicht (Abschnitt 2.5); gemeinsam genutzt wird nur, was wirklich gleich rechnet |
| Bildgröße | Feste Grenze 1.024 Bild-Token pro Bild (rund 1 Megapixel), größere Bilder werden verkleinert, wie bei Inkling |
| Thinking | Bleibt für Qwen 3.6 wie heute aus |
| Hardware | M2 oder neuer (`supportsFamily(.apple8)`), wie bei Gemma und Inkling |
| Git | Lokaler Branch `qwen36-vision` von `inkling2-vision`; Push in den eigenen Fork nur auf Ansage |

## 2. Befunde

Gelesen am 16.12. aus `config.json`, `preprocessor_config.json`,
`chat_template.jinja` und dem Safetensors-Index der festgelegten Revision
(nur Metadaten, keine Gewichte), dazu der Referenzcode in HF Transformers
5.24.1 (`models/qwen3_5_moe/modeling_qwen3_5_moe.py`,
`models/qwen2_vl/image_processing_qwen2_vl*.py`, lokal in
`scratch/mlx-lm-venv`). Der SHA-256 des Index stimmt mit dem in
`SupportedModelSource.swift` hinterlegten überein.

### 2.1 Gewichte

- 333 Tensoren unter `vision_tower.*`, alle in
  `model-00001-of-00004.safetensors`.
- Der Tower ist unquantisiert: Der Index enthält keine Skalen, und laut
  Safetensors-Header sind alle 333 Tensoren BF16 (Phase 0).
- 27 Blöcke mit `norm1`, `attn.qkv` (kombiniert), `attn.proj`, `norm2`,
  `mlp.linear_fc1`, `mlp.linear_fc2` (je Gewicht und Bias), dazu
  `patch_embed.proj`, `pos_embed` und der Merger (`norm`, `linear_fc1`,
  `linear_fc2`).
- Aus der Konfiguration ergeben sich 446.571.248 Parameter, in BF16 also
  893.142.496 Byte (rund 852 MiB).

### 2.2 Ablauf des Towers

Konfiguration: Tiefe 27, Breite 1.152, 16 Köpfe (Kopfgröße **72**), MLP 4.304,
GELU mit tanh-Näherung, Patch 16, `temporal_patch_size` 2, Merge 2×2,
Positionstabelle 2.304 = 48×48, Ausgang 2.048 (Breite des Textmodells),
`deepstack_visual_indexes` leer.

1. **Patch-Embed** ist ein Conv3d über 2×16×16 mit Bias. Ein Standbild wird
   für die Zeitachse verdoppelt; mathematisch gilt dann
   W2D[o,c,y,x] = W3D[o,c,0,y,x] + W3D[o,c,1,y,x], der Bias zählt einmal.
   Bitgleich ist das nicht (Summationsreihenfolge, gegebenenfalls
   BF16-Rundung der Summe). Der Patch-Vektor ist in der Referenz nach Kanal,
   Zeit, Zeile, Spalte geordnet; Inklings Patchbildung liefert Zeile,
   Spalte, Kanal. Das MLX-Gewicht liegt als (O, T, H, W, C) vor, also mit
   dem Kanal zuletzt (Phase 0).
2. **Position:** Die 48×48-Tabelle wird bilinear auf das Patch-Raster des
   Bildes gebracht, mit `align_corners=True` (Inkling: Halbpixel-Mitten),
   und addiert. Kein CLS-Token.
3. **27 Blöcke** mit Pre-LayerNorm, nicht-kausaler Attention je Bild,
   axialer 2D-RoPE und MLP mit GELU (tanh-Näherung); Residual ohne
   gelernte Skalierung.
   - RoPE über die ganze Kopfgröße nach NeoX-Art: Dimension *i* bildet mit
     *i*+36 ein Paar. Die ersten 18 Paare drehen mit der Zeile, die übrigen
     18 mit der Spalte (gleiche Frequenzen). Die Koordinaten beginnen bei
     null. Eine gemeinsame Verschiebung aller Koordinaten ändert die
     Attention bei exakter Rechnung nicht, weil RoPE nur relativ wirkt; ohne
     CLS-Token gibt es keinen festen Bezugspunkt (Phase 0).
4. **Merger:** LayerNorm (vor dem Zusammenfassen, Breite 1.152), dann je
   2×2-Block 4.608 → 4.608 mit exakter GELU (erf) → 2.048.

Alle LayerNorms im Tower und im Merger verwenden ε = 10⁻⁶ (Inkling: 10⁻⁵).
Die Tower-RoPE nutzt laut Referenz θ = 10.000, die Attention skaliert mit
1/√72. Alle linearen Projektionen, auch beide im Merger, haben einen Bias.

Die Patches stehen in der Reihenfolge der 2×2-Fenster, nicht zeilenweise;
das bestimmt der Prozessor. Die zeitliche Verdopplung ändert nur den
inneren Aufbau eines Patch-Vektors, nicht die Reihenfolge der Blöcke.

### 2.3 Vorverarbeitung

`Qwen2VLImageProcessor` mit torchvision-Backend (in Transformers 5.24.1)
und `smart_resize`:

- Faktor 32 (Patch mal Merge). Seitenverhältnisse über 200 werden
  abgelehnt.
- Höhe und Breite werden zuerst auf Vielfache von 32 gerundet, mit
  Pythons `round` (bei halben Schritten zur geraden Zahl; Swifts
  `.rounded()` rundet anders). Die gerundeten Maße entscheiden über den
  Zweig: Liegt ihre Pixelzahl über der Obergrenze, wird mit `floor`, unter
  der Untergrenze mit `ceil` skaliert. Skalierungsfaktor und neue
  Seitenlängen werden dabei aus den ursprünglichen Maßen berechnet; beim
  Verkleinern bleibt jede Seite mindestens 32 Pixel lang.
- Untergrenze 65.536 Pixel (64 Bild-Token). Die Obergrenze der Quelle ist
  16.777.216 Pixel (16.384 Bild-Token); die Grenze aus Abschnitt 1 setzt
  `max_pixels = 1.048.576` in `smart_resize`.
- Transparenz wird auf Weiß gelegt (Inkling: Schachbrett), so wie es
  `convert_to_rgb` des Prozessors tut. Transformers' `load_image` wirft den
  Alphakanal allerdings schon vorher mit `convert("RGB")` weg; die Referenz
  öffnet Bilder deshalb selbst und übergibt sie mit Alphakanal.
- Bikubische Skalierung mit Antialiasing auf uint8, dann je Kanal in FP32
  `(x − 127,5) / 127,5`. So fasst torchvision Skalierung und Normierung
  zusammen; die wörtliche Formel `(x/255 − 0,5) / 0,5` ergibt in FP32 für
  128 der 256 Bytewerte andere Bits.
- EXIF-Ausrichtung und Farbraum legt Phase 3 ausdrücklich fest.
- Gespeicherte Modellpixel (App-Verlauf) werden ohne erneute
  Größenanpassung und ohne erneute Prüfung des Seitenverhältnisses
  geladen. Sonst würde etwa ein zulässiges 40×8.000-Bild als 32×8.000 mit
  Seitenverhältnis 250 abgelehnt.

### 2.4 Einbindung ins Textmodell

- Template: `<|vision_start|><|image_pad|><|vision_end|>` je Bild (IDs
  248053, 248056, 248054). Der Tokenizer des installierten Textmodells
  kennt sie. Das Jinja-Template der Revision, das installierte und die
  beiden Test-Fixtures sind bytegleich. Den beiden ChatML-Test-Tokenizern
  fehlten die Bild-Spezialtoken; Phase 3 hat sie ergänzt.
- `<|image_pad|>` wird auf die Zahl der Bild-Token erweitert; deren Zeilen
  ersetzt der Merger-Ausgang. Ein Bild kostet H×W + 2 Token Kontext (Raster
  nach dem Zusammenfassen plus die beiden Marker): 256×256 → 66,
  512×512 → 258, 1024×1024 → 1.026.
- Vor Phase 3 lehnte der Swift-Renderer multimodales ChatML ab; seitdem
  rendert es `QwenMultimodalPromptRenderer`. `resolveChatMLTokens` prüft
  die Bildmarker weiterhin nicht.
- **MRoPE (neu für die Laufzeit):** Die 10 Attention-Layer drehen 64 der 256
  Dimensionen je Kopf (`partial_rotary_factor` 0,25, also 32
  Frequenzpaare; Paar *i* verbindet *i* und *i*+32), `mrope_section`
  [11, 11, 10], verschachtelt: Paar *i* nimmt bei *i* mod 3 = 1 die Zeilen-,
  bei *i* mod 3 = 2 die Spalten-, sonst die Zeitposition (Zeit 11, Zeile 11,
  Spalte 10 Paare).
  - Text-Token haben drei gleiche Positionen; dann ist MRoPE mathematisch
    die heutige 1D-RoPE.
  - Bild-Token erhalten (t, h, w) = Basis + (0, Zeile, Spalte) im
    zusammengefassten Raster. Die Marker davor und danach haben normale
    Textpositionen.
  - Nach einem Bild mit Raster H×W läuft die Position nur um max(H, W)
    weiter, nicht um H·W (`get_rope_index`). Ab da gilt
    RoPE-Position = KV-Index + Δ, mit
    Δ_nachher = Δ_vorher + max(H, W) − H·W. Ein Bild mit 32×32 ergibt −992.
  - Beginnt ein Chunk beim Bild-Token mit dem nullbasierten Index *j*, gilt
    mit Basis = KV-Start des Bildes + Δ_vorher:
    (t, h, w) = (Basis, Basis + ⌊j/W⌋, Basis + j mod W).
  - Δ ist vorzeichenbehaftet und wird vor der Umwandlung in `UInt32`
    angewendet.
- Getrennt zu halten sind künftig:
  - KV-Zeile, Attention-Maske, gültige Länge, Fortschritt und Zulassung:
    physischer Index.
  - GDN-Rekurrenz: Reihenfolge der Token; die GDN-Layer haben keine RoPE.
  - Q/K-Rotation bei Text: physischer Index + Δ.
  - Q/K-Rotation bei Bild-Zeilen: (t, h, w) je Zeile.
- Die Attention des Textmodells bleibt über Bild-Token kausal. Gemmas
  bidirektionaler Bildblock bleibt für Qwen aus.
- Heute übergibt der Qwen-3.6-Pfad in `RealForwardRunner` eine einzige
  Position für KV-Zeile und RoPE (`encodeNeoxSubdim` im Decode,
  Startposition je Chunk im Prefill). Decode erzeugt nur Text und kann den
  vorhandenen Kernel mit Position + Δ nutzen.
- `RealForwardRunner.prefillMultimodal` ist nur für Gemma gebaut: Er kopiert
  FP16-Zeilen ab Offset 0, behandelt ein Bild als unteilbaren Chunk, und
  sein Scratch-Speicher ist für Gemmas 280 Token bemessen; normaler Prefill
  ist auf 256 Token je Chunk begrenzt.
- Prompt-Cache:
  - Bei abgeschaltetem Thinking endet das Generierungspräfix mit
    `<|im_start|>assistant\n<think>\n\n</think>\n\n`. Rendert man die
    Antwort als Verlauf, fällt der leere Denkblock weg. Die Token weichen
    dann vor der Antwort vom KV ab, und `matchImagePrefix`, das ein exaktes
    Präfix braucht, findet keinen Treffer. Inkling weicht auf den
    Prompt-Snapshot aus, den Qwen 3.6 nicht hat.
  - Für Text gibt es die Fortsetzung schon:
    `ServerPromptCache.matchTextContinuation` →
    `GFTokenizer.encodeTextContinuation` (kann ChatML), und
    `.renderThenResume` → `ServerInference.multimodalContinuation` kann neue
    Bilder übernehmen. `GFTokenizer.encodeMultimodalUserContinuation`
    lehnte ChatML vor Phase 3 ab und kann es seitdem.
    `encodeToolResultContinuation` gibt es nur für Gemma.
  - Der Cache-Eintrag trennt den zusammengefügten Text von der Liste der
    Bild-Hashes (`OpenAIModels`, `ServerPromptCache`). Die Lage eines Bildes
    innerhalb einer Nachricht geht dabei verloren: `[Bild, Text]` und
    `[Text, Bild]` können als gleich gelten. Raster und Vorverarbeitung
    fehlen im Eintrag.
- Raster im Verlauf und beim Wiedereinspielen: `ConversationImageRecord`
  speichert Breite und Höhe, `ConversationDocument` reicht sie aber nicht an
  `AppConversationReplayImage` weiter. `DecodeReplayImage` und
  `MultimodalReplayImage` tragen kein Raster. `VisionFeatures` trägt es
  seit Phase 3 (`grid`), und `MultimodalPrefillInput.prepending` und
  `.suffix` behalten es; ob `MultimodalConversation` es beim Neuaufbau der
  Spans behält, prüft Phase 4. Der RGB-Digest bindet nur die Pixel, nicht
  die Maße.
- Fehler mitten im Chunk: `RealForwardRunner` markiert einen Prefill-Chunk
  vor der Rechnung als verändert, schiebt den KV-Cursor aber erst am Ende
  weiter. `MultimodalConversation` erkennt eine fehlgeschlagene Änderung
  unter anderem am Cursor, und `prepareForContinuation()` löscht die
  Markierung über `resetTransientState()`. Ein teilweise aktualisierter
  GDN-Zustand bei unverändertem Cursor kann so unbemerkt bleiben.

### 2.5 Was schon da ist und was abweicht

- Begleit-Pack nach Familie (`VisionCompanionKind`, `GTurboVisionFormatV1`,
  Writer, Verifier, Installer in CLI und App), Lease und Residency.
  Die Manifeste trennen schon die Identität der Vision-Quelle von der des
  passenden Textmodells.
- `MultimodalPrefillInput` mit Bild-Spans, Suffix beim Prompt-Cache und
  Voranstellen von Grenz-Token; Bild-Hashes im Server-Cache
  (`matchImagePrefix`). Ein Span trug vor Phase 3 Bereich und Features,
  aber kein Raster; seitdem trägt er es über die Features.
- Inkling-Kernels und -Encoder. Wiederverwendbar sind die
  Patch-Reihenfolge innerhalb der Fenster, die BF16-Matrixmultiplikation,
  die LayerNorm (mit ε als Parameter) und die Attention mit Online-Softmax
  (diese aber nur mit Kopfgröße 64). Anders als bei Qwen:

  | Eigenschaft | Inkling | Qwen 3.6 |
  | --- | --- | --- |
  | Kopfgröße | 64 | 72 |
  | RoPE-Paare | benachbarte Werte | *i* und *i*+36 |
  | Achsenfolge | erst Spalte, dann Zeile | erst Zeile, dann Spalte |
  | Erster Patch | (1, 1) | (0, 0) |
  | CLS-Token | ja | nein |
  | QKV | getrennt | kombiniert |
  | Residual | gelernte Lambdas | einfache Addition |
  | GELU in Blöcken | erf | tanh-Näherung |
  | LayerNorm-ε | 10⁻⁵ | 10⁻⁶ |
  | Interpolation | Halbpixel-Mitten | `align_corners` |
  | Raster, Patch | 32, 20 | 48, 16 |
  | Patch-Embed | linear | Conv3d (faltbar) |

  Inkling hat zudem eine LayerNorm nach der Einbettung und überspringt die
  CLS-Zeile im Merger.
- Gemmas Vision-Attention (`Kernels/Vision/VisionAttention.swift`,
  `Metal/Vision/vision.metal`) hat bereits Varianten für Kopfgröße 72, mit
  eigenen Datentyp- und Skalierungskonventionen. Gemmas Runtime begrenzt
  das Raster auf 2.520 Patches; die gepaddeten MLX-Steel- und MPP-Pfade
  haben entsprechend bemessene Zusatzpuffer, die nativen 72er-Kernels
  arbeiten mit dynamischer Länge. Qwen braucht bei 1.024 Bild-Token bis zu
  4.096 Patches.
- Fest auf zwei Familien verdrahtet und für Qwen zu erweitern (Stand vor
  Phase 1; was die Phasen 1 bis 3 erledigt haben, steht in ihren
  Stand-Blöcken):
  - Pack und Installation: `GTurboVisionFormatV1` (Artefaktarten),
    `VisionCompanionKind`, `RepackPlanner` (erwartete Tensoren),
    `VisionPackWriter` und `RemoteVisionPackInstaller`
    (Prozessor-Metadaten), `AppModelInstallDescriptor` (gab für Qwen vor
    Phase 1 `nil` zurück). `RepackVisionPackInstallerClient` und
    `ExistingModelSelection` delegieren die Familienwahl schon weitgehend;
    dort sind Integration und Meldungen zu prüfen.
  - Laufzeit: `VisionTower` (Öffnen, Fähigkeit, Feature-Layout),
    `VisionRuntime` (Breite, Elementgröße, Bildgrenze),
    `MultimodalPrompt.render` und `.placeholder`,
    `GFTokenizer.encodeMultimodalUserContinuation`. Seit Phase 3 kennen
    Layout, Rendering, Platzhalter und Fortsetzung Qwen 3.6; Öffnen,
    Fähigkeit und Feature-Layout der Familie in `VisionTower` bleiben bis
    Phase 5 zu.
  - Server: `OpenAIModels` lässt `image_url` nur für Gemma und Inkling zu,
    unabhängig davon, ob ein Tower geladen ist.
  - CLI: `Run.swift` (Zulassung, automatische Chunk-Wahl).
  - App-Verlauf: `ConversationImageWriter` und `ConversationDocument`
    (beide fallen heute auf Gemma zurück; Platzhalter-ID für Qwen 248056).
  - Bild-Token-Zählung in CLI, Server und App (`VisionImageTokenBudget`;
    die Marker je Bild kennt es seit Phase 3, die Zählung an den
    Oberflächen folgt in Phase 5).
- `TorchBicubicResize` und die Bildquellen aus der Inkling-Vorverarbeitung.
- Referenzcode für Tower, Prozessor und `get_rope_index` in Transformers
  5.24.1, seit Phase 0 ausführbar in der eigenen Referenzumgebung
  `scratch/qwen36-ref-venv`. `mlx-vlm` fehlt weiterhin.

## 3. Phasen

### Phase 0 – Referenzumgebung und Referenzwerte

- Eine getrennte Referenzumgebung mit gepinnten Versionen von Transformers,
  PyTorch und torchvision einrichten (Download, siehe Abschnitt 6). Die
  mlx-lm-Umgebung bleibt unverändert.
- Tower-Tensoren der festgelegten Revision per Range-Request holen (rund
  852 MiB, nur `vision_tower.*`). Datentyp, Form und Achsenlayout des
  Conv3d-Gewichts am Header und an einem Test-Patch klären.
- Mit der Referenz erzeugen und unter `scratch/qwen36-vision-ref` ablegen:
  - Vorverarbeitung: Zielgröße und Patch-Tensor in Fensterreihenfolge für
    ein kleines quadratisches, ein hochformatiges und ein großes
    breitformatiges Bild, dazu Transparenz, EXIF-Ausrichtung, Rundung bei
    halben Schritten, extremes Seitenverhältnis und beide Pixelgrenzen.
  - Tower-Zwischenstände: nach Patch-Embed, nach Position, nach Block 1, 14
    und 27, nach dem Merger; FP32 als Referenz, BF16 zum Vergleich.
  - Ein Toy-Tower (wenige Blöcke, kleine Breite, Kopfgröße 72) mit
    zufälligen Gewichten als Referenzmodell für schnelle Tests.
  - `get_rope_index` für Prompts mit null, einem und zwei Bildern, Text
    dazwischen und danach, samt Δ; auch zwei Bilder mit gleicher Token-Zahl
    und verschiedenem Raster (16×64 und 32×32).
  - Ein kleines Hybridmodell mit GDN, Attention, MRoPE und eingesetzten
    Bild-Features als numerische Gesamtreferenz für den Runner.
- Toleranzen für Qwen gegen FP32 und BF16 kalibrieren, nicht von Inkling
  übernehmen.

**Stand (17.12., erledigt):** Skripte in
[`Scripts/qwen36`](../Scripts/qwen36/README.md), Referenz HF Transformers
5.24.1 mit PyTorch 2.15.0 und torchvision 0.29.2 (CPU, float32) in
`scratch/qwen36-ref-venv`. Goldens in
[`Tests/…/Vision/Fixtures/Qwen36`](../Tests/TurboFieldfare/Core/Runtime/Vision/Fixtures/Qwen36/README.md),
seit Phase 2 als Testressource in `Package.swift` eingetragen. Nach zwei Codex-Reviews am 17.12.
nachgebessert: Transparenz, Schlüsselreihenfolge in Werkzeugdeklarationen,
Toy-Pixel, zusätzliche Fälle, gefaltete Gewichte, KV-Grenze der
Fortsetzungen und Herkunftsprüfung.

- **Tower-Tensoren:** 333 Tensoren, alle BF16, 893.142.496 Byte, nach
  `scratch/qwen36-vision-src/` (`fetch_tower.py`). Sie liegen in Shard 1
  nicht am Stück, sondern zwischen 271 Text-Tensoren; geladen wurden nur
  sie, in 130 zusammenhängenden Abschnitten. SHA-256 des Shard-Headers
  `c77fc19d…`, der Tower-Daten `21dc9c07…`. `fetch_tower.py` prüft jede
  Antwort auf `Content-Range` und Länge, dann den Header-Hash und die
  Tensorliste, bevor es Daten anfordert, und zuletzt den Daten-Hash. `tower` und
  `tower_sensitivity.py` prüfen vor dem ersten Modell Revision, Namen,
  Formen, Datentypen, den Daten-Hash und einen Hash über die Zuordnung
  Name → Tensor-Hash (beide fest im Skript, nicht aus `source.json`), die
  `vision_config` Schlüssel für Schlüssel und am gebauten Modell
  RoPE-Frequenzen, Skalierung, ε und Interpolation. `tower_sensitivity.py`
  vergleicht zusätzlich Quelle, Pixel-Hash und Raster jedes Ausschnitts mit
  `tower-report.json`. Das Patch-Embed liegt im MLX-Layout
  (O, T, H, W, C) = (1152, 2, 16, 16, 3), also mit dem Kanal zuletzt.
- **Toy-Tower** (`toy-golden.json`): Breite 144, 2 Köpfe zu 72, 2 Blöcke,
  Patch 4, Positionsraster 5×5, Merger auf 48; zwei Bilder (2×3 und 3×1
  Blöcke) in einem Aufruf, Attention je Bild. Gewichte als `hashed_tensor`
  im MLX-Layout. Die Pixel sind normierte Bytes (Formel mit Begrenzung auf
  0 bis 255 im Golden), nur 0,9 % davon in BF16 exakt darstellbar. Zustände
  nach Patch-Embed, Position, jedem Block und dem Merger; `check_trace`
  verlangt für jeden Zustand exakte Gleichheit (`torch.equal`) mit dem
  Forward-Pass des Modells.
  - Die geplante Metal-Rechnung weicht im Toy-Tower am Merger um rel. RMS
    0,0027 ab (Kosinus 0,999994, Zeilenfehler 0,0036), am Patch-Embed um
    1,6·10⁻⁷. Daraus die Toy-Grenzen für Phase 2 (`phase2_limits`): am
    Merger das Doppelte (rel. RMS 0,0054, Kosinus-Defizit 1,3·10⁻⁵,
    Zeilenfehler 0,0072), am Patch-Embed 10⁻⁵ relativ (Kosinus-Defizit
    10⁻⁹). Diese Grenzen sind nur in Double auswertbar: Ein in FP32
    berechneter Kosinus identischer Daten liegt schon bei 0,99999988.
- **Unabhängige Gegenrechnung** `vision_numpy_check.py` (NumPy, float64,
  ohne PyTorch, nach Abschnitt 2.2 bis 2.4): Patch-Tensor aus den Pixeln
  exakt; Toy-Zustände und MRoPE-Rotationen mit größter skalierter
  Abweichung (max. Betrag der Differenz durch max. Betrag der Referenz)
  1,5·10⁻⁶; Normierung und Patch-Reihenfolge von `pattern-1024x1024`
  bitgleich; Positionen, Δ und Bild-Spans in allen 15 Sequenzen exakt.
  Welche Fälle, Köpfe und MRoPE-Zeilen vorhanden sein müssen, legt das
  Skript selbst fest, nicht die Fixture, ebenso KV-Grenze, Antwort-Token
  und erste Abweichung jeder Fortsetzung; die Fortsetzung muss das Ende
  des zugehörigen Folgefrage-Falls sein. Bildmarker werden der Reihe nach
  gelesen: Jeder Start öffnet genau einen Block Bild-Token der Rastergröße,
  dann das Ende; jeder andere Bildmarker ist ein Fehler. Getestet mit
  beschädigten Kopien: NaN, fehlende oder vertauschte Köpfe, nur eine
  MRoPE-Zeile, fehlende Fälle, leere Spans, eine falsche KV-Grenze, ein
  verschobenes Antwortfeld, eine geänderte Fortsetzung und ein
  zusätzlicher Bildmarker lassen die Prüfung scheitern.
  - Eingebaute Fehler gegen die Toy-Grenzen, erkannt: Zeilen- statt
    Fensterreihenfolge, Halbpixel-Interpolation (rel. RMS 0,095),
    vertauschte Achsen (0,070), benachbarte RoPE-Paare bei gleichen
    Frequenzen (0,079), Pixel in BF16 (Patch-Embed 1,5·10⁻³), gefaltete
    Gewichte in BF16 (Patch-Embed 1,8·10⁻³), vertauschte Patches im
    2×2-Fenster vor dem Merger, eine Merger-Zeile kopiert oder mit der
    Nachbarzeile getauscht (je Zeilenfehler 1,65).
  - **Befund:** Eine gemeinsame Verschiebung der Koordinaten („Start bei
    eins“) ändert nichts; RoPE wirkt in der Attention nur relativ. Sie ist
    deshalb kein Fehlerfall für die Tests.
  - **Befund:** Falsches ε und erf statt tanh in den Blöcken bleiben unter
    den Toy-Grenzen. Beides prüfen Kerneltests gegen Double mit passenden
    Eingaben, nicht der Toy-Tower.
- **Vorverarbeitung** (`preprocess-golden.json`): sechs Bilder des Korpus
  (Transparenz, Graustufen, EXIF-Ausrichtung 6, Hochformat, Display P3) und
  das RGBA-Testbild von Inkling, dazu neun synthetische Muster: 80×1200 →
  64×1216 und hochkant (halber Schritt zur geraden Zahl), 40×8000 → 32×8000
  (Seitenverhältnis 200, danach 250), 39×8000 abgelehnt (205), 100×100 →
  256×256, 255×257 → 256×256 und 1023×1026 → 1024×1024 (bei einer
  Entscheidung anhand der ursprünglichen Fläche ergäben sich dagegen
  256×288 und 992×1024), 1000×1500 → 832×1248 (1.014 Token), 1024×1024
  unverändert (1.024 Token). Je angenommenem Fall Größen, Raster,
  Token-Zahl, SHA-256 des skalierten RGB und der Pixelwerte, ein Raster aus
  64×64 RGB-Stichproben der skalierten Bytes, der Mittelwert jeder
  Patch-Zeile und Einzelwerte; bei Dateien zusätzlich Modus und
  EXIF-Ausrichtung, beim abgelehnten Fall die Fehlermeldung.
  - Die Referenz öffnet Bilder selbst (EXIF angewandt, Modus erhalten); der
    Prozessor legt Transparenz auf Weiß. Ein ICC-Profil (Display P3) wird
    nicht umgerechnet.
  - Nach der Skalierung ist alles bitgenau: `pixel_values` sind die
    FP32-Normierung (x − 127,5)/127,5 der skalierten Bytes in
    Fensterreihenfolge. Dekodierung, Transparenz und bikubische Skalierung
    hängen dagegen von der Implementierung ab; dafür sind die
    RGB-Stichproben da, die sich mit Toleranz vergleichen lassen und auch
    vertauschte Kanäle oder verschobene Bilder zeigen.
- **Prompts und Positionen** (`prompts-golden.json`): zehn Gespräche, dazu
  zwei Fortsetzungen.
  - Erster Turn mit null, einem und zwei Bildern; Folgefrage mit und ohne
    zweites Bild als vollständiges Neurendern; Werkzeug mit einem und zwei
    Bildern; Werkzeugaufruf mit Ergebnis; zwei Bilder mit je 1.024 Token bei
    16×64 und 32×32. Das zweite kleine Raster ist 2×2, Δ summiert sich also
    über zwei Bilder (−3 − 2 = −5).
  - Nach dem 16×64-Bild ist Δ = −960, das zweite Bild beginnt bei KV 1031
    mit Basis 71, danach Δ = −1952. Das bestätigt Abschnitt 2.4.
  - Nachrichten und Werkzeuge stehen als JSON-Text in der Reihenfolge, die
    das Template sah; `prompts` rendert sie nach dem Schreiben erneut und
    verlangt dieselben Token. Für Fälle mit Werkzeug liegt zusätzlich die
    swift-jinja-Fassung bei (Phase 3): beim Beispiel mit einem Bild und
    dem Wetter-Werkzeug 274 statt 288 Token. Die Werkzeugbeschreibung
    enthält „km/h“, weil swift-jinja „/“ als „\/“ schreibt.
  - Fortsetzungen: Der KV-Cache enthält den Generierungs-Prompt und die
    erzeugte Antwort (28 Token). Das gesampelte, noch nicht verarbeitete
    `<|im_end|>` steht am Anfang der Fortsetzung, wie bei
    `encodeTextContinuation`; danach der Rest des Neurenderns, einmal mit
    Text, einmal mit neuem Bild. Positionen über die ganze Folge. Das
    Neurendern weicht ab Token 20 vom KV ab (leerer Denkblock), wie der
    Cache-Befund in Abschnitt 2.4 sagt.
  - MRoPE auf gehashte Queries für den echten Kopf (256, [11, 11, 10]) und
    einen Toy-Kopf (32, [2, 1, 1]); im Fall mit 2.069 Token die Zeilen an
    Bildrändern und an den absoluten Token-Indizes, die Vielfache von 256
    oder 512 sind (mögliche Chunk-Grenzen).
- `toy`, `preprocess` und `prompts` schreiben in derselben Umgebung
  bitgleiche Dateien; in anderen Versionen oder auf anderen Plattformen
  kann PyTorch in den letzten Bits abweichen.

**Abweichung:** Das Hybridmodell rückt in Phase 4. Der Runner-Test nutzt
ein Toy-Modell mit quantisierten Mustergewichten
(`QwenToySynthetic`); eine passende Referenz lässt sich erst bauen, wenn
feststeht, wie Phase 4 dieses Modell um MRoPE erweitert. Bis dahin decken
die MRoPE-Goldens die Rotation ab.

- **Echter Tower** (`tower`, Ergebnisse unter `scratch/qwen36-vision-ref/`):
  drei Ausschnitte von `nasa-pia21216.jpg` (224×224 → 64 Token, 640×480 →
  300 Token, 1280×800 → 1.000 Token) in vier Varianten: FP32, BF16 wie
  PyTorch es rechnet, die geplante Metal-Rechnung (BF16-Eingänge in jede
  lineare Schicht, FP32-Pixel in ein gefaltetes Patch-Embed, dessen
  Zeitscheiben in FP32 addiert sind, sonst FP32) und dieselbe mit auf BF16
  gerundeten gefalteten Gewichten. Auf der CPU 11 Minuten, maximaler
  Arbeitsspeicher (RSS) 11,9 GB, Footprint-Spitze 12,5 GB.
  - PyTorch-BF16 taugt nicht als Maßstab: Der Residualstrom erreicht in den
    tiefen Blöcken einzelne Werte bis 14.000, wo BF16 nur noch in Schritten
    von 64 auflöst. Am Merger kleinster Zeilenkosinus bis 0,917, größter
    Zeilenfehler bis 0,65.
  - **Befund:** Unter den einzeln untersuchten Ausnahmen senkt die
    Verarbeitung der Pixel in FP32 den relativen RMS-Fehler auf allen drei
    Ausschnitten am stärksten, von 0,026–0,034 auf 0,009–0,012; die meisten
    normierten Pixelwerte sind in BF16 nicht exakt darstellbar. Die übrigen
    Ausnahmen (QKV, Projektion, fc1, fc2, Merger) verbessern die Ergebnisse
    nicht durchgehend und können einzelne Zeilenfehler deutlich verändern,
    in beide Richtungen (`tower_sensitivity.py`, `sensitivity.json`). Der
    Versuch erlaubt keine additive Zuordnung des Gesamtfehlers. **Phase 2
    rechnet das Patch-Embed deshalb mit FP32-Pixeln.**
  - **Befund:** Auf BF16 gerundet ändern sich 54 % der gefalteten Gewichte.
    Der relative RMS-Fehler am Patch-Embed steigt dann von etwa 2,7·10⁻⁷ auf
    1,1·10⁻³, so viel wie durch BF16-Pixel. Am Merger steigt der rel. RMS
    auf allen drei Ausschnitten, der Zeilenfehler auf 224×224 und 640×480
    (0,085 statt 0,055 und 0,13 statt 0,081); nur auf 1280×800 sind
    kleinster Kosinus und Zeilenfehler besser. **Die gefalteten
    Gewichte bleiben deshalb FP32** (1.152 × 768 Werte, 3,4 MiB, 1,7 MiB
    mehr als in BF16).
  - Die geplante Rechnung wurde zweimal gemessen: einmal mit dem
    ungefalteten Conv3d, einmal gefaltet; beide unterscheiden sich nur in
    der Summationsreihenfolge des Patch-Embed (Abweichung dort unter
    10⁻⁶). Am Merger verschieben sich die Werte dadurch um bis zu 31 %,
    etwa beim größten Zeilenfehler auf 224×224 von 0,042 auf 0,055.

  | Ausschnitt | Merger rel. RMS | min. Kosinus | max. Zeilenfehler | PyTorch BF16 zum Vergleich |
  | --- | --- | --- | --- | --- |
  | 224×224 | 0,0082 / 0,0099 | 0,99916 / 0,99951 | 0,055 / 0,042 | 0,046 / 0,9918 / 0,18 |
  | 640×480 | 0,0116 / 0,0121 | 0,99865 / 0,99765 | 0,081 / 0,104 | 0,057 / 0,9170 / 0,65 |
  | 1280×800 | 0,0092 / 0,0092 | 0,98066 / 0,97451 | 0,207 / 0,231 | 0,045 / 0,9733 / 0,57 |

  Geplante Rechnung jeweils gefaltet / ungefaltet. Nach Block 14 und 27
  schwanken einzelne Zeilen stark (gefaltet: Kosinus bis 0,94,
  Zeilenfehler bis 0,57), ohne dass der Merger entsprechend leidet. Die
  Zwischenstände eignen sich zur Fehlersuche, nicht als Schwelle.
  - Jede Merger-Zeile ist ihrer eigenen FP32-Zeile ähnlicher (Kosinus) als
    jeder anderen, in allen drei Ausschnitten und allen Varianten, auch
    PyTorch-BF16; der knappste Abstand ist 0,019 (1280×800).

**Maßstab für Phase 2:** Am Merger gegen FP32 auf denselben drei
Ausschnitten, ausgewertet in Double. Die ersten drei Grenzen sind etwa das
Doppelte des schlechtesten Werts der geplanten Rechnung über beide
Messungen und alle drei Ausschnitte, beim Kosinus das Doppelte des Defizits
1 − cos. Alle vier gelten zugleich:

- relativer RMS-Fehler ≤ 0,025,
- kleinster Zeilenkosinus ≥ 0,95,
- größter Zeilenfehler ≤ 0,46,
- jede Zeile ist ihrer eigenen Referenzzeile ähnlicher als jeder anderen.

Die Zeilengrenze ist weiter als bei Inkling (0,24), weil im
1280×800-Ausschnitt ein einzelner Token schon bei der geplanten Rechnung
gut 20 % abweicht. Die Grenzen sind eine grobe Regressionsschwelle für
diese Ausschnitte, kein Beleg für ausreichende Genauigkeit bei beliebigen
Bildern. Der Faktor zwei ist ein vorläufiger Sicherheitsabstand für
abweichende Summationsreihenfolgen, deren Wirkung die beiden Messungen
zeigen; seine Eignung wird in Phase 2 auf Metal geprüft. Grobe Fehler
fallen durch: ein fehlender Merger-Bias, eine falsche Merge-Reihenfolge
(Codex-Review). Bei einzelnen besonders ähnlichen Nachbarzeilen bleibt
ein Vertauschen oder Kopieren unter den ersten drei Grenzen und fällt erst
an der vierten durch (geprüft an zwei Zeilen auf 1280×800). Auch BF16-gerundete gefaltete Gewichte bestehen diese
Grenzen; das fängt der Toy-Tower am Patch-Embed ab.

### Phase 1 – Bild-Pack

- `VisionCompanionKind.qwen36` mit eigenem Artefakttyp; Familie `qwen36` im
  Text-Manifest wählt es.
- Writer, Verifier, Remote-Installer und Wiederaufnahme: die 333 Tensoren
  unverändert aus der Quelle, Bindung an das Text-Manifest wie bei Inkling.
  Namen, Formen, Datentypen und Bytegrößen aller Tensoren werden gegen die
  bestätigte Revision geprüft.
- Prozessor-Metadaten: Die Quelle liefert `preprocessor_config.json`, das
  Pack verlangt `processor_config.json`. Lokaler Writer und
  Remote-Installer erzeugen dieselben Metadaten aus
  `preprocessor_config.json` und `vision_config`.
- CLI: `--vision-output scratch/qwen36.vision.gturbo --text-model
  scratch/qwen36.gturbo`. App: Installation des Packs und Statuszeile im
  Picker (die Freischaltung der Bildeingabe folgt in Phase 5).
- Tests: Format, Ablehnung eines fremden, ungültigen oder abgeschnittenen
  Packs, Wiederaufnahme nach Abbruch.

**Stand (17.12., erledigt):**

- Artefakttyp `qwen36_vision_companion`; `VisionCompanionKind.qwen36` folgt
  aus `arch.family` = `qwen36`. Writer (`--vision-source`), Remote-Installer
  und Verifier unterstützen ihn analog zum Inkling-2-Pack.
- Der Planner nimmt genau die 333 BF16-Tensoren unter `vision_tower.*`
  (893.142.496 Byte) und prüft Namen, Datentypen und Formen über einen
  festen Hash (`QwenVisionPackIdentity.layoutSHA256`, eine Zeile
  `name|dtype|form` je Tensor, nach Namen sortiert). Reihenfolge:
  Patch-Embed, Positionstabelle, Blöcke nach Nummer, Merger.
  `vision_weights.bin` umfasst mit 16-KiB-Ausrichtung 896.600.320 Byte; sein
  SHA-256 (`b563946f…`) ist aus den Tower-Tensoren aus Phase 0 berechnet
  und fest hinterlegt. Writer und Remote-Installer verwerfen andere
  Gewichte, bevor das Pack entsteht. Der Installer verwirft dabei die
  gespeicherten Abschnitte und legt die Gewichtedatei neu an, weil Kopien nur
  Tensorbereiche schreiben und ein Schaden in der Ausrichtungslücke sonst
  jeden weiteren Download überdauern würde. Vorhandene Manifest- und
  Quittungsdateien im Teilverzeichnis entfernt er ebenfalls; die
  Prozessor-Datei bleibt und wird beim Fortsetzen neu geschrieben. Den
  Commit prüft der Remote-Installer für Qwen gleich nach dem Auflösen der
  Revision, vor Checkpoint und Download.
- Der Verifier prüft die Metadaten eines Qwen-Packs auch ohne Hash der
  Gewichte (`QwenVisionPackIdentity.validate`): Quelle (Repo, Revision,
  Index), genau 333 Regionen mit dem Namenspräfix `vision_tower.` und
  ausschließlich Zeichen aus `[a-z0-9_.]`, jeweils in der festgelegten
  Reihenfolge mit Namen, Offset, Größe, Datentyp und Form (fester Hash
  `regionsSHA256`; Anzahl und Namensschema verhindern,
  dass ein Name mit `|` oder Zeilenumbruch mehrere Regionen vortäuscht),
  den festen Gewichte-Eintrag und die festen Bytes von
  `processor_config.json`. Für alle Familien muss `processorConfigSha256`
  dem Dateieintrag entsprechen, und die Summe der Dateigrößen darf nicht
  überlaufen. Der lokale Writer verlangt für Qwen die festgelegte Revision
  und prüft das Manifest, bevor er das Pack veröffentlicht.
- Bereitschaftsprüfung und Aktivierung verwenden dieselbe
  Herkunftsprüfung: Repo und angeforderte Revision des Checkpoints müssen
  zur Installation passen, Repo, Commit und Index des Checkpoints zum
  vorbereiteten Pack. Die App prüft die Bereitschaft standardmäßig ohne
  erneutes Hashen der Gewichte; das Vorbereiten hasht sie, die Aktivierung
  prüft sie vollständig. Besteht ein vorbereitetes Pack die Prüfung nicht
  mehr, nimmt die App „Aktivieren“ zurück.
- Gemeinsamer Installationscode, alle drei Familien: Der
  Safetensors-Parser lehnt Tensoren ab, deren Bereiche sich überlappen
  (sonst könnte ein Header mit richtigen Namen und Formen weniger Bytes
  anfordern als er verspricht, und der Range-Planer bräche mit einem
  Unterlauf ab); der Range-Planer summiert mit Überlaufschutz. Writer,
  Remote-Installer und Aktivierung lehnen ein Pack-Verzeichnis ab, das das
  Textmodell ist, es enthält oder in ihm liegt, auch über Symlinks oder
  andere Groß-/Kleinschreibung; `--overwrite` könnte sonst das Textmodell
  ersetzen.
- `processor_config.json` entsteht aus `config.json` (ganze `vision_config`
  und Bild-Token-IDs) und `preprocessor_config.json` (Patch, Merge,
  Mittelwerte und Standardabweichungen, Pixelgrenzen als `size` oder
  `min_pixels`/`max_pixels`; falls vorhanden `do_resize`, `do_rescale`,
  `do_normalize`, `do_convert_rgb`, `rescale_factor`, `resample`
  (bikubisch), `image_processor_type` und `processor_class`). Geschrieben wird ein festes
  JSON mit den Werten, die die Laufzeit braucht: Grenzen 65.536 bis
  1.048.576 Pixel, Faktor 32, maximales Seitenverhältnis 200:1, bikubisch
  mit Antialiasing, `(x − 127,5)/127,5`, Weiß als Hintergrund, Token-IDs,
  θ, ε. Die 1.272 Byte (SHA-256 `fe1b04ec…`) stehen als Text im Code, damit
  eine andere Foundation-Version, die Zahlen anders schreibt (`1e-06` statt
  `9.9999999999999995e-07`), das Pack nicht ungültig macht; ein Test
  zeigt, dass sie dieselben Werte enthalten wie das geprüfte Objekt. Der
  Remote-Installer holt `preprocessor_config.json` am aufgelösten Commit.
- App: `ModelFamily.hasVisionPack` ist für Qwen 3.6 wahr,
  `supportsImageInput` bleibt falsch. Download und Aktivieren des Packs
  hängen an `hasVisionPack`, die Bildeingabe an `supportsImageInput`. Der
  Inspector sagt, dass die Bildeingabe später folgt, und bietet die
  Installation nur an, wenn sie tatsächlich möglich ist; der Picker meldet „Vision pack
  ready — image input for this model follows in a later version“. Die
  Bildeingabe bleibt in App, CLI und Server gesperrt; ein gespeichertes
  Gespräch mit Bildern wird für Qwen abgelehnt, bevor der Dienst etwas
  wiederherstellt.
- Tests (`QwenVisionCompanionPlanTests.swift`): Reihenfolge und Größen,
  fehlende Tensoren, falscher Datentyp und transponierte Tensoren, fremde
  Gewichte; Prozessor-Metadaten kanonisch, beide Schreibweisen der Grenzen,
  geänderte `vision_config`, Token-IDs und Vorverarbeitung, anderer
  Prozessor oder andere Skalierung; Verifier mit Qwen-Pack neben Gemma-
  oder Inkling-Textmodell, Gemma- oder Inkling-Pack neben Qwen-Textmodell,
  fremde, abgeschnittene oder falsche Gewichte (mit Hash), vertauschte
  Namen gleich großer Tensoren, zwei zu einer verschmolzene Regionen mit
  gleichem Fingerabdruck, fehlende Region, leeres JSON-Objekt in
  `processor_config.json`,
  andere Revision, falsche Prozessor-Bindung, unlesbares Manifest; feste
  Prozessor-Bytes (Größe, Hash, Inhalt); Neustart nach falschen Gewichten
  (Liste der abgeschlossenen Abschnitte danach leer, Gewichtedatei
  genullt, Manifest und Quittung entfernt); Pack-Verzeichnis gleich, in,
  um, per Symlink oder in anderer Schreibung auf dem Textmodell
  (`VisionPackDirectoryGuardTests`); überlappende Tensoren
  (`SafetensorsHostileHeaderTests`).
  Dazu Bereitschaftsprüfung und Aktivieren bei fremdem Repo (beim Aufrufer
  oder im Pack), anderer angeforderter Revision, anderem Commit oder Index
  (`VisionPackPrepareActivationTests`) und in der App, dass Download und
  Aktivieren für Qwen angeboten werden, die Bildeingabe aber auch mit
  installiertem Pack gesperrt bleibt, während dasselbe Pack sie für Gemma
  öffnet, und dass „Aktivieren“ verschwindet, wenn das vorbereitete Pack
  die Prüfung nicht mehr besteht (`AppVisionPackLayoutProbeTests`). Nur mit
  der echten Installation bzw. im Review geprüft: Abbruch und
  Wiederaufnahme, die Revisionsprüfungen von lokalem Writer und
  Remote-Installer (brauchen die echte Quelle) und die Sperre beim
  Wiederherstellen gespeicherter Gespräche.
- Echte Installation (`TurboFieldfareRepack --vision-output
  scratch/qwen36.vision.gturbo --text-model scratch/qwen36.gturbo`): Die
  `preprocessor_config.json` der Revision nennt die Grenzen als `size` und
  besteht die Prüfung. Der Tower liegt zwischen Text-Tensoren, deshalb
  holen die zusammengefassten Abschnitte 1.137.999.008 Byte (1,1 GiB) statt
  852 MiB. Nach 50 s mit `SIGINT` abgebrochen (25 Abschnitte gespeichert),
  mit `--resume` in 12 s fertig. Dabei entfiel der erneute Download von
  975,1 MiB. Der maximale Speicherbedarf lag bei 34 MB. Der SHA-256-Hash von
  `vision_weights.bin` entspricht dem fest hinterlegten Wert;
  `--verify-vision-install` besteht.
- Abgelehnt (`--verify-vision-install`): Qwen-Pack neben Gemma- oder
  Inkling-Textmodell, Gemma-Pack neben Qwen-Textmodell, ein gekipptes Bit in
  den Gewichten, um 16 KiB gekürzte Gewichte, geänderte
  `processor_config.json` (an einem APFS-Klon, das Original blieb
  unverändert). Nach den Nachbesserungen aus drei Codex-Reviews bestehen
  das echte Qwen-Pack sowie die Gemma- und Inkling-Packs die strengere
  Prüfung mit vollem Hash.
- App-Deskriptor: Download 1.137.999.008 Byte plus 4 MiB Metadaten,
  Installation 896.600.320 Byte plus 4 MiB.

### Phase 2 – Encoder

- Eigene Qwen-Kernels für Einbettung ohne CLS (gefaltetes Patch-Embed,
  Interpolation mit `align_corners`), kombinierte QKV mit Bias und axialer
  RoPE (Paare *i*/*i*+36, Zeile vor Spalte, ab null, θ = 10.000), GELU mit
  tanh-Näherung und Residual ohne Skalierung. LayerNorm mit ε = 10⁻⁶; alle
  Projektionen einschließlich beider im Merger mit Bias.
- Attention mit Kopfgröße 72 und Skalierung 1/√72: Die nativen
  72er-Kernels von Gemma auf Eignung für Qwens Skalierung, Datentypen und
  bis zu 4.096 Patches prüfen; sonst die
  Inkling-Attention um 72 erweitern. Änderungen an gemeinsam genutzten
  Kernels dürfen Gemma und Inkling weder numerisch verändern noch messbar
  verlangsamen (deren Referenztests und eine Zeitmessung laufen mit).
- Faltung beim Öffnen: beide Zeitscheiben in FP32 addieren, für das gewählte
  Patch-Layout umordnen und in FP32 behalten. Die BF16-Rundung der Summe
  erhöht den relativen RMS-Fehler am Patch-Embed von etwa 2,7·10⁻⁷ auf
  1,1·10⁻³ (Phase 0).
- `QwenVisionEncoder` (`Runtime/Vision/Qwen`): Ausgang FP32 mit Breite 2.048,
  eine Zeile je 2×2-Block. Das Patch-Embed rechnet FP32-Pixel mit den
  gefalteten FP32-Gewichten; alle anderen linearen Schichten bekommen
  BF16-Eingänge und BF16-Gewichte mit FP32-Akkumulation; Residual, Normen,
  Softmax und Aktivierungen in FP32 (Phase 0).
- `QwenVisionRuntime` implementiert `VisionTower` vollständig: Planung,
  gespeicherte Bilder, Vorladen und Freigabe. Die Lease umfasst die gesamte
  Nutzung des Packs. Bei `.onDemand` wird nach Abschluss laufender
  GPU-Arbeit und vor dem Tower der Experten-Cache freigegeben; nach dem
  Encode werden Tower-Mappings und gefaltete Gewichte freigegeben, auch im
  Fehlerfall. `.keepReady` behält sie bis zur ausdrücklichen Freigabe.
- Die vollständige Einbindung als `VisionTower` braucht Pack (Phase 1) und
  Vorverarbeitung (Phase 3); der Encoder selbst entsteht parallel dazu.
- Tests:
  - Jeder neue Kernel gegen Double. ε und GELU-Variante prüfen die
    Kerneltests mit Eingaben, bei denen sie sichtbar werden, etwa mit
    geringer Varianz (Phase 0: im Toy-Tower gehen sie unter); die
    Q/K-Rotation prüft ein Kerneltest mit Koordinaten ab null.
  - Der Toy-Tower gegen die Referenzwerte mit den Grenzen aus
    `phase2_limits` (Patch-Embed und Merger), Abstände in Double berechnet
    (etwa mit `RowDistance` aus den Inkling-Tests).
  - Gezielt eingebaute Fehler müssen die Toy-Tests fehlschlagen lassen:
    Zeile und Spalte vertauscht, benachbarte statt *i*/*i*+36-Paare,
    falsche Interpolation, Zeilen- statt Fensterreihenfolge, Pixel oder
    gefaltete Gewichte in BF16, vertauschte Patches im Fenster vor dem
    Merger, kopierte oder vertauschte Nachbarzeilen.
  - Der echte Tower gegen die Referenz aus Phase 0 mit den vier Grenzen
    des Maßstabs, sofern Pack und Referenzdaten vorhanden sind.

**Stand (17.12., Encoder erledigt, `QwenVisionRuntime` folgt mit Phase 3):**
Nach einem Codex-Review am 17.12. nachgebessert: Pin-Prüfung beim Öffnen,
Prozessor-Datei, Tensorgrenzen, Bindung der Faltung, Konfigurations- und
Bildgrenzen, Dispatch-Fehler, Stützstellen, Tests und dieser Abschnitt.

- Eigene Kernels in `Metal/Vision/qwen_vision.metal` (`QwenVisionKernels`):
  Faltung, Patch-Embed als FP32-GEMM, das die Pixel (C, H, W) direkt in
  Fensterreihenfolge liest, Positionsaddition über vier vorberechnete
  Stützstellen, QKV mit Bias und RoPE, Attention, Residual mit Bias,
  Bias allein, Bias mit tanh-GELU. LayerNorm mit BF16-Ausgang, die lineare
  Schicht (BF16 mal BF16, FP32-Akkumulation) und Bias mit erf-GELU für
  den Merger sind Funktionen des Inkling-Shaders, unverändert;
  `QwenVisionKernels` baut für sie eigene Pipelines und eigene
  Dispatcher, die wie alle Qwen-Dispatcher einen Fehler werfen, wenn kein
  Encoder entsteht, statt den Schritt still auszulassen. Gemma- und
  Inkling-Shader und -Dispatcher sind nicht angefasst; neu ist nur der
  Eintrag `qwen_vision` in `MetalContext`.
- Attention: Gemmas 72er-Kernel rechnet mit BF16-Eingängen, auf 80
  aufgefüllt; der Plan sieht FP32 für Q, K und V vor. Deshalb die
  Inkling-Attention als Kopie mit Kopfgröße 72 (Online-Softmax, eine
  Anfrage je Thread, 32 Schlüssel je Kachel).
- Geometrie auf der CPU (`QwenPatchLayout`): Fensterreihenfolge,
  Stützstellen und Gewichte wie Transformers 5.24.1 in FP32
  (`_interpolation_axis_taps_weights`: Index · (Seite − 1)/(Anzahl − 1),
  Gewichte 1 − |Abstand|, Außenprodukt Zeile vor Spalte), RoPE-Positionen
  ab null. Die Faltung (beide Zeitscheiben in FP32 addiert, FP32
  behalten, 3,4 MiB) entsteht beim ersten Gebrauch des Packs
  (`QwenVisionPack.foldedPatchWeight`) und ist an Gewichte und
  Tower-Form gebunden; der Encoder lehnt eine fremde Faltung ab.
- Grenzen des Encoders: Konfiguration mit endlichen, positiven ε und θ und
  Größen, deren Puffer für `maxTokens` (1.024) in die 32-Bit-Indizes der
  Kernels passen; Bilder mit mehr als 1.024 Token, Layouts falscher Länge
  und Tensoren außerhalb ihres Puffers (Offset, Ausrichtung, Länge) werden
  abgelehnt, bevor etwas auf die GPU geht.
- `QwenVisionPack` öffnet das Pack nur zu einem Qwen-3.6-Textmodell, hält
  die Lease und prüft vor dem Abbilden dieselben festen Metadaten wie der
  Installer (`GTurboQwenVisionPinsV1` im Format-Modul: Quelle, alle
  333 Regionen über ihren Fingerabdruck, Gewichtseintrag, kanonische
  Prozessor-Datei). Ein Pack mit vertauschten, gleich großen Tensoren
  oder aus einer anderen Revision wird damit abgelehnt. Die Bytes der
  Gewichte hasht es nicht; wie bei Gemma und Inkling gelten dafür
  Installation, Quittung und Dateigröße. Die Prozessor-Datei liest es
  einmal mit Längengrenze, verlangt die kanonischen Bytes und parst genau
  diese; ganze Zahlen müssen ganzzahlig sein.
- **Befund:** Die gemeinsame lineare Schicht liest bei K, das kein
  Vielfaches von 64 ist, in der letzten K-Kachel bis zu 63 Werte über das
  Zeilenende hinaus und multipliziert sie mit Nullgewichten. Innerhalb des
  Puffers sind das die endlichen Werte der nächsten Zeile, das Ergebnis
  ändert sich nicht. Hinter der letzten Zeile liest sie, was nach dem
  Puffer liegt; im Toy-Tower war das einmal NaN, und 0 · NaN ist NaN.
  Betroffen bei Qwen: fc2 (K = 4.304), im Toy-Tower K = 144 und 96. Der
  Qwen-Encoder hängt an jeden BF16-Eingang der linearen Schicht eine
  genullte Kachel an, und der Dispatcher lehnt einen Eingang ohne sie ab.
  Inkling hat dieselbe Lage am Patch-Embed (K = 1.200); das ist dort
  bisher nicht aufgefallen und nicht geändert.
- Tests:
  - `QwenVisionEncoderTests`, Kernels gegen Double auf den Pfaden, die der
    Encoder nutzt: Faltung bitgenau, Patch-Embed mit Fenster-Gather,
    Positionsaddition, RoPE mit Positionen ab null und Paaren *i*/*i*+36
    (Zeile vor Spalte), Attention, Bias mit tanh-GELU und Bias mit
    erf-GELU mit BF16-Ausgang (jede Variante verfehlt die Schranke der
    anderen an über 190 der 1.344 Werte), LayerNorm mit BF16-Ausgang
    und ε = 10⁻⁶ auf Zeilen mit Varianz um 3·10⁻⁹ (ε = 10⁻⁵ verfehlt die
    Schranke an mehr als der Hälfte der Werte). Die Stützstellen gleichen
    einer unabhängigen FP32-Rechnung bitgenau.
  - Toy-Tower innerhalb von `phase2_limits`: Merger rel. RMS 0,0027,
    Kosinus 0,999994, Zeilenfehler 0,0035 (Grenzen 0,0054, 0,99998715,
    0,0072); Patch-Embed und Position 1,6·10⁻⁷.
  - Eingebaute Fehler wie in `vision_numpy_check.py --mutate`, jeder an
    der Stufe, die er zuerst ändert: Pixel in Zeilenreihenfolge, BF16-Pixel
    und BF16-Faltung am Patch-Embed; halbe Pixel, vertauschte Achsen,
    vertauschte Patches im Fenster nach der Merger-LayerNorm, kopierte und
    vertauschte Nachbarzeile am Merger, während das Patch-Embed in seinen
    Grenzen bleibt (beim Fenstertausch sind alle Zustände vor dem Merger
    bitgleich mit dem unveränderten Lauf). Benachbarte RoPE-Paare,
    Positionen ab eins, ε und erf in den Blöcken bleiben im Toy-Tower
    unter den Grenzen (Phase 0); sie fängt der jeweilige Kerneltest.
  - `QwenVisionPackPinsTests` an `Fixtures/Qwen36/pack-manifest.json`:
    das Manifest des Installers besteht, je eine Änderung (Typ, Revision,
    Repository, Index-Hash, vertauschte Namen, fehlende Region,
    Gewichts-Hash, Prozessor-Hash) scheitert mit dem passenden Grund.
    `QwenVisionPackOpenTests` öffnen synthetische Packs (dünn belegte
    Gewichtsdatei der festen Größe) zum installierten Textmodell und
    erwarten jeweils den bestimmten Fehler; dafür genügt
    `scratch/qwen36.gturbo/manifest.json`.
- Echter Tower aus dem installierten Pack gegen FP32 (`QwenVisionRealTowerTests`):

  | Ausschnitt | Merger rel. RMS | min. Kosinus | max. Zeilenfehler | kleinster Abstand zur nächsten Zeile | geplante Rechnung (CPU) |
  | --- | --- | --- | --- | --- | --- |
  | 224×224 | 0,0076 | 0,99992 | 0,018 | 0,080 | 0,0082 / 0,99916 / 0,055 |
  | 640×480 | 0,0127 | 0,99843 | 0,121 | 0,033 | 0,0116 / 0,99865 / 0,081 |
  | 1280×800 | 0,0095 | 0,97667 | 0,222 | 0,020 | 0,0092 / 0,98066 / 0,207 |

  Alle vier Grenzen halten (0,025, 0,95, 0,46, jede Zeile ihrer eigenen
  Referenzzeile am ähnlichsten). Auf 640×480 liegt der größte
  Zeilenfehler mit 0,121 über beiden Messungen aus Phase 0 (0,081
  gefaltet, 0,104 ungefaltet); die Grenze 0,46 hält er ein. Ein zweiter
  Lauf ergibt bitgleiche Werte (verglichen über die Bitmuster).
- Zeit: Commit `ad29b98` mit den Änderungen dieser Phase (nicht
  committet), Apple M3 Max mit 48 GB, macOS 26.7.3 (25G342), Swift 6.4.4.
  Befehl `Scripts/test.sh --filter QwenVisionRealTowerTests` (Debug-Build
  der Tests, Shader mit sicherer Mathematik), Exit-Code 0. Gemessen ohne
  Beobachtung der Zwischenstände, aber mit 29 Befehlspuffern je Bild
  (Einbettung, 27 Blöcke, Merger), auf deren Ende jeweils gewartet wird:
  64 Token 64 ms, 300 Token 448 ms, 1.000 Token 3.749 ms als Summe der
  GPU-Zeiten der Befehlspuffer; Wanduhr 79, 482 und 3.795 ms. Kein
  Benchmark nach `docs/COMMUNITY_BENCHMARKS.md`, nur eine Messung. Die Zeit
  wächst etwa quadratisch mit den Patches, die Attention überwiegt also.
  Das entspricht der Inkling-Attention gleicher Bauart (Inkling 768
  Patches: 182 ms). Für 1.024 Token (4.096 Patches) sind rund 4 s zu
  erwarten; schneller wird es erst mit einer anderen Attention, nicht Teil
  dieser Phase.
- Gemma und Inkling unverändert: deren Vision-Suiten laufen grün,
  Inkling-Tower 43,5 / 41,8 / 182,5 ms GPU wie zuvor (51 / 42 / 182 ms).
  Die Gleichheit der Laufzeit beruht auf dieser einen Messung.
- Offen für Phase 3: `QwenVisionRuntime` als `VisionTower` (Planung,
  gespeicherte Bilder, Vorladen, Freigabe der Mappings und der Faltung)
  braucht die Vorverarbeitung.

### Phase 3 – Vorverarbeitung und Prompt

- `QwenImagePreprocessor` nach Abschnitt 2.3, einschließlich Rundung wie in
  Python, Transparenz auf Weiß, EXIF-Ausrichtung und Farbraum.
- Prompt: Bildmarker ausschließlich aus typisierten Bildteilen erzeugen,
  `<|image_pad|>` auf die Token-Zahl erweitern; Anzahl, Reihenfolge und IDs
  der Marker nach der Tokenisierung gegen den geladenen Tokenizer prüfen,
  auch wenn Text um ein Bild auf mehrere Teile verteilt ist. Reservierte
  Bildmarker in Texteingaben sind unzulässig. Bild-Spans für
  `MultimodalPrefillInput` mit Raster (Zeilen, Spalten) je Bild; das
  gemeinsame `VisionFeatureLayout.qwen36` gehört zu dieser Schnittstelle.
- `encodeMultimodalUserContinuation` um ChatML erweitern (für neue Bilder in
  einer Fortsetzung); Grenz-Token werden genau einmal übernommen.
- Beide ChatML-Test-Tokenizer um die Bild-Spezialtoken ergänzen. Sie haben
  ein synthetisches Vokabular und können die Token-IDs der Goldens nicht
  erzeugen.
- Werkzeugdeklarationen: Qwen 3.6 rendert sie heute mit swift-jinja, dessen
  `tojson` Schlüssel sortiert und kompakt schreibt; das Python-Template
  behält die Reihenfolge und schreibt mit Leerzeichen. Beim Beispiel mit
  dem Wetter-Werkzeug und einem Bild entstehen 274 statt 288 Token
  (Phase 0). Das betrifft schon den heutigen Textpfad. Phase 3 entscheidet, ob Qwen 3.6 wie Qwen4 einen
  eigenen Renderer mit Pythons `tojson` bekommt; bis dahin vergleichen die
  Bildtests mit der swift-jinja-Fassung im Golden (`swift_jinja_tojson`).
- Bild-Token dürfen nie den Antwort-Parser erreichen; der strukturierte
  Decoder setzt seinen Anfangskanal wie heute aus dem Generierungssuffix.
- Kontext: pro Bild H×W + 2 Token, gezählt über die vollständige
  expandierte Tokenfolge samt ChatML-Rahmen und belegtem Kontext. CLI,
  Server und App nutzen dieselbe Qwen-Geometrie; bestehende Grenzen für
  Dateigröße, Bildmaße, Anhänge und Antwortreserve bleiben.
- Tests auf drei Ebenen:
  - Mit den synthetischen Test-Tokenizern: Rendering, Marker, Erweiterung
    der Platzhalter, Reihenfolge, Ablehnungen und die Struktur der
    Fortsetzung, ohne Vergleich mit den Token-IDs der Goldens.
  - Mit dem installierten Qwen-Tokenizer, erkannt an den Hashes im Golden
    (`tokenizer_sha256`, `template_sha256`): vollständige Token-IDs,
    Token-Zahlen und KV-Grenzen gegen die Goldens. Fehlt er, überspringt
    sich der Test.
  - Positionen und MRoPE aus den gespeicherten Token-IDs und Rastern,
    unabhängig von beiden Tokenizern (Phase 4).
  - Zielgrößen gegen Phase 0, alle Sonderfälle, auch die beiden, bei denen
    die ursprüngliche statt der gerundeten Fläche einen anderen Zweig
    wählen würde.
  - Normierung und Patch-Reihenfolge bitgenau (`pattern-1024x1024`).
    Zielgrößen, Raster und Token-Zahlen exakt. RGB-Stichproben und
    Patch-Mittelwerte der übrigen Fälle mit Toleranz, weil Dekodierung,
    Transparenz und Skalierung von der Implementierung abhängen; die
    Toleranz legt Phase 3 fest.
  - Erster Turn, Fortsetzung auf dem gecachten KV (`continuation_cases`,
    Grenze bei `kv_tokens`, `<|im_end|>` als erstes Token der Fortsetzung)
    und Werkzeug-Template erhalten getrennte Referenztests mit dem
    installierten Tokenizer: Erster Turn und Werkzeug-Template jeweils mit
    einem und zwei Bildern, dazu ein Werkzeugaufruf mit Ergebnis; die
    beiden Fortsetzungen mit einem beziehungsweise zwei Bildern im
    gesamten Gespräch (die Fortsetzung selbst bringt kein beziehungsweise
    ein neues Bild).
  - Literal eingegebene Bildmarker werden abgelehnt.

**Stand (21.12., erledigt, nach drei Codex-Reviews nachgebessert):**

- `QwenImagePreprocessor` und `QwenImageGeometry`
  (`Runtime/Vision/Qwen/QwenImagePreprocessor.swift`):
  - `smart_resize` in Pythons Arithmetik (Rundung zur geraden Zahl, Zweig
    nach der gerundeten Fläche).
  - Transparenz mit Pillows `alpha_composite` auf Weiß, in dessen
    Ganzzahlformel; für alle 256 × 256 Wert-Alpha-Paare gegen die Formel
    mit allgemeinem Hintergrund geprüft.
  - Bikubisch mit Antialiasing über `TorchBicubicResize` oder dieselben
    Gewichte auf der GPU, dann (x − 127,5)/127,5 in FP32.
  - Gespeicherte Bilder werden in ihrer Größe übernommen, ohne Prüfung des
    Seitenverhältnisses; sie müssen Vielfache von 32 mit höchstens 1.024
    Token sein.
  - **Festgelegt:** EXIF-Ausrichtung wie die Referenz. Farbraum wie bei
    Gemma und Inkling nach sRGB; die Referenz lässt Display P3
    unverändert.
  - Von Inkling übernommen: 16-Bit-Kanäle behalten ihr oberes Byte, auch
    bei Graustufen. Pillow begrenzt 16-Bit-Graustufen auf 255, wodurch
    solche Bilder fast ganz weiß würden ([Inkling-Plan](INKLING2_VISION_PLAN.md));
    ein Test hält das fest.
- `QwenMultimodalPromptRenderer`:
  - Bildteile werden zu `<|vision_start|><|image_pad|><|vision_end|>` an
    ihrer Stelle im Nachrichtentext. Gerendert wird wie Text: mit dem
    Swift-ChatML-Template, über swift-jinja bei Werkzeugdeklarationen,
    früheren Aufrufen, Werkzeugergebnissen oder einer Entwicklernachricht,
    auch wenn die Anfrage selbst keine Werkzeuge deklariert.
  - Nach der Tokenisierung muss jeder Bildmarker in genau einem Tripel
    Start–Pad–Ende je Bild stehen; das Pad wird auf Zeilen × Spalten
    erweitert. Jede Bild-Token-Zahl muss vorher zwischen 1 und 1.024
    liegen.
  - Beim Rendern steht zwischen Start und Pad die Nummer des Bildes
    (`<|vision_start|>0<|image_pad|>…`); die Spezialtoken links und rechts
    halten sie als eigenes Textstück. Die Erweiterung verlangt die
    Nummern in Reihenfolge, untereinander verschieden, und entfernt sie.
    Kombinierende und vorangestellte Zeichen direkt neben einem Bild
    (etwa U+0301, U+200D, U+0600) ändern daran nichts; das prüfen Tests mit
    beiden Tokenizern. Ein Template, das
    Nachrichten mit Bildern vertauscht, doppelt ausgibt oder weglässt,
    scheitert so, statt Bilder dem falschen Text zuzuordnen.
  - Einer der fünf Bildmarker wird überall abgelehnt, ob die Vorlage den
    Text behält oder nicht: im Text, auch wenn er erst aus benachbarten
    Textteilen entsteht (jeder zusammenhängende Textabschnitt wird einmal
    geprüft, der Aufwand bleibt linear), in Namen, Aufruf-IDs,
    Werkzeugaufrufen (Name, Argumente samt Schlüsseln) und
    Werkzeugdeklarationen. Bilder außerhalb von Benutzernachrichten werden
    abgelehnt.
  - `encodeMultimodalUserContinuation` kann ChatML:
    `encodeTextContinuation` mit den Markern an ihrer Stelle, bei einem
    ersten Turn das vollständige Rendern.
  - `MultimodalPrompt.render` wählt den Renderer für ChatML.
- Schnittstelle zu Phase 4:
  - `VisionFeatureLayout.qwen36`: FP32, Breite 2.048, höchstens 1.024 je
    Bild, zwei Marker-Token je Bild im Kontextbudget.
  - `VisionImageGrid` steckt in `VisionFeatures.grid` und damit in jedem
    Span, auch nach `prepending` und `suffix`.
  - `MultimodalPrefillInput` verlangt für `.qwen36` ein Raster mit
    Zeilen · Spalten = Spanlänge und lehnt Raster bei anderen Familien
    ab.
  - Gemma- und Inkling-Runner lehnen `.qwen36` schon über ihre
    Layout-Prüfung ab.
- `QwenVisionRuntime` als `VisionTower`:
  - Planung, Kodieren mit Raster, gespeicherte Bilder mit Digest-Prüfung,
    Vorladen und Freigabe von Pack und Faltung.
  - Vorladen hält Pack und Faltung erst, wenn beides gelungen ist. Unter
    `onDemand` ist nach jedem Bild nichts mehr gemappt, auch nach Fehler
    oder Abbruch und auch, wenn vorher `keepReady` oder ein Vorladen etwas
    gehalten hat. Das gilt auch, wenn schon die Planung in
    `VisionTower.encodeImage` scheitert. Diese gemeinsame Funktion gibt
    dann unter `onDemand` frei, wenn sie über das Protokoll aufgerufen
    wird (`any VisionTower`, Qwen und Inkling auch direkt). Gemmas
    `VisionRuntime` hat eigene `encodeImage(at:)`-Varianten, die direkte
    Aufrufe nehmen; wie Gemma und Inkling nach späteren Fehlern aufräumen,
    bleibt unverändert und ist hier nicht zugesichert.
  - Kodiert wird nur, was geplant war: Hat die Datei zwischen Planung und
    Kodieren eine andere Token-Zahl oder ein anderes Raster (etwa 7×11
    statt 11×7), scheitert das Bild vor dem Tower.
  - Abbruch wird vor jedem Command Buffer des Towers geprüft (Einbettung,
    27 Blöcke, Merger) und noch einmal vor der Rückgabe.
  - Geometrie, Raster und Normierung rechnen überlaufsicher; Seiten über
    2³⁰ werden abgelehnt.
  - Noch nicht über `openVisionTower` erreichbar und
    `ModelFamily.visionFeatureLayout` bleibt für Qwen 3.6 leer: Ohne
    Runner aus Phase 4 bleibt die Bildeingabe zu (fail-closed).
- Beide ChatML-Test-Tokenizer (Kern und Server, bytegleich) kennen die
  fünf Bildmarker 248053–248057.
- **Entscheidung Werkzeugdeklarationen:** Qwen 3.6 behält vorerst
  swift-jinja (sortierte, kompakte Schlüssel). Ein eigener Renderer mit
  Pythons `tojson` würde auch den heutigen Textpfad ändern und gehört in
  einen eigenen Schritt. Die Bildtests vergleichen mit der
  swift-jinja-Fassung im Golden.
- Bild-Token des Prompts erreichen den Antwort-Parser nicht: Der
  strukturierte Decoder startet wie bisher am Generierungssuffix. Erzeugt
  das Modell selbst einen Bildmarker (248053–248057) in einem
  Werkzeugaufruf, scheitert der Aufruf, bevor sein Text den Parser
  erreicht. Außerhalb eines Aufrufs lehnt der Decoder ihn nicht ab und
  reicht den Text des Detokenizers weiter, der Spezialtoken wie bisher
  herausfiltert; sichtbar wird der Marker also nicht. Qwen4 hat dieselben
  IDs und denselben Decoder-Pfad.
- Tests:
  - `QwenImagePreprocessorTests`:
    - Zielgrößen, Raster und Token-Zahlen aller 16 Fälle exakt, auch die
      beiden Zweigfälle, die halben Schritte und die Ablehnung.
    - `pattern-1024x1024`: Normierung und Fensterreihenfolge bitgleich.
    - Alle acht Muster: skalierte Bytes und `pixel_values` bitgleich, auf
      CPU und GPU.
    - Dateien: die vier PNGs (Transparenz, Graustufen, Inklings
      RGBA-Verlauf) bitgleich bis `pixel_values`. JPEGs weichen um
      höchstens 3 Stufen ab, im Mittel 0,12; Grenze 4 und 0,25. Das
      Display-P3-Bild weicht durch die sRGB-Umrechnung um bis zu 8 ab, im
      Mittel 1,64; Grenze 12 und 2,5, mindestens 4, damit die Umrechnung
      sichtbar bleibt.
    - Patch-Mittel aus dem normierten Metal-Puffer in Fensterreihenfolge
      gegen `patch_means`: PNGs bis 1e-6, JPEGs höchstens 0,0011
      (Grenze 0,003, also unter 0,4 Stufen), Display P3 0,0062
      (Grenze 0,012).
    - Zu große Maße (bis `Int.max`) scheitern als ungültige Metadaten.
    - 16-Bit-Graustufen: 0x8080 ergibt Mittelgrau, nicht Weiß.
  - `QwenMultimodalPromptTests` mit dem synthetischen Tokenizer: Marker,
    Erweiterung, Reihenfolge, Ablehnungen (auch zusammengesetzte Marker,
    Marker in Namen, Aufrufen, Deklarationen und in verworfenem
    Denktext), Bild-Token-Zahlen außerhalb 1 bis 1.024, Fortsetzung und
    erster Turn, Werkzeug-Template auch für Verlauf ohne Deklarationen,
    Raster in den Spans samt überlaufenden Rastern. Templates, die
    Nachrichten mit Bildern vertauschen, doppelt ausgeben oder weglassen,
    scheitern; falsche oder gleiche Bildnummern bei der Erweiterung
    ebenso. 50.000 Textteile in einer Nachricht und in einer Fortsetzung.
    Kombinierende Zeichen neben Bildern, auch mit dem installierten
    Tokenizer.
  - `ChatMLDecoderTests`: jeder der fünf Bildmarker in einem
    Werkzeugaufruf scheitert. Ein Bildmarker zwischen zwei Wörtern lässt
    den sichtbaren Text unverändert, in ChatML und Qwen4.
  - `QwenMultimodalPromptGoldenTests` mit dem installierten Tokenizer
    (Hashes wie im Golden, sonst übersprungen): alle zehn Gespräche Token
    für Token und mit gleichen Bild-Spans, bei Werkzeugen gegen die
    swift-jinja-Fassung. Beide Fortsetzungen: KV aus Generierungs-Prompt
    und Antwort, Fortsetzung ab `<|im_end|>`.
  - `QwenVisionRuntimeTests` mit dem installierten Pack: EXIF-Bild mit 77
    Token und Raster 7×11. Die gespeicherte Kopie ergibt bitgleiche
    Features, ein falscher Digest und eine Datei, die keine Modellgröße
    hat, werden abgelehnt. `keepReady` hält genau die ganze
    Gewichtsdatei (896.600.320 Byte, aus der Dateigröße bestimmt) plus das
    gefaltete Gewicht (3.538.944 Byte), Vorladen und Freigabe ebenso. Nach
    `keepReady` oder Vorladen gibt `onDemand` alles frei: bei falschem
    Digest einer gültigen gespeicherten Kopie, bei einer Datei, die sich
    über `any VisionTower` nicht planen lässt, und bei Abbruch vor der
    Vorverarbeitung oder im Tower. `keepReady` behält bei einem
    Planungsfehler, was es hielt. Eine zwischen Planung und Kodieren
    ersetzte Datei (gedreht mit gleicher Token-Zahl, oder anders groß)
    scheitert vor dem Tower und gibt unter `onDemand` frei. Ein Abbruch greift vor dem Tower, nach der Einbettung,
    mitten in den Blöcken und vor der Rückgabe.
- Offen für Phase 5: Kontextzählung in CLI, Server und App mit der
  Qwen-Geometrie (`VisionImageTokenBudget` kennt `.qwen36` schon).

### Phase 4 – Runner: Features und MRoPE

- Eigener multimodaler Prefill für Qwen 3.6 im `RealForwardRunner`:
  - Merger-Ausgang FP32 explizit nach FP16 wandeln, bevor er ins Embedding
    geht.
  - Kausaler Prefill-Plan, der Bild-Spans an Chunk-Grenzen teilen darf.
    Jeder Teil trägt den Offset seiner ersten Feature-Zeile und seine
    Position im Bildraster. Scratch nach Chunk-Größe bemessen.
  - KV-Zeile und RoPE-Position trennen (Abschnitt 2.4). Neuer
    Prefill-Kernel für MRoPE mit (t, h, w) je Zeile, nur für Chunks mit
    Bild-Zeilen; Text-Chunks und Decode nehmen die vorhandenen Kernels mit
    Position + Δ.
- Δ gehört zum Zustand der aktuellen KV-Linie: Der Runner behält es über
  `prepareForContinuation()` und reine Textfortsetzungen hinweg, `reset()`
  setzt es auf null, beim vollständigen Wiedereinspielen wird es aus den
  Bildrastern neu aufgebaut. Änderungen am Positionszustand werden mit dem
  erfolgreichen Prefill-Chunk übernommen.
- Fehlerbehandlung (GDN lässt sich nicht zurückspulen):
  - Ein fehlgeschlagener Chunk mit möglicherweise verändertem KV- oder
    GDN-Zustand erzwingt Reset und Wiedereinspielen, auch bei unverändertem
    KV-Cursor. `prepareForContinuation()` darf einen solchen Zustand nicht
    freigeben.
  - Ein regulärer Abbruch an einer bestätigten Decode-Token-Grenze bleibt
    fortsetzbar.
  - Fehler vor dem ersten Zustandszugriff lassen die bisherige Linie gültig.
- Tests:
  - Für reine Textanfragen bleibt der bisherige Rechenpfad unverändert;
    Bitgleichheit gegenüber dem bisherigen Stand ist ein eigenes
    Regressionskriterium.
  - Positionen und Δ gegen `get_rope_index`, auch für gleiche Token-Zahl bei
    verschiedenem Raster und für beide Fortsetzungen; MRoPE-Zeilen an
    Bildrändern und an den absoluten Token-Indizes 256, 512 usw. gegen die
    Goldens. Das sind Golden-Zeilen, keine Chunk-Größen: Der Runner kennt
    32, 64, 128 und 256 Token je Chunk (`PrefillRuntimeConfig`) und kappt
    größere Werte auf 256.
  - Mindestens zwei tatsächlich unterstützte Chunk-Größen, deren
    tatsächliche Aufteilung der Test prüft, gegen einen ungeteilten
    Referenzlauf des kleinen Hybridmodells (`QwenToySynthetic`, dessen
    Bildpfad aus Phase 0 in diese Phase verschoben wurde), mit definierten
    Toleranzen. Dieser Lauf ist seine eigene Referenz. Das Modell hat ein
    Vokabular von 1.024 und Breite 64; es bekommt deshalb synthetische
    gültige Token-IDs und Features der Breite 64, behält aber die
    Positionsfolge der Produktion. Fälle: Chunk-Grenze mitten im Bild,
    Bildanfang und Bildende innerhalb eines Chunks, danach Text-Decode. Ein tokenweiser Vergleich mit Bild bräuchte
    Embedding-Override und 3D-Positionen im Decode und ist nicht vorgesehen.
  - Ein Fehler, eingebaut nach dem ersten GDN-Update und vor dem ersten
    Chunk-Commit, führt zu Reset und Wiedereinspielen, nicht zu einer
    Fortsetzung auf dem beschädigten Zustand.

**Stand (21.12., umgesetzt, nach zwei Codex-Reviews nachgebessert):**

- `QwenMRoPE` (`Runtime/Vision/Qwen/QwenMRoPE.swift`) berechnet (t, h, w)
  je Token und Δ an jeder Token-Grenze wie `get_rope_index`. Δ ist
  vorzeichenbehaftet und wird vor der Wandlung nach `UInt32` angewendet;
  Positionen außerhalb von 0…2³²−1 werden abgelehnt. Innerhalb eines
  Bildes ist Δ noch das von vor dem Bild; eine Fortsetzung kann dort nicht
  ansetzen (siehe Fehlerbehandlung).
- Kernels (`Metal/Prefill/prefill.metal`):
  - `prefill_rope_mrope_neox_subdim_block`: NeoX-Teil-RoPE mit einer
    (t, h, w)-Position je Zeile. Paar i nimmt h bei i mod 3 = 1, w bei
    i mod 3 = 2, sonst t. Das ist `apply_interleaved_mrope` für eine
    `mrope_section` gleich den Restklassen-Anzahlen der Paare ([11, 11, 10]
    bei 32 Paaren, [2, 1, 1] beim Toy); der Test prüft diese Gleichheit.
    Die Pipeline wird nur für Qwen 3.6 gebaut (`PrefillRoPE(mrope:)`).
  - `prefill_f32_rows_to_half`: Merger-Zeilen (FP32) direkt in den
    FP16-Hidden-Block des Chunks. **Abweichung:** auf den endlichen
    FP16-Bereich begrenzt, damit ein einzelner großer Wert keine Zeile auf
    unendlich setzt.
  - Beide Encoder werfen, wenn sie keinen Compute-Encoder bekommen. Sie
    überspringen dann nicht still, denn sonst würden Platzhalterzeilen oder
    ungedrehte Zeilen übernommen. Der Fehler läuft in die
    Fehlerbehandlung des Chunks.
- `RealForwardRunner`:
  - `prefillMultimodal` leitet Qwen-3.6-Features (Layout `.qwen36`, Breite
    = Modellbreite) an `prefillQwenImages` weiter; andere Familien und
    Breiten werden abgelehnt, ohne Zustand anzufassen.
  - `prefillQwenImages`: kausale Chunks der eingestellten Größe (Scratch
    nach Chunk-Größe). Jeder Chunk trägt die Bild-Zeilen, die in ihn
    fallen, mit dem Byte-Offset ihrer ersten Feature-Zeile. Alle Token-IDs
    werden vorab gegen das Vokabular geprüft, dann wie Text eingebettet; die
    Bild-Zeilen werden danach überschrieben. Bilder bei leerer Token-Liste
    werden abgelehnt.
  - Chunks mit Bild-Zeilen drehen mit dem MRoPE-Kernel. Alle anderen Chunks
    und der Decode nehmen den bisherigen Kernel an KV-Index + Δ.
  - Δ (`ropeDelta`) wird nach jedem erfolgreich übernommenen Chunk gesetzt,
    bleibt über `prepareForContinuation()` und Textfortsetzungen erhalten,
    und nur `reset()` setzt es auf null. Ein vollständiges Wiedereinspielen
    baut es aus den Rastern neu auf.
- Fehlerbehandlung bei Modellen mit GDN-Zustand. Gemma bleibt beim
  bisherigen Verhalten.
  - **Wann ein Chunk „offen“ ist:** Bei GDN wird ein Prefill-Chunk oder
    Decode-Schritt erst unmittelbar vor seinem ersten `commit()` als offen
    markiert, denn erst ein abgeschickter Command Buffer kann den
    rekurrenten Zustand verändern. Gemma markiert wie bisher vor dem
    Kodieren.
  - **Fehler im offenen Chunk oder Decode-Schritt:** Der Runner setzt sich
    selbst zurück (nach Abwarten des GPU-Queues). Das gilt für
    Prefill-Chunks wie für einzelne Decode-Schritte (`produce`, auch beim
    Prefill „aus“). Der Cursor fällt damit auf 0, und jeder Aufrufer
    erkennt die bewegte Linie und spielt neu ein; die App tut das über
    `kvNeedsReplay`, der Server über `runner.reset()` im `defer`.
    Zusätzlich verweigert `prepareForContinuation()` bei GDN einen offenen
    Chunk.
  - **Fehler vor dem ersten `commit()`** lassen Cursor, Δ und Zustand
    unverändert: Eingabeprüfung, Abbruch vor dem ersten Chunk, ein beim
    nächsten Schritt gemeldeter Fehler des spekulativen Expert-Lesens
    (`beginForward`), Embedding, Tensorauflösung von Schicht 0.
  - **Stopp zwischen zwei Chunks desselben Bildes** (Abbruch oder Fehler):
    Der Runner setzt ebenfalls zurück. Dort kann nichts fortsetzen, denn der
    Rest des Bildes bräuchte seine Features, und Δ ändert sich erst am
    Bildende.
  - Ein Stopp an einer Chunk-Grenze außerhalb von Bildern und ein Stopp
    zwischen zwei Decode-Schritten lassen den Runner fortsetzbar. Ob ein
    Aufrufer danach fortsetzt oder doch neu einspielt, entscheiden App und
    Server nach ihren eigenen Regeln.
  - Test-Haken `layerFault(layer, submitted)`: in Prefill und Decode für
    jede Schicht vor dem Kodieren (`submitted == false`) und nach ihrem
    ersten Command Buffer (`true`). Dazu `kvCacheForTesting`.
- Toy: `QwenToySynthetic.write(variedWeights:fullRopeTheta:)`.
  **Befund:** Das bisherige Toy hat nur konstante Gewichte. Damit sind alle
  Logits gleich, und selbst ein um 40 verschobenes Δ ändert kein Bit. Die
  neuen Runner-Tests nutzen deshalb gehashte Gewichte und RoPE-Basis 100.
  Auch dann reagieren die Logits auf Positionen nur in der Größenordnung
  einer FP16-Rundung. Die Positionen werden deshalb an den gedrehten Keys
  von Schicht 1 im KV-Cache geprüft: Diese Keys entstehen aus den
  Embeddings über eine positionsfreie GDN-Schicht. Mit der Drehung zu den
  erwarteten Positionen zurückgerechnet, müssen alle Läufe mit gleichen
  Token und Features dieselben Keys liefern.
- Tests:
  - `QwenMRoPETests`:
    - Positionen und Δ aller 12 Golden-Fälle gegen `get_rope_index`, auch
      gleiche Token-Zahl bei anderem Raster und beide Fortsetzungen.
    - Kernel gegen `mrope_real`/`mrope_toy` aller vier `mrope_cases`,
      darunter die Zeilen an Bildrändern und bei 256, 512 usw.
      Größte Abweichung 0,000488 (eine halbe FP16-Stelle); Schranke 0,001.
      NaN zählt als unendlich, der Command-Buffer-Status wird geprüft.
    - Textzeilen bitgleich zum bisherigen Kernel; MRoPE ohne gebaute
      Pipeline wirft.
    - `PrefillFloatRowsToHalf` gegen `Float16(_:)` mit Offsets auf beiden
      Seiten, Begrenzung und unberührten Nachbarzeilen.
  - `QwenImagePrefillTests`:
    - Chunks 32 und 64 (Aufteilung über die Fortschrittsmeldungen geprüft:
      [32, 64, 96, 98] und [64, 98]) gegen einen ungeteilten 128er-Lauf.
      Die Logits sind auf diesem Rechner bitgleich; Schranke 0,4 % des
      Maximums.
    - Keys für drei Raster (6×8, 8×6, 1×48) × drei Chunk-Größen gleich, mit
      einer Gegenprobe bei falschen Positionen.
    - Decode-Key an 98 + Δ.
    - Beide Golden-Fortsetzungen gegen Wiedereinspielen, mit Keys zu den
      Golden-Positionen.
    - Features kommen an: Andere Features für beide Bilder ändern die Keys
      jeder Bildzeile und lassen die Textzeilen vor dem ersten Bild
      bitgleich. Andere Platzhalter-IDs ändern kein Bit.
    - Text über den Bildeingang ohne Bilder ist bitgleich zum Textpfad.
    - Injizierter Fehler nach der ersten GDN-Schicht im Bild-Prefill, im
      Text-Prefill und im Decode-Schritt setzt zurück.
    - Injizierter Fehler vor dem ersten `commit()` in einem Bild-Chunk
      (Cursor 16), einem Text-Chunk (Cursor 90, Δ −52) und einem
      Decode-Schritt (Cursor 98): Die Linie bleibt, und die Wiederholung ist
      bitgleich zu einem ungestörten Lauf mit denselben Chunk-Grenzen.
    - Abbruch bei 32 und 64 (mitten im Bild) setzt zurück; Abbruch bei 96
      (nach den Bildern) bleibt fortsetzbar und bitgleich.
    - Ungültige Token-IDs, Bilder ohne Token, frühe Fehler, fremde
      Features.
    - Vergleiche scheitern bei nicht endlichen Werten in beide Richtungen:
      Abweichung und Skala sind dann NaN, also scheitert die Toleranz
      (`<=`) wie die Gegenprobe (`>`).
    - Neun Mutationen werden erkannt: h/w im Kernel vertauscht, Δ im
      Decode vergessen, Δ in Text-Chunks vergessen, Features nicht
      eingesetzt, kein Reset im Bild, kein Schutz im Decode-Schritt,
      Markierung vor dem ersten `commit()`, Bilder ohne Token angenommen,
      keine Markierung im Decode.
- Reine Textanfragen bleiben bitgleich, gemessen gegen Commit `7fec479`
  (M3 Max 48 GB, macOS 26.7.3, Swift 6.4.4):
  - Echtes Modell (`scratch/qwen36.gturbo`), vor und nach den
    Review-Korrekturen:
    - `--score-tokens` über 280 Text-Token (Vision-Marker entfernt) mit
      `--logits-out`: Die Logits sind Byte für Byte gleich (SHA-256
      `c427c114…`).
    - Greedy-Rohvervollständigung (`--temperature 0 --max-new 48
      --prefill-chunk-tokens 64`, 336 Token Prompt) mit gleicher Ausgabe.
    - `--score-prefill` gibt es für Qwen 3.6 nicht.
  - Chunkweiser Text-Prefill bitgenau, auf dem Toy mit gehashten Gewichten:
    - Ein temporärer Test lief auf beiden Ständen: Text-Prefill
      200 Token, Fortsetzung 60 Token, 4 Decode-Schritte, bei den
      Chunk-Paaren 64/32, 256/128 und 32/64.
    - Logits und Greedy-Token sind Byte für Byte gleich (SHA-256
      `dc0d6ec0…`).
  - Die Korrekturen der zweiten Review-Runde ändern nur die Buchführung,
    nicht die Rechnung; sie wurden nicht erneut gegen `7fec479` gemessen.
- Bekannte Lücke, nicht Teil von Phase 4: Viele gemeinsam genutzte Encoder
  (Q/K-Normen, GDN-Kernels, Greedy-Kopf) kehren still zurück, wenn kein
  Compute-Encoder entsteht. Das betrifft alle Modelle und Textanfragen
  genauso und wäre eine eigene Änderung an Kernels, die auch Gemma nutzt.
- Noch nicht verdrahtet (in Phase 5 erledigt): `ModelFamily.visionFeatureLayout`
  blieb für qwen36 nil, App, Server und CLI nahmen noch keine Qwen-Bilder an.

### Phase 5 – CLI, Server und App

- CLI: `--image` und `--messages-file` mit `image_file` für Qwen 3.6, wenn das
  Pack da ist.
- Server:
  - Bilder für Qwen 3.6 nur in Benutzernachrichten annehmen, wenn das Pack
    gültig ist; sonst wie heute ablehnen (fail-closed). Dafür die
    Dialektprüfung in `OpenAIModels` an die Tower-Fähigkeit binden. Bilder
    in Werkzeugergebnissen werden auch mit gültigem Pack abgelehnt.
    `/v1/models` meldet `image` nur mit Pack.
  - Prompt-Cache: `matchImagePrefix` allein genügt nicht (Abschnitt 2.4).
    - Der Cache speichert je Nachricht die geordnete Folge aus Text und
      Bildidentitäten einschließlich Raster und Version der
      Vorverarbeitung. Die Prüfung erfolgt vor jeder Wiederverwendung des
      KV.
    - Folgefragen laufen über die vorhandene ChatML-Fortsetzung auf den
      tatsächlich gespeicherten KV-Token; neue Bilder über die in Phase 3
      erweiterte `encodeMultimodalUserContinuation`. Das Δ der Linie geht in
      die Fortsetzung mit ein.
    - Bei unklarer Fortsetzung oder nicht unterstützter Abschlussart wird
      der Prompt vollständig neu eingespielt. Für textuelle
      Werkzeugergebnisse gilt das bei ChatML zunächst immer; eine eigene
      Werkzeugfortsetzung bräuchte einen eigenen Nachweis der Grenz-Token.
- App:
  - „Add images“ für Qwen 3.6 freischalten (die Installation des Packs
    kommt aus Phase 1).
  - Der Verlauf speichert die tatsächlich verwendeten Qwen-RGB-Pixel samt
    Digest, Maßen und Token-Zahl. `ConversationImageWriter` und
    `ConversationDocument` erhalten eine explizite Qwen-Zuordnung.
  - Das Raster wird aus den gespeicherten Eingabemaßen abgeleitet
    (H = Höhe/32, W = Breite/32, H·W = Token-Zahl) und bis zum Runner
    durchgereicht: `AppConversationReplayImage`, Decode-Service-Protokoll
    (`DecodeReplayImage`), `MultimodalReplayImage`, `VisionFeatures` und
    verschobene Spans.
  - Beim Wiederöffnen müssen gespeicherte Maße, tatsächlich dekodierte
    Maße, Digest und vollständige Markerfolge übereinstimmen; fehlende oder
    widersprüchliche Angaben verhindern die Wiederherstellung. Mehrere
    bebilderte Runden müssen sich vollständig wiederherstellen lassen.
- Doku: README, `OPENAI_SERVER.md`, `SYSTEM_DESIGN.md`,
  `RUNTIME_CONTROLS.md`.
- Tests:
  - Eine gewöhnliche Textfolgefrage nach einem Bild hat Cache-Treffer
    (cached > 0) und startet den Tower nicht erneut.
  - Cache-Identität: gleicher Bild-Hash an anderer Position, `[Bild, Text]`
    gegen `[Text, Bild]` in derselben Nachricht, vertauschte Bilder, gleiche
    Token-Zahl mit anderem Raster, geänderte Vorverarbeitung.
  - Verlauf: gespeicherte Maße, die nicht zum Raster oder zur Token-Zahl
    passen, verhindern die Wiederherstellung.
  - Fail-closed: fehlendes, ungültiges, fremdes, abgeschnittenes und
    gleichzeitig ersetztes Pack, fehlende oder beschädigte gespeicherte
    Bilder; Abbruch, Fehler, Austausch und Löschen des Packs.
  - Bildnachrichten mit und ohne Werkzeuge, gestreamt, unterbrochen, mit
    nachfolgenden textuellen Werkzeugergebnissen.

**Stand (21.12., umgesetzt, nach drei Codex-Reviews nachgebessert):**

- Laufzeit:
  - `ModelFamily.visionFeatureLayout` liefert für qwen36 `.qwen36`;
    `openVisionTower` öffnet `QwenVisionRuntime`. Damit gelten
    `supportsImageInput` und `hasVisionPack` für Qwen 3.6. Fehlermeldungen
    nennen die Familien über `ModelFamily.imageInputFamilyNames`.
  - `MultimodalReplayImage` trägt das Raster. `restore` prüft vor dem
    Kodieren (`checkReplaySpan`): Qwen verlangt ein Raster mit Seiten > 0 und
    H·W = Spanlänge, und der Span muss genau die Pad-Folge zwischen
    `<|vision_start|>` und `<|vision_end|>` sein. Andere Familien dürfen
    kein Raster mitbringen. Nach dem Kodieren (`checkReplayFeatures`) müssen
    Token-Zahl und Raster der Features zum Datensatz passen; der Digest
    bindet nur die Pixel, nicht ihre Form.
- CLI: `--image` und `image_file` laufen über den gemeinsamen Pfad
  `vision.encodeImage(at:)`. Die Chunk-Schätzung für `auto` rechnet für Qwen
  mit `QwenImagePreprocessor.geometry` (Token plus zwei Marker). Ein
  Textteil mit `path` und ein `image_file`-Teil mit `text` werden abgelehnt;
  vorher ging das Bild beziehungsweise der Text still verloren.
- Server:
  - `validate` nimmt `imagesReady` an. Bilder in Benutzernachrichten gelten
    für Gemma und Inkling wie bisher und für ChatML nur bei
    `vision == ready`; Bilder in Werkzeug- und Assistentennachrichten bleiben
    abgelehnt (HTTP 400 `unsupported_content`).
  - Bildidentität je Nachricht: `Bytes:Text-SHA-256:Bild-SHA-256`
    (`ServerImageIdentity`), also Länge und Hash der UTF-8-Bytes des
    Nachrichtentexts davor und der Bildinhalt. Damit unterscheiden sich
    `[Bild, Text]` und `[Text, Bild]`, ein verschobenes Bild und vertauschte
    Bilder; Byte-genau, weil Swift Strings kanonisch vergleicht („é“ gleich
    „e“ + U+0301). Raster und Vorverarbeitung
    sind durch die Bytes bestimmt (gleiche Bytes ergeben dasselbe Raster);
    ein Wechsel der Vorverarbeitung ändert die Laufzeitidentität und damit
    die Cache-Domäne.
  - Keine eigene Qwen-Logik im Cache: Textfolgefragen treffen über
    `matchTextContinuation`, neue Bilder laufen über `.renderThenResume`
    und `encodeMultimodalUserContinuation`, alles andere wird voll neu
    eingespielt. ChatML-Werkzeugfortsetzungen verfehlen den Cache mit
    `unsupportedContinuation`: ChatML endet auch nach einem Werkzeugaufruf
    mit `<|im_end|>`, der rohe Stoppgrund ist also Rundenende, nicht
    Werkzeugaufruf, und die Brücke wird gar nicht versucht.
  - Nach den Codex-Reviews:
    - `VisionPackWatch` vergleicht Ordner (Gerät, Inode) und Dateien (Name,
      Gerät, Inode, Größe, Änderungszeit) mit einer Aufnahme von *vor* dem
      Öffnen des Packs. Geprüft wird vor jeder Bildanfrage (auch bei einem
      Cache-Treffer), nach dem Kodieren sowie bei `/health` und
      `/v1/models`. Findet eine Prüfung das Pack gelöscht, ergibt das
      `missing`, abgeschnitten, ersetzt oder ergänzt `invalid`, beides bis
      zum Neustart; ein nur gerade nicht lesbarer Ordner lehnt allein diese Anfrage ab. Welche Dateien nicht
      zählen, entscheidet dieselbe Regel wie beim Öffnen
      (`isSidecarEntry`). Ein `VisionPackError` beim Kodieren wird
      `vision_unavailable` statt HTTP 500, ohne zweiten Versuch als voller
      Neuaufbau.
    - Die Dateizugriffe laufen nie auf der Event-Loop: Sie liest nur den
      zuletzt bekannten Zustand, die Prüfung liegt in `prepare` und
      `generate` oder auf einer eigenen Queue.
    - Bei ChatML prüft der Server reservierte Vision-Marker in allen
      Nachrichten und Werkzeugfeldern in `prepare`
      (`QwenMultimodalPromptRenderer.requireNoReservedMarker`), also vor dem
      Cache-Abgleich und vor dem Beginn eines Streams: Dieselbe Anfrage wird
      mit und ohne Cache-Treffer gleich und mit HTTP 400 abgelehnt.
    - Ein Inhaltsteil mit `text` und `image_url` zugleich wird abgelehnt,
      ebenso ein vom Body-Parser abgelegtes Bild, das kein `image_url`-Teil
      verwendet (für alle Familien).
- App:
  - `ConversationImageWriter` speichert für Qwen die Ausgabe von
    `QwenImagePreprocessor.preprocess(fileURL:)` (CPU-Kopie, bitgleich mit
    der GPU-Vorverarbeitung aus Phase 3) samt Maßen und Token-Zahl.
  - `ConversationDocument` ordnet die Familie über die Template-Identität
    zu, prüft die Markerfolge und leitet das Raster aus den Maßen ab
    (Vielfache von 32, H·W = Token). Ein Widerspruch ergibt
    `imageGridMismatch`; das Gespräch bleibt lesbar, lässt sich aber nicht
    fortsetzen. In einer Benutzerrunde mit Bildern müssen Marker und
    Bildzeilen genau zu den Datensätzen passen; jede andere Runde und das
    Grenz-Token dürfen keine vollständige Bildfolge (Start, Pads, Ende)
    enthalten, sonst `imageRecordMissing` (nach den Codex-Reviews: vorher
    konnte ein fehlender Datensatz ein Bild in die falsche Folge rücken oder
    die Runde als Text wiederherstellen). Einzelne Marker sind erlaubt: Das
    Modell kann sie unsichtbar erzeugen, und das Gespräch lief damit weiter.
    Eine Benutzerrunde ohne Datensätze darf aber keine 64 Bildzeilen
    (`minimumTokens`, das kleinste Bild) enthalten: Das ist eine Bildrunde,
    der Datensätze und ein Teil der Folge fehlen. Das Grenz-Token einer
    abgebrochenen Antwort steht am Anfang der nächsten Runde und zählt dort
    nicht mit; sonst machte ein dort erzeugter Marker die folgende Bildrunde
    unfortsetzbar.
    `restore` vergleicht die vollständigen Bildfolgen der ganzen Linie samt
    Grenz-Token mit den Datensätzen (`checkQwenImageRunsRecorded`), bevor
    das Pack angefragt wird.
  - Das Raster läuft als optionales `gridRows`/`gridColumns` durch
    `AppConversationReplayImage`, `DecodeReplayImage` (alte Nachrichten
    dekodieren mit nil) und `RealInferenceClient` bis
    `MultimodalReplayImage`. Eine halbe oder ungültige Angabe lehnt
    `RealInferenceClient` ab.
- Tests (neu): `QwenImageServerTests`, `QwenConversationDocumentTests`,
  `QwenReplayImageTests`, `VisionFamilyFlagsTests`,
  `CLIQwenImageEstimateTests`, `DecodeReplayImageGridTests`,
  `VisionPackWatchTests`, `QwenReservedMarkerCheckTests`, dazu
  `openVisionTowerOpensQwensTower` (fehlendes und leeres Pack schlagen fehl)
  in `QwenVisionRuntimeTests`; angepasst `ExistingModelSelectionTests`,
  `AppModelSelectionTests` und `AppVisionPackLayoutProbeTests` (Qwen nimmt
  Bilder erst mit installiertem Pack und unterstützter Hardware an).
- Echte Läufe (M3 Max 48 GB, macOS 26.7.3, Swift 6.4.4, Basis `8e4f1bf` mit
  den Änderungen dieser Phase, `--temperature 0`):
  - CLI, Zebra-Bild 512×512 (aus `/Library/User Pictures`): „The animal in
    this picture is a zebra.“, 282 Prompt-Token, Encode 0,80 s.
    Kopfrichtung „right“ stimmt; ein 512×256-Ausschnitt ebenso.
  - Server (`--max-context 8192`, `vision=ready`, `/v1/models` mit
    `["text","image"]`): Bild → „This is a zebra.“ (cached 0); Textfolgefrage
    cached 284 von 312, pp 0,44 s ohne Tower; neues Bild als Fortsetzung
    cached 313 von 597 („electric guitar“); Folgefrage nennt beide Dinge,
    cached 608 von 634. Gestreamt gleiche Antwort. Bild im Werkzeugergebnis:
    HTTP 400. Ein nach 11 s abgebrochener Stream wird als „cancelled by
    client“ beendet; die nächste Anfrage läuft normal (voller Prefill).
  - Server nach dem zweiten Codex-Review, mit einer Kopie des Packs, deren
    Nachweis auf ihren Ort umgeschrieben war (eine unveränderte Kopie lehnt
    der Server als `invalid` ab): Antworten und Cache-Treffer wie oben
    (284 von 312, 313 von 597). Markertext in einer gestreamten Anfrage:
    HTTP 400 vor dem Stream. Nach dem Entfernen des Packs im Betrieb:
    Folgefrage auf das Bild im Cache und neues Bild `vision_unavailable`,
    `/health` `missing`, `/v1/models` nur `text`; das zurückgelegte Pack
    bleibt bis zum Neustart aus, Textanfragen laufen weiter.
  - App (22.12., `285c3ef`, `Scripts/build_app.sh`, eigener Datenordner,
    Kontext 8K, 16 Slots, Standard-Sampling): Zebra-Bild 512×512 → „This is
    a zebra.“; Folgefrage „Right.“ (cached 284 von 312). Nach „New Chat“ und
    Wiederöffnen beschreibt die Antwort den Hintergrund richtig. Zwei Bilder
    in einer Runde (512×512 und 512×256, 256 und 128 Token) werden in
    Reihenfolge erkannt. Nach einem Neustart der App spielt sie alle drei
    Bilder wieder ein und nennt Farbe und f-förmige Schalllöcher der Gitarre
    (cached 801 von 846). Eine abgebrochene Antwort lässt ein Token übrig
    (`needsReplay`); nach dem Wiederöffnen beginnt die nächste Runde damit
    und antwortet.
  - Die Antwort auf „more animal or background?“ zum breiten Bild war dort
    falsch. Der Server gibt mit demselben Verlauf ohne Wiederherstellen
    dieselbe falsche Aussage; nach dem Prozentsatz gefragt, nennt er an jeder
    Bildposition 60–70 % und den richtigen Hintergrund. Das spricht für einen
    Schätzfehler des Modells und gegen einen Fehler beim Einspielen.
- Noch offen:
  - Eine Bildrunde direkt nach einer abgebrochenen Antwort ist nur im
    Dokumenttest geprüft, nicht in der laufenden App.
  - Austausch und Abschneiden des Packs sind nur an `VisionPackWatch` mit
    kleinen Testdateien geprüft, das Löschen im Betrieb auch am echten
    Server mit `on-demand`, nicht mit `keep-ready`. Ein Austausch genau
    zwischen Prüfung und Kodieren hat keinen automatischen Test. CLI und App
    verlassen sich auf die Prüfungen beim Öffnen des Packs.
  - Bildnachrichten gefolgt von textuellen Werkzeugergebnissen sind nur
    über den Cache-Fehlgriff (`unsupportedContinuation`, volle
    Neueinspielung) abgedeckt, nicht mit dem echten Modell.
  - Dass ein Cache-Treffer den Tower nicht erneut startet, zeigt der echte
    Serverlauf (0,44 s Prefill für 28 Token, kein Encode); ein
    automatischer Test mit zählendem Tower fehlt, weil die Server-Sitzung
    ein geladenes Modell braucht. Der Cache-Test prüft nur die
    Cache-Entscheidung.
  - Ein Qwen-Textverlauf mit einer *vollständigen* Bildfolge aus wörtlich
    getippten oder erzeugten Markern lässt sich nicht fortsetzen
    (fail-closed), ebenso einer mit 64 oder mehr wörtlich getippten
    `<|image_pad|>` in einer Nachricht; beides ist von einem Bild ohne
    Datensatz nicht zu unterscheiden.
  - Aus dem dritten Codex-Review, nicht geändert: Verschwindet das Pack
    während des Kodierens und liegt es vor der nächsten Prüfung unverändert
    wieder da, bleibt die Bildunterstützung an (die betroffene Anfrage wird
    abgelehnt, und das Pack wird beim Öffnen neu geprüft). Eine hängende
    Prüfung für `/health` oder `/v1/models` kann nach dem Herunterfahren
    enden; SwiftNIO meldet das als Fehler. Schon vor Phase 5 vorhanden:
    die frühe Kontextprüfung für Bilder ist eine Näherung.
  - Schon vor Phase 5 vorhanden, nach Phase 6 behoben:
    - Gemma und Inkling setzen einen Verlauf nicht mehr fort, wenn ein Bild
      keinen Datensatz hat. Bisher landeten dann die Pixel eines anderen
      Bilds in der Lücke, oder die Bild-Token liefen als Text mit. Geprüft
      wird gegen die gespeicherte Nachricht: Bildmarken, die sie nicht
      ausschreibt, stammen von einem Bild, auch wenn von der Bildfolge nur
      ein Rest da ist. Getippte Marken stören deshalb in keiner Menge, vom
      Modell erzeugte einzelne auch nicht. Bei Qwen lehnt die App eine
      vollständig getippte Bildfolge weiterhin ab.
    - Ein Bild-Datensatz muss zu einer ganzen, gerahmten Bildfolge seines
      Nutzerzugs gehören, wie bei Qwen schon zuvor. Steht einer doppelt
      anstelle eines anderen, wird der Verlauf abgelehnt (alle Familien).
      Zwei vertauschte Datensätze gleich großer Bilder sind weiterhin nicht
      zu erkennen: Die Reihenfolge steht nur in der Liste der Datensätze.
    - Brach die vorige Antwort an einem erzeugten Bild-Token ab, ließ sich
      ein Gemma- oder Inkling-Verlauf mit Bild danach nicht fortsetzen. Das
      Token zählt jetzt zur Antwort, auch in Verläufen aus der Zeit, bevor
      jede Antwort ihren Rest selbst speicherte: Dort gilt eine Bildmarke
      ganz am Anfang des nächsten Zugs als dieser Rest.
    - Die App nennt den Grund schon beim Öffnen des Verlaufs, behält ihn bei
      einem Kontextwechsel und prüft ihn vor dem Pack. Bisher stand dort „no
      replay record“, und erst nach dem Senden.
    - Scheitert das Pack erst beim Kodieren (Öffnen, Einblenden, bei Inkling
      auch fehlende oder falsch große Tensoren), antwortet der Server mit
      `vision_unavailable` statt HTTP 500 und schreibt den Grund ins Log;
      die CLI endet mit Code 4. Beim Streaming ist HTTP 200 dann schon
      gesendet, der Fehler kommt als Ereignis. Ein Gemma-Pack mit falschen
      Namen, Formen oder Typen wird schon beim Öffnen abgelehnt. Meldet das
      System beim Lesen oder Nachprüfen des Packs zu wenig Speicher oder
      Dateideskriptoren (`ENOMEM`, `EMFILE`, `ENFILE`), bleibt das ein
      Serverfehler.
    - Scheitert bei einer Folgefrage mit neuem Bild der Tower, die GPU oder
      der Speicher, meldet der Server das, statt den ganzen Verlauf samt
      allen Bildern noch einmal zu rechnen.
    - App, ohne Bezug zu Bildern: Wird das Senden in einem gespeicherten
      Chat abgelehnt, fehlt im geladenen Chat nicht mehr der letzte
      Austausch. Kopieren aus einem gespeicherten Chat nimmt nicht mehr den
      letzten Austausch des geladenen mit.
    - Mit laufendem Modell geprüft (22.12., `1d88fca`, M3 Max 48 GB,
      macOS 26.7.3): Server und App mit allen drei Bildmodellen, CLI mit
      Gemma und Qwen, Pack-Fehler an einer Kopie des Packs.
      Bild-Chats aus der App setzen fort, auch mit getippten Bildmarken;
      Kopien ohne Datensatz oder ohne Anfangsmarke sind gesperrt. Mit
      ausgeschöpften Dateideskriptoren kommt HTTP 500, das nächste Bild
      geht wieder. Dabei fiel auf, dass nach einem abgelehnten Senden im
      geladenen Chat zwar die Frage wieder dastand, nicht aber die Antwort;
      das ist behoben. Kopieren ist nur durch Tests geprüft.
    - `--score-tokens` lehnt `--image` ab, statt es zu ignorieren.

### Phase 6 – Validierung und Messung

- Echte Bilder (die Testbilder der Inkling-Läufe, dazu Text im Bild):
  Beschreibung, zwei Bilder im Vergleich, Folgefrage mit Cache-Treffer,
  Wiederöffnen eines Verlaufs in der App.
- Tower-Zeit und Speicherspitze je Bildgröße, Größe des Packs, Footprint
  mit und ohne Bild, zusätzlicher Experten-I/O durch geteilte Chunks.
- Ganze Testsuite; Gemma und Inkling mit Bild unverändert, Qwen 3.6 mit
  Text unverändert.

**Stand (22.12., gemessen):** M3 Max 48 GB, macOS 26.7.3, Swift 6.4.4,
Release-Build von `73a6651` (Quellcode wie `285c3ef`), Qwen 3.6, 16 Slots,
Kontext 4096 (Qualität 8192), `--temperature 0`.

- **Bilder (Server):**
  - Tabelle 900×640 als Markdown, dazu Datum, Kennung und eine Zeile in
    18 px: fehlerfrei. Folgefrage richtig, cached 749 von 782.
  - Bildschirmfoto 1280×800 mit Code in 18 px und Statuszeile in 13 px:
    Zeichen für Zeichen richtig, nur eine Leerzeile fehlt.
  - Balkendiagramm: Farben, Jahre und Reihenfolge richtig.
  - Eule und Cello im Vergleich, Folgefrage (cached 628 von 659), drittes
    Bild als Fortsetzung (670 von 953), Aufzählung aller drei (972 von 999):
    richtig.
  - `natural-square.png` und `natural-panorama.jpg` (Marsoberfläche):
    Struktur und Farbe stimmen, das Motiv wird für getrockneten Schlamm
    beziehungsweise behauenen Stein gehalten. Inkling nennt beim ersten Bild
    den Mars.
  - Wiederöffnen in der App: siehe Phase 5.
- **Zeit** (Netzbetrieb, frischer Prozess, ein Vorlauf, dann drei
  Durchgänge; Spanne):

  | Bild | Bild-Token | Encode | Prefill (Token) | Decode |
  | --- | --- | --- | --- | --- |
  | 256×256 | 64 | 0,17–0,52 s | 7,3–7,7 s (82) | 32,6–33,5 tok/s |
  | 512×512 | 256 | 0,49 s | 8,4–8,8 s (274) | 33,2–33,9 tok/s |
  | 768×768 | 576 | 1,52 s | 10,2–10,5 s (594) | 33,4–33,8 tok/s |
  | 1024×1024 | 1.024 | 4,00–4,07 s | 13,1–13,3 s (1.042) | 32,8–33,7 tok/s |
  | 4000×3000 | 972 | 3,90–3,92 s | 12,8–14,5 s (990) | 32,0–32,9 tok/s |
  | nur Text | – | – | 12,5–12,6 s (1.032) | 31,7–32,3 tok/s |

  Der erste Prefill eines Prozesses enthält rund 7 s, die nicht von der
  Token-Zahl abhängen. Der Tower wächst wie in Risiko 9 erwartet stärker als
  linear. Bei 1.024 Token braucht er knapp ein Drittel der Prefill-Zeit;
  ohne die 7 s, also in einem laufenden Prozess, wären es rund zwei Drittel
  (abgeleitet, nicht eigens gemessen).
- **Speicherspitze** (`/usr/bin/time -l`, je ein Lauf, Akkubetrieb,
  Messbuild): nur Text 1.674–1.676 MiB Footprint; mit Bild 1.678 (64 Token),
  1.681 (256), 1.704 (576), 1.702 (1.024) und 1.790 MiB (12 Megapixel).
  `keep-ready` ändert die Spitze bei einem Bild nicht (1.700 MiB). Das Pack
  (855 MiB auf der Platte) ist eingeblendet und zählt nicht zum Footprint;
  auf 8 GB RAM ist das nicht gemessen.
- **Experten-I/O** (Messbuild mit Zähler in einer Quellkopie; gelesene
  Bytes im Prefill, Bild-Prompt 1.042 Token gegen Text 1.032 Token):

  | Chunk | mit Bild | nur Text | Mehr |
  | --- | --- | --- | --- |
  | 64 | 152,3 GB | 109,6 GB | 39 % |
  | 128 (Vorgabe) | 94,8 GB | 69,0 GB | 37 % |
  | 256 | 56,5 GB | 42,1 GB | 34 % |

  Bilder erzeugen keine zusätzlichen Chunks, weil der Prefill sie teilen
  darf. Das Mehr entsteht durch den Inhalt: Bild-Token verteilen sich auf
  mehr Experten. Die Bytes sind `pread`-Aufrufe; auf diesem Mac kommen sie
  überwiegend aus dem Seitencache, auf 8 GB eher von der SSD.
- **Unverändert gegenüber `a83b04d`** (vor Phase 0, eigener Build): Gemma
  mit Bild (134 Token) und Inkling mit Bild (160 Token) geben denselben Text
  aus; Qwen 3.6 mit Text ebenso (200 Token), und seine Logits über
  280 Token sind bitgleich.
- **End-to-End-Referenz** (Abschnitt 6, Punkt 3): Vergleich mit `mlx-vlm`
  0.8.5 (`mlx` 0.32.5, `transformers` 5.27.1, `torch` 2.15.0) und dem
  vollständigen `mlx-community/Qwen3.6-35B-A3B-4bit`, Revision `38740b8`,
  Prüfsummen geprüft.
  - **Weg:** Die Referenz antwortet greedy (100–128 Token), danach bewerten
    beide Seiten dieselben Token. `--score-tokens` nimmt keine Bilder an;
    unsere Logits stammen deshalb aus einem Messbuild von `3a15c0f` mit
    demselben Prefill- und Decode-Weg. Acht Fälle: fünf mit einem Bild,
    Eule/Violine im Vergleich, ein Verlauf mit zwei Bildern, einmal nur Text.
  - **Prompt:** Token-IDs in allen acht Fällen gleich.
  - **Logits** (996 Antwort-Positionen, KL in Nat gegen die Referenz in
    FP32):

    | Pfad | KL Mittel | KL Median | KL p99 | Top-1 |
    | --- | --- | --- | --- | --- |
    | TurboFieldfare | 0,0022 | 0,00002 | 0,032 | 98,59 % |
    | `mlx-vlm` BF16 | 0,0033 | 0,00006 | 0,044 | 98,69 % |

    Mit Bild ist die Abweichung größer als im Textfall (0,0003), bei
    `mlx-vlm` BF16 ebenso (0,0015). Eule/Violine und der Verlauf lagen als
    JPEG bei 0,0057 und 0,0039, mit denselben Pixeln als PNG bei 0,0015 und
    0,0013: Der Rest ist der JPEG-Dekoder.
  - **Gegenprobe:** Gegen absichtlich falsche Referenzen steigt die KL über
    die sieben Bildfälle (868 Positionen, JPEG-Paare als PNG) von 0,0015 auf
    0,0041 (Höhe und Breite vertauscht), 0,0047 (Δ in der Antwort fehlt) und
    0,0082 (reine Textpositionen). In jedem einzelnen Fall liegt unser
    Runner der richtigen Variante am nächsten.
  - Auch die Referenz erkennt die beiden Marsbilder nicht. Das ist also eine
    Grenze des Modells, kein Fehler im Bildweg.
  - Nicht verglichen: die Logits innerhalb des Prompts und Bilder über
    1.024 Token, die die Referenz weniger stark verkleinert.
- **Testsuite** (`Scripts/test.sh`, in drei Teilen nebeneinander, nur einer
  mit Modell): Kern 873, App 665, Server 208, Repack 164, Decode-Service 48,
  Format 39 und 3 grün. In MacPresentation (408) scheitern wie bisher nur
  die drei von der Systemsprache abhängigen Tests.
- **Noch offen:** eine Messung mit Bild auf einem Mac mit 8 GB RAM
  (mindestens M2).

## 4. Risiken

1. **Δ über alle Fortsetzungswege:** Server-Cache, App, Wiedereinspielen,
   Grenz-Token, Abbruch. Ein falsches Δ verschiebt den Text nach einem Bild
   und die Positionen späterer Bilder; die Antworten bleiben plausibel,
   werden aber schlechter. Gegenmittel: Tests gegen `get_rope_index` für
   jeden Fortsetzungsweg.
2. **Abweichungen von Inkling im Tower:** RoPE-Paarung, Achsenfolge, CLS,
   Residual, ε, GELU-Variante, Pixel in FP32. Wer Inkling-Kernels nur umparametrisiert,
   bekommt still falsche Features. Gegenmittel: eigene Kernels, Toy-Tower
   und eingebaute Fehler im Test.
3. **Cache bei Folgefragen:** Ohne passende ChatML-Fortsetzung erfordern
   gewöhnliche Folgefragen nach einem Bild häufig einen vollständigen
   Prefill samt Tower. Umgekehrt darf eine zu großzügige Prüfung kein KV
   wiederverwenden, dessen Bildlage, Raster oder Vorverarbeitung nicht
   passt.
4. **Raster und Fehlerzustand:** Das Raster muss auf jedem Weg bis zum
   Runner ankommen. Ein abgebrochener Chunk darf keinen unbemerkt
   veränderten GDN-Zustand hinterlassen.
5. **Fensterreihenfolge und Conv3d-Layout:** Vertauschungen können trotz
   korrekter Tensorformen unbemerkt bleiben. Gegenmittel: Referenz für Patch-Tensor und Faltung.
6. **Referenz:** Die Goldens hängen an Transformers 5.24.1 und PyTorch
   2.15.0 auf der CPU; andere Versionen oder Plattformen können in den
   letzten Bits abweichen. Exakt verglichen werden deshalb nur Token,
   Positionen, Zielgrößen, Raster, Token-Zahlen, Normierung und
   Patch-Reihenfolge, alles andere mit Toleranzen.
7. **Toleranzen:** Die Tower-Grenzen wurden in Phase 0 für Qwen auf der CPU
   kalibriert und werden in Phase 2 auf Metal überprüft.
8. **Feature-Speicher im Verlauf:** 1.024 Bild-Token in FP32 sind 8 MiB je
   Bild, 32 im Speicher gehaltene Bilder also 256 MiB, vor Scratch, KV und
   GDN-Zustand.
9. **Tower-Kosten großer Bilder:** Von 1.024 auf 16.384 Bild-Token steigen
   die Patches um das 16-Fache, die Attention-Paare um rund das 256-Fache.
   Deshalb gilt eine feste Grenze von 1.024 Bild-Token (Abschnitt 6).
10. **Experten-I/O:** zusätzliche Chunks können geroutete Experten erneut
    lesen.
11. **Speicherbedarf auf Geräten mit 8 GB RAM:** Pack rund 852 MiB plus
    Arbeitspuffer; nur auf dem M3 Max über die Speicherspitze abschätzbar.

## 5. Aufwand und Reihenfolge

| Phase | Aufwand | Hängt ab von |
| --- | --- | --- |
| 0 Referenzumgebung und Referenzwerte | mittel | – |
| 1 Bild-Pack | mittel bis groß | 0 |
| 2 Encoder | groß | 0; Einbindung als `VisionTower` zusätzlich 1 und 3 |
| 3 Vorverarbeitung und Prompt | mittel bis groß | 0 |
| 4 Runner: Features und MRoPE | groß | 0 und 3 (Schnittstelle) |
| 5 CLI, Server, App | groß | 1, 2, 4 |
| 6 Validierung | mittel bis groß | 5 |

Phasen 1, 2 und 3 können nach Phase 0 nebeneinander laufen; Phase 4 kann mit
synthetischen Features beginnen, sobald die Schnittstelle aus Phase 3 steht.
Ein erster echter Bildtest braucht die Phasen 1 bis 4 zusammen; das ist der
sinnvolle Punkt für ein Review. Der Aufwand dürfte höher sein als bei der
Inkling-Bildintegration ohne Upstream-Merge: Der Encoder braucht eigene
Kernels; MRoPE, Feature-Übergabe, ChatML-Fortsetzung und der
Rastertransport kommen neu hinzu.

## 6. Entscheidungen vom 16.12.

1. **Grenze pro Bild:** 1.024 Bild-Token (rund 1 Megapixel), fest, nicht
   einstellbar.
2. **Downloads für Phase 0:** freigegeben sind die Tower-Tensoren der
   festgelegten Revision (rund 852 MiB, nur `vision_tower.*`) und eine eigene
   Referenzumgebung mit gepinnten Versionen von Transformers, PyTorch und
   torchvision, getrennt von `scratch/mlx-lm-venv`.
3. **End-to-End-Referenz:** Ob `mlx-vlm` `qwen3_5_moe` mit Bildern
   unterstützt, wird zuerst ohne Installation geprüft. Das Ergebnis wird vor
   Phase 6 vorgelegt; erst dann fällt die Entscheidung über eine
   Installation. Bis dahin genügen Tower-Referenz und Hybridmodell.
   Am 22.12. freigegeben und durchgeführt; Ergebnis unter Phase 6.
4. **Branch:** lokaler Branch `qwen36-vision`, abgezweigt von
   `inkling2-vision`; Push in den eigenen Fork nur auf Ansage.

## 7. Danach: Qwen4

Umgesetzt am 2026-12-22, siehe [QWEN4_VISION_PLAN.md](QWEN4_VISION_PLAN.md).
Der Abschnitt unten ist der Stand davor. In einem Punkt trifft er nicht zu: Die
Patch-Einbettung liegt in der MLX-Konvertierung von Qwen4 in anderer
Elementreihenfolge vor.

Lokal geprüft: Die numerischen Tower-Parameter und die MRoPE-Konfiguration
(Theta, Abschnitte, Rotationsanteil) von `Qwen/Qwen4-35B-A3B` stimmen mit
Qwen 3.6 überein; nur `model_type` der `vision_config` weicht ab. Encoder,
Vorverarbeitung und MRoPE-Kern lassen sich voraussichtlich übernehmen.

- **Referenz:** Transformers 5.24.1 enthält unter `qwen4_exp` bereits einen
  Vision-Tower, die Bildintegration, `get_rope_index` und den QSA-Indexer.
  Das Originalmodell verwendet `qwen4_moe`; vor der Übernahme ist zu prüfen,
  wo dessen Implementierung von `qwen4_exp` abweicht.
- **Quelle:** Das installierte Textmodell stammt aus
  `mlx-community/Qwen4-35B-A3B-4bit-text` und hat keinen Tower (die
  Bild-IDs und `language_model_only: false` stehen trotzdem in der
  Konfiguration). Das multimodale `mlx-community/Qwen4-35B-A3B-4bit` ist im
  Modellverzeichnis aufgeführt. Vor der Freigabe werden seine Revision, der
  Index, die Tower-Gewichte und die Vorverarbeitung geprüft. Ob beide
  Repositories dieselbe Textkonvertierung enthalten, ist offen. Die
  Kompatibilität wird für ein ausdrücklich freigegebenes Paar aus Text- und
  Vision-Revision nachgewiesen und im Manifest gebunden; ein neues
  Wire-Format ist dafür nicht zwingend nötig.
- **Runner:** MRoPE in `Qwen4ForwardRunner`. Laut lokaler Referenz:
  - PLE hasht die ursprünglichen Token-IDs einschließlich der
    Bild-Platzhalter.
  - Der QSA-Indexer dreht die Queries mit ihren Positionen und die
    zusammengefassten Keys mit der Position des ersten Tokens der Gruppe.
    Ein skalares Δ genügt nicht, wenn ein Gruppenanfang in einem Bild liegt.
  - Zu klären ist die Übernahme dieser Regeln in den Swift-Runner, über
    Bild-, Chunk- und Snapshot-Grenzen hinweg, und das Zusammenspiel des
    Prompt-Snapshots mit Bildern und Δ.

Das wird ein eigener Plan, sobald Qwen 3.6 mit Bildern läuft; sein Umfang
hängt von den offenen Quellfragen ab.
