# Plan: Bildeingabe für Qwen 3.6 (und danach Qwen4)

Stand: 2026-12-16 · Basis: Branch `inkling2-vision` (`2fe5b6e`). Entwurf,
nichts davon ist umgesetzt; nach zwei Codex-Reviews überarbeitet.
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
- Der Index enthält keine Skalen oder Quantisierungsparameter für den Tower.
  Phase 0 bestätigt anhand des Safetensors-Headers, ob die Gewichte
  unquantisiert sind und welchen Datentyp sie haben.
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
   Bitgleich ist das nicht (BF16-Rundung, Summationsreihenfolge). Der
   Patch-Vektor ist in der Referenz nach Kanal, Zeit, Zeile, Spalte
   geordnet; Inklings Patchbildung liefert Zeile, Spalte, Kanal. Das
   tatsächliche Achsenlayout des MLX-Gewichts lässt sich aus dem Index nicht
   ablesen und wird in Phase 0 geklärt.
2. **Position:** Die 48×48-Tabelle wird bilinear auf das Patch-Raster des
   Bildes gebracht, mit `align_corners=True` (Inkling: Halbpixel-Mitten),
   und addiert. Kein CLS-Token.
3. **27 Blöcke** mit Pre-LayerNorm, nicht-kausaler Attention je Bild,
   axialer 2D-RoPE und MLP mit GELU (tanh-Näherung); Residual ohne
   gelernte Skalierung.
   - RoPE über die ganze Kopfgröße nach NeoX-Art: Dimension *i* bildet mit
     *i*+36 ein Paar. Die ersten 18 Paare drehen mit der Zeile, die übrigen
     18 mit der Spalte (gleiche Frequenzen). Die Koordinaten beginnen bei
     null.
4. **Merger:** LayerNorm (vor dem Zusammenfassen, Breite 1.152), dann je
   2×2-Block 4.608 → 4.608 mit exakter GELU (erf) → 2.048.

Alle LayerNorms im Tower und im Merger verwenden ε = 10⁻⁶ (Inkling: 10⁻⁵).
Die Tower-RoPE nutzt laut Referenz θ = 10.000, die Attention skaliert mit
1/√72. Alle linearen Projektionen, auch beide im Merger, haben einen Bias.

Die Patches stehen in der Reihenfolge der 2×2-Fenster, nicht zeilenweise;
das bestimmt der Prozessor. Die zeitliche Verdopplung ändert nur den
inneren Aufbau eines Patch-Vektors, nicht die Reihenfolge der Blöcke.

### 2.3 Vorverarbeitung

`Qwen2VLImageProcessorFast` mit `smart_resize`:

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
- Transparenz wird auf Weiß gelegt (Inkling: Schachbrett).
- Bikubische Skalierung mit Antialiasing, dann `(x/255 − 0,5) / 0,5` je
  Kanal.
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
  fehlen aber die Bild-Spezialtoken.
- `<|image_pad|>` wird auf die Zahl der Bild-Token erweitert; deren Zeilen
  ersetzt der Merger-Ausgang. Ein Bild kostet H×W + 2 Token Kontext (Raster
  nach dem Zusammenfassen plus die beiden Marker): 256×256 → 66,
  512×512 → 258, 1024×1024 → 1.026.
- Der Swift-Renderer lehnt multimodales ChatML heute ab, und
  `resolveChatMLTokens` prüft die Bildmarker nicht.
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
    Bilder übernehmen. `GFTokenizer.encodeMultimodalUserContinuation` lehnt
    ChatML aber ab, und `encodeToolResultContinuation` gibt es nur für
    Gemma.
  - Der Cache-Eintrag trennt den zusammengefügten Text von der Liste der
    Bild-Hashes (`OpenAIModels`, `ServerPromptCache`). Die Lage eines Bildes
    innerhalb einer Nachricht geht dabei verloren: `[Bild, Text]` und
    `[Text, Bild]` können als gleich gelten. Raster und Vorverarbeitung
    fehlen im Eintrag.
- Raster im Verlauf und beim Wiedereinspielen: `ConversationImageRecord`
  speichert Breite und Höhe, `ConversationDocument` reicht sie aber nicht an
  `AppConversationReplayImage` weiter. Auch `DecodeReplayImage`,
  `MultimodalReplayImage` und `VisionFeatures` tragen kein Raster, und
  `MultimodalPrefillInput.prepending` und `.suffix` sowie
  `MultimodalConversation` bauen Spans neu auf. Der RGB-Digest bindet nur
  die Pixel, nicht die Maße.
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
  (`matchImagePrefix`). Ein Span trägt heute Bereich und Features, aber
  kein Raster.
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
- Fest auf zwei Familien verdrahtet und für Qwen zu erweitern:
  - Pack und Installation: `GTurboVisionFormatV1` (Artefaktarten),
    `VisionCompanionKind`, `RepackPlanner` (erwartete Tensoren),
    `VisionPackWriter` und `RemoteVisionPackInstaller`
    (Prozessor-Metadaten), `AppModelInstallDescriptor` (gibt für Qwen `nil`
    zurück). `RepackVisionPackInstallerClient` und
    `ExistingModelSelection` delegieren die Familienwahl schon weitgehend;
    dort sind Integration und Meldungen zu prüfen.
  - Laufzeit: `VisionTower` (Öffnen, Fähigkeit, Feature-Layout),
    `VisionRuntime` (Breite, Elementgröße, Bildgrenze),
    `MultimodalPrompt.render` und `.placeholder`,
    `GFTokenizer.encodeMultimodalUserContinuation`.
  - Server: `OpenAIModels` lässt `image_url` nur für Gemma und Inkling zu,
    unabhängig davon, ob ein Tower geladen ist.
  - CLI: `Run.swift` (Zulassung, automatische Chunk-Wahl).
  - App-Verlauf: `ConversationImageWriter` und `ConversationDocument`
    (beide fallen heute auf Gemma zurück; Platzhalter-ID für Qwen 248056).
  - Bild-Token-Zählung in CLI, Server und App (`VisionImageTokenBudget`).
- `TorchBicubicResize` und die Bildquellen aus der Inkling-Vorverarbeitung.
- Referenzcode für Tower, Prozessor und `get_rope_index` in Transformers
  5.24.1. Ausführbar ist er lokal nicht: Die Umgebung hat weder PyTorch noch
  torchvision noch `mlx-vlm`.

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
  Patch-Layout umordnen, Rundung auf BF16 gegen die ungefaltete Referenz
  vermessen.
- `QwenVisionEncoder` (`Runtime/Vision/Qwen`): Ausgang FP32 mit Breite 2.048,
  eine Zeile je 2×2-Block.
- `QwenVisionRuntime` implementiert `VisionTower` vollständig: Planung,
  gespeicherte Bilder, Vorladen und Freigabe. Die Lease umfasst die gesamte
  Nutzung des Packs. Bei `.onDemand` wird nach Abschluss laufender
  GPU-Arbeit und vor dem Tower der Experten-Cache freigegeben; nach dem
  Encode werden Tower-Mappings und gefaltete Gewichte freigegeben, auch im
  Fehlerfall. `.keepReady` behält sie bis zur ausdrücklichen Freigabe.
- Die vollständige Einbindung als `VisionTower` braucht Pack (Phase 1) und
  Vorverarbeitung (Phase 3); der Encoder selbst entsteht parallel dazu.
- Tests: jeder neue Kernel gegen Double, der Toy-Tower gegen die
  Referenzwerte. Gezielt eingebaute Fehler (Zeile und Spalte vertauscht,
  benachbarte statt *i*/*i*+36-Paare, Start bei eins, falsches ε, falsche
  Interpolation, Fensterreihenfolge) müssen die Tests fehlschlagen lassen.
  Der echte
  Tower gegen die Referenz aus Phase 0 mit den kalibrierten Toleranzen
  (rel. RMS, min. Kosinus, max. Zeilenfehler).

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
- Beide ChatML-Test-Tokenizer um die Bild-Spezialtoken ergänzen.
- Bild-Token dürfen nie den Antwort-Parser erreichen; der strukturierte
  Decoder setzt seinen Anfangskanal wie heute aus dem Generierungssuffix.
- Kontext: pro Bild H×W + 2 Token, gezählt über die vollständige
  expandierte Tokenfolge samt ChatML-Rahmen und belegtem Kontext. CLI,
  Server und App nutzen dieselbe Qwen-Geometrie; bestehende Grenzen für
  Dateigröße, Bildmaße, Anhänge und Antwortreserve bleiben.
- Tests: Zielgrößen und Patch-Tensor gegen Phase 0 (alle Sonderfälle).
  Erster Turn, Fortsetzung und Werkzeug-Template erhalten getrennte
  Referenztests, jeweils mit einem und zwei Bildern; dazu literal
  eingegebene Bildmarker, die abgelehnt werden.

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
    verschiedenem Raster.
  - Mehrere Chunk-Größen gegen den ungeteilten Referenzlauf des
    Hybridmodells aus Phase 0, mit definierten Toleranzen: Chunk-Grenze
    mitten im Bild, Bildanfang und Bildende innerhalb eines Chunks, danach
    Text-Decode. Ein tokenweiser Vergleich mit Bild bräuchte
    Embedding-Override und 3D-Positionen im Decode und ist nicht vorgesehen.
  - Ein Fehler, eingebaut nach dem ersten GDN-Update und vor dem ersten
    Chunk-Commit, führt zu Reset und Wiedereinspielen, nicht zu einer
    Fortsetzung auf dem beschädigten Zustand.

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

### Phase 6 – Validierung und Messung

- Echte Bilder (die Testbilder der Inkling-Läufe, dazu Text im Bild):
  Beschreibung, zwei Bilder im Vergleich, Folgefrage mit Cache-Treffer,
  Wiederöffnen eines Verlaufs in der App.
- Tower-Zeit und Speicherspitze je Bildgröße, Größe des Packs, Footprint
  mit und ohne Bild, zusätzlicher Experten-I/O durch geteilte Chunks.
- Ganze Testsuite; Gemma und Inkling mit Bild unverändert, Qwen 3.6 mit
  Text unverändert.

## 4. Risiken

1. **Δ über alle Fortsetzungswege:** Server-Cache, App, Wiedereinspielen,
   Grenz-Token, Abbruch. Ein falsches Δ verschiebt den Text nach einem Bild
   und die Positionen späterer Bilder; die Antworten bleiben plausibel,
   werden aber schlechter. Gegenmittel: Tests gegen `get_rope_index` für
   jeden Fortsetzungsweg.
2. **Abweichungen von Inkling im Tower:** RoPE-Paarung, Achsenfolge,
   Startkoordinate, CLS, Residual. Wer Inkling-Kernels nur umparametrisiert,
   bekommt still falsche Features. Gegenmittel: eigene Kernels, Toy-Tower
   und eingebaute Fehler im Test.
3. **Cache bei Folgefragen:** Ohne passende ChatML-Fortsetzung erfordern
   gewöhnliche Folgefragen nach einem Bild häufig einen vollständigen
   Prefill samt Tower. Umgekehrt darf eine zu großzügige Prüfung kein KV
   wiederverwenden, dessen Bildlage, Raster oder Vorverarbeitung nicht
   passt.
4. **Raster und Fehlerzustand:** Das Raster muss auf jedem Weg bis zum
   Runner ankommen, und ein halb gerechneter Chunk darf den GDN-Zustand
   nicht unbemerkt hinterlassen.
5. **Fensterreihenfolge und Conv3d-Layout:** Vertauschungen bleiben im Tower
   unbemerkt. Gegenmittel: Referenz für Patch-Tensor und Faltung.
6. **Referenz:** PyTorch und torchvision fehlen lokal; ohne die neue
   Umgebung gibt es keine ausführbare Referenz.
7. **Toleranzen:** von Inkling übernommene Grenzen passen nicht
   zwangsläufig; sie werden für Qwen kalibriert.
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
4. **Branch:** lokaler Branch `qwen36-vision`, abgezweigt von
   `inkling2-vision`; Push in den eigenen Fork nur auf Ansage.

## 7. Danach: Qwen4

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
