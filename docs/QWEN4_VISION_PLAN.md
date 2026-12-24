# Bildeingabe für Qwen4

Stand: 2026-12-24 · Basis: Branch `qwen36-vision` (`c79ceb8`). Umgesetzt;
offene Punkte in Abschnitt 5. Folgt auf
[QWEN36_VISION_PLAN.md](QWEN36_VISION_PLAN.md), Abschnitt 7.

## 1. Entscheidungen

| Thema | Entscheidung |
| --- | --- |
| Textmodell | Unverändert `mlx-community/Qwen4-35B-A3B-4bit-text`, `a273992c…`; keine Neuinstallation |
| Tower | `mlx-community/Qwen4-35B-A3B-4bit`, Revision `8f55c0174eea7d6ee46ccaefdc1b59b219800209`, Index-SHA-256 `4bad7e89…712d` |
| Pack | Eigene Art `qwen4_vision_companion`, 333 BF16-Tensoren, 896.600.320 Byte Gewichte, neben dem Textmodell als `qwen4.vision.gturbo` |
| Bildgrenze | Wie Qwen 3.6: höchstens 1.024 Token je Bild |
| Thinking | Wie im Textbetrieb, alle vier Stufen |
| Referenz | Transformers 5.24.1, `qwen4_exp` |

## 2. Befunde

- **Zwei Repositories, ein Textmodell.** Die Texttensoren haben in beiden
  dieselben Namen und Formen, die `text_config` ist gleich, und 48 von 48
  stichprobenartig verglichenen Byte-Bereichen stimmen überein. Ein Vergleich
  aller Textgewichte fand nicht statt.
- **`qwen4_moe` und `qwen4_exp`:** Vision- und Positionscode stimmen im
  Verhalten überein. Beide entsprechen `qwen3_5_moe`.
- **Patch-Einbettung in anderer Reihenfolge.** Die Konvertierung speichert
  `patch_embed.proj.weight` als `[1152, 1536]`, Qwen 3.6 als
  `[1152, 2, 16, 16, 3]`. Beide sind gleich groß. Die Reihenfolge ist
  (C, T, y, x): So gelesen sind die Filter in y und x glatt und in beiden
  Einzelbildern fast gleich, und der Kosinus zum Gewicht von Qwen 3.6 beträgt
  0,98 (nächstbeste Reihenfolge 0,79). Als (T, y, x, C) gelesen liefe jedes
  Bild ohne Fehlermeldung durch, mit falschen Features. Deshalb gehört die
  Reihenfolge zu `QwenVisionConfig`, und die Form steht im Layout-Hash.
- **Positionen.** Q und K der Attention und die Queries des Indexers drehen
  mit der (t, h, w)-Position ihrer Zeile, ein Block-Key mit der des ersten
  Tokens im Block. Der n-Gramm-Hash sieht die IDs der Bild-Platzhalter.

## 3. Umsetzung

- **Format und Installer:** `GTurboQwenVisionPinsV1` und
  `QwenVisionPackIdentity` haben je eine Ausprägung für `qwen36` und `qwen4`.
  Die Quelle des Towers darf von der des Textmodells abweichen; das Pack ist
  über den Hash des Textmanifests an das Textmodell gebunden. Kein Pack passt
  zum jeweils anderen Modell.
- **Encoder:** unverändert bis auf das Falten der Patch-Gewichte. Gewichte nennen
  ihre Reihenfolge; ein Encoder für die andere lehnt sie ab.
- **Runner:** `Qwen4ForwardRunner.prefillMultimodal`. Bilder dürfen über
  Chunk-Grenzen gehen. Der Versatz Δ gehört zum Prompt-Snapshot. Ein Abbruch
  oder Fehler zwischen zwei Chunks eines Bildes sperrt den Runner bis
  `reset()`; ungültige Token werden vor dem ersten Chunk abgelehnt. Der Chat
  der App erkennt einen gesperrten Runner auch dann, wenn sich dessen Position
  nicht geändert hat, und spielt das Gespräch neu ein.
- **Prompt:** `Qwen4ChatTemplate` schreibt die Marker als Gerüst. Markertext in
  Nachrichten bleibt Text und wird nicht abgelehnt.
- **CLI, Server, App:** Bilder sind frei, sobald das Pack geöffnet ist. Der
  Server setzt wie bei Inkling auf dem Prompt-Snapshot auf und vergleicht die
  Bilder davor über ihren Inhalts-Hash.
- **Länge vorab:** `MultimodalPrompt.tokenCount` liefert für alle Modelle die
  genaue Promptlänge aus den Bildmaßen. Server und CLI lehnen damit zu lange
  Bildprompts ab, bevor ein Bild kodiert wird.
  Ist bei Gemma oder Qwen 3.6 die Fortsetzung aus dem Cache länger als der neu
  gerenderte Prompt und passt nicht mehr, rechnet der Server neu.

## 4. Validierung

Apple M3 Max mit 48 GB, macOS 26.7.3, Swift 6.4.4, Arbeitsstand über `c79ceb8`.

**Encoder** gegen Transformers (float32), Pack-Gewichte, Ausgang des Mergers.
Grenzen wie bei Qwen 3.6: 0,025 / 0,95 / 0,46.

| Ausschnitt | Token | rel. RMS | kleinster Zeilenkosinus | größte rel. Zeilenabweichung |
| --- | --- | --- | --- | --- |
| 224×224 | 64 | 0,0078 | 0,99921 | 0,047 |
| 640×480 | 300 | 0,0087 | 0,99918 | 0,069 |

**Runner** auf dem Toy-Modell gegen die CPU-Referenz: Prefill in Chunks von 1,
16 und 128, Decode, Fortsetzung mit Bild und mit Text, Snapshot, Abbruch. Die
Abweichung beträgt höchstens 0,0007 des größten Logits (Testgrenze 0,002). Ist
die Auswahlgrenze des Indexers so knapp, dass Rundung über einen Block
entscheidet, sind es bis zu 0,005 (Testgrenze 0,01). Falsche Positionen, ein
anderes Raster, ein anderes Bild und andere Platzhalter-IDs überschreiten die
Grenze in der Referenz jeweils um mehr als das Doppelte.

**Prompts:** drei Gespräche mit Bildern, gerendert von Transformers aus dem
festgelegten Template, stimmen zeichengenau.

**Echtes Modell** (greedy, 16 Slots, je ein Lauf, keine Leistungsmessung):

- CLI, ein Bild (Kreis, Quadrat, Text „ZEBRA 4827“), Thinking aus: Formen,
  Farben, Lage und Text richtig. 643 Token Prefill in 17,3 s, Bild 1,65 s,
  Decode 24,3 tok/s.
- CLI, zwei Bilder, Thinking `low`: richtig zugeordnet.
- Server: Eine Folgefrage setzt auf dem Snapshot auf (636 bzw. 637 Token aus
  dem Cache; 2,2 s mit `low`, 0,7 s ohne Thinking). Mit einem anderen Bild im
  selben Verlauf wird neu gerechnet.

**App** (23.12.2026, `dist/TurboFieldfare.app` aus diesem Arbeitsstand, eigener
Datenordner, 8K Kontext, 16 Slots):

- Installation des Packs über das Netz: bei rund 18 % abgebrochen, am selben
  Stand fortgesetzt, etwa vier Minuten nach dem Fortsetzen bereit und mit
  „Activate“ aktiviert. Gewichte, Manifest und Prozessor-Konfiguration sind
  bytegleich mit dem lokal gebauten Pack; nur `toolVersion` in
  `verified-install.json` unterscheidet sich.
- Bild über den Dateidialog, Folgefrage, neuer Textchat: richtig beantwortet.
- Nach einem Neustart der App: gespeicherten Bildchat geöffnet und mit einem
  zweiten Bild fortgesetzt. Die Antwort beschreibt beide Bilder richtig.

**M1 MacBook Air mit 8 GB** (24.12.2026, `a4099ef`, macOS 27.2.1,
Swift 6.4.4):

- `TurboFieldfareRepack --vision-output` hat das Pack über das Netz
  installiert; die Prüfung mit `--verify-vision-install` lief durch, und das
  Manifest ist bytegleich mit dem auf dem M3 Max (SHA-256 `60b7f718…`).
- **Keine Bilder auf dem M1.** Der Tower verlangt die Metal-Familie Apple8,
  also M2 oder neuer. Die Grenze gilt für alle Modelle seit der Bildeingabe
  für Gemma 4. Alle sechs Bildläufe endeten vor dem Laden des Modells mit
  Exit 1 und der Meldung „the image tower requires an M2 or newer Apple
  Silicon Mac“.
- Text läuft: 3,2–3,8 tok/s bei höchstens 1.442 MiB Footprint, siehe
  [BENCHMARKS.md](BENCHMARKS.md#qwen4-on-the-same-m1-macbook-air).

## 5. Offen

- Kein Vergleich der Logits des ganzen Modells mit Bild gegen Transformers
  oder mlx.
- Keine Messung mit Bild auf einem Mac mit 8 GB. Dafür ist ein M2 oder neuer
  nötig.
