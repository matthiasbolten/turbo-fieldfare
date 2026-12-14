# Inkling 2: Prompt-Cache über einen Zustands-Schnappschuss

Stand: 14.12.2026. Die Phasen 1–5 sind umgesetzt.

## Problem

Der Server-Prompt-Cache greift bei Inkling 2 nie. Nach einer Antwort hält der
KV den Prompt, den Denkteil (`<|content_thinking|>…`) und die Antwort. Der
Client schickt nur die Antwort zurück, und das Template rendert sie als
`<|message_model|><|content_text|>…<|end_message|>`. Der neue Prompt weicht
also dort vom KV ab, wo der Denkteil begann. Seit der Inkling-Review gilt nur
ein token-genauer Präfix des ganzen KV (`ServerPromptCache.match`), daher
endet jede Folgerunde mit `history-diverged`. `reasoning_effort: none`
ändert daran nichts: Die niedrigste Stufe verkürzt das Denken nur. Im
Phase-4-Lauf erzeugte Inkling bei `none` 123 Tokens für einen Satz von etwa
30 Tokens.

Folge: Jede Runde rechnet den ganzen Verlauf neu. Im Phase-4-Lauf lag der
Prefill bei etwa 87 Tokens/s (M3 Max). Ein Chat von 4.000 Tokens bräuchte
damit grob 45 s bis zum ersten Token. Das ist geschätzt, nicht gemessen.

Die App verhält sich anders. `MultimodalConversation` schreibt bei Inkling
auf dem KV mit Denkteil weiter (`kvTokenIDs = result.kvBackedTokenIDs`). In
einer laufenden Unterhaltung sieht das Modell also seine früheren Gedanken,
nach dem Neu-Einspielen eines gespeicherten Chats nicht mehr. Server, App
und Replay rendern damit drei verschiedene Kontexte.

## Idee

Am Ende jedes Prompt-Prefills, vor dem ersten erzeugten Token, wird der
Zustand des Runners gesichert. In der nächsten Runde gilt:

- Der neue Prompt ist das alte Prompt plus die kanonische Antwort (ohne
  Denkteil) plus die neue Nachricht. Das Template hat keinen
  Generierungs-Prompt und endet direkt nach der letzten Nachricht. Die
  Effort-Zeile steht vor der ersten Nicht-System-Nachricht. Der alte Prompt
  ist also ein Token-Präfix des neuen, solange Tools, Effort und frühere
  Nachrichten gleich bleiben. `InklingMultimodalContinuationTests` prüft
  genau diese Gleichheit schon (Eröffnung + Antwort + Folgerunde ergibt das
  volle Rendern).
- Der Runner springt auf den Schnappschuss zurück und füllt nur den Rest
  vor: die Antwort und die neue Nachricht.

Der Zustand an Position P hängt nur von den Tokens 0..P−1 ab. Das Ergebnis
entspricht also dem Template bis auf Rundungsunterschiede durch andere
Chunk-Grenzen. Dieselben Unterschiede gibt es heute schon bei Gemma-Treffern.

## Zustand und Kosten

Inkling hat 48 Layer-Durchläufe: Prelude 0–5, Kern 6–17 dreimal, Coda
18–23. 40 davon sind lokal (Sliding Window 1.024), 8 global (Layer 5, 11×3,
17×3, 23).

| Teil | Zurücksetzen | Größe |
|---|---|---|
| Globaler KV (linear, `maxContext` Zeilen) | Position zurücksetzen; Zeilen ab P überschreibt der nächste Prefill | 0 |
| Ringpuffer der 40 lokalen Durchläufe (`window + chunkTokens − 1` = 1.087 Zeilen, Layout `[kvHeads][capacity][headDim]`, FP16, K und V) | Kopie des ganzen Puffers | 1.087 × 8 × 128 × 2 B × 2 ≈ 4,25 MiB je Durchlauf, ≈ 170 MiB |
| Short-Conv-Zustände (4 je Durchlauf, `(K−1) × {kvDim, kvDim, D, D}` FP32) | Kopie | ≈ 80 KB je Durchlauf, ≈ 3,8 MB |
| Übriges (`hidden`, `blocks`, `msgStates` …) | Scratch je Schritt, kein Zustand | 0 |

Der Ring muss nur gesichert werden, wenn ein Schritt eine Zeile
überschreibt, die der Zustand an P noch braucht. Position p landet im Slot
`p % capacity`. Eine Abfrage an q liest die Positionen q − 1.023 … q. Nötig
sind also die Positionen ab max(0, P − 1.023). Die erste schädliche
Schreibposition ist max(0, P − 1.023) + capacity. Ab P ≥ 1.023 ist das
P + 64, bei kürzeren Prompts erst Position 1.087. Der Runner kopiert
die Ringe deshalb erst unmittelbar vor dem ersten Schritt, der diese Grenze
erreicht. Bis dahin sind die nötigen Zeilen noch unversehrt. Kurze Chats
kopieren nie. Lange Chats kopieren einmal je Runde, sobald die Antwort mehr
als 64 Tokens hat. Die Kopie ist ein Blit der ganzen Puffer, weil die Zeilen
eines Slots im kopfweisen Layout nicht zusammenhängen. Bei `maxContext` <
1.087 reicht der Ring über den ganzen Kontext, und es wird nie kopiert.

## Phasen

### Phase 1: Runner

- Neues Protokoll `PromptStateSnapshotting` (neben
  `ContinuableLogitProducer` in `LogitProducer.swift`):
  - `capturePromptSnapshot() throws -> PromptStateSnapshot`: kopiert die
    Conv-Zustände und merkt sich P, die Grenze für die Ringe und eine
    Kennung, die im ganzen Prozess eindeutig ist. Ein Runner nimmt also nie
    den Schnappschuss eines anderen an. Ein neuer Schnappschuss ersetzt den
    alten.
  - `restorePromptSnapshot(_:) throws`: kopiert zurück, die Ringe nur, wenn
    sie gesichert wurden, und setzt `position = P`. Wirft, wenn der
    Schnappschuss nicht der aktuelle ist, der Runner inkonsistent ist oder
    seit dem Schnappschuss zurückgesetzt wurde. Der Schnappschuss bleibt
    gültig und lässt sich in späteren Runden erneut nutzen.
  - `discardPromptSnapshot()` gibt den Speicher frei, `promptSnapshotBytes`
    meldet ihn.
- `InklingForwardRunner` setzt das Protokoll um. `step` sichert die Ringe vor
  dem ersten Schritt über die Grenze und wartet darauf. `reset()` verwirft
  den Schnappschuss, behält aber die Puffer bis `discardPromptSnapshot()`.
  Andere Runner bleiben unverändert.
- Ein fehlgeschlagener Schritt lässt den Runner inkonsistent. Zurückspringen
  wirft dann bis zum nächsten `reset()`, das den Schnappschuss verwirft.

**Stand (erledigt, 14.12.):** umgesetzt wie oben. Tests in
`InklingPromptSnapshotTests` mit dem Toy-Modell (Fenster 4):

- Prompt von 7 Tokens, Schnappschuss, 1–8 Tokens Umweg, zurückspringen und
  eine Fortsetzung vorfüllen. Die Logits entsprechen der CPU-Referenz für
  Prompt plus Fortsetzung.
- Geprüft für Chunk 3 und 7, jeweils mit und ohne Ring-Kopie, auch genau an
  der Grenze: Bei Chunk 3 kopieren 3 Umweg-Tokens nicht, 4 schon; bei Chunk 7
  kopieren 7 nicht, 8 schon. Ob kopiert wurde, ist ausdrücklich geprüft.
- Zwei Runner mit gleich langen Prompts nehmen den Schnappschuss des
  jeweils anderen nicht an.
- Danach eine zweite Runde mit anderem Umweg und anderer Fortsetzung zum
  selben Schnappschuss.
- Ein älterer Schnappschuss, einer nach `reset()` oder nach
  `discardPromptSnapshot()` und ein Schnappschuss vor dem ersten Token
  werfen.
- Alle Tests laufen durch, ebenso `InklingRunnerTests` und
  `InklingRunnerImageTests`.
- Codex-Review (14.12.): Die Kennung zählte zuerst je Runner und war damit
  zwischen Runnern verwechselbar. Außerdem rechnete die Grenze ab P − 1.024
  und kopierte so einen Token früher als nötig. Beides ist behoben. Weitere
  Zustände, die über Tokens hinweg leben, hat das Review nicht gefunden.
- Nicht eigens getestet ist das Zurückspringen nach einem fehlgeschlagenen
  Schritt. Es nutzt dieselbe Prüfung auf Inkonsistenz wie jeder andere
  Schritt, die `failedStepBlocksContinuationUntilReset` abdeckt.

### Phase 2: RawCompletion

- `RawCompletionStart` bekommt den Fall `.restore(RawPromptSnapshot)`.
  `RawPromptSnapshot` enthält den Schnappschuss des Producers und die
  Token-IDs des Prompts, an dessen Ende er genommen wurde.
- Vor jedem Eingriff in den Producer wird geprüft:
  - Das neue Prompt beginnt mit diesen IDs und ist länger.
  - Der Producer kann Schnappschüsse.
- Danach ruft der Fall `restorePromptSnapshot(_:)` und
  `prepareForContinuation` auf und füllt nur den Rest vor.
- Bilder lassen sich an den IDs nicht unterscheiden, weil der Platzhalter
  bei jedem Bild derselbe ist. Ein Aufrufer mit Bild-Prompts vergleicht die
  Bilder deshalb selbst, wie der Server über die Hashes.
- `runRawCompletion(..., capturePromptSnapshot:)`: Ist der Parameter
  gesetzt, sichert die Schleife nach dem Prefill und vor dem ersten
  Decode-Schritt. Sie prüft, dass der Schnappschuss genau am Prompt-Ende
  liegt, und meldet ihn in `RawDecodeResult.promptSnapshot`. Ein Producer
  ohne Schnappschüsse läuft wie bisher und meldet `nil`.

**Stand (erledigt, 14.12.):** umgesetzt wie oben. Neue Tests in
`RawCompletionLoopTests+Snapshot.swift` mit einem protokollierenden
Producer:

- Reihenfolge `reset`, Prefill, Sichern, dann Decode.
- Folgerunde mit `restore`, `prepare`, Prefill nur des neuen Teils und neuem
  Sichern, mit den passenden `cachedPromptTokens`.
- Ein ersetzter Schnappschuss wird abgelehnt.
- Ein Prompt mit anderem Präfix, ohne neue Tokens oder kürzer wird
  abgelehnt, ebenso ein Producer ohne Schnappschüsse. In allen diesen Fällen
  bleibt der Producer unberührt.
- Ein Producer ohne Schnappschüsse liefert `nil`.

Zusammen mit `RawCompletionLoopTests`, den Runner-Tests und den
Fortschrittstests laufen 33 Tests durch.

### Phase 3: Server

- `ServerPromptCacheEntry` bekommt `promptTokenIDs` (das gesamte Prompt der
  letzten Anfrage) und die Kennung des Schnappschusses.
- Veröffentlichen: Für Schnappschuss-Einträge gelten die Ablehnungen wegen
  Stop-String, Tool-Calls oder Längen-Abbruch nicht, denn der Zustand am
  Prompt-Ende hängt nicht davon ab, wie die Antwort endete.
- Abgleich bei Inkling, in dieser Reihenfolge:
  1. Der bisherige token-genaue Präfix des ganzen KV führt zu `.hit` und
     `.resume`. Das bleibt der schnellste Fall.
  2. Neu: Domain und Tools sind gleich, der neue Prompt ist länger als P und
     beginnt mit `promptTokenIDs`, und die Bild-Identitäten der Nachrichten im
     Präfix stimmen mit dem Eintrag überein. Dann gibt es einen neuen Fall
     `.restore(effectivePromptIDs:cachedPromptTokens: P)`.
  3. Sonst ein Fehlschlag wie bisher.
- `matchImagePrefix` wird ebenso erweitert. Alle Bilder des alten Prompts
  liegen im Präfix und müssen nach Hash gleich sein. Kodiert werden nur die
  Bilder hinter P.
- Fehler und Abbruch: wie heute. Eine abgebrochene Anfrage verwirft Eintrag
  und Schnappschuss (das ließe sich später lockern).
- Log: `prompt cache restore snapshot cached=P`.
- Unit-Tests für den Abgleich, ohne Modell: gleicher Verlauf, andere Tools,
  andere frühere Nachricht, geändertes Bild im Präfix, neues Bild dahinter,
  Prompt nicht länger als P, und Veröffentlichen nach jedem Stop-Grund.

**Stand (erledigt, 14.12.):**

- **Cache-Eintrag:** Er trägt `promptSnapshot: RawPromptSnapshot?`, also
  Schnappschuss und Token-IDs des Prompts. Neu ist `kvReusable`: Ein
  Stop-String oder ein Stop-Grund außerhalb von Turn-Ende, Tool-Calls und
  Länge sperrt nur noch die KV-Pfade. Mit Schnappschuss wird der Eintrag
  trotzdem veröffentlicht, ohne Schnappschuss abgelehnt wie bisher.
- **Neuer Treffer-Fall:** `.restore(effectivePromptIDs:snapshot:)`.
- **Text:**
  - Der Schnappschuss greift, wenn der token-genaue KV-Pfad nicht passt, in
    zwei Fällen: bei Inkling und Qwen4 an der Stelle, wo bisher
    `history-diverged` kam, und bei einem nicht mehr nutzbaren KV-Eintrag.
  - Voraussetzung ist, dass weder Anfrage noch Eintrag Bilder haben.
  - Gemma und Qwen 3.6 bekommen nie einen Schnappschuss, weil ihre Runner
    keinen nehmen; für sie ändert sich nichts.
- **Bilder:** `matchImagePrefix` prüft zuerst den KV-Präfix, dann den
  Schnappschuss. Die Prüfung ist dieselbe: Die Bilder im Präfix liegen ganz
  darin und stimmen in der Reihenfolge nach Hash mit dem Eintrag überein.
- **Server:**
  - `runRawCompletion` sichert bei `--prompt-cache-mode single-prefix`
    immer.
  - `.restore` startet mit `RawCompletionStart.restore` und kodiert nur die
    Bilder hinter P.
  - Ein Fehlschlag setzt den Runner zurück und verwirft damit auch den
    Schnappschuss. Ein Fehler nach dem Start verwirft Eintrag und Runner wie
    bisher.
  - Codex-Review (14.12.): Kein wichtiger Befund. Zwei kleine Punkte sind
    behoben. Erstens gibt ein Fehler oder Abbruch nach dem Start jetzt auch
    den Speicher des Schnappschusses frei (`discardPromptSnapshot()`); ein
    gewöhnlicher Fehlschlag behält ihn für die nächste Runde. Zweitens nennt
    `OPENAI_SERVER.md` die Bedingung für die Ring-Kopie jetzt genau, statt
    „ab 1.087 Tokens“.
- **Tests:** zwei neue Unit-Tests in `ServerPromptCacheTests`, einer für Text
  (Fixture-Tokenizer, vier Stop-Varianten, ohne Schnappschuss, andere
  frühere Nachricht, dasselbe Prompt noch einmal, andere Tools) und einer
  für Bilder (Treffer, anderer Hash, fehlendes Bild, anderer Verlauf,
  Prompt nicht länger). Die Server- und RawCompletion-Suiten laufen durch
  (115 + 23 Tests).
- **Live:** Release-Build von `0a2331d` plus diesen Änderungen, M3 Max 48 GB,
  macOS 26.7.3, Swift 6.4.2, Inkling-Server mit `--max-context 16384`,
  `temperature 0`, `reasoning_effort: low`.
  - **Text, drei Runden:** `cached` = 0, 25, 50. Prefill 0,61 s und 0,64 s
    statt 0,93 s und 1,17 s ohne Cache.
  - **Bilder:**
    - Bild, Folgefrage, neues Bild: `cached` = 0, 124, 143.
    - Die Folgefrage braucht im Prefill 0,48 s statt 1,98 s, weil das alte
      Bild nicht neu kodiert wird.
    - Beim neuen Bild wird nur dieses kodiert: 3,7 s statt 5,4 s.
  - **Ersatzbild gleicher Größe** in einer Folgerunde: `images-diverged`,
    voller Prefill, die Antwort beschreibt das neue Bild.
  - **Langes Prompt** (2.142 Tokens, also über die Ringgröße von 1.087):
    - `cached` = 0, 2.142, 2.175.
    - Prefill der Folgerunden 0,83 s und 0,72 s statt 27,6 s und 28,9 s.
    - Die erste Antwort hatte 75 Tokens. Nach der Rechnung oben wurde der
      Ring dabei kopiert; das zeigt kein Zähler direkt.
  - **Vergleich ohne Cache** (`--prompt-cache-mode off`, dieselben
    Anfragen): Alle 10 Antworten sind identisch, ebenso die Zahl der
    erzeugten Tokens.
  - **Nicht live geprüft:** Gemma und Qwen. Ihre Cache-Pfade sind durch die
    Unit-Tests abgedeckt, und ihre Runner nehmen keinen Schnappschuss.

### Phase 4: App

- `MultimodalConversation` hält bei Inkling nach jeder Runde das Prompt (P
  Tokens) und den Schnappschuss statt des KV mit Denkteil.
- Die nächste Runde springt zurück und füllt die kanonische Antwort plus die
  neue Nachricht vor. Dafür braucht der Tokenizer eine
  `encodeAssistantTurn(content:)` für Inkling, abgesichert durch einen Test
  gegen das volle Rendern.
- `kvImageSpans` bleibt bis P gültig. `trimHiddenStopTokens` und
  `boundaryNeedsReplay` sind für Inkling dann nicht mehr nötig.
- Verhaltensänderung: Das Modell sieht in der laufenden App-Unterhaltung
  seine früheren Gedanken nicht mehr. Live-Chat, Neu-Einspielen und Server
  rendern danach denselben Kontext, so wie das Template. Die Anzeige der
  Kontextnutzung zeigt die Tokens ohne früheres Denken.
- Der Speicher des Decode-Service im HUD enthält die Bytes des
  Schnappschusses.

**Stand (erledigt, 14.12.):**

- **Tokenizer:** `GFTokenizer.encodeAssistantTurn(content:)` gibt für
  Inkling `<|message_model|><|content_text|>…<|end_message|>` zurück, für
  alle anderen Dialekte nil. Das Ende-Token gehört wie bisher zur folgenden
  Fortsetzung. Ein Test vergleicht Prompt plus Runde plus Fortsetzung mit dem
  vollen Rendern, für vier Antworten und drei Denkstufen. Der bestehende
  Bild-Fortsetzungstest nutzt die Funktion jetzt auch.
- **`MultimodalConversation`:**
  - Nutzt Schnappschüsse, wenn der Dialekt Inkling ist und der Runner
    `PromptStateSnapshotting` kann.
  - Nach jeder Runde gilt `kvTokenIDs` = Prompt + kanonische Antwort, und
    der Schnappschuss wird gehalten. Der Turn-Datensatz (`generatedTokenIDs`)
    ist die kanonische Antwort, also gilt die Historie wie bisher als
    Summe der Datensätze.
  - Die nächste Runde startet mit `.restore`, `cachedTokens` ist das
    vorige Prompt. Bilder bekommen die kanonische Antwort vorangestellt.
  - Stop-String-Kürzung und Grenz-Token entfallen auf diesem Weg.
  - Ein Fehler nach dem Start setzt den Runner zurück, verwirft den
    Schnappschuss und spielt den Datensatz neu ein, wie bisher. Bei einer
    Runde mit Rücksprung gilt das für jeden Fehler, auch wenn der Cursor
    stehen blieb (Befund aus dem Codex-Review). Sonst blieb ein halb
    kopierter Zustand oder ein Schnappschuss, den der Runner nicht mehr
    hat, stehen, und jede Wiederholung scheiterte gleich.
  - `reset`, `restore(lineage:)` und `close` verwerfen den Schnappschuss;
    `close` gibt auch seine Puffer frei.
  - Ältere Historie mit Denkteil bleibt gültig: Nach dem Einspielen passt
    das KV genau, die erste Runde setzt normal fort, danach greift der
    Schnappschuss.
- **Anzeige:** Die Kontextanzeige fällt nach jeder Runde auf Prompt plus
  Antwort zurück, weil das Denken nicht mehr zum Kontext gehört. Während
  der Runde zählt sie wie bisher mit. Der Speicher im HUD ist der
  Prozess-Footprint und enthält die Puffer ohne eigenen Code.
- **Modelltests**
  (`TURBO_FIELDFARE_INKLING_CONVERSATION_SMOKE=1`, Debug-Build):
  - **Text**, drei Runden und eine vierte:
    - Der Kontext jeder Runde ist das frische Rendern des Transkripts.
    - `cached` = 0, 27, 51, 78.
    - Die Runden erzeugten 126, 92 und 93 Tokens, im Kontext blieben 37,
      64 und 82.
    - Ein aus dem Datensatz neu eingespielter Chat gibt dieselbe vierte
      Antwort, Token für Token.
  - **Verlorener Schnappschuss** (Runner von außen zurückgesetzt): Die
    Runde scheitert einmal. Die Konversation bleibt nutzbar, die Runde
    bleibt vorgemerkt, und die Wiederholung spielt den Datensatz neu ein
    (`cached` = 0, Kontext = volles Rendern).
  - **Bilder**, Bild, Folgefrage, zweites Bild:
    - `cached` = 0, 315, 377, der Kontext ist jeweils das volle Rendern.
    - Die dritte Antwort ist gleich der eines einzigen Prefills des ganzen
      Transkripts von leerem KV (660 Tokens).
- **Nicht geprüft:** ein Lauf in der App selbst. Der App- und
  Decode-Service-Code ist unverändert, er reicht Datensatz und Zahlen
  durch. Das gehört zu Phase 5.

### Phase 5: Doku und Messung

- Doku:
  - `OPENAI_SERVER.md`, Abschnitt Reasoning: Die Wiederverwendung reicht bei
    Inkling bis zum Ende des vorigen Prompts.
  - `SYSTEM_DESIGN.md`: Speichertabelle und neuer Abschnitt zum Schnappschuss.
  - README: Speicherzeile und Hinweis zum Kontext der App.
- Messung (Release, ein Modellprozess, Vorabprüfungen nach AGENTS.md):
  - Server, Inkling, Text: drei Runden bei `--temperature 0`. Ab der
    zweiten Runde `cached > 0`; Zeit bis zum ersten Token vorher und
    nachher. Die Antworten werden mit kalten Anfragen gleichen Inhalts
    verglichen; Abweichungen durch Chunk-Grenzen werden gemeldet.
  - Server, Inkling, Bilder: ein Bild, Folgefrage, zweites Bild. Nur neue
    Bilder werden kodiert; ein ersetztes Bild im Präfix ergibt
    `images-diverged`.
  - App: Live-Folgefrage und Neu-Einspielen eines gespeicherten Chats.
  - Gemma und Qwen: unverändert (`Scripts/test.sh`, je ein kurzer
    Server-Lauf).

**Stand (erledigt, 14.12.):**

Alle Läufe auf `5120548` plus den Doku-Änderungen dieser Phase,
Release-Build, M3 Max 48 GB, macOS 26.7.3, Swift 6.4.2. Immer nur ein
Modellprozess; vor jedem Start Vorabprüfungen nach AGENTS.md.

- **Doku:**
  - README: Speicherbedarf des Schnappschusses (etwa 4 MB, bis zu etwa
    170 MiB mehr nach einer Ring-Kopie) und die Kontextanzeige der App.
  - `OPENAI_SERVER.md`: Die Reuse-Beschreibung stand schon seit Phase 3
    drin; neu ist, dass `--prompt-cache-mode off` keinen Zustand sichert.
  - `SYSTEM_DESIGN.md`: Die Puffer des Schnappschusses stehen jetzt beim
    Inkling-Abschnitt, nicht in den Ressourcentabellen (die gelten für
    Gemma). Der Absatz „App conversations“ sagte noch „Conversations are
    not saved“; er beschreibt jetzt den gespeicherten Verlauf und den
    Rücksprung bei Inkling.
  - Codex-Review (14.12.): ein kleiner Befund, behoben. Der Server gibt die
    Puffer nur frei, wenn eine Anfrage nach dem Start der Generierung
    scheitert oder abbricht (`completionStarted`). Ein Fehler davor, etwa
    beim Kodieren eines Bildes, lässt den KV unberührt und behält den
    Schnappschuss. README, `SYSTEM_DESIGN.md` und `OPENAI_SERVER.md` sagen
    das jetzt so.
- **Testsuite** (`Scripts/test.sh`, alle Ziele): 2.234 Tests; nur die
  drei bekannten Fehler in `TurboFieldfareMacPresentationTests`, die vom
  Gebietsschema de_DE kommen (Tausendertrennzeichen).
- **Server**, drei Runden Text, `temperature 0`, sonst Standardwerte
  (`--max-context 16384`, Prompt-Cache an):

  | Modell | `cached` | Prefill der Folgerunden |
  | --- | --- | --- |
  | Gemma 4 | 0, 33, 65 | 0,29 s, 0,28 s |
  | Qwen 3.6 | 0, 32, 64 | 0,67 s, 0,54 s |
  | Qwen4 (`low`, `reasoning_content` zurückgeschickt) | 0, 76, 265 | 0,52 s, 0,54 s |
  | Inkling (`low`) | 0, 27, 49 | 0,58 s, 0,64 s |
  | Inkling, `--prompt-cache-mode off` | 0, 0, 0 | 1,04 s, 1,16 s |

  Gemma und beide Qwen verhalten sich wie vorher. Inkling meldet
  `prompt cache restore snapshot` ab der zweiten Runde. Mit und ohne
  Cache sind alle drei Antworten, die Zahl der erzeugten Tokens und die
  Länge des Denkteils gleich. Die Bild-Läufe am Server stammen aus
  Phase 3; der Server-Code hat sich seitdem nicht geändert.
- **App** (`Scripts/build_app.sh`, eigener Datenordner über
  `TURBO_FIELDFARE_APP_DATA_PATH`, Inkling über
  `TURBO_FIELDFARE_MODEL_PATH`, Standardwerte: 8K, Temperatur 0,2):
  - **Live, drei Runden:** Die Runden erzeugten 99, 103 und 77 Tokens. Im
    Verlauf stehen als Antwort nur 7, 10 und 9 Tokens: die kanonische
    Antwort ohne Denkteil. `cachedTokens` der Nutzer-Runden ist 0, 27
    und 49, das Prompt 27, 49 und 75.
  - **Anzeige:** Die Kontextanzeige fällt nach jeder Runde auf Prompt plus
    Antwort zurück (34, dann 59 von 8,2K). Der Speicher im HUD lag bei
    2,71 GB.
  - **Neu-Einspielen:** New Chat, dann den gespeicherten Chat in der
    Seitenleiste öffnen (84 Tokens = 75 + 9) und fortsetzen. Die vierte
    Runde füllt den Datensatz vor und setzt darauf fort (`cachedTokens`
    84, Prompt 99). Die fünfte springt wieder auf den Schnappschuss
    zurück (`cachedTokens` 99, Prompt 125, Anzeige 138).
  - Alle Antworten waren sachlich passend (Frankreich, Paris, Seine,
    Ärmelkanal, Calais).
- **App, Bild-Chat** (gleicher Build, neuer Datenordner): Die Bilder kamen
  über den Dateidialog „Add images“; den bediente ich mit voller
  Bildschirmkontrolle, weil er in einem eigenen Prozess läuft.
  - **Bild 1** (Marsoberfläche, 641×641): `cachedTokens` 0, Prompt 318.
    853 Tokens erzeugt, 62 im Verlauf, die Beschreibung passt. Prompt plus
    Antwort überschreiten Zeile 1.087, der Ring wurde also kopiert. Der
    Speicher im HUD stieg von 2,71 GB (Text-Chat ohne Kopie) auf 2,9 GB.
  - **Folgefrage ohne Bild:** `cachedTokens` 318, Prompt 393, Antwort
    „Mars.“. Der Rücksprung klappt also auch nach einer Ring-Kopie, und
    das Bild wird nicht neu kodiert.
  - **Bild 2** (roter Kreis, blaues Quadrat, „ZEBRA 4827“): `cachedTokens`
    393, Prompt 810. Nur das neue Bild wird kodiert. Die Antwort liest den
    Text und grenzt das Bild richtig vom ersten ab.
  - **Anzeige:** 380, 398 und 867 von 8,2K, also jeweils Prompt plus
    kanonische Antwort. Der Speicher lag am Ende bei 3,11 GB.
  - **Neu-Einspielen:** New Chat, dann den gespeicherten Chat öffnen und
    nach dem ersten Bild fragen. Der Datensatz wird mit beiden Bildern
    neu vorgefüllt (Statuszeile „Prefill 0/867“), `cachedTokens` 867,
    Prompt 896. Die Antwort bezieht sich auf das erste Bild.

## Risiken und offene Punkte

- **Veralteter Schnappschuss:** Der größte Fehler wäre, einen Zustand
  wiederherzustellen, der nicht zum Eintrag gehört. Deshalb trägt jeder
  Schnappschuss eine Kennung, die der Cache-Eintrag mitführt, und `reset()`,
  Fehler und `invalidate()` verwerfen beide gemeinsam.
- **Speicher:** bis zu etwa 170 MiB zusätzlich, nur bei Inkling und nur bei
  langen Chats. Auf Macs mit 8 GB ist das spürbar. Option: im Server mit
  `--prompt-cache-mode off` abschaltbar, wie heute.
- **Zahlen:** Andere Chunk-Grenzen ergeben im FP16-KV kleine Abweichungen.
  Bei Temperatur 0 kann eine Antwort dadurch an einer knappen Stelle anders
  ausfallen. Das gilt heute schon für Gemma-Treffer.
- **Qwen4** hat dasselbe Grundproblem (Denken im KV, GDN-Zustand). Der
  Schnappschuss ließe sich dort übertragen (GDN-Zustände ≈ 2 MiB je Layer
  plus KV-Position). Das ist nicht Teil dieses Plans.

## Fertig, wenn

- Inkling-Folgerunden im Server mit Text und mit Bildern `cached > 0`
  melden und nur den Rest vorfüllen.
- Die App live und nach dem Neu-Einspielen denselben Kontext rendert.
- Die Toy-Tests für Zurückspringen mit und ohne Ringumlauf grün sind.
- Gemma, Qwen 3.6 und Qwen4 sich nicht ändern.
