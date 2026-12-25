# Plan: HTTP-Server in der Mac-App

Stand: 2026-12-07 · Basis: Branch `inkling2-support`, Commit `7abf89b`.
Status: Stufe 1 ist umgesetzt (2026-12-23, Branch `app-server`); Abweichungen
stehen in 3.6. Stufe 2 ist umgesetzt (2026-12-24); die Machbarkeitsprüfung steht
in 4.0.1, die Leistungsabnahme in 4.5.1, Abweichungen und Offenes in 4.6. Die
Abschnitte 1 bis 3.5 geben den Stand vor Stufe 1 wieder, 4.0 bis 4.5 den vor
Stufe 2.

## 1. Ausgangslage

Die Mac-App lädt das Modell nicht im eigenen Prozess. Sie startet über
`launchctl` den `TurboFieldfareDecodeService` und spricht mit ihm über einen
Unix-Socket (`DecodeServiceInferenceClient`). Der `TurboFieldfareServer` lädt
ein eigenes Modell (`ServerModelSession.load`). Wer App und Server zusammen
nutzt, hat also zwei Modellprozesse: Gewichte, Experten-Cache und KV-Cache sind
doppelt vorhanden.

Die Runtime ist auf einen Strom ausgelegt:

- Ein `RealForwardRunner` besitzt genau einen `KVCacheManager` und eigene
  Scratch-Puffer.
- Die Slots für gestreamte Experten hängen am `Model` (`StreamersBox`, Zugriff
  über `streamersQueue`). Kein Slot darf wiederverwendet werden, solange
  GPU-Arbeit in der Warteschlange ihn noch benutzt.
- Decode läuft über GEMV-Kernel für genau ein Token.
- Der Server führt eine Generierung aus und hält bis zu vier weitere in der
  Warteschlange (`ServerCoordinator`). Auch der Decode-Service arbeitet Befehle
  strikt der Reihe nach ab.
- [SYSTEM_DESIGN](SYSTEM_DESIGN.md) nennt Server-Batching ausdrücklich als
  außerhalb des Umfangs.

## 2. Entscheidungen

| Thema | Entscheidung |
| --- | --- |
| Ort des HTTP-Listeners | Im Decode-Service-Prozess, nicht im GUI-Prozess |
| Modellprozesse | Genau einer für Chat und HTTP |
| Netz | Nur `127.0.0.1`, wie beim eigenständigen Server |
| Echtes Batching (Stufe 3) | Nicht Teil dieses Plans |
| Reihenfolge | Stufe 1 vollständig; für Stufe 2 zuerst nur die Machbarkeitsprüfung (4.0) |

## 3. Stufe 1: ein Modellprozess, eine Warteschlange

**Ziel:** Die Mac-App und der HTTP-Server teilen sich den Decode-Service-Prozess.
Anfragen laufen nacheinander.

### 3.1 Einen gemeinsamen Inferenz-Kern bauen

Heute halten zwei Klassen das Modell, und sie arbeiten verschieden:

| | `RealInferenceSession` (App) | `ServerModelSession` (Server) |
| --- | --- | --- |
| Eingabe | Prompt-String, Chat-Template | Nachrichtenverlauf und Tools |
| KV-Cache | `runner.reset()` bei jeder Generierung | Ein Präfix wird wiederverwendet (`singlePrefix`) |
| Laufzeit-Optionen | kommen aus der App | fest `RuntimeConfiguration(forceLogitsHead: true)` |

- **Gemeinsamer Kern:** `ServerModelSession` wird der gemeinsame Kern. Eine
  Chat-Anfrage der App wird auf einen `ValidatedChatRequest` abgebildet.
  Schickt die App später den ganzen Verlauf mit, profitiert auch der Chat vom
  Präfix-Cache.
- **Optionen beim Laden:** `ServerModelSession.load` bekommt die
  Laufzeit-Optionen der App als Parameter. Die Optionen gehen schon in den Hash
  der Prompt-Cache-Domain ein; die Domain bleibt also stimmig.
- **forceLogitsHead:** Entweder gilt es immer, oder es gilt immer dann, wenn der
  Server eingeschaltet ist.
- **Sampling-Parameter:** Zu prüfen ist, ob die App Temperatur, Top-K und Top-P
  vollständig auf `generationConfig` abbilden kann.

### 3.2 Eine Warteschlange für Chat und HTTP

- **Gemeinsamer Coordinator:** Auch die Chat-Generierung läuft über
  `ServerCoordinator.run`.
- **Chat ohne Limit, an der Spitze:** Eine Chat-Anfrage wird immer angenommen
  und an die Spitze der Warteschlange gestellt. Eine laufende Generierung
  unterbricht sie nicht, auch keine HTTP-Generierung: Der HTTP-Client bekäme
  sonst eine abgebrochene Antwort. Die App erlaubt ohnehin nur eine
  Chat-Generierung zur selben Zeit (`GenerationTaskRegistry`); es wartet also
  höchstens eine Chat-Anfrage.
- **Limit nur für HTTP:** Die Belegung ist höchstens eine laufende Generierung,
  eine wartende Chat-Anfrage und `queueLimit` (Standard 4) wartende
  HTTP-Anfragen. Jede weitere HTTP-Anfrage bekommt wie heute HTTP 429 mit dem
  Code `queue_full`.
- **Anpassung im Coordinator:** `ServerCoordinator.run` bekommt einen
  Parameter, etwa `priority: .interactive`. Er reiht die Anfrage vorn ein und
  nimmt sie von der Prüfung `waiters.count < queueLimit` aus.
- **Wartezeit des Chats:** Der Chat wartet höchstens auf das Ende der gerade
  laufenden Generierung, nie auf die ganze Warteschlange. Bei großem
  `max_completion_tokens` einer HTTP-Anfrage kann das trotzdem dauern.
- **Wartestatus in der App:** Das Gegenstück zum Heartbeat beim Streaming ist
  ein Status im HUD, etwa „wartet auf laufende Server-Anfrage“. Ohne ihn wirkt
  die App beim Warten eingefroren.
- **Gezieltes Abbrechen:** Heute bricht `.cancel` alles ab, was gerade läuft
  (`Sources/TurboFieldfareDecodeService/Entry.swift`). Nötig ist ein
  `cancel(generationID)`, damit ein abgebrochener HTTP-Client nicht den Chat
  stoppt und der Chat nur sich selbst abbricht.
- **Bewusste Einschränkung:** Chat und HTTP verdrängen sich gegenseitig das
  KV-Präfix; nach jedem Wechsel muss neu vorgerechnet werden (Prefill). Das
  wird dokumentiert und erst in Stufe 2 gelöst.

### 3.3 Den HTTP-Listener in den Decode-Service verlegen

- **Abhängigkeit:** Das Target `TurboFieldfareDecodeService` bekommt
  `TurboFieldfareServerCore` als Abhängigkeit in `Package.swift`; damit kommt
  NIO in das Service-Binary.
- **Neue Protokoll-Elemente:**
  - Befehle: `.startHTTPServer(port, queueLimit, modelID)` und `.stopHTTPServer`
  - Events: `serverStarted`, `serverFailed` und `serverStatus(active, queued)`
- **Hauptschleife umbauen:** Die Schleife in `Entry.swift` arbeitet heute streng
  seriell und blockiert, solange generiert wird. Generierungen müssen dort als
  Tasks über den Coordinator laufen, nicht inline.
- **Socket-Schreibzugriffe:** Jede Generierung hat heute einen eigenen
  Writer-Thread (`DecodeServiceOutbox`). Diese Schreibzugriffe auf den Socket
  müssen serialisiert werden. Die Events tragen schon eine `generationID`.
- **Lebenszyklus:**
  - Der Listener bindet weiter nur an `127.0.0.1`; das ist in
    `TurboFieldfareHTTPServer.start` schon fest eingestellt.
  - Ist der Port belegt, etwa weil ein eigenständiger `TurboFieldfareServer`
    läuft, erscheint ein Fehler in der UI.
  - Wird das Modell neu geladen, zum Beispiel nach einer Änderung der
    Kontextlänge, stoppt der Server vorher oder antwortet mit 503.
  - Der Server lebt nur so lange wie die App.

### 3.4 Die App-Oberfläche erweitern

- **Einstellungen:** Schalter „Lokaler Server“, Port und Größe der
  Warteschlange.
- **HUD:** URL sowie Anzeige, ob gerade generiert wird und wie viele Anfragen
  warten.
- **Neustart-Hinweis:** Steuerelemente, die einen Neustart des Modells
  auslösen, zeigen einen Hinweis, solange der Server läuft.

### 3.5 Tests

- **Unit-Tests:** zwei Quellen in einem Coordinator, Abbrechen über die ID,
  Codec der neuen Befehle. Eine Chat-Anfrage wird bei voller HTTP-Schlange
  angenommen und als nächste ausgeführt; die nächste HTTP-Anfrage bekommt 429.
- **Integrationstest:** über `Scripts/test.sh`, mit nur einem Modellprozess. Ein
  Chat läuft, während eine curl-Anfrage wartet. Geprüft werden Reihenfolge,
  Abbrechen und `/health`.

### 3.6 Umsetzung und Abweichungen

Bedienung: [OPENAI_SERVER](OPENAI_SERVER.md#run-it-inside-the-mac-app). Aufbau:
[SYSTEM_DESIGN](SYSTEM_DESIGN.md#local-server-in-the-app).

- **Kern (3.1):** Der Chat wird nicht auf `ValidatedChatRequest` abgebildet.
  Seit dem Entwurf hält die App ein laufendes Gespräch, dessen Token-IDs exakt
  im Verlauf gespeichert werden; ein neu gerenderter Verlauf hätte andere
  Token. Stattdessen übernimmt `ServerModelSession.sharing` das geladene Modell
  samt Runner. Vor einer HTTP-Anfrage gibt der Chat den KV-Cache ab, sein
  nächster Turn rechnet das Gespräch neu vor.
- **Bilder:** Für dieses Vorrechnen behält das Gespräch die Bild-Features jetzt
  bei allen Modellen, auch bei Gemma 4 und auch bei ausgeschaltetem Server. Das
  sind einige MB je Bild; frei werden sie mit dem Gespräch, also bei „New Chat“.
- **`forceLogitsHead` (3.1):** gilt, sobald der Server beim Laden eingeschaltet
  ist. Wurde das Modell für Temperatur 0 ohne ihn geladen, verlangt die App
  einen Neustart des Modells.
- **Hauptschleife (3.3):** Sie wartet weiter auf jeden Chat-Turn; das hält die
  Reihenfolge der Gesprächsbefehle. Start, Stopp und Abbrechen des Servers
  laufen an ihr vorbei, HTTP-Anfragen ohnehin.
- **Gespeicherter Chat:** Wiederherstellen und Senden sind zwei Befehle.
  Dazwischen hält der Koordinator das Modell höchstens zehn Sekunden für den
  Chat frei, sonst würde eine wartende Anfrage den KV-Cache übernehmen und das
  Gespräch müsste zweimal vorgerechnet werden. Solange das Wiederherstellen auf
  eine Anfrage wartet, kann der Nutzer die Nachricht zurückziehen.
- **Wartestatus (3.2):** Er ist kein eigenes Event. Die App leitet ihn ab: Ein
  Turn läuft, und der Server generiert.
- **Oberfläche (3.4):** Das HUD zeigt ein Symbol und die Zahl der wartenden
  Anfragen, die URL steht im Tooltip und im Inspector. Port und Warteschlange
  sind nur bei ausgeschaltetem Server änderbar.
- **Integrationstest (3.5):** `LocalServerRealModelTests` startet den echten
  Decode-Service mit Gemma 4 und läuft nur auf Wunsch:
  `TURBO_FIELDFARE_LOCAL_SERVER_SMOKE=1 Scripts/test.sh --filter LocalServerRealModel`
  (vorher `swift build -c release`). Geprüft sind Reihenfolge, 429, gezieltes
  Abbrechen, belegter Port, Neuladen und ein Chat mit Bild. Mit Qwen 3.6,
  Inkling 2 Mini und Qwen4 ist der Server in der App noch nicht geprüft.

## 4. Stufe 2: zwei Sitzungen, abwechselnd Token für Token

**Ziel:** Chat und HTTP generieren verzahnt, jede Seite mit eigenem KV-Cache und
eigenem Präfix.

### 4.0 Machbarkeitsprüfung vor jedem Umbau

- **Was geteilt wäre:** Ein `RealForwardRunner` besitzt seinen eigenen KV-Cache
  und eigene Scratch-Puffer. Geteilt wäre nur das `Model` mit den
  Experten-Slots in `StreamersBox`; dieser Zugriff ist schon über
  `streamersQueue` serialisiert.
- **Sichere Wechselpunkte:** `produce` und das Ende eines Prefill-Abschnitts
  scheinen auf die GPU zu warten (`waitForCompletion` in
  `RealForwardRunner.swift`). Danach wären Token-Grenzen sichere Wechselpunkte.
  Das ist zu bestätigen, vor allem für den Zustand der LFU-Zählung und der
  Slots in `PreadExpertStreamer`.
- **Speicher:** messen, was ein zweiter Runner mit KV-Cache, Scratch und
  `RawCompletionScratch` je Kontextlänge kostet.
- **Korrektheitsprobe:** Zwei Runner auf einem `Model` erzeugen abwechselnd
  Tokens mit Temperatur 0. Die Ausgabe muss Token für Token mit einem
  Einzellauf übereinstimmen. Scheitert diese Probe, endet Stufe 2 hier.

### 4.0.1 Ergebnis der Machbarkeitsprüfung

Gemessen am 2026-12-24 auf Commit `c775aca`: M3 Max, 48 GB, interne SSD,
macOS 26.7.3, Swift 6.4.4, Release-Build, 16 Slots, LFU, Prefetch aus, Kontext
4K, Logits-Kopf, Temperatur 0.

**Korrektheit: bestanden.** Zwei Runner auf einem `Model` liefern verzahnt und
einzeln Bit für Bit dieselben Logits, bei Gemma 4, Qwen 3.6, Inkling 2 und
Qwen4. Geprüft wurden strikter Wechsel, ein Prompt, der während des Decodes der
anderen Sitzung ankommt, und (nur im Messprogramm) zufällig lange Turns. Mit
Experten-Prefetch gilt dasselbe für Gemma 4 und Qwen 3.6. Wiederholen:
`TURBO_FIELDFARE_TWO_STREAM_PROBE=1 Scripts/test.sh --filter TwoStreamRealModelTests`.
Bilder sind nicht geprüft.

**Wechselpunkte: bestätigt** (im Code nur für `RealForwardRunner` gelesen, bei
den anderen durch die Probe). `produceToken` und jeder Prefill-Abschnitt kehren
erst zurück, wenn ihre Command-Buffer fertig sind. Bricht ein Schritt mit einem
Fehler ab, kann noch einer laufen; vor der Rückgabe des Turns ist dann zu warten.

**Tempo beim Decode** (Token/s, Mittel aus zwei Runden in umgekehrter
Reihenfolge; Prompts mit rund 30 und 530 Tokens):

| Modell | Tokens je Sitzung | Einzeln | Zwei Sitzungen gesamt, Wechsel je Token | Wechsel alle 8 Tokens |
| --- | ---: | ---: | ---: | ---: |
| Gemma 4 | 160 | 30,1 | 28,9 | 30,0 |
| Qwen 3.6 | 100 | 30,3 | 29,9 | 31,1 |
| Inkling 2 | 48 | 21,1 | 20,0 | 20,8 |
| Qwen4 | 48 | 26,7 | 25,6 | 24,4 |

Bei Qwen 3.6 und Qwen4 schwankten gleiche Läufe um rund 10 %; ihre Unterschiede
sind kleiner als das. Jede Sitzung bekommt etwa die halbe Rate. Mehr Durchsatz
gibt es nicht, der Verlust ist mit 4 bis 5 % (Gemma 4, Inkling 2) aber klein.

**Experten-Cache:** Beim Wechsel je Token werden mehr Experten verdrängt: bei
Gemma 4 131 statt 95 je Token, bei Qwen 3.6 205 statt 151. Alle 8 Tokens sind es
107 und 166. Hier fängt der Seiten-Cache von macOS die zusätzlichen Lesezugriffe
ab. Auf Macs mit 8 GB kann der Verlust deutlich größer sein; das ist nicht
gemessen.

**Speicher für den zweiten Runner** (mit KV-Cache und Prefill-Scratch, ohne die
1 MB von `RawCompletionScratch`): Gemma 4 353 MB bei 4K, 433 MB bei 8K, 913 MB
bei 32K. Bei 8K brauchen Qwen 3.6 241 MB, Qwen4 294 MB und Inkling 2 561 MB.

**Prefill:** Ein Abschnitt von 128 Tokens dauert rund 0,6 s (Gemma 4, Qwen 3.6),
1,1 bis 1,4 s (Qwen4) oder 1,5 s (Inkling 2). So lange steht die andere Sitzung.
Den ganzen Prefill zu sperren hieße bei 5.000 Tokens hochgerechnet rund 25 s
Stillstand mit Gemma 4.

**Folgen für 4.1 und 4.2:**

- Weiterbauen ist möglich. Der Gewinn ist, dass der Chat nicht mehr auf eine
  laufende HTTP-Anfrage wartet und seinen KV-Cache behält, nicht mehr Durchsatz.
- Den Prefill von Anfang an je Abschnitt freigeben, nicht erst als zweiten
  Schritt.
- Die Turn-Länge einstellbar bauen. 8 Tokens schonen den Experten-Cache, halten
  die andere Sitzung aber je Wechsel rund 0,3 s an.
- Ein `TurnGatedProducer` um den Runner reicht so nicht: `runRawCompletion`
  fragt den konkreten Typ `RealForwardRunner` und mehrere Protokolle ab
  (Prefill, Bilder, Schnappschüsse, Anfrageende). Der Wrapper müsste sie alle
  weiterreichen; ein optionaler Haken in Decode-Schleife und Prefill ist
  einfacher.

### 4.1 Scheduler für den GPU-Zugriff

- **Ein Turn für alle:** Ein Actor `ModelTurnScheduler` vergibt einen einzigen
  globalen Turn. Jede Sitzung holt ihn pro Decode-Token beziehungsweise pro
  Prefill-Abschnitt und gibt ihn danach zurück. Die Reihenfolge ist
  Round-Robin; Chat-Priorität ist optional.
- **Einbau:** `runRawCompletion` wartet bei jedem Token auf `produce`. Ein
  Wrapper `TurnGatedProducer` um den Runner kann den Turn dort holen, ohne die
  Runtime anzufassen.
- **Prefill:** Zuerst wird der ganze Prefill gesperrt. Das ist einfach, aber ein
  langer Prompt blockiert den anderen Strom dann für Sekunden. Danach kommt ein
  asynchroner Haken pro Abschnitt in `prefillChunked`; der heutige `onProgress`
  ist synchron und reicht dafür nicht.

### 4.2 Pool aus geladenem Modell und Generierungsplätzen

- **Aufteilung:** `ServerModelSession` wird geteilt in `LoadedModel` (Context,
  Model, Tokenizer, einmal vorhanden) und `GenerationSlot` (Runner, Scratch,
  Prompt-Cache, mehrfach vorhanden).
- **Zuordnung:** Am Anfang N = 2 Plätze, Chat fest auf A und HTTP fest auf B.
  Später können HTTP-Clients über einen Präfix-Treffer zugeordnet werden.
- **Warteschlangen:** Der Coordinator führt eine Warteschlange pro Platz statt
  einer globalen. Die Chat-Regel aus 3.2 entfällt dann: Der Chat wartet nicht
  mehr auf HTTP, und `queueLimit` gilt nur für den HTTP-Platz.

### 4.3 Experten-Cache beobachten

Zwei Kontexte konkurrieren um 16 LFU-Slots pro Schicht. `evictionCount` und I/O
pro Token werden getrennt nach Solo- und Zwei-Strom-Betrieb gemessen. Defaults
wie die Slot-Zahl ändern sich nur auf Grundlage dieser Messungen.

### 4.4 Diagnose und Oberfläche

- **Rate pro Strom:** Das HUD zeigt die Rate je Strom. Die Zähler des Runners
  gelten pro Strom, die I/O-Zähler im Model sind global und müssen den Strömen
  zugeordnet werden.
- **Kleine Macs:** Auf 8-GB-Macs wird der zweite Platz eventuell gesperrt oder
  auf 4K begrenzt.

### 4.5 Abnahme

- **Korrektheit:** Verzahnte und einzelne Ausgaben sind bei Temperatur 0
  identisch.
- **Leistung:** Nach [COMMUNITY_BENCHMARKS](COMMUNITY_BENCHMARKS.md) messen:
  Solo-Betrieb gegen zwei Ströme, jeweils Gesamtrate, Rate pro Strom und Zeit
  bis zum ersten Token.
- **Abbruchkriterium:** Liegt die Gesamtrate mit zwei Strömen deutlich unter dem
  Solo-Betrieb, bringt Stufe 2 nur Bequemlichkeit und keinen Durchsatz. Dann
  reicht Stufe 1.

### 4.5.1 Ergebnis der Leistungsabnahme

Gemessen am 2026-12-24 auf Commit `8153034` mit Gemma 4: MacBook Pro M3 Max,
48 GB, interne SSD, Netzstrom, macOS 26.7.3, Swift 6.4.4, Release-Build,
16 Slots, Prefetch aus, Kontext 4K, Temperatur 0,2, Top-K 64, Top-P 0,95.

**Bestanden:** Zwei Ströme zusammen sind 1 bis 3 % langsamer als einer allein.
Das Abbruchkriterium greift nicht; mehr Durchsatz gibt es aber auch nicht.

**CLI nach Anleitung** (je ein Lauf nach einem verworfenen Aufwärmlauf, alle
`endOfTurn`):

| Fall | Prompt / erzeugte Tokens | Prefill | Decode | Token/s |
| --- | ---: | ---: | ---: | ---: |
| kurz | 61 / 489 | 6,20 s | 16,42 s | 29,782 |
| mittel | 430 / 760 | 7,70 s | 26,77 s | 28,394 |
| lang | 3.015 / 594 | 23,03 s | 21,88 s | 27,150 |

**Ein Strom gegen zwei** (Token/s, Mittel aus zwei Runden in umgekehrter
Reihenfolge, je Lauf ein frischer Dienst). Der zweite Strom kommt nach etwa 64
Tokens des ersten dazu. „Einzeln“ ist das Mittel der beiden Fälle allein,
„Gesamt“ gilt für die Zeit, in der beide schreiben:

| Zuerst + dazu | Einzeln | Gesamt | Je Strom |
| --- | ---: | ---: | ---: |
| HTTP mittel + Chat kurz | 30,0 | 29,2 | 14,5 / 14,6 |
| Chat mittel + HTTP kurz | 29,7 | 29,2 | 14,7 / 14,6 |
| HTTP mittel + Chat lang | 28,5 | 28,2 | 14,0 / 14,3 |
| Chat mittel + HTTP lang | 28,6 | 28,0 | 14,0 / 14,0 |

**Zeit bis zum ersten Token** (Prozess schon benutzt, je zwei Läufe; ein
frischer Prozess braucht beim ersten Prompt rund 5 s mehr):

| Prompt | Allein | Während der andere Strom schreibt |
| --- | ---: | ---: |
| kurz, Chat | 0,56 s | 0,86 s |
| kurz, HTTP | 0,47 s | 0,87 s |
| lang, Chat | 19,3 s | 25,8 und 29,9 s |
| lang, HTTP | 19,2 s | 25,6 und 26,9 s |

Liest der andere Strom einen langen Prompt, stockt die laufende Antwort immer
wieder, höchstens 1,2 s am Stück. Die HTTP-Antworten in voller Länge waren mit
einem und mit zwei Strömen gleich dem Text der CLI.

**Abweichungen von der Anleitung:** Während eines Teils der Läufe lief ein
Backup (Stichproben: bis 37 % eines CPU-Kerns, in einem verworfenen
Aufwärmlauf 90 %); ein klarer Einfluss ist nicht zu sehen, aber nicht
ausgeschlossen. Die CLI kann keine zwei Ströme; diese Läufe steuerte
ein befristetes Testprogramm über den Release-Dienst der App. Der Chat nimmt
keinen Seed an, seine Texte unterscheiden sich daher je Lauf. Qwen 3.6, Qwen4
und Inkling 2 sind nur in 4.0.1 gemessen.

### 4.6 Umsetzung und Abweichungen

- **Scheduler:** `ModelTurnScheduler` in der Runtime. Statt eines
  `TurnGatedProducer` rufen die Decode-Schleife und alle Prefill-Schleifen einen
  Haken auf, der über eine Task-lokale Variable zum Scheduler findet. Ohne
  zweite Sitzung tut er nichts. Gewechselt wird reihum, ohne Vorrang für den
  Chat, nach 8 Tokens, einem Prefill-Abschnitt oder einem Bild.
- **Exklusiv außer an den Haken:** Eine Sitzung hält das Modell vom Beginn bis
  zum Ende ihres Turns und gibt es nur an den Haken ab, statt es je Schritt zu
  holen. Der Encode eines Bildes, Schnappschüsse und das Aufräumen nach Fehlern
  bleiben so ohne eigene Absicherung ungestört. Zwischen zwei Bildern wird
  gewechselt; sonst müsste auch das Ein- und Ausschalten des Servers auf alle
  Bilder eines Turns warten. Eine
  HTTP-Anfrage, die so noch vor ihrem Beginn wartet, bekommt Heartbeats und
  lässt sich abbrechen.
- **Plätze:** Kein Umbau in `LoadedModel` und `GenerationSlot`.
  `ServerModelSession.sharing` bekommt einfach einen eigenen Runner und Scratch.
- **Warteschlange:** Der Coordinator kennt je eine Spur für Chat und HTTP. Ob
  beide zugleich laufen dürfen, setzt `LocalServerHost` beim Serverstart.
- **Kleine Macs:** Unter 16 GB, oder wenn zwei KV-Caches nicht passen, bleibt es
  beim Nacheinander aus Stufe 1. Gerechnet wird mit dem, was der Runner des
  Chats wirklich belegt; die Geometrie von Gemma 4 passt nicht für alle
  Familien. Die Grenze von 16 GB ist vorsichtig gewählt, nicht
  gemessen.
- **Oberfläche:** „Waiting for server request“ erscheint nur noch, wenn der Chat
  wirklich wartet. Die I/O-Zähler gehören dem Runner und damit schon der
  Sitzung.
- **Offen:** Die Rate der HTTP-Sitzung wird nicht angezeigt; die Rate im HUD ist
  die des Chats samt Wartezeit. Eine Messung mit 8 GB fehlt. Zwei HTTP-Anfragen
  zugleich sind weiterhin nicht möglich.

## 5. Stufe 3: echtes Batching (nicht geplant)

Zwei Sequenzen pro Vorwärtsdurchlauf bräuchten neue Decode-Kernel für kleine
Batches statt GEMV, eine Attention über getrennte KV-Caches und Expert-Routing
über die Vereinigungsmenge der Experten. Weil jedes Token andere Experten
wählt, steigt der I/O-Aufwand; der Gewinn ist bei diesem SSD-Streaming-Design
deshalb viel kleiner als bei Modellen, die komplett im RAM liegen. Der
batched-MoE-Pfad aus dem Prefill wäre ein möglicher Ausgangspunkt.
