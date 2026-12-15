# Qwen4: Prompt-Cache über einen Zustands-Schnappschuss

Stand: 14.12.2026. Phase 1 ist umgesetzt, die Phasen 2 und 3 sind offen. Vorbild ist der
[Inkling-Schnappschuss](INKLING2_PROMPT_SNAPSHOT_PLAN.md); dessen Protokoll,
`RawCompletion`-Pfad und Server-Cache sind generisch und werden hier
wiederverwendet.

## Problem

Qwen4 hält 30 Gated-DeltaNet-Layer mit rekurrentem Zustand. Der lässt sich
nicht um Tokens zurücksetzen. Der Server-Cache kann deshalb nur fortsetzen,
wenn das neue Prompt mit dem ganzen KV beginnt, Token für Token
(`ServerPromptCache.match`, gleiche Regel wie bei Inkling). Jede Abweichung
hinter dem vorigen Prompt kostet einen vollen Prefill des Verlaufs.

Das Template behält das Denken früherer Runden (`preserve_thinking`). Solange
der Client jede Antwort mit ihrem `reasoning_content` zurückschickt und das
Rendern genau die erzeugten Tokens ergibt, greift der Cache schon heute. Im
Phase-5-Lauf des Inkling-Plans waren das `cached` = 0, 76, 265. Er greift
nicht, wenn:

- **der Client das Denken weglässt.** Das tun viele OpenAI-Clients, weil
  `reasoning_content` kein Standardfeld ist. Das Template rendert dann
  `<think></think>` plus Antwort, der KV hält aber das Denken.
  `QWEN4_PLAN.md` hat das gemessen: 58 von 73 Tokens mit Echo, ohne Echo 0.
- **das Rendern von den erzeugten Tokens abweicht.** Das Template trimmt
  Denken und Antwort (`trimmed`) und schreibt Tool-Argumente in seiner
  eigenen Form. Ein Modell, das Leerraum am Rand oder Argumente in anderer
  Schreibweise erzeugt, bricht den Präfix.
- **die Runde nicht sauber endet.** Bei einem Stop-String, einem Abbruch im
  Denkteil (`max_tokens`) oder einem vom Client gekürzten Verlauf passt der
  KV nicht mehr.

In all diesen Fällen ist das vorige Prompt (P Tokens) aber unverändert ein
Präfix des neuen. Genau dort setzt der Schnappschuss an.

## Idee

Wie bei Inkling: Am Ende jedes Prompt-Prefills, vor dem ersten erzeugten
Token, sichert der Runner seinen Zustand. Passt der KV-Präfix in der
nächsten Runde nicht, springt der Server auf den Schnappschuss zurück und
füllt nur den Rest vor: die zurückgeschickte Antwort in der Form des
Templates (mit oder ohne Denken, wie der Client sie sendet) und die neue
Nachricht.

Der KV-Treffer bleibt der erste Weg, weil er mehr wiederverwendet. Der
Schnappschuss ist nur der Rückfall. `ServerPromptCache.match` ist dafür
schon gebaut: Für `.qwen4` ruft es nach dem KV-Präfix `snapshotRestore()`
auf. Heute liefert das nichts, weil `Qwen4ForwardRunner` keine
Schnappschüsse kann und `runRawCompletion` deshalb keinen aufnimmt.

Das Ergebnis entspricht dem Template für den Verlauf, den der Client
schickt. Lässt er das Denken weg, sieht das Modell es auch nicht. Das ist
dasselbe wie heute ohne Cache, nur ohne den vollen Prefill. Rundung durch
andere Chunk-Grenzen wie bei Gemma- und Inkling-Treffern.

## Zustand und Kosten

40 Layer: 30 Gated DeltaNet (Maske 2), 10 volle Attention (Maske 1) mit
QSA-Indexer. Werte aus `scratch/qwen4.gturbo/manifest.json`.

| Teil | Zurücksetzen | Größe |
|---|---|---|
| GDN-Zustand (`GDNStateManager`, je Layer `numVHeads × valueDim × keyDim` FP32 = 32 × 128 × 128 × 4 B) | Kopie | 2 MiB je Layer, 60 MiB |
| GDN-Conv-Ende (`(K − 1) × qkvDim` FP16 = 3 × 8.192 × 2 B) | Kopie | 48 KiB je Layer, 1,4 MiB |
| PLE-Conv-Zustand (`pleConvState`, `(K − 1) × Dilation × 4 Ströme × 2.048` FP32) | Kopie | 288 KiB |
| n-Gramm-Hasher (zwei vorige Tokens) | Wert kopieren | 8 B |
| `position` | setzen | 0 |
| KV der 10 Attention-Layer (linear, `fp16RingEnabled: false`, `slidingWindow` 0) | nichts; Zeilen ab P überschreibt der nächste Prefill | 0 |
| Indexer: rohe Schlüssel je Position, Blockschlüssel je vollem Block aus 4 Positionen | nichts; ein Block, der P schneidet, wird erst beim Vollwerden geschrieben, aus Schlüsseln < P und den neuen | 0 |
| Diagnose (`sparseAttentionRows`, `lastSelectedCounts`, `counters`) | kein Zustand der Rechnung | 0 |

Zusammen etwa 62 MiB. Anders als bei Inkling ändert sich der GDN-Zustand
mit jedem Token, also gibt es keine verzögerte Kopie: Der Schnappschuss
kopiert beim Sichern und beim Zurückspringen immer alles. Das sind je zwei
Blits von 62 MiB, auf einem M3 Max unter einer Millisekunde, auf einem M1
mit 68 GB/s grob 2 ms. Der Speicher bleibt wie bei Inkling bis
`discardPromptSnapshot()` belegt, `reset()` behält die Puffer.

Vor der Umsetzung zu prüfen: dass es keinen weiteren Zustand über Tokens
gibt (Hyper-Connection-Ströme sind Scratch je Schritt; der Indexer hält
keine laufende Summe). Das Codex-Review von Phase 1 soll gezielt danach
suchen, wie bei Inkling.

## Phasen

### Phase 1: Runner

- `Qwen4ForwardRunner` setzt `PromptStateSnapshotting` um:
  - `capturePromptSnapshot()`: legt die Puffer beim ersten Mal an, kopiert
    GDN-Zustände, Conv-Enden und PLE-Conv per Blit, merkt sich Hasher,
    `position` und eine neue `PromptStateSnapshot`-Kennung. Nur nach einem
    vollständigen Schritt, sonst wirft es.
  - `restorePromptSnapshot(_:)`: wirft bei fremder oder veralteter Kennung,
    nach `reset()` oder wenn der Runner inkonsistent ist; sonst Blit zurück,
    Hasher und `position` setzen. Der Schnappschuss bleibt gültig.
  - `discardPromptSnapshot()` gibt die Puffer frei,
    `promptSnapshotBytes` meldet sie.
  - `reset()` verwirft den Schnappschuss und behält die Puffer.
- `GDNStateManager` bekommt dafür einen Zugriff auf seine Zustands- und
  Conv-Puffer (oder eine eigene Kopierfunktion); andere Runner, die ihn
  nutzen, bleiben unverändert.
- Tests (`Qwen4PromptSnapshotTests`, Toy-Modell aus `Qwen4ToyModel`,
  Referenz `Qwen4Reference`):
  - Prompt, Schnappschuss, Umweg von 1–8 Tokens, zurückspringen, Fortsetzung
    vorfüllen. Die Logits entsprechen der Referenz für Prompt plus
    Fortsetzung.
  - P kein Vielfaches von 4, damit ein Indexer-Block über P reicht. Ein
    Fall, in dem die Fortsetzung über das Toy-Budget (64) in die dünne
    Attention läuft.
  - Fortsetzung, deren erste Tokens andere n-Gramme ergeben als der Umweg
    (prüft Hasher und PLE-Conv).
  - Zwei Runner nehmen den Schnappschuss des anderen nicht an; veraltete
    Kennung, nach `reset()`, nach `discardPromptSnapshot()` und nach einem
    fehlgeschlagenen Schritt wirft es; zweite Runde zum selben
    Schnappschuss.
  - `Qwen4RunnerTests` laufen unverändert durch.

**Stand (erledigt, 14.12.):**

- **Runner:** `Qwen4ForwardRunner` setzt `PromptStateSnapshotting` um wie
  oben. Gesichert werden `gdnState.recurrentBuffers` (neu: alle Zustände
  und Conv-Enden der GDN-Layer) und `pleConvState` per Blit, dazu der
  Hasher als Wert. Beim Zurückspringen setzt der Runner auch den Cursor des
  `KVCacheManager` zurück (`kv.rewind(to:)`). Der zählt seine Position
  selbst mit, und ohne Rücksetzen liefe er bei jeder Runde weiter, bis
  `advance` an `maxContext` abbricht.
- **Tests** (`Qwen4PromptSnapshotTests`, Toy-Modell):
  - Prompt von 9 Tokens (der Schnappschuss liegt mitten in einem
    Indexer-Block), Umweg, zurückspringen, jede Zeile der Fortsetzung in
    Chunks bewerten (`scoreChunked`) und zwei Tokens dekodieren. Zwei Runden
    zum selben Schnappschuss, der Umweg einmal als Prefill, einmal
    dekodiert. Chunk 1, 3 und 16, Umweg 1 bis 12 Tokens. Umweg und Fortsetzung teilen Tokens in anderer Reihenfolge,
    damit ein falscher Hasher- oder PLE-Zustand andere n-Gramme ergibt.
  - Jede Zeile der Fortsetzung und jeder Decode-Schritt ist bitgleich
    (FP16-Bitmuster) mit einem frischen Runner, der Prompt und Fortsetzung mit denselben Chunks
    rechnet, und liegt innerhalb der Toleranz der CPU-Referenz.
  - Über das Indexer-Budget: Schnappschuss bei 61, Umweg und Fortsetzung
    laufen in die dünne Attention. Alle 49 Fortsetzungszeilen gegen die
    Referenz und bitgleich mit einem frischen Lauf, für Chunk 16 und 128.
  - Vier Runden nahe am Kontextende (`maxContext` 24) mit Zurückspringen
    dazwischen; das prüft den KV-Cursor.
  - Fremder Schnappschuss, veralteter, nach `reset()`, nach
    `discardPromptSnapshot()` und vor dem ersten Token: wirft. `reset()`
    behält die Puffer. `promptSnapshotBytes` entspricht der Rechnung aus der
    Konfiguration.
  - Fehlgeschlagener Schritt: Eine Fehlereinspeisung nur für Tests
    (`failingLayerForTesting`) lässt den Schritt nach Attention und Router
    der letzten Schicht scheitern, wenn GDN, PLE, Hasher und KV-Zeilen schon
    halb geschrieben sind; einmal als Prefill, einmal als Decode, jede
    Runde mit eigenem, gültigem Schnappschuss. Danach werfen
    Zurückspringen, neuer Schnappschuss und Fortsetzung bis zum `reset()`;
    nach dem Reset rechnet der Runner wieder wie die Referenz.
  - Gegenprobe: Ohne Rücksetzen des Hashers oder ohne den PLE-Conv-Zustand
    schlagen die Bit- und die Referenzvergleiche fehl. Ohne die Sperre nach
    einem Fehlschlag schlägt der Fehlertest in beiden Runden fehl.
  - Alle 6 Tests grün, ebenso die Suiten zu Qwen4, GDN, RawCompletion,
    `ServerPromptCache`, `ServerInference` und dem Inkling-Schnappschuss
    (85 + 31 + 15 Tests).
- **Codex-Review (14.12.):** kein Korrektheitsfehler. Umgesetzt: Test für
  den fehlgeschlagenen Schritt, alle Zeilen im kurzen Test, Doku
  präzisiert. Ein zweites Review fand im Fehlertest einen Schnappschuss,
  der in der zweiten Runde schon durch den Reset ungültig war, und
  Vergleiche über `Float` statt Bitmuster; beides behoben. Offen bleibt
  bewusst: Der Server springt für Qwen4 schon ab
  Phase 1 zurück, die Qwen4-Fälle in `ServerPromptCacheTests` kommen erst
  mit Phase 2. Ob die Speicherzulassung des Servers die rund 62 MiB richtig
  einrechnet, prüft Phase 3 live.
- **Folge für den Server:** Weil der Qwen4-Runner jetzt Schnappschüsse
  kann, nimmt der Server bei `single-prefix` schon ab dieser Phase einen auf
  und springt bei einem Fehlschlag des KV-Präfixes zurück. Das war in
  `ServerPromptCache` schon so angelegt. Eigene Tests und Kommentare dafür
  kommen in Phase 2, die Live-Messung in Phase 3.

### Phase 2: Template und Server

- **Template:** Ein Test in `Qwen4TemplateTests` prüft, dass das gerenderte
  vorige Prompt (mit Generierungs-Prompt) ein Token-Präfix des neuen
  Renderns ist: Antwort mit und ohne `reasoning_content`, mit Tool-Aufruf
  und Tool-Ergebnis, Denkstufe `off` (`<think></think>` schon im
  Generierungs-Prompt) und `high`. Eine geänderte Denkstufe steht in der
  Systemzeile und darf nicht passen.
- **Server:** Kein neuer Pfad nötig. `runRawCompletion` nimmt bei
  `single-prefix` schon einen Schnappschuss auf, wenn der Runner es kann;
  `.restore` und das Freigeben bei Fehlern sind generisch. Zu ändern sind
  nur Kommentare, die von Inkling allein sprechen (`ServerInference`,
  `ServerPromptCache`).
- **Tests** in `ServerPromptCacheTests` mit dem Qwen4-Fixture-Tokenizer:
  - Folgeanfrage ohne `reasoning_content`: `.restore`.
  - mit genau zurückgeschicktem Denken: weiterhin `.hit` auf dem KV.
  - Tool-Aufruf mit anders geschriebenen Argumenten, `max_tokens` im
    Denkteil, Stop-String: `.restore`.
  - andere Denkstufe, andere frühere Nachricht, andere Tools: Fehlschlag.

### Phase 3: Doku und Messung

- **Doku:**
  - `OPENAI_SERVER.md`: Abschnitt Reasoning. Qwen4 nutzt den KV, wenn das
    Denken zurückkommt, sonst den Zustand am Ende des vorigen Prompts;
    Speicher etwa 62 MiB, immer kopiert. Der Satz „reuses the prompt cache
    only when …“ entfällt.
  - `SYSTEM_DESIGN.md`: Qwen4-Absatz zum Schnappschuss neben dem von
    Inkling.
  - README: Speicherzeile für Qwen4.
- **Messung** (Release, ein Modellprozess, Vorabprüfungen nach AGENTS.md):
  - Server, Qwen4, drei Textrunden bei `temperature 0` und `low`:
    - ohne zurückgeschicktes Denken: heute `cached` = 0, danach P der
      vorigen Runde;
    - mit Denken: `cached` wie heute (KV-Treffer);
    - beides mit `--prompt-cache-mode off` vergleichen, Antworten und
      Tokenzahlen.
  - Ein Tool-Kreislauf (Aufruf, Ergebnis, Antwort) ohne Denken im Verlauf.
  - Ein langes Prompt (etwa 2.000 Tokens): Zeit bis zum ersten Token der
    Folgerunde mit und ohne Schnappschuss.
  - Speicher: Footprint vor und nach der ersten Runde.
  - Gemma, Qwen 3.6, Inkling: `Scripts/test.sh` und je ein kurzer
    Server-Lauf, unverändert.

## Nicht Teil dieses Plans

- **App:** `MultimodalConversation` setzt bei Qwen4 auf dem KV mit Denken
  fort. Das entspricht `preserve_thinking`, Live-Chat und Neu-Einspielen
  rendern also schon denselben Kontext. Der Schnappschuss brächte dort nur
  bei Fehlern etwas (heute Neu-Einspielen des ganzen Verlaufs), und die App
  setzt keine Stop-Strings. `usesPromptSnapshots` bleibt auf Inkling
  beschränkt, die App nimmt bei Qwen4 also auch keinen Speicher dafür.
- **Qwen 3.6** hat dieselben GDN-Layer und kann ebenfalls nicht
  zurückspulen. Sein Server-Cache setzt über die Brücke für ChatML fort, wenn
  die Antwort gleich zurückkommt. Ein Schnappschuss ließe sich mit wenig
  Aufwand übertragen, ist aber erst sinnvoll, wenn dort Fehlschläge gemessen
  sind.

## Risiken und offene Punkte

- **Vergessener Zustand:** Der größte Fehler wäre ein Zustand über Tokens,
  den der Schnappschuss nicht sichert. Die Toy-Tests gegen die Referenz
  decken Hasher, PLE-Conv, GDN und Indexer-Grenzen ab; das Review sucht
  gezielt nach weiteren.
- **Speicher:** etwa 62 MiB dauerhaft, sobald der Server eine Qwen4-Anfrage
  beantwortet hat, auch bei kurzen Chats. Abschaltbar mit
  `--prompt-cache-mode off`. Auf Macs mit 8 GB zu messen.
- **Kosten je Anfrage:** zwei Kopien à 62 MiB, auch wenn der KV-Treffer
  greift (gesichert wird immer). Erwartet unter 2 ms; die Messung in
  Phase 3 prüft das.
- **Semantik:** Lässt der Client das Denken weg, sieht das Modell es nicht,
  obwohl der KV es hätte. Das ist Absicht: Der Server rechnet, was der
  Client schickt, wie ohne Cache.
- **Zahlen:** Andere Chunk-Grenzen ergeben kleine Abweichungen. Bei
  Temperatur 0 kann eine Antwort an einer knappen Stelle anders ausfallen.

## Fertig, wenn

- Qwen4-Folgerunden im Server ohne zurückgeschicktes Denken `cached > 0`
  melden und nur den Rest vorfüllen.
- Mit zurückgeschicktem Denken der KV-Treffer unverändert greift.
- Die Antworten bei `temperature 0` denen ohne Cache entsprechen, oder
  Abweichungen durch Chunk-Grenzen benannt sind.
- Die Toy-Tests für Zurückspringen grün sind.
