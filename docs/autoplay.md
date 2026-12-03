
# Schach automatisch spielen

## Partiearchiv und Trainingsdaten

Der Hintergrundmodus speichert jede abgeschlossene Partie **vor dem Neustart** unter `data/autoplay`: `games/*.pgn` enthält die Partie, `records/*.json` den geprüften Verlauf und das Ergebnis, `training/*.npz` die numerischen Trainingsdaten. Wiederholter Export erzeugt keine zusätzlichen Kopien. Schlägt das Speichern fehl, startet keine neue Runde. Ein abgebrochener Skriptlauf während einer noch laufenden Partie wird nicht als abgeschlossenes Trainingsbeispiel gewertet.

`.\.venv\Scripts\python.exe -m Code.autoplay_background --archive-only` speichert nur die gerade angezeigte abgeschlossene Partie. `.\.venv\Scripts\python.exe -m Code.rl.recorded_games` zeigt den Archivbestand.

Ein separates Offline-Training ist möglich mit `.\.venv\Scripts\python.exe -m Code.rl.recorded_games --train --resume models/full_v9.npz --out runs/recorded-offline/model.npz --epochs 1`. Es verwendet die gespeicherten Stellungen und den diskontierten Partieausgang aus Sicht der Zugpartei (Monte-Carlo-Ziele; bei Shaping abzüglich Potential). Es handelt sich um Ergebnislernen aus aufgezeichneten Partien, nicht um den bestehenden Self-Play-/TD-Leaf-Lauf. Das aktive Modell und die Registry werden nicht automatisch verändert. Ein bestehendes Ausgabemodell wird nicht überschrieben.

Trainings- und Testdaten müssen nach ganzen Partien getrennt werden; der Loader liefert dazu je Stellung eine `game_id`. Partien sollten vor einem Modellwechsel auf einer unabhängigen Testmenge bewertet werden.

## Hintergrundmodus

Nach einem Partieergebnis klickt der Hintergrundmodus automatisch auf den sichtbaren Button **Neue 10 Minuten** und spielt die nächste Runde. Er wartet nach dem Klick auf das Verschwinden des Ergebnisfensters und setzt Stellung und Farbe zurück. Es gibt keine feste Rundenanzahl: Beenden mit **Strg+C**. `--no-auto-next` beim direkten Python-Aufruf deaktiviert den Neustart; `--once` und `--dry-run` starten ebenfalls keine weitere Runde.

`Schach-Hintergrund.cmd -NurBrowser` öffnet ein separates Chrome-Profil. Einmal anmelden und eine Computerpartie starten. Anschliessend `Schach-Hintergrund.cmd` starten; andere Fenster dürfen im Vordergrund sein, der Mauszeiger bleibt frei. Chrome und den Schach-Tab geöffnet lassen. Stoppen mit **Strg+C in der Skriptkonsole** (Esc und Fensterwechsel stoppen nur den alten Bildschirmmodus). `-Trockenlauf` berechnet ohne Klick, `-Testzug` spielt genau einen Zug. Die aktuelle Partie im normalen Chrome wird nicht ins neue Profil übertragen.

Der Hintergrundmodus benötigt zusätzlich `websocket-client` (hier bereits installiert); Installation bei Bedarf mit `.\.venv\Scripts\python.exe -m pip install -r requirements-autoplay.txt`. Das separate Profil liegt unter `runs/chrome-autoplay`, der Steuerport ist `127.0.0.1:9222`. Ein eigener Browser-Tab wird anhand des Brett-Elements ausgewählt, nicht anhand seiner URL. 59 Offline-Tests bestanden; der Hintergrundmodus muss nach der ersten Einrichtung noch mit einer echten Partie geprüft werden.

Eine Computerpartie im vorhandenen Chrome-Fenster öffnen und im Projektordner `Schach-Autoplay.cmd` doppelklicken. Das Skript sucht das sichtbare Brett, verwendet die lokale Engine und spielt automatisch die untere Farbe. Es liest keine URL und benötigt weder einen API-Server noch einen Browser-Debug-Modus oder eine erneute Anmeldung. Es startet selbst keine neue Partie. Am zuverlässigsten ist der Start aus der Grundstellung.

Alternativ: `.\.venv\Scripts\python.exe -m Code.autoplay`. Alle Optionen sind optional:

- `--dry-run`: Stellung erkennen und einen Zug berechnen, ohne zu klicken.
- `--seconds 0.25`: Suchbudget in Sekunden; Standard ist 0,4 Sekunden.
- `--color` und `--orientation`: Standardmäßig `auto`. Mit `black` lässt sich die Farbe bzw. Brettausrichtung explizit angeben.
- `--fen`: Vollständige FEN-Stellung verwenden.
- `--image`: Ein Bild offline erkennen, ohne eine Partie zu spielen.
- `--once`: Einen bestätigten Zug ausführen und dann beenden.
- `--help`: Hilfe anzeigen. `--version v9`: eine Modellversion wählen; sonst wird das aktive Modell verwendet.

## Verhalten und Grenzen

- Die Erkennung verwendet den vorhandenen `TileClassifier`; für die Suche wird das lokale RL-Modell aus der Registry verwendet. Die Suche hat ein kooperatives Zeitbudget: Erkennung, Oberfläche und Animationen kommen zur tatsächlichen Zugzeit hinzu. Insbesondere kann die Suche mit Tiefe 1 das Budget überschreiten. Die Zeitangaben werden im Terminal ausgegeben; eine feste Reaktionszeit ist nicht garantiert.
- Das Skript fragt alle 0,15 Sekunden ab und wartet auf stabile Bildschirmaufnahmen. Ein vorgeschlagener Zug wird erst nach Bestätigung durch einen weiteren Screenshot übernommen. Dadurch kann auch eine schnelle Antwort des Gegners berücksichtigt werden. Züge werden durch Klicken auf Start- und Zielfeld ausgeführt.
- Bei Umwandlungen wird das Menü optional anhand der vier Figuren erkannt. Ist die Auswahl unklar, bricht das Skript ab, statt eine Figur zu erraten.
- Pixelbilder enthalten keine Information über frühere Rochade- oder En-passant-Rechte, die Halbzugzahl oder – bei einer bereits laufenden Stellung – darüber, wer am Zug ist. Ohne vollständigen Verlauf nimmt der Startzustand daher an, dass die untere Seite am Zug ist, und deaktiviert Rochade und En passant. In einer normalen neuen Partie bleibt der vollständige Zugverlauf erhalten.
- Die automatische Orientierung beruht auf der Königsposition und kann unzuverlässig werden, nachdem die Könige die Brettmitte gekreuzt haben. `--orientation` oder eine FEN-Stellung können dann helfen.
- Die Themenerkennung kann fehlschlagen. Das mitgelieferte Fixture `tests/fixtures/brett_chesscom.png` ist für das Chess.com-Design vorgesehen. Ein Live-Test ist noch nicht erfolgt; eine vollständige Live-Validierung oder Installation wird nicht zugesichert.
- Vermeide während des Laufens andere Interaktionen, Overlays oder Scrollen: Sie können die Erkennung beeinträchtigen oder das Skript stoppen. Die Aufnahme erfasst das ausgewählte Fenster über `all_screens` und unterstützt auch negative Bildschirmpositionen.

Zum Beenden: `Esc`, `Ctrl+C`, den Mauszeiger in die linke obere Ecke des Hauptbildschirms bewegen oder das Fenster wechseln.
