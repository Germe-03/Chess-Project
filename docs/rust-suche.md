# Entscheidung: Suche und Bewertung in Rust

Entschieden am 2026-12-05 vom Projektinhaber, nach den Messungen vom 3. bis 5. Dezember. Stand: beschlossen, noch nicht umgesetzt.

## Anlass

Die Python-Suche (`Code/rl/suche2.py`) bewertet 10 000 bis 17 000 Stellungen pro Sekunde. Damit sind 4 Halbzüge spielbar, 5 nicht mehr. Drei Versionen mit dieser Tiefe liegen gegen Stockfish gleichauf, obwohl jede ihren Vorgänger im direkten Vergleich schlägt:

| Version | Änderung | direkt gegen Vorgänger (SPRT) | Messlatte |
|---|---|---|---|
| v11.1 | Ausgangslage, 4 Halbzüge | - | 1479 ± 16 |
| v12 | Schach in der Ruhesuche | +52 ± 21 | 1495 ± 15 |
| v13 | Netzausgabe mit 0.7 multipliziert | +62 ± 23 | 1489 ± 16 |

Weitere Befunde derselben Messreihe (Protokoll: `messlatte/sprt.jsonl`):

- Ohne Netz, nur mit dem Potential Φ, spielt die Engine gleich stark wie v13 (52.1 % aus 240 Partien).
- Fünf mit TD-Leaf weitertrainierte Netze verlieren unskaliert 66 bis 137 Elo gegen den Vorgänger. Zurückskaliert sind sie gleich stark wie v13, nicht stärker.
- Das Profil gegen Stockfish ist unverändert: rund 72 % gegen Stufe 1400, rund 25 % gegen Stufe 1600.
- Der frühere Sprung von 1250 (v9, 2 Halbzüge) auf 1463 (v11.1, 4 Halbzüge) kam bei gleichem Netz aus der Suchtiefe.

Daraus folgt die Annahme, dass die Suchtiefe die Spielstärke begrenzt. Sie ist nicht bewiesen; die Messlatte der ersten Rust-Version prüft sie.

## Entscheidung

Suche, Ruhesuche, Potential Φ und Netzauswertung werden in Rust neu geschrieben. Das Lernverfahren bleibt eigenes Reinforcement Learning (TD-Leaf); Stockfish bleibt Messlatte und wird nicht zum Lehrer.

## Verworfen

- **Numba:** kleinster Eingriff, aber python-chess lässt sich damit nicht beschleunigen; Zugerzeugung und Brett müssten trotzdem neu geschrieben werden.
- **C:** gleich schnell wie Rust, aber ohne fertige, geprüfte Schachbibliothek und ohne Speichersicherheit.
- **Weiter in Python optimieren:** Schritt 1 brachte Faktor 1.37 auf die Suche. Für einen Halbzug mehr braucht es Faktor 3 bis 5.

## Vorgaben für die Umsetzung

- **Bestehende Versionen bleiben unberührt.** v1 bis v13 spielen weiter über den Python-Pfad und bitgenau gleich. Rust-Versionen sind neue Einträge in `models/registry.json` (ab v14).
- **Eigenständiges Programm mit UCI-Schnittstelle** in `engine/` (Cargo-Projekt), kein Python-Erweiterungsmodul. Messlatte, SPRT und Lichess-Bot sprechen es über `chess.engine` an, so wie heute Stockfish. Das braucht keine neue Python-Abhängigkeit und keinen Build-Schritt beim `pip install`.
- **Neue Abhängigkeiten:** die Rust-Toolchain (rustc/cargo, lokal 1.97.1) und die Crate `shakmaty` für Brett und Zugerzeugung. Sonst keine.
- **Gewichte:** Die `.npz`-Dateien bleiben die Quelle. Ein Python-Skript exportiert sie in ein flaches Binärformat, das die Engine lädt.
- **Gleichheit prüfen, bevor Tiefe dazukommt.** Die Rust-Bewertung (V + Φ) wird an den Referenzstellungen aus `tests/` gegen Python verglichen (Toleranz für Fliesskomma, f32 gegen f64). Danach muss die Rust-Engine bei 4 Halbzügen gegen v13 im SPRT gleich stark sein. Erst dann wird die Tiefe erhöht.
- **Annahmeregel unverändert:** SPRT auf frischen Eröffnungen gegen die Vorversion, danach Messlatte (1400 bis 2000, je 200 Partien). Massgebend ist die Messlatte; die drei Versionen oben zeigen, dass der direkte Vergleich allein überschätzt.
- **Bedenkzeit:** Die Messlatte gibt Stockfish 0.2 s pro Zug. Die Rust-Engine bekommt eine feste Tiefe oder ein festes Zeitbudget; welches, wird mit der ersten Messung festgelegt und in der Registry vermerkt.

## Offen

- Die Webseite auf render.com baut nur Python. Solange dort kein Rust-Binary gebaut wird, bleiben Rust-Versionen lokal und beim Lichess-Bot.
- Training über die Rust-Suche (Blattstellung und Hauptvariante zurückgeben) kommt erst, wenn die Engine gemessen ist.
- `tests/test_testbench.py::test_pruefbericht_passt_zur_registry` ist rot, seit v12 eingetragen ist: Der Prüfstand braucht die Theorie-Dateien von v10 (`theorie/buch.bin`, `theorie/syzygy`), die auf dem Messrechner fehlen.
