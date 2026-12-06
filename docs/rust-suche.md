# Entscheidung: Suche und Bewertung in Rust

Entschieden am 2026-12-05 vom Projektinhaber, nach den Messungen vom 3. bis 5. Dezember. Stand: umgesetzt am selben Tag, v14 gemessen (siehe [Umsetzung und Ergebnis](#umsetzung-und-ergebnis)).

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

## Umsetzung und Ergebnis

Umgesetzt am 2026-12-05. Alle Zahlen gemessen auf dem Apple M3 Pro; Protokolle in `messlatte/sprt.jsonl`, `messlatte/stufen.jsonl` und `messlatte/ergebnisse.json`.

### Was gebaut wurde

- `engine/` (Cargo, einzige Crate `shakmaty` 0.30): `eval.rs` (Netz und Φ), `search.rs` (Suche, Ruhesuche, Zugreihenfolge wie python-chess), `main.rs` (UCI). Bauen: `cd engine && cargo build --release`.
- `Code/rl/export_gewichte.py` schreibt die Gewichte einer `.npz` in ein flaches Binärformat nach `engine/gewichte/` (abgeleitet, nicht im Repo; der Name enthält den Hash der Quelle).
- `Code/rl/uci_engine.py` bindet die Engine über `chess.engine` an. Eine Version mit Rust-Engine trägt in `models/registry.json` das Feld `"uci"`; `sprt.py` (`--neu-uci`, `--alt-uci`, `--neu-zeit`, `--alt-tiefe`) und `messlatte.py` (`--zeit`) spielen sie darüber. Die Weboberfläche blendet solche Versionen aus.
- `Code/rl/schaukampf.py` zeichnet Partien auf und gibt sie als HTML-Seite zum Abspielen aus (für Präsentationen).

### Gleichheit mit der Python-Suche

Geprüft in `tests/test_rust_engine.py` und mit Vergleichsläufen:

| Prüfung | Ergebnis |
|---|---|
| Reihenfolge der legalen Züge, 3610 Stellungen | gleich in allen |
| V (Netz), float32 | Abweichung höchstens 4e-8 |
| Φ, float64 | Abweichung höchstens 7e-18 |
| Suche ohne Tabelle und Reduktionen, Tiefe 3, 60 Stellungen | gleicher Zug in 60, Wert bis 6e-8 |
| Suche wie v13, Tiefe 4, 150 Stellungen | gleicher Zug in 150, Wert bis 6e-8 |
| 8 ganze Partien, Tiefe 4, Option `Pythontreu` | gleicher Zug und Wert in 1124 von 1124 Zügen |
| dieselben Partien ohne die Option | 3 von 1124 Zügen mit anderem Wert oder Zug |
| SPRT Rust Tiefe 4 gegen v13 | 16 S / 1 R / 15 N, 15 von 16 Paaren genau 1:1 |

Eine der 80 Referenzstellungen in `tests/fixtures/referenz_potential.json` ist nicht legal (Weiss im Schach, Schwarz am Zug); die Engine lehnt sie ab, der Test lässt sie aus.

**Ein Unterschied bleibt, bewusst.** Die Python-Suche legt ihren Bewertungs-Cache je Suche neu an, und ihr Schlüssel unterscheidet nicht, ob das En-passant-Merkmal des Netzes gesetzt ist (Doppelschritt ohne legales Schlagen). Zwei solche Stellungen teilen sich dort den Wert derjenigen, die zuerst bewertet wurde. Die Engine behält den Cache zwischen den Zügen und nimmt das Merkmal in den Schlüssel; die Bewertung hängt damit nicht mehr von der Reihenfolge ab. Mit der UCI-Option `Pythontreu` rechnet sie genau wie Python, das dient nur dem Vergleich. Der erste SPRT (13 S / 2 R / 17 N) lief noch ohne diese Bereinigung und zusätzlich mit einer Anbindung, die Partien bei fünffacher Wiederholung beendete; beides ist behoben.

### Tempo und Tiefe

Die Engine bewertet rund 700 000 Stellungen pro Sekunde auf einem Kern (Python: 10 000 bis 17 000). Zeit pro Zug in ganzen Partien (679 Züge):

| Tiefe | Mittel | Median | 90 % | längster Zug |
|---|---|---|---|---|
| 6 | 47 ms | 5 ms | 123 ms | 1.1 s |
| 7 | 87 ms | 9 ms | 237 ms | 1.8 s |
| 8 | 256 ms | 23 ms | 801 ms | 5.8 s |
| 9 | 564 ms | 61 ms | 1.5 s | 9.8 s |

Jeder Halbzug mehr gewinnt im direkten Vergleich, je 32 Partien, gleiches Netz:

| Vergleich | Punkte | Elo-Differenz (Selbstvergleich) |
|---|---|---|
| Tiefe 5 gegen 4 | 79.7 % | +238 ± 68 |
| Tiefe 6 gegen 5 | 79.7 % | +238 ± 59 |
| Tiefe 7 gegen 6 | 75.0 % | +191 ± 50 |
| Tiefe 8 gegen 7 | 68.8 % | +137 ± 42 |
| 0.2 s pro Zug gegen Tiefe 8 | 23.4 % | -206 ± 54 |

**Bedenkzeit: feste Tiefe 8.** Das feste Zeitbudget von 0.2 s verliert klar. Die aus Python übernommene Zeitregel beginnt nach 40 % des Budgets keine neue Runde mehr und verwirft eine abgebrochene; in den schweren Mittelspielstellungen endet sie deshalb bei Tiefe 5 bis 7 (rund 28 % der Züge), während sie im Endspiel Tiefe 12 und mehr erreicht. Tiefe 8 braucht im Mittel 0.26 s, also etwa so viel wie Stockfish in der Messlatte, aber einzelne Züge bis rund 6 s.

### v14

Netz von v13 unverändert, Rust-Engine, 8 Halbzüge. SPRT gegen v13 auf frischen Eröffnungen: 32 Siege aus 32 Partien.

| Stufe | v13 (Python, 4 Halbzüge) | v14 (Rust, 8 Halbzüge) |
|---|---|---|
| 1400 | 144.5 / 200 | 194.5 / 200 |
| 1600 | 48.0 / 200 | 133.0 / 200 |
| 1800 | 26.5 / 200 | 119.5 / 200 |
| 2000 | 14.0 / 200 | 72.5 / 200 |
| **Messlatte** | **1489 ± 16** | **1848 ± 15** |

Die Annahme ist damit bestätigt: Bei gleichem Netz und gleicher Suche bringen vier Halbzüge mehr rund 360 Elo auf der Messlatte. Die Grenzen der Messlatte gelten weiter (keine FIDE-Elo, Stockfishs `UCI_Elo` ist für längere Bedenkzeit geeicht). Die Stufen sind unter sich nicht stimmig: Gegen 1800 holt v14 fast so viel wie gegen 1600.

### Netz bei 8 Halbzügen

Gemessen am 2026-12-05 nach dem Eintrag von v14. Frage: Trägt das Netz bei 8 Halbzügen noch etwas bei? Dazu spielt dasselbe Netz (v9) mit anders skalierter Ausgabe gegen v14 (Skala 0.7), beide Seiten mit der Rust-Engine und fester Tiefe 8, je höchstens 240 Partien auf frischen Eröffnungen (11095 bis 11367). Skala 0 heisst: V ist konstant 0, es bewertet nur das Potential Φ.

| Skala der Netzausgabe | Partien | S / R / N | Punkte | Elo-Differenz zu v14 | SPRT (0 gegen +40) |
|---|---|---|---|---|---|
| 0 (ohne Netz) | 240 | 111 / 44 / 85 | 55.4 % | +38 ± 20 | nicht entschieden, LLR +1.75 |
| 0.5 | 240 | 101 / 68 / 71 | 56.3 % | +44 ± 20 | nicht entschieden, LLR +2.42 |
| 0.7 (v14) | - | - | 50 % | 0 | Bezug |
| 1.5 | 32 | 5 / 5 / 22 | 23.4 % | -206 ± 50 | abgelehnt, LLR -6.32 |
| 1.5, Absicherung (-40 gegen 0) | 32 | 2 / 4 / 26 | 12.5 % | -338 ± 70 | klar schwächer, LLR -10.16 |

Die Fehlerangabe ist ein Standardfehler aus den Partiepaaren, kein 95-%-Bereich. Zum Vergleich dieselbe Skala bei 4 Halbzügen (Python, gegen v13): Skala 0 +15 ± 20, Skala 0.5 +23 ± 19, je 240 Partien; Skala 1.5 gegen v12 -130 ± 45 aus 56 Partien.

Lesart:

- **Das Netz trägt bei 8 Halbzügen nichts bei.** Ohne Netz spielt die Engine nicht schwächer als v14, der Tendenz nach stärker (+38, knapp zwei Standardfehler). Der SPRT hat das nicht entschieden; gesichert ist nur "nicht schwächer", nicht "stärker".
- Skala 0 und Skala 0.5 unterscheiden sich untereinander nicht (+38 gegen +44). Beide Läufe haben denselben Gegner und sind als zwei Tests nicht korrigiert.
- Die Tendenz geht in dieselbe Richtung wie bei 4 Halbzügen und ist bei 8 eher grösser: Je tiefer die Suche, desto weniger hilft die Netzausgabe. Unskaliert verstärkt (1.5) schadet sie deutlich.
- Es sind Selbstvergleiche. Auf der Messlatte ist keine dieser Varianten gemessen, und keine ist als Version eingetragen.

**Empfehlung: Suche zuerst, Training danach.**

- Die 1848 von v14 kommen aus Suche und Φ. Ein Training über die Rust-Suche hätte kein Netz, auf dem es aufbaut; es müsste den Beitrag des Netzes erst herstellen. Die fünf mit TD-Leaf weitertrainierten Netze haben das schon bei 4 Halbzügen nicht geschafft (siehe Anlass). Aufwand hoch, Ertrag offen.
- Die Suche hat gemessene, sichere Reserven: Tiefe 8 gegen 7 bringt +137 ± 42, und die heutige Zeitregel verliert bei gleichem Zeitaufwand 206 Elo gegen die feste Tiefe. Die Zeiteinteilung braucht zudem der Lichess-Bot ohnehin.
- Günstiger Zwischenschritt vor beidem: die Variante ohne Netz auf der Messlatte messen (800 Partien). Bestätigt sie v14, kann die Netzauswertung in der Suche entfallen; wie viel Rechenzeit das spart, ist nicht gemessen.
- Für das spätere Training folgt aus der Messung: Es muss über die Suche mit 8 Halbzügen laufen. Was ein Netz bei geringer Tiefe gelernt hat, ersetzt die tiefere Suche.

Vorbehalt: Die Empfehlung setzt Spielstärke als Ziel. Soll das Projekt in erster Linie zeigen, was das eigene Lernverfahren leistet, ist ein Programm ohne Netz kein Fortschritt, und das Training rückt trotz des offenen Ertrags nach vorn. Das entscheidet der Projektinhaber.

### Training über die Rust-Suche

Auftrag: das Netz mit TD-Leaf im Selbstspiel über die Rust-Suche trainieren und messen, ob es bei 8 Halbzügen stärker ist als die Engine ohne Netz. Start ist `runs/skala/v9_x000.npz` (V konstant 0) als Generation 0.

**Basislinie ohne Netz auf der Messlatte.** `messlatte.py` nimmt nur Registry-Namen. Eingetragen wurde nichts; gemessen wurde über ein Skript mit denselben Bausteinen (`evaluate.duel`, `elo_schaetzen`), Rust, Tiefe 8, Stockfish 0.2 s/Zug, je 200 Partien, 9 Prozesse. Die Zeilen stehen mit dem Vermerk "nicht eingetragen" in `messlatte/stufen.jsonl` und `messlatte/ergebnisse.json`.

| Stufe | Sieg / Remis / Niederlage | Punkte | Leistung |
|---|---|---|---|
| 1400 | 191 / 4 / 5 | 193.0 | 1976 |
| 1600 | 130 / 0 / 70 | 130.0 | 1708 |
| 1800 | 99 / 5 / 96 | 101.5 | 1805 |
| 2000 | 71 / 6 / 123 | 74.0 | 1908 |

Ergebnis: **1821 ± 15** (v14: 1848 ± 15). Die Messlatte bestätigt den Vorsprung aus dem Selbstvergleich (+38 ± 20 gegen v14) nicht; der Unterschied von -27 liegt bei gut einem Standardfehler der Differenz (rund 21). Gesichert ist nur: Mit und ohne Netz liegen bei 8 Halbzügen nahe beieinander. Mit wie vielen Prozessen v14 gemessen wurde, steht nicht im Protokoll.

**Blattausgabe der Engine.** Neue UCI-Option `Blattausgabe` (Standard aus). Mit ihr gibt die Engine nach jeder Suche eine Zeile aus:

    info string blatt wert <W> exakt <0|1> luecke <0|1> pv <Züge bis zum Blatt>

Die Züge führen von der Wurzel bis zu der Stellung, deren Bewertung den Suchwert bestimmt hat, einschliesslich Ruhesuche. `exakt` heisst: Der Wert stammt von einem Partieende (Matt, Patt, Remis), nicht von der Bewertung. `luecke` heisst: Die Variante ist unvollständig (exakter TT-Treffer ohne gespeicherte Linie); solche Zeilen werden nicht gelernt. Die Suche verfolgt die Variante passiv mit und rechnet nichts neu.

Geprüft:

- `tests/test_rust_engine.py` und `tests/test_selbstspiel.py` grün (17 Tests); volle Suite 443 grün, 1 rot (das bekannte `test_pruefbericht_passt_zur_registry`), 3 übersprungen. Vor den Änderungen: 437 / 1 / 3.
- v14 bei Tiefe 8 über 4 Partien, 522 Züge: Engine vor der Änderung, neue Engine ohne Option und neue Engine mit Option liefern in jedem Zug denselben Zug, dieselbe Knotenzahl und denselben Wert. Keine Lücke, 16 exakte Werte.
- In den Selbstspieldaten wird jedes Blatt in Python nachgerechnet: `|W - (-gamma)^k · Deckel · tanh((V + Φ) / Deckel)|` blieb in allen bisherigen Zeilen unter 4e-8, Lücken 0.

**Selbstspiel und Lernen getrennt.** `Code/rl/selbstspiel.py` spielt mit der Engine gegen sich selbst (Zufallseröffnungen wie im bisherigen Training, epsilon 0.02, höchstens 400 Halbzüge) und schreibt je Zug eine Zeile nach `<lauf>/daten/block_NNNNN.npz`: Blattstellung, Suchwert, Länge der Variante, Φ des Blatts, Zufallszug ja/nein, je Partie den Ausgang. `Code/rl/lernen.py` rechnet daraus die Lernziele wie `tdleaf.py` (λ-Return, Deckel zurückgestaucht, minus Φ; die Rechnung ist als `tdleaf.lambda_returns` herausgelöst und wird von beiden benutzt) und lernt mit `ValueNet.update`. Die letzten 5 % der Partien sind Prüfdaten; darauf werden Fehler und mittlerer Betrag von V je Epoche protokolliert.

**Durchsatz** (M3 Pro, 9 Prozesse, Netz von Generation 0):

| Tiefe | Partien | Partien/h | Zeilen/h | lernbare Stellungen/h | 1 Million lernbare Stellungen |
|---|---|---|---|---|---|
| 6 | 180 | 2930 | 374 000 | 340 000 | rund 3 h |
| 8 | 90 | 445 | 56 000 | 46 000 | rund 21 h |

Lernbar ist eine Zeile, wenn ihr Wert nicht exakt ist und kein Zufallszug davor den λ-Return abschneidet (rund 90 % bei Tiefe 6, 84 % bei Tiefe 8). Eine Partie hat im Mittel rund 125 Halbzüge. Bei Tiefe 8 reicht eine Nacht für etwa 400 000 Stellungen, nicht für eine Million. Generation 1 wird deshalb bei Tiefe 6 erzeugt; gemessen wird bei Tiefe 8.

### Offen

- **Lizenz.** `shakmaty` steht unter GPL-3.0-or-later, das Projekt unter MIT. Das gebaute Programm `schach-engine` ist damit GPL-3.0; die Python-Seite spricht es nur als eigenen Prozess über UCI an. Vor einer Weitergabe des Programms klären.
- **Lichess-Bot.** `Code/lichess_bot.py` lädt Versionen noch über den Python-Pfad und kann v14 nicht spielen. Für Partien mit Uhr braucht die Engine zudem eine bessere Zeiteinteilung als die 40-Prozent-Regel.
- **Prüfstand.** `Code/rl/testbench.py` rechnet alle Versionen über den Python-Pfad und kennt das Feld `"uci"` nicht; v14 fehlt im Prüfbericht wie schon v12 und v13.
- **Aktive Version.** Aktiv bleibt v9; v14 ist eingetragen, nicht aktiviert.
- Weiterhin offen wie oben: Training über die Rust-Suche, render.com.
