# Entscheidung: Suche und Bewertung in Rust

Entschieden am 2026-12-05 vom Projektinhaber, nach den Messungen vom 3. bis 5. Dezember. Stand: umgesetzt am selben Tag, v14 gemessen (siehe [Umsetzung und Ergebnis](#umsetzung-und-ergebnis)); v15 mit dem über die Rust-Suche trainierten Netz eingetragen am 2026-12-07 (siehe [v15](#v15)).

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

**Generation 1, Daten** (`runs/g1/daten`, 2026-12-06). Netz von Generation 0 (V = 0), Tiefe 6, epsilon 0.02, Seed 1: 9134 Partien, 1 172 992 Zeilen, davon 1 050 087 lernbar; Abweichungen 0, Lücken 0. 8431 Partien enden entschieden, 694 remis, 9 am Zuglimit. 8.8 % der Zeilen haben einen exakten Wert, 1.8 % sind Zufallszüge.

Die Lernziele für V hängen stark von λ ab (alle lernbaren Zeilen, gamma 0.99, Deckel 0.9):

| λ | mittlerer Betrag des Ziels | Anteil unter 0.02 | Anteil am Anschlag ±1 | Korrelation mit Φ des Blatts |
|---|---|---|---|---|
| 0.5 | 0.025 | 84 % | 0.8 % | +0.27 |
| 0.8 | 0.051 | 69 % | 1.5 % | +0.41 |
| 0.95 | 0.128 | 39 % | 4.2 % | +0.59 |
| 1.0 | 0.297 | 26 % | 14.7 % | +0.65 |

Je grösser λ, desto mehr sagt das Ziel nur "Φ stimmt, ist aber zu klein": Wer nach Φ vorn liegt, gewinnt meist, und der Ausgang ±1 ist grösser als Φ (Betrag im Mittel 0.16). Ein Netz, das nur das lernt, verstärkt Φ und ändert an der Zugwahl wenig. Zum Vergleich die Grösse der vorhandenen Netze auf denselben Blättern: v9 mit Skala 0.7 (v14) hat einen mittleren Betrag von 0.065, mit Skala 1.5 (im SPRT klar schwächer) 0.137.

**Generation 1, Training.** `lernen.py`, Start V = 0, Batch 256, 997 484 Lern- und 52 603 Prüfstellungen (die letzten 5 % der Partien). Eine Epoche dauert rund 6 s. Angegeben ist der quadratische Fehler auf den Prüfstellungen im Verhältnis zu "ohne Netz" (V = 0) nach 8 Epochen; darunter in Klammern die beste Epoche, wenn es nicht die letzte ist. Der mittlere absolute Fehler taugt hier nicht als Mass: Die meisten Ziele liegen bei 0, und V = 0 ist dafür der Median.

| λ | Lernrate | Fehlerquadrat / ohne Netz | mittlerer Betrag V | Korrelation V mit Ziel |
|---|---|---|---|---|
| 0.5 | 1e-5 | 0.765 | 0.025 | 0.49 |
| 0.5 | 3e-5 | 0.705 | 0.025 | 0.54 |
| 0.5 | 1e-4 | 0.672 (Epoche 6: 0.671) | 0.029 | 0.58 |
| 0.8 | 1e-5 | 0.603 | 0.051 | 0.63 |
| 0.8 | 3e-5 | 0.544 | 0.050 | 0.68 |
| 0.8 | 1e-4 | 0.511 (Epoche 6: 0.511) | 0.054 | 0.70 |
| 0.95 | 1e-5 | 0.465 | 0.116 | 0.73 |
| 0.95 | 3e-5 | 0.429 | 0.115 | 0.76 |
| 0.95 | 1e-4 | 0.424 (Epoche 4: 0.419) | 0.123 | 0.76 |

Das Lernen selbst funktioniert: Das Netz sagt die Ziele auf ungesehenen Partien deutlich besser voraus als V = 0, und die Ausgabe bleibt in der Grösse der Ziele (kein Aufblähen wie bei den Läufen über die Python-Suche). Die Fehler verschiedener λ sind untereinander nicht vergleichbar, weil jedes λ andere Ziele hat. Mit Lernrate 1e-4 ist nach 4 bis 6 Epochen Schluss, mit den kleineren sinkt der Fehler nach 8 Epochen noch.

**Generation 1, Spielstärke.** Gemessen wird direkt gegen die Variante ohne Netz (`runs/skala/v9_x000.npz`), beide Seiten Rust mit Tiefe 8, frische Eröffnungen ab 11367. `sprt.py` nimmt dafür mit `--alt-wie` auch auf der alten Seite eine Modelldatei. Der direkte Vergleich hat bei 240 Partien einen Standardfehler von rund 20 Elo; der Umweg über v14 (Differenz zweier Messungen) hätte rund 28. Je λ das Netz mit dem kleinsten Prüffehler:

| Generation | Stellungen | Trainingstiefe | λ | Lernrate | Epoche | Partien | S / R / N | Elo-Differenz zu "ohne Netz" | SPRT (0 gegen +40) |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 1 050 087 | 6 | 0.5 | 1e-4 | 6 | 56 | 24 / 22 / 10 | +89 ± 32 | angenommen, LLR +3.01 |
| 1 | 1 050 087 | 6 | 0.8 | 1e-4 | 6 | 240 | 91 / 59 / 90 | +1 ± 21 | nicht entschieden, LLR -1.65 |
| 1 | 1 050 087 | 6 | 0.95 | 1e-4 | 4 | 80 | 49 / 11 / 20 | +132 ± 38 | angenommen, LLR +3.86 |

Vorsicht bei der Lesart: Ein SPRT, der früh an der Schranke endet, überschätzt die Differenz, und es sind drei Tests ohne Korrektur. Dass λ 0.5 und 0.95 klar gewinnen, λ 0.8 dazwischen aber nichts bringt, ist als Verlauf nicht plausibel. Die beiden angenommenen Netze wurden deshalb mit fester Partienzahl nachgemessen (alpha = beta = 1e-9, damit der Test nicht vorzeitig endet; Eröffnungen 11555 bis 11795):

| λ | Lernrate | Epoche | Partien | S / R / N | Punkte | Elo-Differenz zu "ohne Netz" |
|---|---|---|---|---|---|---|
| 0.5 | 1e-4 | 6 | 240 | 102 / 73 / 65 | 57.7 % | +54 ± 18 |
| 0.95 | 1e-4 | 4 | 240 | 130 / 55 / 55 | 65.6 % | **+112 ± 21** |

Beide bestätigen sich auf neuen Eröffnungen, mit kleinerer Differenz als im früh beendeten Test (+54 statt +89, +112 statt +132). Das Netz mit λ 0.95 liegt gut fünf Standardfehler über der Variante ohne Netz. Warum λ 0.8 nichts bringt, ist nicht geklärt; gemessen ist dort nur ein Netz.

**Gegen v14 trägt der Gewinn nicht.** Dasselbe Netz (λ 0.95) gegen v14, SPRT 0 gegen +40, Eröffnungen 11795 bis 11915: 107 / 48 / 85 aus 240 Partien, 54.6 %, **+32 ± 20**, nicht entschieden (LLR +1.27). Die drei Paarungen passen nicht zusammen:

| Paarung | Elo-Differenz |
|---|---|
| ohne Netz gegen v14 | +38 ± 20 |
| Generation 1 gegen ohne Netz | +112 ± 21 |
| Generation 1 gegen v14 | +32 ± 20 |

Wären die Differenzen additiv, müsste Generation 1 rund 150 vor v14 liegen; gemessen sind 32, der Abstand zur Erwartung beträgt rund 118 bei einem Standardfehler von rund 35. Gegen v14 ist das trainierte Netz also nicht besser als gar kein Netz. Naheliegende Erklärung, nicht geprüft: Das Netz hat aus Partien gelernt, in denen die Engine ohne Netz gegen sich selbst spielt, und kennt damit genau die Fehler dieses einen Gegners. Der Vorsprung im direkten Vergleich wäre dann zum Teil gegnerspezifisch. Ob er allgemein gilt, entscheidet die Messlatte gegen Stockfish.

**Generation 1 auf der Messlatte.** Netz λ 0.95, Lernrate 1e-4, Epoche 4 (`runs/g1/netze/l0.95_lr1e-4_e4.npz`, nicht eingetragen), gemessen wie die Basislinie: Rust, Tiefe 8, Stockfish 0.2 s/Zug, je 200 Partien, 9 Prozesse, dieselben Eröffnungen. Punkte von 200:

| Stufe | v14 | ohne Netz | Generation 1 | Generation 1: S / R / N |
|---|---|---|---|---|
| 1400 | 194.5 | 193.0 | 194.5 | 193 / 3 / 4 |
| 1600 | 133.0 | 130.0 | 139.0 | 137 / 4 / 59 |
| 1800 | 119.5 | 101.5 | 124.5 | 121 / 7 / 72 |
| 2000 | 72.5 | 74.0 | 89.5 | 87 / 5 / 108 |
| **Messlatte** | **1848 ± 15** | **1821 ± 15** | **1884 ± 15** | |

Ergebnis: Das über die Rust-Suche trainierte Netz ist auf der Messlatte **63 Elo stärker als die Engine ohne Netz** (Standardfehler der Differenz rund 21, also drei Standardfehler) und auf keiner Stufe schwächer. Der Selbstvergleich (+112) hat wie erwartet überschätzt. Gegenüber v14 sind es +36 bei demselben Standardfehler; das ist eine Tendenz, kein gesicherter Vorsprung, und deckt sich mit dem SPRT gegen v14 (+32 ± 20). Es ist das erste Mal in diesem Projekt, dass ein mit TD-Leaf weitertrainiertes Netz auf der Messlatte mehr bringt als gar kein Netz.

Einschränkungen: eine Messung je Variante, je 800 Partien; ausgewählt wurde das Netz als bestes von drei im Selbstvergleich, nicht auf der Messlatte. Die Trainingsdaten stammen aus Tiefe 6, gespielt wird mit Tiefe 8; ob Daten aus Tiefe 8 mehr brächten, ist weiterhin ungeprüft.

**Generation 2, Daten** (`runs/g2/daten`, 2026-12-07). Gespielt mit dem besten Netz der Generation 1 (λ 0.95, Epoche 4), sonst wie Generation 1 (Tiefe 6, epsilon 0.02), Seed 2: 8910 Partien, 1 157 822 Zeilen, davon 1 050 012 lernbar; Abweichungen 0, Lücken 0; 364 000 lernbare Stellungen/h. 7936 Partien enden entschieden, 970 remis (Generation 1: 694), 4 am Zuglimit.

Die Suchwerte enthalten jetzt die Ausgabe des Netzes, und die Lernziele für V sind entsprechend grösser: mittlerer Betrag 0.149 bei λ 0.5, 0.165 bei λ 0.8, 0.214 bei λ 0.95 (Generation 1: 0.025, 0.051, 0.128). Das Netz der Generation 1 hat auf diesen Blättern einen mittleren Betrag von 0.140.

**Generation 2, Training.** 996 137 Lern- und 53 875 Prüfstellungen. Fehlerquadrat auf den Prüfstellungen, in Klammern die Epoche; "Start" ist das Netz, von dem aus gelernt wird, vor dem ersten Schritt:

| Start | Daten | λ | Lernrate | Fehlerquadrat Start | Fehlerquadrat bestes | mittlerer Betrag V |
|---|---|---|---|---|---|---|
| Generation 1 | G2 | 0.5 | 3e-5 | 0.00366 | 0.00299 (4) | 0.151 |
| Generation 1 | G2 | 0.5 | 1e-4 | 0.00366 | 0.00302 (2) | 0.151 |
| Generation 1 | G2 | 0.8 | 3e-5 | 0.00943 | 0.00657 (6) | 0.167 |
| Generation 1 | G2 | 0.8 | 1e-4 | 0.00943 | 0.00663 (2) | 0.167 |
| Generation 1 | G2 | 0.95 | 3e-5 | 0.03506 | 0.02202 (6) | 0.206 |
| Generation 1 | G2 | 0.95 | 1e-4 | 0.03506 | 0.02217 (2) | 0.207 |
| Generation 1 | G1 + G2 | 0.95 | 3e-5 | 0.03583 | 0.02457 (6) | 0.182 |
| V = 0 | G2 | 0.95 | 1e-4 | 0.12951 | 0.02355 (6) | 0.209 |
| V = 0 | G1 + G2 | 0.95 | 1e-4 | 0.13132 | 0.02492 (4) | 0.184 |

Fast der ganze Gewinn fällt in die erste Epoche, danach ändert sich wenig. Die Ausgabe wächst von Generation zu Generation (bei λ 0.95 von 0.12 auf 0.21): Die Ziele enthalten das eigene V, und der Partieausgang ±1 zieht bei grossem λ weiter nach aussen. Die beiden Zeilen mit G1 + G2 haben doppelt so viele Prüfstellungen (106 970: die letzten 5 % aller Partien, alle aus G2) und sind mit den anderen nur ungefähr vergleichbar.

**Generation 2, Spielstärke.** Zuerst gegen das beste Netz der Generation 1 (λ 0.95, Epoche 4), beide Rust mit Tiefe 8, SPRT 0 gegen +40, Eröffnungen 11915 bis 11975:

| Generation | Stellungen | Trainingstiefe | Start | λ | Lernrate | Epoche | Partien | S / R / N | Elo-Differenz zu Generation 1 | SPRT |
|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 1 050 012 | 6 | Generation 1 | 0.95 | 3e-5 | 6 | 32 | 17 / 11 / 4 | +150 ± 42 | angenommen, LLR +3.92 |
| 2 | 1 050 012 | 6 | Generation 1 | 0.8 | 3e-5 | 6 | 88 | 49 / 16 / 23 | +106 ± 36 | angenommen, LLR +3.08 |

Beide Tests enden früh und überschätzen deshalb; der erste nach der kleinsten zulässigen Zahl von 16 Paaren. Nach der Erfahrung mit Generation 1 (Selbstvergleich +112, Messlatte +63, gegen v14 kaum etwas) sagt der direkte Vergleich nur, dass die Richtung stimmt.

**Generation 2 auf der Messlatte.** Netz λ 0.95, Lernrate 3e-5, Epoche 6 (`runs/g2/netze/l0.95_lr3e-5_e6.npz`, nicht eingetragen), gemessen wie zuvor: Rust, Tiefe 8, Stockfish 0.2 s/Zug, je 200 Partien, 9 Prozesse. Punkte von 200:

| Stufe | v14 | ohne Netz | Generation 1 | Generation 2 | Generation 2: S / R / N |
|---|---|---|---|---|---|
| 1400 | 194.5 | 193.0 | 194.5 | 191.5 | 190 / 3 / 7 |
| 1600 | 133.0 | 130.0 | 139.0 | 153.0 | 148 / 10 / 42 |
| 1800 | 119.5 | 101.5 | 124.5 | 121.0 | 118 / 6 / 76 |
| 2000 | 72.5 | 74.0 | 89.5 | 93.5 | 88 / 11 / 101 |
| **Messlatte** | **1848 ± 15** | **1821 ± 15** | **1884 ± 15** | **1900 ± 15** | |

Ergebnis: Generation 2 liegt **79 Elo über der Engine ohne Netz** (Standardfehler der Differenz rund 21, knapp vier Standardfehler) und 52 über v14 (gut zwei Standardfehler). Gegenüber Generation 1 sind es **+16 bei einem Standardfehler von rund 22**: kein gesicherter Fortschritt. Die Stufen zeigen kein einheitliches Bild (1600 und 2000 besser, 1400 und 1800 schlechter als Generation 1). Der direkte Vergleich (+150 und +106 gegen Generation 1) hat wieder stark überschätzt.

Vorbehalt zur Messung: Der Rechner lief bis 09:28 auf Akku (Ladung von 95 % auf 37 %), danach am Netz; die Stufen 1400 und 1600 und der grössere Teil der Stufe 1800 fallen in die Zeit auf Akku. Der Stromsparmodus war aus. Die eigene Engine rechnet mit fester Tiefe, Stockfish mit festem Zeitbudget; ob Stockfish auf Akku weniger weit rechnet und die Zahl dadurch zu hoch ausfällt, ist nicht gemessen. Die Messungen von v14, ohne Netz und Generation 1 liefen am Netz. Nachtrag: am Netz wiederholt, siehe [v15](#v15).

**Generation 2 gegen v14.** Dasselbe Netz gegen v14, beide Rust mit Tiefe 8, feste 240 Partien (alpha = beta = 1e-9), Eröffnungen 11975 bis 12095, Rechner am Netz: 155 / 33 / 52, 71.5 %, **+159 ± 24**. Im Protokoll steht wegen der engen Schranken "nicht entschieden"; mit den üblichen Schranken (0 gegen +40, ±2.94) wäre der Test bei der ersten zulässigen Prüfung nach 32 Partien angenommen worden (LLR +7.81), am Ende steht LLR +13.90. Generation 1 kam gegen denselben Gegner auf +32 ± 20.

| Paarung (Tiefe 8) | Elo-Differenz im Selbstvergleich | Differenz auf der Messlatte |
|---|---|---|
| ohne Netz gegen v14 | +38 ± 20 | -27 ± 21 |
| Generation 1 gegen ohne Netz | +112 ± 21 | +63 ± 21 |
| Generation 1 gegen v14 | +32 ± 20 | +36 ± 21 |
| Generation 2 gegen Generation 1 | +150 ± 42 und +106 ± 36 (früh beendet) | +16 ± 22 |
| Generation 2 gegen v14 | +159 ± 24 | +52 ± 21 |

Gegen v14 ist Generation 2 im direkten Spiel klar stärker, anders als Generation 1. Der Sprung von Generation 1 zu Generation 2 beträgt im Selbstvergleich über 100 Elo, auf der Messlatte 16. Selbstvergleiche zwischen diesen Netzen sagen also die Richtung, nicht die Grösse. Naheliegende Erklärung, nicht geprüft: Die Netze lernen aus Partien der eigenen Familie (gleiche Suche, gleiches Φ) und nutzen deren Schwächen; gegen Stockfish zählt das weniger. Generation 2 direkt gegen die Engine ohne Netz ist nicht gemessen.

**Befund.** Alle Netze aus rund 1.05 Millionen lernbaren Stellungen, erzeugt bei Tiefe 6, gemessen bei Tiefe 8. Fehlerangaben sind Standardfehler.

| Generation | Stellungen | Trainingstiefe | λ | Lernrate | Epoche | Vergleich | SPRT | Elo-Differenz | Messlatte |
|---|---|---|---|---|---|---|---|---|---|
| 0 (ohne Netz) | - | - | - | - | - | gegen v14 | nicht entschieden, 240 Partien | +38 ± 20 | 1821 ± 15 |
| 1 | 1 050 087 | 6 | 0.5 | 1e-4 | 6 | gegen ohne Netz | angenommen nach 56; fest 240 | +54 ± 18 | - |
| 1 | 1 050 087 | 6 | 0.8 | 1e-4 | 6 | gegen ohne Netz | nicht entschieden, 240 Partien | +1 ± 21 | - |
| 1 | 1 050 087 | 6 | 0.95 | 1e-4 | 4 | gegen ohne Netz | angenommen nach 80; fest 240 | +112 ± 21 | 1884 ± 15 |
| 1 | | | 0.95 | 1e-4 | 4 | gegen v14 | nicht entschieden, 240 Partien | +32 ± 20 | |
| 2 | 1 050 012 | 6 | 0.8 | 3e-5 | 6 | gegen Generation 1 | angenommen nach 88 | +106 ± 36 | - |
| 2 | 1 050 012 | 6 | 0.95 | 3e-5 | 6 | gegen Generation 1 | angenommen nach 32 | +150 ± 42 | 1900 ± 15 |
| 2 | | | 0.95 | 3e-5 | 6 | gegen v14 | fest 240 (üblicher SPRT: angenommen nach 32) | +159 ± 24 | |

- **Die Frage des Auftrags ist mit Ja beantwortet.** Ein über die Rust-Suche mit TD-Leaf trainiertes Netz ist bei 8 Halbzügen stärker als die Engine ohne Netz: auf der Messlatte +63 ± 21 (Generation 1) und +79 ± 21 (Generation 2), im direkten Vergleich +112 ± 21 (Generation 1).
- **Die zweite Generation bringt auf der Messlatte keinen gesicherten Zuwachs** (+16 ± 22 gegen Generation 1), im Selbstvergleich dagegen einen grossen. Von der Abbruchregel (mehr als zwei Generationen ohne Fortschritt) ist das nicht erfasst: Beide Generationen liegen klar über der Variante ohne Netz.
- **λ 0.95 ist in Generation 1 das beste der drei gemessenen λ** (+112 gegen +54 und +1). In Generation 2 liegt es im Selbstvergleich vor λ 0.8 (+150 ± 42 gegen +106 ± 36), der Unterschied ist nicht gesichert. Gespielt hat je λ nur das Netz mit dem kleinsten Prüffehler; wie die Lernrate auf die Spielstärke wirkt, ist damit nicht gemessen. In Generation 2 fällt fast der ganze Lerngewinn in die erste Epoche.
- **Die Netzausgabe wächst** (mittlerer Betrag 0.12 in Generation 1, 0.21 in Generation 2, mehr als v9 mit Skala 1.5, das im SPRT klar verlor). Bisher schadet das nicht; ob es in einer dritten Generation kippt, ist offen.

Einschränkungen: je Variante eine Messlatte mit 800 Partien; die Netze wurden im Selbstvergleich ausgewählt, nicht auf der Messlatte; die erste Messlatte von Generation 2 lief zum Teil auf Akku (am Netz wiederholt, siehe [v15](#v15)); Daten aus Tiefe 6, Spiel bei Tiefe 8, Daten aus Tiefe 8 sind ungeprüft; warum λ 0.8 in Generation 1 nichts bringt, ist ungeklärt. Das Netz der Generation 2 (λ 0.95) ist als v15 eingetragen.

### v15

Eingetragen am 2026-12-07: das Netz der Generation 2 (λ 0.95, Lernrate 3e-5, Epoche 6) als `models/full_v15.npz`, gleicher Hash wie `runs/g2/netze/l0.95_lr3e-5_e6.npz`. Suche wie v14: Rust über UCI, Tiefe 8, gleiche Optionen. Aktiv bleibt v9.

**Messlatte am Netz wiederholt.** `python -m Code.rl.messlatte --version v15 --workers 9`, Stockfish 19 mit 0.2 s/Zug, je 200 Partien, dieselben Eröffnungen wie bei der ersten Messung. Der Rechner hing durchgehend am Netz und schlief nicht; der Stromzustand wurde alle 2 Minuten protokolliert (`runs/g2/messlatte_v15_strom.log`, nicht im Repo). Die Rechnerlast wurde wie bei den früheren Messungen nicht protokolliert. Punkte von 200:

| Stufe | v14 | ohne Netz | Generation 1 | v15, erste Messung (teils Akku) | v15 am Netz | v15 am Netz: S / R / N |
|---|---|---|---|---|---|---|
| 1400 | 194.5 | 193.0 | 194.5 | 191.5 | 196.0 | 196 / 0 / 4 |
| 1600 | 133.0 | 130.0 | 139.0 | 153.0 | 159.5 | 158 / 3 / 39 |
| 1800 | 119.5 | 101.5 | 124.5 | 121.0 | 128.5 | 124 / 9 / 67 |
| 2000 | 72.5 | 74.0 | 89.5 | 93.5 | 102.5 | 100 / 5 / 95 |
| **Messlatte** | **1848 ± 15** | **1821 ± 15** | **1884 ± 15** | **1900 ± 15** | **1938 ± 16** | |

Ergebnis: **1938 ± 16**. Diese Zahl steht in der Registry als Messlatte von v15, die erste Messung daneben als `messlatte_akku`. Der Abstand beträgt +90 zu v14, +117 zur Engine ohne Netz und +54 zu Generation 1, jeweils bei einem Standardfehler der Differenz von rund 22.

Die zweite Messung liegt auf allen vier Stufen über der ersten, insgesamt um 38 Elo. Woher der Unterschied kommt, ist offen. Die eigene Engine rechnet mit fester Tiefe, ihre Züge hängen also nicht von der Rechenzeit ab. Stockfish rechnet mit festem Zeitbudget und spielt deshalb auch bei denselben Eröffnungen nicht dieselben Partien. Der Akku hätte in die Gegenrichtung gewirkt: Ein langsamerer Stockfish hätte die erste Zahl erhöht, nicht gesenkt. Zusätzliche Last auf dem Rechner während der zweiten Messung würde Stockfish schwächen und die Zahl in die beobachtete Richtung verschieben. Laut Energieprotokoll lief von 21:30 bis zum Ende der Messung in Chrome eine Videowiedergabe ("Video Wake Lock"), während der ersten Messung nicht. Die Last selbst ist nicht protokolliert. Auch Streuung ist möglich. Weil beide Messungen dieselben Eröffnungen spielen, sind sie aber nicht unabhängig, und der Unterschied ist weniger zufällig, als der Standardfehler der Differenz von rund 22 nahelegt.

Für die Vergleiche folgt daraus: v14, die Variante ohne Netz und Generation 1 sind je nur einmal gemessen. Zwei Messungen derselben Engine liegen hier 38 Elo auseinander. Eine einzelne Differenz von 20 bis 40 Elo trägt deshalb wenig. In beiden Messungen ist v15 klar stärker als v14 (+52 und +90, direkt +159 ± 24) und als die Engine ohne Netz (+79 und +117). Ob v15 stärker ist als Generation 1, bleibt offen: Die erste Messung ergab +16, die zweite +54.

### Offen

- **Lizenz.** `shakmaty` steht unter GPL-3.0-or-later, das Projekt unter MIT. Das gebaute Programm `schach-engine` ist damit GPL-3.0; die Python-Seite spricht es nur als eigenen Prozess über UCI an. Vor einer Weitergabe des Programms klären.
- **Lichess-Bot.** `Code/lichess_bot.py` lädt Versionen noch über den Python-Pfad und kann v14 und v15 nicht spielen. Für Partien mit Uhr braucht die Engine zudem eine bessere Zeiteinteilung als die 40-Prozent-Regel.
- **Prüfstand.** `Code/rl/testbench.py` rechnet alle Versionen über den Python-Pfad und kennt das Feld `"uci"` nicht; v14 und v15 fehlen im Prüfbericht wie schon v12 und v13.
- **Aktive Version.** Aktiv bleibt v9; v14 und v15 sind eingetragen, nicht aktiviert.
- **Training über die Rust-Suche.** Gemessen bis Generation 2, eingetragen als v15 (Messlatte am Netz 1938 ± 16). Offen: eine dritte Generation, Daten aus Tiefe 8, Generation 2 direkt gegen die Engine ohne Netz.
- Weiterhin offen wie oben: render.com.
