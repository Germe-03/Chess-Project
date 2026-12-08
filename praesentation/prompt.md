Erstelle eine PowerPoint-Präsentation (5-10 Minuten, Ziel rund 8 Minuten) über den Reinforcement-Learning-Teil des Schach-Projekts in ~/Desktop/chess. Anspruch: so gut, dass sie ohne Nacharbeit gehalten werden kann. Jede Aussage ist sichtbar gemacht (Diagramm, Animation, Video), statt als Text auf der Folie zu stehen.

## Rahmen

- Publikum: Modul Reinforcement Learning, FHNW, HS 2026 (Dozierende und Mitstudierende) [zu bestätigen: Publikum, Namen der Vortragenden, Zeitlimit]. Vor dem Folienplan einmal gesammelt nachfragen: Publikum, Namen, Zeitlimit. Nichts davon erfinden. Verständlich für jemanden mit nur leichten KI/IT/ML-Kenntnissen: Jeder Fachbegriff (Halbzug, neuronales Netz, Elo, Reinforcement Learning, TD-Leaf, SPRT) wird beim ersten Auftreten in einem Satz erklärt, am besten mit Bild statt Formel. Sprache Deutsch (de-CH, ss statt ß, kein Em-Dash).
- Repo: ~/Desktop/chess, Branch training-rust. origin = Germe-03/Chess-Project ist Davids Repo: nie dorthin pushen, keine PRs oder Issues, main nicht anfassen, abgabe/ nicht anfassen (das ist Davids AIOps-Abgabe). Für diese Aufgabe sind keine Commits nötig.
- Alles entsteht in ~/Desktop/chess/runs/praesentation/ (runs/ ist gitignored): media/, charts/, scripts/, die .pptx, sprechertext.md. Keine Projekt-Abhängigkeiten ändern. Für python-pptx, matplotlib usw. eine eigene venv unter runs/praesentation/.venv anlegen. Das Projekt-venv (~/Desktop/chess/.venv) nur zum Ausführen des Projektcodes benutzen (Partien aufzeichnen, Netze laden).
- Werkzeuge: Skill anthropic-skills:pptx. ffmpeg, node/npx, Google Chrome, LibreOffice (soffice), Keynote und PowerPoint sind installiert.

## Quellen (alle Zahlen nur von hier, nichts schätzen oder runden, ohne es zu sagen)

- README.md, Teil B: Lernverfahren (V(s), TD(λ), TD-Leaf, Reward Shaping mit Φ, Endspiele kqk/krk, Versionen v1 bis v11)
- docs/rust-suche.md: Plateau bei 4 Halbzügen, Entscheidung für Rust, Tempo und Tiefe, v14, Netz bei 8 Halbzügen, Training über die Rust-Suche (Generation 1 und 2), v15, Grenzen
- models/registry.json: alle Versionen mit Notes und Resultaten
- messlatte/ergebnisse.json, messlatte/stufen.jsonl: Messlatte gegen Stockfish 19 (Stufen 1400 bis 2000, je 200 Partien, 0.2 s/Zug)
- messlatte/sprt.jsonl: alle direkten Vergleiche (SPRT)
- runs/g1/, runs/g2/: erzeugung.log (Partien, Stellungen), netze/*.csv (je Epoche: quadrat = Prüffehler, v_betrag = mittlerer Betrag von V), netze/*.npz (Netze je Epoche)
- Code/rl/valuenet.py (774 Merkmale -> 512 ReLU -> 1 tanh, NumPy), Code/rl/features.py, Code/rl/shaping.py, engine/ (Rust, UCI)

Kernzahlen zum Gegenprüfen (stehen in den Quellen): Messlatte v9 1250 (Tiefe 2), v11 1381 (3), v11.1 1463 (4) - diese drei auf einem anderen Rechner gemessen; ab 2026-12-03 alles auf dem M3 Pro: v11.1 1479, v12 1495, v13 1489, v14 1848 (8, gleiches Netz wie v13), ohne Netz 1821, Generation 1 1884, v15 1938 ± 16 (erste Messung teils auf Akku: 1900 ± 15). Python 10 000 bis 17 000 Stellungen/s, Rust rund 700 000 auf einem Kern. Generation 1: 9134 Partien, 1 050 087 lernbare Stellungen; Generation 2: 8910 Partien, 1 050 012. v15 direkt gegen v14: +159 ± 24 aus 240 Partien.

Ehrlichkeit: Die Zahlen heissen "Messlatte gegen Stockfish 19 (0.2 s/Zug)", sie sind keine FIDE-Elo. Fehlerangaben (±) immer zeigen. Grenzen gehören auf eine eigene Folie: Selbstvergleiche überschätzen; zwei Messungen von v15 liegen 38 auseinander, die Ursache ist offen; ob Generation 2 stärker ist als Generation 1, ist offen (+16 bzw. +54). Wer was gebaut hat, nicht behaupten; Namen nur aus der Bestätigung oben.

## Geschichte (eine Botschaft pro Folie, 12 bis 15 Folien, mit Sprechertext und Zeit je Folie)

1. Opener: das Brag-Video runs/brag-output/brag.mp4 (rund 20 s, falls vorhanden; sonst ein starkes Titelbild mit Brett). Titel und Kernaussage "Von 1489 auf 1938" (v13, letzte Python-Version, gegen v15, beide auf dem M3 Pro; nicht 1250, das lief auf einem anderen Rechner).
2. Die Aufgabe: Die Engine lernt eine Bewertung V(s) aus Selbstspiel; der Zug entsteht durch Vorausrechnen. Was ist RL hier und was nicht (Suche ist klassisch).
3. Wie die Engine einen Zug findet: Animation Stellung -> 774 Merkmale -> Netz V(s) plus Potential Φ -> Alpha-Beta-Suche über einen Baum -> Zug. Den Suchbaum wachsen lassen (Tiefe 2, 4, 8) und zeigen, wie viele Stellungen das sind.
4. Das Netz: Architektur 774 -> 512 -> 1 (397 313 Parameter, nachrechnen), Eingabe als 12 x 64 Figurenfelder plus Zusatzmerkmale (aus features.py ablesen). Visualisierung "was das Netz gelernt hat": Heatmaps je Figur, wie V sich ändert, wenn man die Figur in einer festen Stellung auf jedes Feld stellt, für das handgeschriebene Potential Φ, das Netz von v13/v14 (models/full_v13.npz) und v15 nebeneinander, also vor und nach dem Selbstspiel über Rust. Generation 0 nicht zeigen: V = 0 ergibt eine leere Karte.
5. Wie gelernt wird: TD-Leaf(λ) als Schleife animiert: Selbstspiel -> Blattstellung und Suchwert je Zug -> λ-Return als Lernziel -> Gradientenschritt -> neues Netz -> nächste Generation. λ an einer kurzen Beispielpartie zeigen (wie weit der Ausgang zurückwirkt).
6. Erste Etappe kurz: Endspiele kqk/krk, dann ganze Partien mit Reward Shaping, v1 bis v9 (nur das Nötigste, 30 s).
7. Das Plateau: Diagramm Messlatte über die Versionen (Punkte vom anderen Rechner sichtbar abgesetzt). v12 und v13 schlagen ihren Vorgänger direkt (+52, +62) und bleiben auf der Messlatte bei rund 1490. Folgerung: Die Suchtiefe begrenzt.
8. Rust: 10 000 bis 17 000 gegen rund 700 000 Stellungen pro Sekunde; Tiefe 4 -> 8 mit gleichem Netz: 1489 -> 1848. Tabelle "jeder Halbzug mehr" als animierter Balken.
9. Das Netz trainiert sich selbst über die Rust-Suche: Generation 0 -> 1 -> 2, Datenmengen, Lernkurven aus runs/g*/netze/*.csv (Prüffehler je Epoche, mittleres |V| wächst von 0.12 auf 0.21).
10. Spielvideo 1: v15 gegen Stockfish 1800 (eine gewonnene Partie), mit Bewertungsbalken, zeitgerafft.
11. Spielvideo 2: v15 gegen v14 oder v15 gegen v13 (Tiefe 8 gegen 4): sichtbar machen, was die tiefere Suche plus das neue Netz anders spielt.
12. Wie gemessen wird: SPRT gegen den Vorgänger, dann Messlatte gegen Stockfish auf vier Stufen. Diagramm "Selbstvergleich gegen Messlatte" (Tabelle in docs/rust-suche.md): Der direkte Vergleich überschätzt systematisch.
13. Ergebnis v15: Messlatte 1938 ± 16, Stufenbalken v14 / ohne Netz / Generation 1 / v15.
14. Grenzen und Ausblick: siehe Ehrlichkeit oben; offen sind eine dritte Generation, Trainingsdaten aus Tiefe 8, Lichess-Bot mit Uhr.
15. Schluss: eine Zeile plus das Brag-Video als Loop oder Standbild.

Das Brag-Video gibt es in zwei Fassungen: runs/brag-output/brag.mp4 (21 s) und runs/brag-output/lang/brag.mp4 (50 bis 60 s, mit Erklärungen für Laien). Als Opener passt die kurze, die lange kann als Zusammenfassung am Schluss oder separat dienen.

## Assets

- Spielvideos: Partien mit `python -m Code.rl.schaukampf --a v15 --b sf1800 --partien 4` (und v15 gegen v14/v13) aufzeichnen; die HTML-Ausgabe in runs/schaukampf/ hat Brett, Bewertungsbalken und Zugliste. Daraus MP4 rendern (Headless-Chrome-Frames einer zeitgesteuerten Wiedergabe, oder eigenes Rendering mit python-chess), 1920x1080, H.264, 20 bis 40 s je Video, mit Posterbild. Die beste Partie anhand des Ergebnisses und eines klaren Verlaufs auswählen, nicht die erste. Nicht starten, solange eine Messlatte läuft.
- Diagramme: einheitlicher Stil, Farben und Schrift aus web/index.html bzw. Code/rl/schaukampf.html, gross lesbar (ab 20 pt im Bild), Achsen beschriftet, Fehlerbalken.
- Animationen: PowerPoint-Animationen (Erscheinen, Morph) oder kurze MP4-Clips, wo Bewegung die Erklärung trägt (Suchbaum, TD-Leaf-Schleife). Kein Effekt ohne Aussage.
- Design: 16:9, ruhiges dunkles oder helles Theme passend zum Projekt, grosse Zahlen, höchstens rund 15 Wörter Fliesstext pro Folie, alles Weitere in den Sprechertext.

## Vorgehen

1. Zuerst runs/praesentation/folienplan.md: je Folie Botschaft, Visual, Quelle der Zahlen, Sekunden. Summe 7 bis 9 Minuten. Dann bauen.
2. Asset-Produktion (Videos, Diagramme, Heatmaps) parallel mit Subagenten, wenn das Kontextbudget es verlangt.
3. Sprechertext in die Notizen jeder Folie und als runs/praesentation/sprechertext.md; natürlich gesprochen, nicht vorlesen, was auf der Folie steht.

## Prüfen, bevor "fertig" gesagt wird

- Mit soffice nach PDF und PNG wandeln und jede Folie ansehen: Überläufe, Kontrast, Lesbarkeit, Ausrichtung. Fehler beheben und neu prüfen.
- Jedes Video mit ffprobe prüfen (Dauer, Auflösung, Codec) und in der .pptx eingebettet (nicht verlinkt) mit Posterbild. Ehrlich angeben, ob das Abspielen in PowerPoint tatsächlich getestet wurde oder nicht.
- Jede Zahl auf den Folien gegen die Quelle abgleichen; Liste "Zahl -> Datei" in folienplan.md.
- Am Ende: Pfad der .pptx mit Öffnen-Befehl, Dauer laut Sprechertext, was geprüft ist und was nicht.
