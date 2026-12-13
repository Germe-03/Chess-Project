# Chess-Project — Schach-Assistent

Web-Service, der zu einer Schachstellung den besten Zug liefert und gegen den man
auch selbst spielen kann. Stellungen lassen sich als FEN eingeben oder per
Screenshot einfügen. Die Oberfläche folgt den Prinzipien der
Mensch-Maschine-Interaktion. Live: https://chess-project-sebj.onrender.com

### Video: der Reinforcement-Learning-Teil in 64 Sekunden

[![Video: Ein Schachprogramm, das sich Schach selbst beibringt](praesentation/RL-Video.jpg)](praesentation/RL-Video.mp4)

Ohne Sprache, mit Musik: vom ersten Matt im Endspiel über ganze Partien und die
Suche in Rust bis zum Netz, das aus eigenen Partien lernt (1938 auf der Messlatte
gegen Stockfish 19, keine FIDE-Elo). Bild anklicken zum Abspielen.

## Ein Projekt, zwei Module

Das Repository gehört zu zwei FHNW-Modulen. Beide arbeiten am selben
Schach-Assistenten, aber mit getrennten Aufgaben und getrennten Ordnern:

| | Reinforcement Learning | AI Operations |
|---|---|---|
| Frage | Wie lernt die Engine gute Züge? | Wie wird die Engine automatisch und sicher betrieben? |
| Inhalt | Self-Play-Training der Bewertungsfunktion, Alpha-Beta-Suche, Modellversionen v1 bis v11, Prüfstand | lokale API (1.1), Deployment auf render.com (1.2), Azure ML AutoML (2), Supply Chain (3.1), Guardrail (3.2) |
| Ordner | `Code/rl/`, `models/`, `testbench/`, `messlatte/`, `theorie/`, `azure_ml/training/` | `Code/main.py`, `Code/azure_lage.py`, `render.yaml`, `azure_ml/` (ohne `training/`), `ops/`, `security/`, `.github/`, `abgabe/` |
| Doku | [Teil B](#teil-b-reinforcement-learning) | [Teil A](#teil-a-ai-operations), Projektarbeit und Videos in `abgabe/` |

**Die Schnittstelle ist schmal:** Das RL-Modul liefert Modelldateien
(`models/*.npz`) mit einem Eintrag im Manifest `models/registry.json`. Der
Dienst lädt die aktive Version, liefert sie aus und überwacht die Dateien mit
Prüfsummen (`models/SHA256SUMS`). Wie ein Modell trainiert wurde, spielt für den
Betrieb keine Rolle, und das Training kennt weder render.com noch die Guardrail.

**Berührungspunkte:** Die Versionen v8 und v9 wurden auf Rechnern von Azure ML
trainiert (`azure_ml/training/`), also auf der Infrastruktur aus AI Operations.
Umgekehrt stammen die Daten für das AutoML-Modell aus Aufgabe 2 aus Partien des
RL-Prüfstands. Gemeinsam genutzt werden die Stellungserkennung
(`Code/vision/`), die Oberflächen (`web/`) und die Testsuite (`tests/`), siehe
[Teil C](#teil-c-gemeinsam-genutzt).

## Projektstruktur

```
Gemeinsam
  Code/vision/         Stellungserkennung aus Screenshots
  web/                 Oberflächen: Analyse, Spielen, Prüfstand, Engine-Test
  tests/               Testsuite (pytest), kommt ohne Netzzugriff aus
  requirements.txt     Abhängigkeiten des Dienstes (requirements-dev.txt für die Tests)

AI Operations
  Code/main.py         FastAPI-App: API und Oberflächen ausliefern (1.1)
  render.yaml          render.com Blueprint, Infrastructure as Code (1.2)
  azure_ml/            AutoML: Merkmale, Datensatz, Daten, Notebook, Anleitung (2)
  Code/azure_lage.py   Aufruf des Azure-ML-Endpoints für POST /lage (2)
  ops/                 Prüfsummen, Schlüssel-Suche, Nachbau der Guardrail (3.1, 3.2)
  security/            Guardrail-Regeln und Prüfberichte (3.1, 3.2)
  .github/             GitHub Actions (Supply-Chain-Prüfung) und Dependabot (3.1)
  abgabe/              Projektarbeit (Word, PDF), Präsentation, Screenvideos

Reinforcement Learning
  Code/rl/             Umgebung, Training, Suche, Messungen, Registry
  models/              trainierte Modelle (.npz) und registry.json
  azure_ml/training/   Start der RL-Trainings auf Azure ML (v8, v9)
  testbench/           Prüfstand: 50 Teststellungen und Bericht für /test
  messlatte/           Messlatte gegen Stockfish in Stufen (v11)
  theorie/             Eröffnungsbuch und Endspieltabellen (v10)
  logs/, runs/         Trainingsprotokolle und Lauf-Mappen (nicht im Repo)
  tools/               Stockfish zum Messen (nicht im Repo, 103 MB)
```

Stockfish wird **nur zum Messen** gebraucht, nie zum Ausliefern. Die Datei lädt
beim Start ein eigenes neuronales Netz nach und würde die 512-MB-Instanz
sprengen; sie ist deshalb per `.gitignore` ausgeschlossen.

## Inhalt

- [Teil A: AI Operations](#teil-a-ai-operations): lokal starten, Deployment, API, Azure ML, Supply Chain, Guardrail
- [Teil B: Reinforcement Learning](#teil-b-reinforcement-learning): Lernverfahren, Training, Resultate, Modellversionen, Prüfstand
- [Teil C: Gemeinsam genutzt](#teil-c-gemeinsam-genutzt): Oberflächen, Tests, Stellungserkennung

# Teil A: AI Operations

Projektaufgaben des Moduls AI Operations (HS 2026). Die Projektarbeit, die
Präsentation und ein Screenvideo pro Aufgabe liegen in `abgabe/`.

## Lokal starten (Aufgabe 1.1 — DevOps lokal)

```bash
python -m venv .venv
.\.venv\Scripts\activate        # Windows
pip install -r requirements.txt
uvicorn Code.main:app --reload
```

- UI:      http://127.0.0.1:8000/
- API-Doku: http://127.0.0.1:8000/docs

## API (Aufgabe 1.1)

| Endpoint                     | Eingabe                        | Ausgabe                                     |
|------------------------------|--------------------------------|---------------------------------------------|
| `GET /health`                | –                              | `{"status":"ok"}`                           |
| `GET /versions`              | –                              | verfügbare Modellversionen, aktive markiert |
| `POST /best-move`            | `{fen, version?}`              | `{best_move, san, evaluation, engine, version, depth, pv}` |
| `POST /legal-moves`          | `{fen, square}`                | erreichbare Felder dieser Figur             |
| `POST /spielen/zug`          | `{fen, move, version?}`        | Stellung nach beiden Zügen, Status          |
| `POST /recognize`            | Bild, `side`, `flipped`        | erkannte Stellung, Sicherheit, Hinweis      |
| `POST /best-move-from-image` | Bild, `side`, `flipped`        | erkannte Stellung **und** bester Zug        |
| `POST /lage`                 | `{fen}`                        | `{lage, modell}`: wer besser steht, laut Azure ML |
| `GET /test/bericht.json`     | –                              | Prüfbericht des letzten Releases            |

Das Feld `engine` sagt, wer den Zug gewählt hat: `rl` oder `material`. Die Skala
von `evaluation` hängt davon ab — Centipawns bei `material`, erwarteter
Partieausgang in `[-1, 1]` bei `rl`. `version` nennt das antwortende Modell,
etwa `v2` oder `endspiel-queen`.

`depth` ist die Vorausschau in Halbzügen, mit der gerechnet wurde, und `pv` die
erwartete Zugfolge (Hauptvariante) in lesbarer Notation, beginnend mit dem
empfohlenen Zug — etwa `["Nc7+", "Kd7"]`. Ab Tiefe 2 ist `evaluation`
der Suchwert, also die Bewertung **nach** dem Vorausrechnen; bei Tiefe 1 bleibt
es wie bisher die Netzbewertung der Stellung selbst. `/spielen/zug` liefert
`depth` und `pv` ebenfalls.

## Deployment (Aufgabe 1.2 — DevOps Cloud, render.com)

Neuer **Web Service** auf render.com, mit diesem GitHub-Repo verbunden:

| Einstellung   | Wert                                                  |
|---------------|-------------------------------------------------------|
| Branch        | `main`                                                |
| Build Command | `pip install -r requirements.txt`                     |
| Start Command | `uvicorn Code.main:app --host 0.0.0.0 --port $PORT`   |
| Instance Type | Free                                                  |

Alternativ die mitgelieferte `render.yaml` als **Blueprint** verwenden.

Das Training braucht kein PyTorch und der Service auch nicht: Das Value-Netz ist
in reinem NumPy implementiert, die Modelldateien sind wenige hundert Kilobyte
gross. Damit bleibt die 512-MB-Instanz auf render.com ausreichend.

**Konfiguration über Umgebungsvariablen:**

| Variable | Standard | Bedeutung |
|---|---|---|
| `MAX_SEARCH_DEPTH` | `2` | Obergrenze der Vorausschau in Halbzügen. Auf der Free-Instanz (0.1 CPU) dauert ein Zug mit Tiefe 2 etwa 1 bis 3 Sekunden, mit Tiefe 3 eher 15 bis 30 — zu lang für eine Web-Anfrage. Lokal lässt sich die Grenze anheben. |
| `OPENBLAS_NUM_THREADS` (und `OMP_`/`MKL_`) | `1` | Rechenthreads von NumPy. Wird in `Code/main.py` gesetzt, bevor NumPy geladen wird. |
| `AZURE_ML_KEY` | – (geheim) | Schlüssel des Azure-ML-Endpoints für `/lage`. Nur im Render-Dashboard setzen, nie ins Repo. Ohne ihn ist die Funktion aus. |

**Warum ein einziger Rechenthread:** Nach der Aktivierung von v5 dauerte ein Zug
im Mittelspiel auf render.com rund 15 Sekunden — lokal sind es 0.09. Auch ein
einfacher Zug von v3 brauchte 1.2 statt 0.005 Sekunden, während Anfragen ohne
Rechnung (`/health`) schnell blieben. Alles Rechnende war rund 170-mal langsamer,
nicht nur 10-mal, wie die 0.1 CPU erwarten liessen. Die Ursache ist ein
bekanntes Containerproblem: NumPys Matrixbibliothek startet so viele Threads,
wie der Server Kerne hat, nicht so viele, wie dem Container zugeteilt sind. Die
Threads warten aktiv, verbrauchen dabei das Kontingent, und der Container
drosselt daraufhin den ganzen Prozess. Für die kleinen Matrizen hier bringt
Mehrfädigkeit ohnehin nichts.

Nach dem Fix, gemessen auf render.com mit v5 (Antwortzeit inklusive rund 0.3 s
Übertragung):

| Zug von v5 | vorher | nachher |
|---|---|---|
| Grundstellung | 3.5 s | 0.6 s |
| Mittelspiel | 15 s | 1.2 s |

Die Grenze steht als Umgebungsvariable und nicht im Code, weil sie zur
Umgebung gehört und nicht zum Modell: Derselbe Stand läuft lokal tiefer als auf
der kleinen Cloud-Instanz. Greift sie, meldet die API im Feld `depth`, mit
welcher Tiefe tatsächlich gerechnet wurde. In `render.yaml` ist sie gesetzt;
wurde der Dienst von Hand angelegt, gilt ohne Eintrag der Standardwert.

## Azure ML AutoML (Aufgabe 2): zweite Meinung über `POST /lage`

Das AutoML-Modell aus Projektaufgabe 2 (Azure ML, Endpoint `schach-lage-dgerm`,
Bereitstellung `runde2`) sagt zu einer Stellung, wer besser steht:
`weiss_besser`, `ausgeglichen` oder `schwarz_besser`. Auf 1 373 Stellungen aus
Partien, die es nie gesehen hat, liegt es zu 88 % richtig. Die Analyse-Seite
zeigt das als Zeile «Azure ML» unter dem empfohlenen Zug.

Der Dienst ruft Azure selbst auf (`Code/azure_lage.py`), mit denselben
24 Merkmalen wie beim Training (`azure_ml/merkmale.py`). Der Schlüssel bleibt
auf dem Server:

| Wo | Schlüssel |
|---|---|
| lokal | Datei `azure_ml/endpoint_key.txt` (in `.gitignore`) oder Umgebungsvariable `AZURE_ML_KEY` |
| render.com | Dashboard → Service → **Environment** → `AZURE_ML_KEY` |

Ohne Schlüssel antwortet `/lage` mit 503 und die Zeile verschwindet. Ist der
Endpoint in Azure gelöscht, kommt 502 und die Seite zeigt «gerade nicht
verfügbar». Der Rest des Dienstes läuft in beiden Fällen normal weiter. Der
Endpoint kostet rund 0.14 $ pro Stunde, solange er läuft. Training, Daten und
Anleitung stehen in `azure_ml/ANLEITUNG.md`.

## Supply-Chain-Prüfung (Aufgabe 3.1)

Jedes `pip install` und jede Modelldatei gehört zur Lieferkette des Dienstes
(OWASP LLM04). Besonders exponiert ist er, weil das Repo öffentlich ist, jeder
Push auf `main` automatisch auf render.com in Betrieb geht und `/recognize`
sowie `/best-move-from-image` fremde Bilder annehmen, die Pillow und
python-multipart verarbeiten. Fünf Prüfungen decken das ab:

| Prüfung | Werkzeug | lokal ausführen |
|---|---|---|
| Bekannte Lücken in Paketen | pip-audit | `python -m pip_audit -r requirements.txt` |
| Eigener Code (SAST) | Bandit | `python -m bandit -r Code azure_ml ops -c pyproject.toml` |
| Schlüssel in den Dateien | detect-secrets | `git ls-files -z \| xargs -0 detect-secrets-hook --baseline .secrets.baseline` |
| Schlüssel im ganzen Git-Verlauf | eigenes Skript | `python -m ops.schluessel_suche` |
| Modelle, Daten und Guardrail-Regeln unverändert | SHA-256-Prüfsummen | `python -m ops.hashes --verify` |

**Automatisch:** `.github/workflows/supply-chain.yml` führt alle fünf Prüfungen
und die Tests aus: bei jedem Push auf `main`, bei Pull Requests, jeden Montag um
06:00 UTC (neue Lücken in unveränderten Paketen) und von Hand unter
*Actions → Supply-Chain-Prüfung → Run workflow*. Dependabot
(`.github/dependabot.yml`) schlägt wöchentlich Updates für Python-Pakete und
GitHub Actions vor.

**Ergebnisse** (27.11.2026, Berichte in `security/berichte/`):

- **pip-audit:** vorher 97 bekannte Lücken: 69 in Pillow 10.4.0, 14 in
  python-multipart 0.0.9, 14 in Starlette 0.38.6 (über FastAPI). Nach dem Update
  auf FastAPI 0.165.0 (Starlette 1.10.0), python-multipart 0.0.34 und
  Pillow 13.0.0: keine. Starlette 1.0 hat `add_event_handler` entfernt; Stockfish
  wird deshalb über einen Lifespan-Kontext beendet (`Code/main.py`).
- **Bandit:** ein mittlerer Fund behoben. `urlopen` in `Code/azure_lage.py`
  hätte auch `file://`-Adressen geöffnet; der Schlüssel geht jetzt nur noch an
  eine HTTPS-Adresse (Test `test_schluessel_geht_nur_ueber_https`). Fünf tiefe
  Funde sind Fehlalarme oder bewusst akzeptiert und mit `# nosec` samt
  Begründung markiert.
- **Schlüssel:** keine Funde in den Dateien und im Verlauf. Der Azure-Schlüssel
  wurde nie committet; er liegt lokal in `azure_ml/endpoint_key.txt`
  (`.gitignore`) und auf render.com als Umgebungsvariable.
- **Artefakte:** `models/SHA256SUMS` hält die Prüfsummen von 18 Dateien fest: Modelle, Prüfstellungen, Trainings- und Testdaten für Azure ML und die Guardrail-Regeln (laut Vorlesung gehören auch Datensätze und Guardrail-Konfigurationen zu den Artefakten).
  `.gitattributes` verhindert, dass Git unter Windows Zeilenenden umwandelt;
  sonst stimmten die Prüfsummen unter Linux nicht. Nach jedem neuen Modell, neuen Daten oder geänderten Guardrail-Regeln
  `python -m ops.hashes --write` ausführen, sonst schlägt die Prüfung an –
  gewollt, denn genau so fällt eine ausgetauschte Datei auf.
- **Kein Container-Scan:** render.com baut die Python-Umgebung direkt, ohne
  Docker-Image. Mit einem Dockerfile käme `trivy image` dazu.

## Guardrail für Zugangsschlüssel (Aufgabe 3.2)

Beim Debuggen mit einem LLM gelangen leicht Schlüssel in den Prompt: der
Azure-ML-Schlüssel, ein GitHub-Token, der Deploy-Hook von render.com
(OWASP LLM02, Sensitive Information Disclosure). Die Guardrail läuft im
Anonymizer des Moduls (`https://guardrail.romanbrun.ch`) zwischen Jan.AI und
dem Modell `azure_ai/gpt-oss-120b` (Jan: OpenAI-kompatibler Provider, Base URL
`https://guardrail.romanbrun.ch/v1`, persönlicher `ano_…`-Key). Die acht Regeln
sind im Dienst unter «Meine Guardrail» eingetragen und stehen versioniert in
`security/guardrail/regeln.json`, im Format des Dienstes:

| Regeln | Aktion |
|---|---|
| `AZURE_ML_KEY`, `ZUFALLSSCHLUESSEL`, `JUPYTER_TOKEN`, `AZURE_ENDPOINT` | maskieren: Platzhalter wie `[AZURE_ML_KEY_1]`, die Antwort wird zurückübersetzt |
| `GITHUB_TOKEN`, `RENDER_DEPLOY_HOOK`, `PRIVATER_SCHLUESSEL`, `PASSWORT` | blockieren: die Anfrage erreicht das LLM nicht |

```bash
python -m ops.guardrail                      # lokal: Nachbau des Dienstes, 28 Beispiele
python -m pytest tests/test_guardrail_regeln.py
```

Alle Schlüssel in den Beispielen sind erfunden und werden erst zur Laufzeit zusammengesetzt: Der
Dienst speichert Anfragen im Klartext, und die eigene Schlüssel-Suche würde bei
fertigen Testschlüsseln im Code anschlagen.

**Ergebnis:** Lokal und im Dienst verhalten sich alle 28 Beispiele gleich
(14 Treffer, 11 harmlose Texte wie Schachfragen, FEN, Hashes und Commit-IDs,
3 Umgehungsversuche). In Jan kam eine Frage mit erfundenem Azure-Schlüssel beim
LLM als `[AZURE_ML_KEY_1]` an, eine mit GitHub-Token zeigte die Block-Meldung.
**Grenzen:** Ein Regex erkennt Formen, keine Bedeutung. «P a s s w o r t: 1234»,
«Mein Passwort ist geheim» oder ein zerlegter Schlüssel kommen durch.

# Teil B: Reinforcement Learning

Modul Reinforcement Learning (HS 2026): Die Engine lernt ihre
Bewertungsfunktion durch Self-Play. Zuerst die Endspiel-Spezialisten, dann ein
versioniertes Modell für ganze Partien; ab v4 rechnet sie mit einer
Alpha-Beta-Suche über die gelernte Bewertung mehrere Halbzüge voraus.


## Was gelernt wird

Gelernt wird eine **Bewertungsfunktion** `V(s)`: Wie gut steht die Partei, die am
Zug ist? Der Zug selbst entsteht dann durch Vorausschau. Bei v1 bis v3 ist das
ein Halbzug — für jeden legalen Zug wird die Folgestellung bewertet und die
beste genommen. Ab v4 rechnet eine Alpha-Beta-Suche mehrere Halbzüge tief
(siehe [Vorausrechnen](#vorausrechnen-alpha-beta-suche)).

Ehrliche Einordnung: Reinforcement Learning ist hier **ausschliesslich** das
Lernen von `V(s)` aus Self-Play. Die Vorausschau ist klassische Suche, denn das
Modell der Umwelt (die Schachregeln) ist bekannt. Mit einem Halbzug hatte die
bisherige Platzhalter-Engine genau diese Struktur auch — ersetzt wurde nur die
handgeschriebene Materialzählung durch eine gelernte Funktion. Wo Suche und
Lernen ineinandergreifen, nämlich beim Training mit TD-Leaf, ist das unten
eigens beschrieben.

| Modul (`Code/rl/`) | Aufgabe |
|---|---|
| `features.py` | Stellung → 774 Merkmale aus Sicht der Zugpartei |
| `valuenet.py` | das Netz `V(s)`, NumPy, Gradient von Hand, Adam, Net2Net |
| `shaping.py` | Φ(s) für das Reward Shaping, statische Abtauschbewertung (SEE) |
| `engine.py` | Zugwahl mit einem Halbzug, Bewertung aller Folgestellungen in einem Netzaufruf |
| `search.py` | Alpha-Beta-Suche mit Ruhesuche und Hauptvariante |
| `positions.py` | Startstellungen: Endspiel-Curriculum, Zufallseröffnungen |
| `train.py` | Self-Play-Training mit TD(λ), ab Tiefe 2 mit TD-Leaf(λ) |
| `tdleaf.py` | eine Trainingspartie mit Suche und die Lernziele für TD-Leaf |
| `parallel.py` | Partien auf mehreren Prozessorkernen |
| `evaluate.py` | Messungen gegen Zufall, Heuristik, Stockfish und andere Versionen |
| `stockfish.py` | Stockfish als Messlatte (nur lokal, nie im Dienst) |
| `registry.py` | Modellversionen: Netz, Suchtiefe, Herkunft, Resultate |
| `testbench.py` | Prüfstand vor jedem Release: Teststellungen, Turnier, Zugbewertung mit Stockfish |

## Aufgabenstellung: Endspiele statt ganzer Partien

Trainiert wird auf **König + Dame gegen König** (`kqk`) und **König + Turm gegen
König** (`krk`). Das ist bewusst gewählt:

- Ein AlphaZero-artiges Training auf dem vollen Brett braucht Rechenleistung, die
  hier nicht zur Verfügung steht.
- Die Endspiele trennen sauber zwischen gelernt und heuristisch: Das Material
  ändert sich nicht, also ist die Materialbilanz als Bewertung **wertlos**. Wer
  hier mattsetzt, hat wirklich etwas gelernt.
- Das Ergebnis ist messbar: Wie oft gelingt das Matt, und wie schnell?

Auf ganzen Partien (`--task full`) wurde danach mit Reward Shaping
weitertrainiert; daraus sind die Versionen v1 bis v3 entstanden (siehe
[Zwischenbelohnungen](#zwischenbelohnungen-für-ganze-partien) und
[Resultate](#resultate)).

## MDP-Formulierung

| Element | Definition |
|---|---|
| Zustand `s` | Stellung inklusive Zugpartei, kodiert als 768 Merkmale (12 Figurenebenen × 64 Felder) |
| Aktion `a` | ein legaler Zug |
| Reward `r` | nur am Partieende, aus Sicht der Partei, die gezogen hat: **+1** Matt gesetzt, **0** Remis |
| Episodenende | Matt, Patt, ungenügendes Material, 50-Züge-Regel; zusätzlich Abbruch nach `max_plies` |
| `gamma` | 0.99 |

Zwei Entscheidungen, die zum Reward-Engineering aus dem Modul gehören:

**Kein Schrittabzug.** Im Grid-World-Beispiel gibt es zwei Wege, kurze Lösungen zu
belohnen: −1 pro Schritt oder `gamma < 1`. In einem Nullsummenspiel ist der
Schrittabzug falsch — er bestraft beide Seiten gleich und würde dem Verteidiger
das schnelle Verlieren belohnen. Mit `gamma < 1` stimmen die Anreize für beide:
Der Angreifer will das Matt früh (weniger Diskontierung auf +1), der Verteidiger
will es spät (die −1 wird stärker diskontiert).

**Perspektive statt Farbe.** Die Merkmale sind immer aus Sicht der Zugpartei
kodiert; bei Schwarz am Zug wird das Brett gespiegelt. Dadurch gilt exakt
`V_ich(s) = −V_gegner(s)` (Negamax), und ein einziges Netz spielt im Self-Play
beide Seiten.

## Algorithmus

TD(λ) mit Funktionsapproximation. Das Ein-Schritt-Ziel in Negamax-Form:

```
Ziel_t = r + gamma * ( -V(s') )
```

Reines TD(0) trägt den Mattwert aber nur einen Halbzug pro Update zurück,
während ein Matt aus einer zufälligen Endspielstellung 20 bis 30 Halbzüge
entfernt liegt. Deshalb werden die Ziele am Episodenende rückwärts zu
λ-Returns verrechnet:

```
G_t = (1 - lambda) * Ziel_t  -  gamma * lambda * G_(t+1)
```

Der letzte Schritt behält sein Ein-Schritt-Ziel. `lambda = 0` ergibt wieder
TD(0), `lambda = 1` den reinen Monte-Carlo-Return.

- **Netz:** 774 → 128 (ReLU) → 1 (tanh), rund 99 000 Parameter, ab v3 mit 512
  Neuronen und rund 397 000 Parametern; reines NumPy mit handgeschriebenem
  Gradienten und Adam. Die 774 Merkmale sind 768 Figurenfelder plus Rochaderechte,
  En passant und Zugzähler; die Endspielmodelle lesen nur die ersten 768.
- **Exploration:** ε-greedy, ε linear von 0.9 auf 0.05. Gelernt wird auch aus den
  zufälligen Zügen (on-policy).
- **Updates:** pro Episode ein Batch statt eines Updates pro Halbzug — schneller
  und ruhiger, bei identischem Ziel.

## Curriculum gegen das Sparse-Reward-Problem

Gemessen (siehe unten): Unter zufälligem Spiel endet ein KQK-Endspiel nur in
**1 %** der Fälle mit Matt, ein KRK-Endspiel praktisch **nie** — fast alle Partien
enden mit Patt oder geschlagener Dame. Ein Agent, der nie eine positive Belohnung
sieht, lernt nichts.

Deshalb startet das Training mit Stellungen, in denen der schwache König bereits
in einer Ecke steht und der starke König daneben; das Matt ist dann wenige Züge
entfernt. Das hebt die Mattquote bei Zufallsspiel auf **9.3 %** (KQK) bzw.
**3.7 %** (KRK). Über das Training wird der Anteil dieser einfachen Stellungen
auf null gefahren (`difficulty` 0 → 1).

Wichtig für die Bewertung: Die **Belohnungsfunktion bleibt unangetastet** —
verändert wird nur die Verteilung der Startzustände. Damit entsteht kein Risiko
von Reward Hacking, und die Evaluation läuft immer auf gleichverteilten
Stellungen (`difficulty = 1`).

## Training und Evaluation starten

```bash
python -m Code.rl.train --task kqk --episodes 30000
python -m Code.rl.train --task krk --episodes 30000
python -m Code.rl.train --task full --shaping --episodes 5000 --max-plies 400
python -m Code.rl.train --task full --resume models/full_v2.npz --widen 512 \
    --episodes 3000 --max-plies 400 --eval-opponent stockfish
python -m Code.rl.evaluate --task kqk --model models/value_kqk.npz --games 200
python -m Code.rl.evaluate --task full --model models/full_v2.npz --stockfish

# Duell-Modus: ein Modell mit gewählter Tiefe gegen genau einen Gegner, parallel
python -m Code.rl.evaluate --task full --model models/full_v3.npz --depth 2 \
    --opponent stockfish --games 200 --max-plies 400 --workers 12
python -m Code.rl.evaluate --task full --model models/full_v3.npz --depth 2 \
    --opponent models/full_v3.npz --opponent-depth 1 --games 200 --max-plies 400 --workers 12
```

Im Duell-Modus beginnt jede Partie mit einer Zufallseröffnung (0 bis 8
Halbzüge, ohne Materialverlust), und jede Eröffnung wird zweimal gespielt, je
einmal mit jeder Farbe. Alle Kandidaten bekommen dieselben Eröffnungen. Ohne
das spielen zwei deterministische Engines aus der Grundstellung immer dieselbe
Partie (siehe [Resultate](#ganze-partien)).

Mit `--resume` setzt ein Lauf auf einem vorhandenen Modell auf, statt bei null zu
beginnen. Das Ergebnis wird danach als neue Version eingetragen:

```bash
python -m Code.rl.registry --register v3 --file full_v3.npz --episodes 5000 --parent v2 --notes "..."
```

Für den Stockfish-Vergleich muss die Programmdatei unter `tools/stockfish/`
liegen oder über `STOCKFISH_PATH` erreichbar sein.

Wichtigste Optionen: `--td-lambda`, `--gamma`, `--lr`, `--hidden`, `--eps-start` /
`--eps-end`, `--curriculum-episodes`, `--resume`, `--seed`, `--search-depth`
(Vorausschau beim Spielen, ab 2 mit TD-Leaf) und `--workers` (Partien
gleichzeitig auf mehreren Kernen). Das Training schreibt eine Lernkurve nach
`logs/train_<task>.csv` (pro Episode, mit Rechenzeit) und die
Zwischenevaluationen nach `logs/train_<task>_eval.csv`.

Gespeichert wird bei **jeder** Zwischenevaluation der aktuelle Stand, zusätzlich
der beste unter `<name>_best.npz`. Das ist wörtlich zu nehmen: Eine frühere
Fassung speicherte nur bei einer Verbesserung — als die Wertung gegen die
Heuristik ihr Maximum von +100 Prozent erreichte, stand danach kein Fortschritt
mehr auf der Platte, und ein fünfstündiger Lauf war am Ende nicht zu gebrauchen.
Wer als Messlatte etwas wählt, das sättigen kann, darf die Speicherung nicht
davon abhängig machen.

### Die Wahl des Prüfgegners

`--eval-opponent` bestimmt, woran der Fortschritt während des Trainings gemessen
wird. Die Material-Heuristik ist ab rund 1 000 Episoden erschöpft — der Agent
schlägt sie dann in jeder Partie, und eine Messlatte bei +100 Prozent misst
nichts mehr. Für längere Läufe gehört deshalb

```bash
--eval-opponent stockfish --stockfish-elo 1320
```

dazu. Der Unterschied ist sofort sichtbar: Wo die Heuristik konstant +100 Prozent
zurückmeldet, liefert Stockfish Werte wie −16.7 Prozent, die sich mit dem
Training bewegen können.

Ob Stockfish vorhanden ist, wird **vor der ersten Episode** geprüft. Fehlt die
Programmdatei, bricht das Training sofort mit einer klaren Meldung ab, statt
nach einer Stunde Rechnen bei der ersten Prüfung. Ein ausdrücklich angegebener
Pfad wird dabei nie stillschweigend durch eine andere gefundene Engine ersetzt.
Jeder Prozess öffnet seine Engine einmal und behält sie für den ganzen Lauf.

## Zwischenbelohnungen für ganze Partien

Für Endspiele reicht der Partieausgang als einziges Signal. In ganzen Partien
nicht — dort vergehen hunderte Halbzüge ohne jede Rückmeldung. Mit `--shaping`
kommt deshalb eine Grundbewertung Φ dazu (`Code/rl/shaping.py`), die als
**Differenz** zwischen zwei Stellungen ausgezahlt wird:

```
Belohnung = r_Ende  −  gamma · Φ(s')  −  Φ(s)
```

Das ist Potential-Based Reward Shaping (Ng, Harada & Russell 1999). Entscheidend
ist, dass für die geshapte Bewertung

```
V_geshaped(s) = V*(s) − Φ(s)
```

gilt. Weil `Φ(s)` für alle Züge aus derselben Stellung derselbe Wert ist,
verschiebt es die Reihenfolge der Züge nicht — die beste Wahl bleibt die beste
Wahl. Das Shaping ändert also nur, **wann** die Rückmeldung kommt, nicht **was**
sich lohnt.

**Eine Falle, in die wir zuerst getappt sind:** Das übliche Teleskop-Argument —
die Φ-Terme höben sich über eine Episode paarweise weg, übrig bleibe nur der
Ausgang — gilt hier **nicht**. In der Negamax-Form steht `−γ·Φ(s')` und im
nächsten Halbzug `−Φ(s')`; beide haben dasselbe Vorzeichen und addieren sich,
statt sich aufzuheben. An einer echten Partie nachgerechnet summierten sich die
Belohnungen auf **+17.35** statt auf null. Das Teleskop gilt für einen
Einzelagenten, nicht für zwei abwechselnde Parteien. Die Policy-Invarianz bleibt
trotzdem bestehen, aber über die Gleichung oben.

Dass in der Praxis nichts ausufert, lässt sich an den Lernzielen einer Episode
ablesen: Sie liegen zwischen −0.34 und +0.40, wechseln bei 304 von 333 Halbzügen
das Vorzeichen und haben einen Mittelwert von +0.02 — genau das Bild, das man bei
abwechselnder Bewertung zweier Seiten erwartet.

Φ besteht aus vier Teilen, alle in Bauerneinheiten, zusammen gestaucht auf ±0.5:

| Teil | Inhalt |
|---|---|
| Material | Bauer 1, Springer 3, Läufer 3, Turm 5, Dame 9 |
| Zentrum | je Feld `0.20 · tanh(0.7·d)` auf d4/e4/d5/e5 und `0.05 · tanh(0.7·d)` auf c3–f6, mit `d` = eigene minus gegnerische Angreifer |
| Abtausch | `0.7 ·` eigenes bestes SEE `−` `0.3 ·` gegnerisches bestes SEE |
| Schach | `−0.3` im Schach, `−1.5` bei Doppelschach |

Zwei Details, die den Unterschied machen. Die **Sättigung** im Zentrum macht das
Aufgeben der Oberhand teuer, das Verkleinern eines ohnehin bestehenden
Vorsprungs aber fast gratis. Und die **statische Abtauschbewertung** (SEE)
rechnet den Schlagabtausch auf einem Feld zu Ende — dadurch ist ein guter Tausch
schon positiv, bevor der Gegner zurückschlägt, und ein schlechter negativ.

Der Schachabzug ist nie positiv, weil im legalen Schach nur die Partei am Zug im
Schach stehen kann. Belohnt wird dadurch der Übergang ins Schach; pariert der
Gegner, fliesst der Betrag wieder ab. Dauerschachs bringen also nichts — genau
die Eigenschaft, die eine direkte Schachbelohnung nicht hätte.

Gemessene Belohnungen einzelner Ereignisse:

| Ereignis | Belohnung |
|---|---|
| Matt setzen | bis **+1.000** |
| Läufer schlägt gedeckten Turm (SEE +2) | +0.118 |
| Doppelschach geben | +0.042 |
| Turm schlägt freien Bauern (SEE +1) | +0.017 |
| Schach geben | +0.010 |
| gedeckte Figur stehen lassen | +0.001 |
| ungedeckte Figur stehen lassen | −0.058 |
| Turm schlägt gedeckten Bauern (SEE −4) | −0.136 |

Der Preis: Φ muss auch beim Ausführen mitgerechnet werden, sonst wählt der Agent
systematisch falsch. Jede Modelldatei merkt sich deshalb im `.npz`, ob sie mit
Shaping trainiert wurde, und die Zugwahl richtet sich danach. Gemessene
Mehrkosten: **Faktor 2.4** pro Halbzug (2.7 ms auf 6.5 ms), also rund 1.5 bis 3
Stunden für 10 000 ganze Partien.

## Vorausrechnen: Alpha-Beta-Suche

Mit einem Halbzug Vorausschau sieht die Engine nur ihren eigenen Zug, nicht die
Antwort darauf. Eine Springergabel, die erst nach dem Ausweichen des Königs eine
Figur gewinnt, bleibt so unsichtbar: In der Stellung
`r3k3/pp3ppp/8/1N6/8/8/PP3PPP/4K3 w` spielt v3 `b4`, v4 dagegen `Sc7+` mit der
erwarteten Folge `Sc7+ Kd7`. Dass danach der Turm auf a8 hängt, erfasst schon
die Abtauschbewertung in Φ an diesem Blatt; mit Tiefe 3 steht `Sxa8` dann auch
ausgeschrieben in der Folge. Die Suche liegt in `Code/rl/search.py`.

**Negamax mit Diskont.** Wie im Training gilt jeder Wert aus Sicht der Partei am
Zug. Ein Zug ist `r` wert, wenn er die Partie beendet, sonst `−gamma · W(s')`, und
`W(s)` ist das Maximum über alle Züge. Mit Tiefe 1 ist das exakt die bisherige
Zugbewertung — die Suche ist deren Verallgemeinerung, keine zweite Logik. Bewertet
werden die Blätter wie bisher mit `V + Φ`.

**Alpha-Beta.** Ein Zug muss nicht fertig gerechnet werden, sobald feststeht, dass
er schlechter ist als ein bereits gefundener. Am Ergebnis ändert das nichts, ein
Test vergleicht dazu mit einer Minimax-Suche ohne jede Abkürzung. Damit früh
abgeschnitten wird, werden die Züge in jedem Knoten nach ihrer Ein-Zug-Bewertung
sortiert.

**Killer-Heuristik.** Gemessen schnitt im letzten Halbzug vor den Blättern in 98
von 105 Knoten schon der **erste** Antwortzug ab — die übrigen rund 30
Folgestellungen wurden umsonst bewertet. Oft ist es derselbe Antwortzug, der eben
einen Nachbarzug widerlegt hat. Er wird deshalb zuerst allein geprüft; erst wenn
er nicht reicht, kommen alle anderen dran. Im Mittelspiel sank die Zahl der
bewerteten Stellungen bei Tiefe 2 dadurch von 1 484 auf 463.

**Ruhesuche.** Eine Suche mit fester Tiefe hat einen blinden Fleck, den
Horizonteffekt: Endet die Rechnung mitten in einem Schlagabtausch, wird eine
Stellung bewertet, in der gerade eine Figur hängt. An den Blättern rechnet die
Suche deshalb weiter, aber nur noch Schlagzüge und Umwandlungen zur Dame, die nach
der Abtauschbewertung kein Material verschenken — höchstens sechs Halbzüge. Die
Partei am Zug darf jederzeit aufhören, wenn kein Schlagzug ihre Lage verbessert.
Bewusst vereinfacht: Auch im Schach darf sie aufhören, statt alle Ausweichzüge zu
prüfen. Das hält die Ruhesuche klein; ein Matt genau am Horizont kann ihr dadurch
entgehen.

**Hauptvariante.** Die Suche liefert die erwartete Zugfolge mit. Sie endet in
der Stellung, deren Bewertung den Suchwert bestimmt hat:

```
Suchwert = (−gamma)^k · Gesamtbewertung(Blatt),   k = Länge der Variante
```

Die Oberfläche zeigt diese Folge an, und das Training mit TD-Leaf lernt genau an
diesem Blatt.

### Schneller rechnen, ohne etwas zu verändern

Beim Vorausrechnen wird jede Folgestellung bewertet, im Mittelspiel mit Tiefe 2
einige hundert pro Zug. Der grösste Posten war Φ, vor allem die Abtauschbewertung.
Φ und die Brettkodierung wurden deshalb neu geschrieben — mit einer harten
Bedingung: **dieselben Werte, Bit für Bit**. Sonst würden die bereits trainierten
Modelle in einzelnen Stellungen anders ziehen.

| Baustein | vorher | nachher | Faktor | Werte |
|---|---|---|---|---|
| Φ an einem Blatt | 0.266 ms | 0.101 ms | 2.6 | identisch auf 611 Stellungen |
| Abtauschbewertung | 0.136 ms | 0.044 ms | 3.1 | identisch |
| Brettkodierung | 0.142 ms | 0.023 ms | 6.3 | identisch auf 3 615 Stellungen |

Woher die Faktoren kommen: Angreifer beider Farben werden in einem Durchgang über
Bitmasken bestimmt statt in zweien, die Abtauschbewertung prüft die Ziele von der
wertvollsten Figur abwärts und hört auf, sobald kein Ziel mehr mehr einbringen
kann, und die Brettkodierung packt die zwölf Figurenebenen mit NumPy in einem
Schritt aus, statt das Brett zu kopieren und zu spiegeln. Eine Falle dabei: Die
Abtauschbewertung schlägt immer mit der billigsten Figur, und Springer und Läufer
sind beide 3 wert. Bei Gleichstand entschied bisher das niedrigste Feld — genau
diese Regel musste erhalten bleiben, denn wer zuerst den Läufer statt des
Springers wegnimmt, öffnet unter Umständen eine andere Röntgenlinie.

Gemessene Rechenzeit pro Zug, lokal (Intel, 14 Kerne, ein Kern genutzt):

| Stellung | Tiefe 1 | Tiefe 2 | Tiefe 3 |
|---|---|---|---|
| Grundstellung | 0.01 s | 0.05 s | 0.52 s |
| Mittelspiel | 0.02 s | 0.13 s | 1.54 s |

Auf render.com (0.1 CPU) ist mit etwa dem Zehnfachen zu rechnen. Tiefe 2 passt
damit in eine Web-Anfrage, Tiefe 3 nicht — daher `MAX_SEARCH_DEPTH=2`.

## Training mit Vorausrechnen: TD-Leaf(λ)

Spielt die Engine mit Suche, bewertet sie gar nicht mehr die Stellung, in der sie
am Zug ist, sondern die Stellungen am Ende ihrer Varianten — meist ruhige
Stellungen nach einem Schlagabtausch. Genau dort sollte das Netz gut sein.
**TD-Leaf(λ)** (Baxter, Tridgell & Weaver 1998, Schachprogramm KnightCap) lernt
deshalb nicht an `s_t`, sondern am Blatt der Hauptvariante (`Code/rl/tdleaf.py`):

1. In jeder Stellung `s_t` rechnet die Suche: Suchwert `W_t`, Hauptvariante,
   Blatt.
2. Gezogen wird der beste Zug, mit Wahrscheinlichkeit ε ein zufälliger.
3. Ein-Schritt-Ziel wie bisher, nur mit Suchwerten: `Ziel_t = r` am Partieende,
   sonst `−gamma · W_(t+1)`. Bei Abbruch am Zuglimit liefert eine letzte Suche
   den Wert zum Bootstrappen.
4. λ-Return mit derselben Rekursion wie bisher.
5. Zurückgerechnet aufs Blatt: `V(Blatt_t)` soll `G_t / (−gamma)^k − Φ(Blatt_t)`
   werden. Endet die Variante im Matt oder Remis, ist der Suchwert exakt, und
   das Blatt fällt aus dem Lernbatch.

Für Tiefe 1 bleibt das Training beim bisherigen TD(λ). So bleibt das Verfahren
hinter v1 bis v3 jederzeit nachvollziehbar.

### Partien parallel auf allen Kernen

Mit Vorausrechnen dauert eine Trainingspartie nicht mehr Sekundenbruchteile,
sondern im Mittel 37 Sekunden. 3 000 Partien wären auf einem Kern über 30
Stunden. Der Rechner hat aber 14 Kerne, von denen das Training bisher genau einen
nutzte. `--workers N` verteilt die Partien auf N Prozesse (`Code/rl/parallel.py`):

- Bis zu N Partien laufen gleichzeitig, jede mit den Gewichten zum Zeitpunkt
  ihres Starts. Ist eine fertig, lernt der Hauptprozess daraus und startet sofort
  die nächste, schon mit den neuen Gewichten. Eine Partie spielt dadurch mit
  Gewichten, die höchstens N−1 Lernschritte alt sind — bei Tausenden Partien und
  kleiner Lernrate unerheblich; dasselbe Prinzip nutzen A3C und IMPALA.
- Prozesse statt Threads, weil Python wegen des Global Interpreter Lock nur einen
  Thread gleichzeitig rechnen lässt.
- Jeder Prozess rechnet NumPy mit **einem** Thread. Sonst starten zwölf Prozesse
  je zwanzig Rechenthreads und behindern sich gegenseitig.
- Vor jeder Zwischenauswertung wartet das Training, bis alle laufenden Partien
  fertig sind. Die Auswertungspartien laufen ebenfalls parallel, jeder Prozess
  mit seiner eigenen Stockfish-Instanz.
- Der Preis: Die Reihenfolge der Lernschritte hängt von der Rechenzeit ab, ein
  Lauf ist nicht mehr exakt wiederholbar. Mit `--workers 1` läuft alles im
  Hauptprozess und bleibt es.

Ein Fehler, der dabei auffiel und für jeden Einsatz von python-chess mit Prozessen
lehrreich ist: Der erste Probelauf blieb am Ende stehen. python-chess betreibt
jede Engine in einem eigenen Thread, und Python wartet beim Beenden auf alle
Threads, **bevor** die `atexit`-Aufräumfunktionen laufen. Die Stockfish-Instanzen
wurden also nie geschlossen, und die Prozesse warteten ewig auf sich selbst.
Gelöst mit `multiprocessing.util.Finalize`, das in einem Kindprozess vor diesem
Warten läuft.

**Probelauf** mit 24 Partien, Tiefe 2, 12 Prozessen, ausgehend von v3: **0.47
Partien pro Sekunde**, eine Partie zwischen 18 und 62 Sekunden, Länge 48 bis 400
Halbzüge, zwei Drittel enden mit Matt. Hochgerechnet dauern 3 000 Partien damit
knapp **zwei Stunden** — eine Nacht reicht auch für deutlich mehr.

### v5: wenige Partien, tiefe Suche

Zur Wahl standen zwei Wege mit ähnlichem Rechenaufwand:

| Variante | Episoden | Vorausschau im Training | Dauer auf 12 Kernen |
|---|---|---|---|
| A | 3 000 | 2 Halbzüge | ca. 2 h |
| **C** | **200** | **4 Halbzüge** | 5.1 h, in drei Sitzungen gerechnet |

Gewählt wurde C, nach einer Diskussion mit dem Dozenten: lieber wenige Partien,
in denen jedes Lernziel aus einer tiefen Suche stammt, als viele mit flacher
Suche. Genau so hat KnightCap mit TD-Leaf in wenigen hundert Partien gelernt.
Noch tiefer geht nicht: Gemessen dauert ein Zug im Mittelspiel mit Tiefe 4 rund
16 Sekunden, mit Tiefe 5 schon 93 Sekunden; jeder weitere Doppelschritt kostet
etwa das Hundert- bis Zweihundertfache. Acht Halbzüge, wie zuerst überlegt,
wären mehrere Tage pro Zug.

```bash
python -m Code.rl.train --task full --resume models/full_v3.npz \
    --search-depth 4 --workers 12 --episodes 200 --max-plies 400 \
    --eps-start 0.1 --eps-end 0.05 --lr 5e-4 \
    --eval-every 0 --snapshot-every 25 --log-every 1 \
    --run-dir runs/v5 --out models/full_v5.npz
```

Die Wahl der Einstellungen:

- **Lernrate 5·10⁻⁴**, halb so gross wie bei v1 bis v3. Kleiner, weil es eine
  Feinabstimmung eines brauchbaren Netzes ist; aber nicht zu klein, weil 200
  Partien nur 200 Lernschritte sind.
- **Wenig Zufall** (ε von 0.1 auf 0.05): Das Netz spielt schon brauchbar, die
  Vielfalt kommt aus den Zufallseröffnungen.
- **Keine Zwischenprüfung während des Trainings.** Mit Tiefe 4 dauerte eine
  einzige Prüfung über 100 Partien gegen Stockfish über eine Stunde. Stattdessen
  legt der Lauf alle 25 Partien einen Zwischenstand ab, und die werden danach im
  Duell-Modus mit je 200 Partien gemessen. Das gibt eine genauere Lernkurve und
  bremst das Training nicht.
- Gespielt wird v5 später mit **Tiefe 2** — auf Render geht nicht mehr. Das
  passt: Das Netz lernt, Stellungen zu bewerten, unabhängig davon, mit welcher
  Tiefe es danach eingesetzt wird.

### Unterbrechen und fortsetzen

Ein Lauf über mehrere Stunden soll sich auf mehrere Sitzungen verteilen lassen —
etwa zwei Stunden heute und vier morgen. Dafür gibt es die **Lauf-Mappe**
(`--run-dir`):

| Datei | Inhalt |
|---|---|
| `state.json` | Einstellungen des Laufs, Fortschritt, Zahl der Sitzungen |
| `checkpoint.npz` | Gewichte **samt Zustand des Optimierers** nach der letzten fertigen Partie |
| `train.csv` | Protokoll je Partie mit Sitzungsnummer, wird beim Fortsetzen ergänzt |
| `snapshots/ep0025.npz` … | Zwischenstände für die Lernkurve |

- **Fortsetzen:** derselbe Befehl noch einmal. Liegt in der Mappe ein Stand,
  geht es dort weiter, mit den gespeicherten Einstellungen. Nur `--workers` darf
  sich ändern, etwa wenn der Rechner nebenher gebraucht wird.
- **Anhalten:** `python -m Code.rl.train --run-dir runs/v5 --stop`, eine Datei
  `STOP` (oder `STOP.txt`) in der Mappe oder Ctrl+C. Das Training sichert und
  beendet sich innerhalb weniger Sekunden.
- **Absturz, Neustart, leerer Akku:** Gesichert wird nach jeder fertigen Partie,
  verloren gehen also nur die Partien, die gerade liefen.

Zwei Details, die das zuverlässig machen. Der Zustand von Adam wird
mitgesichert; ohne ihn liefe der Optimierer nach jeder Pause neu an und das
Training anders als ohne Unterbrechung. Und jede Datei wird zuerst unter einem
Hilfsnamen geschrieben und dann in einem Schritt umbenannt — bricht der Rechner
mitten im Schreiben ab, bleibt der vorige Stand unversehrt. Ein Test spielt
Anhalten und Fortsetzen im Kleinen durch (`tests/test_training.py`).

Nach Abschluss liegt das Netz unter `models/full_v5.npz` und wird als v5 mit
`--depth 2 --keep-active` eingetragen. Aktiviert wird es erst, wenn die Messung
gegen v4 zeigt, dass es besser spielt.

**Wie es tatsächlich lief:** drei Sitzungen über zwei Tage. Die erste wurde nach
79 Partien wie geplant mit `--stop` angehalten. Die zweite endete ungeplant nach
Partie 140, weil der Terminal-Tab neu gestartet wurde und den Prozess mitnahm —
ohne Stopp-Anforderung, also der Ernstfall. Der Stand nach Partie 140 war
trotzdem vollständig und lesbar; verloren gingen nur die zwölf Partien, die
gerade liefen. Die dritte Sitzung lief bis Partie 200 durch. Von den 200
Partien endeten 176 mit Matt und 24 remis, im Mittel nach 116 Halbzügen. Mit
sinkendem ε wurden die Partien länger (anfangs rund 65, gegen Ende rund 130
Halbzüge), weil weniger zufällige Patzer sofort bestraft werden.

### v7 und v7b: Weitertrainieren macht v6 nicht besser

**Kurz: v7 spielt klar schwächer als v6. Das Rezept von v7b ergab lokal ein
schwächeres Netz, in drei Wiederholungen auf Azure ML ein etwa gleich starkes
(siehe [Gegenprobe auf Azure ML](#gegenprobe-auf-azure-ml)). Besser als v6 wird
keines.** Was stattdessen half, zeigt [v8](#training-so-tief-wie-das-spiel-v8):
Training mit 2 statt 4 Halbzügen. Die Netze von v7 und v7b sind nicht im Register
eingetragen. Der Abschnitt hält fest, was versucht wurde und warum es nicht
aufging.

v7 setzt auf dem Netz von v5 auf und trainiert mit **denselben Einstellungen
wie v5** — nur rechnet die Suche im Training jetzt mit den Korrekturen von v6
(siehe [Matt und Wiederholung](#matt-und-wiederholung-v6)). So bleibt der
Vergleich sauber: Was v7 besser kann als v6, kommt aus dem Training unter der
korrigierten Bewertung.

```bash
python -m Code.rl.train --task full --resume models/full_v5.npz \
    --search-depth 4 --cap 0.9 --repetition-draw --workers 12 --episodes 200 \
    --max-plies 400 --eps-start 0.1 --eps-end 0.05 --lr 5e-4 \
    --eval-every 0 --snapshot-every 25 --log-every 1 \
    --run-dir runs/v7 --out models/full_v7.npz
```

Die Überlegung dahinter, warum das Training die Korrekturen braucht und nicht
erst die fertige Engine:

- **Deckel.** Mit ihm bewertet die Suche ein Blatt mit `0.9 · tanh(V + Φ)`.
  TD-Leaf rechnet das Lernziel deshalb zuerst zurück (`tdleaf.py`), damit `V`
  in derselben Skala lernt, in der es gespielt wird.
- **Wiederholung.** Endet eine Hauptvariante in einer Wiederholung, ist ihr
  Wert ein exaktes Remis; das Blatt fällt wie Matt und Patt aus dem Lernbatch.
- Weil die Engine im Self-Play jetzt Matt setzt, statt mit grossem Vorsprung
  zu pendeln, sollten mehr Partien mit einem echten Ausgang enden.

Die letzte Erwartung traf nicht ein: Von den 200 Partien endeten wie bei v5
176 mit Matt und 24 remis.

Weil v7 schwach abschnitt, folgte ein kurzer Gegenversuch **v7b**: 50 Partien,
im Training nur die Wiederholungsregel, ohne Deckel (`--cap` weggelassen,
`--run-dir runs/v7b --out models/full_v7b.npz`, sonst derselbe Befehl, gut
eine Stunde). Gespielt und gemessen wird auch v7b mit beiden Korrekturen.

**Messung.** Alle Netze spielen mit der Suche von v6 (2 Halbzüge, Deckel,
Wiederholungsregel), je 200 Partien aus Zufallseröffnungen. Der Unterschied
kommt also nur aus dem Netz.

| Messung | **v6** | v7 (200 Partien) | v7b (50 Partien) |
|---|---|---|---|
| gegen Stockfish (Elo 1320) | **48.0 Punkteprozent** | 28.7 Punkteprozent | 44.2 Punkteprozent |
| direkt gegen v6 | — | 26.0 Punkteprozent | 34.8 Punkteprozent |
| Taktik-Test | **72.7 % gelöst** | 68.0 % gelöst | nicht gemessen |

Die Zwischenstände von v7 gegen Stockfish lagen nach 25, 50, 75, 100, 125 und
150 Partien bei 42.0, 32.0, 40.8, 31.8, 36.0 und 35.0 Punkteprozent — schon der
erste Stand unter v6, danach kein Weg zurück. v7b lag gegen v6 nach 25 Partien
bei 38.5, nach 50 bei 34.8 Punkteprozent. Bei 200 Partien schwankt ein Wert um
rund 3.5 Punkte; ein Rückstand von 15 bis 24 Punkten im direkten Vergleich ist
kein Zufall mehr.

Was sich daraus ablesen lässt, mit Vorbehalt — die Ursachen sind vermutet,
nicht einzeln nachgewiesen:

- **Der Deckel gehört nicht ins Training.** Das Zurückrechnen mit `arctanh`
  bläht Werte nahe am Deckel stark auf: Ein Blatt mit 0.89 wird zu rund 2.3,
  nach dem Abschneiden auf [-1, 1] lernt `V` dort schlicht «gewonnen». Der
  Unterschied zwischen guten und sehr guten Stellungen geht verloren. Ohne
  Deckel im Training (v7b) ist der Rückstand deutlich kleiner.
- **Das Rezept von v5 trägt nicht weiter.** Von v3 auf v5 halfen dieselben
  Einstellungen stark (siehe [v5](#lernen-mit-vorausrechnen-v5)); ein schon
  trainiertes Netz machen sie nicht besser. Ob v7b schwächer ist oder nur
  gleich stark, entscheidet der Zufall des Laufs (siehe Gegenprobe unten).
  Kandidaten, nicht geprüft: die Lernrate von `5e-4` ist für Feinarbeit zu
  gross, oder das Training mit 4 Halbzügen passt nicht zum Spiel mit 2.

Die Netze `models/full_v7.npz` und `models/full_v7b.npz` liegen nur lokal und
sind nicht eingecheckt. Ein nächster Versuch sollte nicht dasselbe Rezept
wiederholen, sondern eine dieser Ursachen gezielt prüfen. Gemessen und
eingetragen wird wie immer erst, wenn ein Netz gegen v6 vorne liegt:

```bash
python -m Code.rl.evaluate --task full --model models/full_v7.npz --depth 2 \
    --cap 0.9 --repetition-draw --opponent models/full_v5.npz --opponent-depth 2 \
    --opponent-cap 0.9 --opponent-repetition-draw --games 200 --max-plies 400 --workers 12
```

#### Gegenprobe auf Azure ML

Das Rezept von v7b lief am 10. und 11.11.2026 noch dreimal auf Azure ML, als
Befehlsauftrag auf einem serverlosen Rechner mit 16 Kernen (F16s_v2). Einmal
lief es Zeichen für Zeichen wie lokal, zweimal mit anderem Zufall
(`--seed 1`, `--seed 2`). Gemessen wurde wie oben.

| Lauf | Trainingszeit | gegen v6 nach 25 | gegen v6 nach 50 | gegen Stockfish 1320 |
|---|---|---|---|---|
| lokal, Seed 0 (v7b) | 67 min | 38.5 | 34.8 | 44.2 |
| Azure, Seed 0 | 28 min | 52.2 | 53.0 | 45.0 |
| Azure, Seed 1 | 39 min | 45.2 | 50.2 | 44.0 |
| Azure, Seed 2 | 35 min | 61.0 | 48.8 | 48.0 |

Alle Werte sind Punkteprozent. Alle drei Azure-Läufe liegen nach 50 Partien
gegen v6 um 50 Punkteprozent und gegen Stockfish bei v6 (48.0) oder knapp
darunter. Der lokale Lauf ist der Ausreisser. Ob das Pech war oder an 12
statt 16 Prozessen beziehungsweise Windows statt Linux liegt, zeigen diese
Läufe nicht. Die ersten zwei Partien verliefen auf Azure genau wie lokal,
danach gehen die Läufe auseinander, weil die Partien in anderer Reihenfolge
fertig werden. Der Wert 61.0 von Seed 2 nach 25 Partien müsste vor einer
Aktivierung mit mehr Partien nachgemessen werden.

Drei Läufe auf Azure kosteten zusammen rund 1.30 CHF. Startskript, Ablauf und
Stolpersteine (PIM-Rolle, Anmeldung) stehen in
[`azure_ml/TRAINING_AZURE.md`](azure_ml/TRAINING_AZURE.md).

## Resultate

Je 200 Partien × 3 Seeds. Die getestete Strategie führt die starke Seite gegen
einen Zufallsverteidiger, die Startstellungen sind gleichverteilt über das Brett.

**König + Dame gegen König**

| Strategie | Matt gesetzt | Halbzüge bis Matt |
|---|---|---|
| **RL-Agent** | **97.8 %** ± 0.2 % | 18.1 |
| Material-Heuristik | 6.5 % ± 2.5 % | 16.9 |
| Zufall | 1.5 % ± 0.0 % | 45.7 |

**König + Turm gegen König**

| Strategie | Matt gesetzt | Halbzüge bis Matt |
|---|---|---|
| **RL-Agent** | **94.8 %** ± 0.6 % | 25.9 |
| Material-Heuristik | 5.3 % ± 1.3 % | 24.9 |
| Zufall | 0.5 % ± 0.0 % | 43.7 |

Die 5 bis 7 Prozent der Material-Heuristik stammen ausschliesslich aus dem
Matt-in-eins-Zusatz. Reines Materialzählen kann in diesen Endspielen
definitionsgemäss nichts ausrichten, weil sich das Material gar nicht ändert.

**Lernverlauf KQK:** 23 % nach 1 000 Episoden, 59 % nach 9 000, ab 13 000 stabil
über 93 %. Die Mattlänge fiel dabei von 40 auf 17 Halbzüge. 30 000 Episoden in
44 Minuten.

**TD(λ) gegen TD(0)**, vorab per A/B-Lauf geprüft (KQK, identische Einstellungen,
nur λ verschieden):

| λ | Mattquote nach 1 000 Episoden |
|---|---|
| 0.0 (reines TD(0)) | 24.2 % |
| 0.9 | **44.2 %** |

### Ganze Partien

Alle Paarungen nach demselben Protokoll (Duell-Modus von `Code.rl.evaluate`):
200 Partien, 100 Zufallseröffnungen mit 0 bis 8 Halbzügen ohne Materialverlust,
jede Eröffnung mit beiden Farben gespielt, Abbruch nach 400 Halbzügen. Die
Punktewertung zählt ein Remis als halben Sieg. Bei 200 Partien liegt die
statistische Unsicherheit der Punkte bei etwa ±3 Prozentpunkten (eine
Standardabweichung). Gemessen am 14. Oktober 2026.

| Paarung | Sieg | Remis | Niederlage | Punkte |
|---|---|---|---|---|
| v2 gegen v1 | 50.5 % | 36.0 % | 13.5 % | 68.5 % |
| v3 gegen v2 | 36.0 % | 35.5 % | 28.5 % | 53.8 % |
| **v4 gegen v3** | **97.5 %** | 2.5 % | **0 %** | **98.8 %** |
| v3 gegen Material-Heuristik | 96.0 % | 4.0 % | 0 % | 98.0 % |
| nur Φ, untrainiert, gegen Material | 85.5 % | 14.5 % | 0 % | 92.8 % |
| v1 gegen Stockfish (Elo 1320) | 8.5 % | 8.0 % | 83.5 % | 12.5 % |
| v2 gegen Stockfish (Elo 1320) | 14.5 % | 13.0 % | 72.5 % | 21.0 % |
| v3 gegen Stockfish (Elo 1320) | 13.5 % | 11.0 % | 75.5 % | 19.0 % |
| **v4 gegen Stockfish (Elo 1320)** | 15.5 % | 11.5 % | 73.0 % | **21.2 %** |

Was sich daraus ablesen lässt:

**v2 ist klar besser als v1, v3 kaum besser als v2.** 68.5 Punkteprozent für v2
gegen v1 sind ein deutlicher Fortschritt. 53.8 Prozent für v3 gegen v2 liegen nur
knapp über dem Gleichstand, und gegen Stockfish sind v2 und v3 im Rahmen der
Messunsicherheit gleich stark (21.0 gegen 19.0). Das breitere Netz und die
längeren Partien haben v3 also nicht messbar stärker gemacht.

**Vorausrechnen schlägt dasselbe Netz ohne Vorausrechnen fast immer.** v4 gewinnt
97.5 Prozent der Partien gegen v3 — mehr dazu unten in
[Suche allein](#suche-allein-v3-gegen-v4).

**Der TD-Fehler taugt nicht als Fortschrittsmass.** Bei v3 blieb er über alle
3 000 Episoden flach bei 0.11 und lag damit über dem Endwert von v2 (0.099). Er
misst, wie gut der Agent seine **eigenen** Partien vorhersagt; werden die
Partien länger und schwerer, kann er steigen, ohne dass die Spielstärke sinkt.
Nur der direkte Vergleich zählt.

**Ein grosser Teil der Spielstärke ist handgeschrieben.** Ein völlig
untrainiertes Netz schlägt mit Φ allein die Material-Heuristik bereits mit 92.8
Punkteprozent — fast so deutlich wie v3 mit 98.0. Gegen die Heuristik misst man
damit vor allem Φ. Was das Lernen beiträgt, zeigt erst ein stärkerer Gegner:
Gegen Stockfish liegt v2 mit 21 Punkteprozent deutlich vor v1 mit 12.5.

#### Korrektur der ersten Messungen

Die erste Fassung dieser Tabelle meldete «v3 gegen v2: 100 Prozent» und schloss
daraus, jede Version schlage ihren Vorgänger klar. Gemessen wurde damals aus der
Grundstellung, 25 Partien × 2 Seeds. Unsere Engines sind aber deterministisch:
Aus derselben Stellung spielen sie immer denselben Zug. Zwischen zwei eigenen
Versionen gab es deshalb nur **zwei verschiedene Partien**, eine mit jeder
Farbe, und die wurden je 25-mal wiederholt. Gewinnt v3 diese beiden, stehen 100
Prozent da. Mit Zufallseröffnungen sind es 53.8 Prozent.

Gegen Stockfish war der Fehler kleiner, weil dessen Elo-Begrenzung zufällige
Fehler einbaut und die Partien dadurch auseinanderlaufen. Direkt vergleichbar
sind die alten Werte trotzdem nicht: andere Startstellungen, weniger Partien und
ein Abbruch schon nach 160 Halbzügen, der als Remis zählt. Zur
Nachvollziehbarkeit die erste Messung im Original (in `models/registry.json` mit
dem Zusatz `_grundstellung`):

| Paarung (erste Messung, aus der Grundstellung) | Sieg | Remis | Niederlage | Punkte |
|---|---|---|---|---|
| v3 gegen v2 | 100 % | 0 % | 0 % | 100 % |
| v2 gegen v1 | 52 % | 48 % | 0 % | 76 % |
| v3 gegen Material-Heuristik | 100 % | 0 % | 0 % | 100 % |
| v3 gegen Stockfish (Elo 1320) | 24 % | 10 % | 66 % | 29 % |
| v2 gegen Stockfish (Elo 1320) | 16 % | 22 % | 62 % | 27 % |
| v1 gegen Stockfish (Elo 1320) | 12 % | 20 % | 68 % | 22 % |
| Material-Heuristik gegen Stockfish | 0 % | 6 % | 94 % | 3 % |
| nur Φ, untrainiert, gegen Material | 50 % | 50 % | 0 % | 75 % |

Die Lehre daraus: Wer deterministische Engines vergleicht, braucht verschiedene
Startstellungen, sonst zählt er Wiederholungen statt Partien.

**Warum Stockfish auf Elo 1320:** Ohne Begrenzung gewinnt Stockfish 20 von 20
Partien gegen alles hier — auch gegen die Heuristik. Selbst `depth 1` reicht
nicht, weil die Engine eine Quiescence-Suche anhängt und die Blätter mit einem
neuronalen Netz bewertet. Erst die Elo-Begrenzung macht den Vergleich
aussagekräftig; Knotenlimits allein wirken nicht.

**Was jede Version ausmacht:**

| | Episoden | Netz | Abbruchlimit | Dauer |
|---|---|---|---|---|
| v1 | 1 000 | 128 Neuronen, 99 k Parameter | 160 Halbzüge | – |
| v2 | 5 000 | 128 Neuronen, 99 k Parameter | 160 Halbzüge | 104 min |
| **v3** | 3 000 | **512 Neuronen, 397 k Parameter** | **400 Halbzüge** | 134 min |
| v4 | – | Netz von v3, rechnet 2 Halbzüge voraus | – | – |
| **v5** | 200 | 512 Neuronen, TD-Leaf mit 4 Halbzügen | 400 Halbzüge | 5.1 h auf 12 Kernen |
| v6 | – | Netz von v5, korrigierte Suche | – | – |
| **v8** | 1 000 | Netz von v6, TD-Leaf mit **2 Halbzügen** | 400 Halbzüge | 15 min auf 16 Kernen (Azure ML) |
| v9 | 3 000 | Netz von v8, TD-Leaf mit 2 Halbzügen | 400 Halbzüge | 48 min auf 16 Kernen (Azure ML) |

Zwei Änderungen machten v3 aus. Das Netz wurde per **Net2Net** verbreitert, also
funktionserhaltend: v3 startete exakt auf v2-Niveau statt bei null, die Abweichung
lag bei 6·10⁻⁸. Gemessen kostet die vierfache Kapazität nur 3 Prozent Rechenzeit,
weil nicht das Netz der Flaschenhals ist, sondern Φ mit seiner SEE-Rechnung
(3.7 von 6.7 ms pro Halbzug).

Und das **Abbruchlimit** stieg von 160 auf 400 Halbzüge. Das war der grössere
Hebel: Bei v2 endeten 55 Prozent der Episoden am Limit, der Agent bekam dort also
nie ein echtes Ergebnis zu sehen, sondern bootstrappte aus der eigenen Schätzung.
Bei v3 sind es noch 1.9 Prozent. Gemessen an 30 Partien mit Limit 600 endet
**jede** Partie von selbst, im Median bei Halbzug 238.

### Suche allein: v3 gegen v4

v4 ist Bit für Bit das Netz von v3, rechnet aber zwei Halbzüge voraus statt
einem, plus Ruhesuche. Jeder Unterschied zwischen den beiden geht also allein
auf die Suche zurück — kein neues Training, keine andere Bewertung.

| Messung | v3 (1 Halbzug) | v4 (2 Halbzüge) |
|---|---|---|
| direkt gegeneinander, 200 Partien | 1.2 Punkteprozent | **98.8 Punkteprozent**, keine Niederlage |
| gegen Stockfish (Elo 1320), 200 Partien | 19.0 Punkteprozent | 21.2 Punkteprozent |
| Taktik-Test, 150 Stellungen mit genau einem klar besten Zug | 64.0 % gelöst | **71.3 % gelöst** |
| Rechenzeit pro Zug im Mittelspiel, lokal | 0.02 s | 0.13 s |

Zwei Ergebnisse, die auf den ersten Blick nicht zusammenpassen. Gegen v3 ist v4
erdrückend überlegen: v3 verliert fast jede Partie an einer kurzen Taktik — einer
Gabel, einer hängenden Figur, einem Schlag, dessen Antwort es nicht sieht. Genau
das deckt der zweite Halbzug auf. Gegen Stockfish dagegen bringt die Suche nur
gut zwei Punkte, und das liegt innerhalb der Messunsicherheit. Stockfish macht
diese kurzen Fehler auch bei Elo 1320 selten; dort entscheiden Pläne und
Taktiken, die tiefer liegen als zwei Halbzüge, und die Qualität der Bewertung
selbst.

**Der Taktik-Test** (`tests/fixtures/taktikstellungen.json`) prüft das gezielt.
Die 150 Stellungen stammen aus Partien von v3 und wurden von Stockfish 19 ohne
Begrenzung bewertet (Tiefe 12, die zwei besten Züge). Aufgenommen wurde eine
Stellung nur, wenn der beste Zug mindestens drei Bauern besser ist als der
zweitbeste. Gezählt wird, wie oft die Engine genau diesen Zug spielt: v1 62.0,
v2 63.3, v3 64.0, v4 **71.3** Prozent. Die drei trainierten Versionen liegen
fast gleichauf, die zweite Ebene der Suche bringt sieben Punkte. Dass es nicht
mehr sind, liegt an der Zusammensetzung: Viele dieser Stellungen löst schon die
Abtauschbewertung in Φ mit einem Halbzug, etwa das Schlagen einer hängenden
Figur. Einschränkung: Weil die Stellungen aus Partien von v3 stammen, sind sie
auf dessen typische Fehler zugeschnitten.

```bash
python -m Code.rl.evaluate --task full --model models/full_v3.npz --depth 2 \
    --tactics tests/fixtures/taktikstellungen.json
```

Daraus folgte der nächste Schritt. Das Netz von v3 wurde nur dafür trainiert,
Stellungen mit einem Halbzug Vorausschau zu beurteilen. Ob es mit TD-Leaf lernt,
die Blätter der Suche besser zu bewerten, und ob das gegen Stockfish etwas
bringt, zeigt v5.

### Lernen mit Vorausrechnen: v5

v5 ist das Netz von v3, weitertrainiert mit TD-Leaf: 200 Partien mit 4
Halbzügen Vorausschau, 5.1 Stunden auf 12 Kernen, verteilt auf drei Sitzungen
(siehe [v5: wenige Partien, tiefe Suche](#v5-wenige-partien-tiefe-suche)).
Gespielt und gemessen wird es mit 2 Halbzügen, also mit derselben Suche wie v4.
Jeder Unterschied zwischen v4 und v5 geht damit allein auf das Training zurück.

| Messung (200 Partien, Protokoll wie oben) | v4 | **v5** |
|---|---|---|
| gegen Stockfish (Elo 1320) | 21.2 Punkteprozent | **38.8 Punkteprozent** |
| direkt gegeneinander | 44.8 Punkteprozent | **55.2 Punkteprozent** |
| Taktik-Test | 71.3 % gelöst | 73.3 % gelöst |

Gegen Stockfish fast eine Verdoppelung: 27.5 Prozent Siege, 22.5 Prozent Remis,
50 Prozent Niederlagen — v5 verliert damit erstmals nur noch die Hälfte der
Partien. Das ist mit Abstand der grösste Sprung im ganzen Projekt, grösser als
alle Trainingsläufe von v1 bis v3 zusammen, und das mit nur 200 Partien.

**Die Lernkurve** — jeder Zwischenstand mit 2 Halbzügen gegen Stockfish, je 200
Partien:

| nach Partie | 0 (= v4) | 25 | 50 | 75 | 100 | 125 | 150 | 175 | 200 (= v5) |
|---|---|---|---|---|---|---|---|---|---|
| Punkteprozent | 21.2 | 28.2 | 34.8 | 35.8 | 37.2 | 32.5 | 39.0 | 41.5 | 38.8 |

Der grösste Teil des Gewinns kommt in den ersten 50 Partien. Danach steigt die
Kurve nur noch langsam, die Ausschläge (32.5 bei 125, 41.5 bei 175) liegen im
Rahmen der Messunsicherheit von etwa ±3.4 Punkten. Als v5 gilt bewusst der
Endstand nach 200 Partien und nicht der beste Zwischenstand: Wer den besten aus
neun Messungen auswählt, wählt zum Teil den, bei dem der Zufall am günstigsten
war.

**Netz und Suche gehören zusammen.** Die aufschlussreichste Messung ist die
Gegenprobe mit nur einem Halbzug Vorausschau:

| gegen Stockfish | 1 Halbzug | 2 Halbzüge |
|---|---|---|
| Netz von v3 | 19.0 % | 21.2 % (v4) |
| Netz von v5 | 18.8 % | **38.8 %** (v5) |

Mit einem Halbzug ist v5 kein bisschen stärker als v3 — auch im Taktik-Test
nicht (64.0 Prozent, genau wie v3). Das Training hat das Netz also nicht
allgemein verbessert. Es hat gelernt, genau die Stellungen zu bewerten, bei
denen die Suche ankommt: ruhige Stellungen nach einem Schlagabtausch, einige
Halbzüge in der Zukunft. Erst zusammen mit der Suche wirkt das. Das ist der Kern
von TD-Leaf, und hier ist er direkt messbar.

Die Taktik bleibt dagegen Sache der Suche: Die Stellungen mit einem kurzen,
klaren Gewinnzug löst v5 kaum öfter als v4 (73.3 gegen 71.3 Prozent).

**Zur Frage aus der Diskussion mit dem Dozenten** — viele Partien mit flacher
Suche oder wenige mit tiefer? Gerechnet wurde nur Variante C. Dass 200 Partien
einen so grossen Sprung bringen, während 3 000 Partien ohne Suche von v2 zu v3
gegen Stockfish nichts Messbares brachten, spricht deutlich für die tiefe Suche
im Training. Ein sauberer Vergleich bräuchte zusätzlich Variante A (3 000
Partien mit 2 Halbzügen, rund 2 Stunden).

### Matt und Wiederholung: v6

Anlass war eine verlorene Partie gegen einen sehr schwachen Gegner (rund 200
Elo). Die Diagnose: v5 mit 2 Halbzügen gegen drei schwache Gegner, je 24
Partien aus Zufallseröffnungen, alle Nicht-Siege danach von Stockfish Zug für
Zug geprüft.

| v5 gegen | Sieg | Remis | Niederlage |
|---|---|---|---|
| Zufallsspieler | 21 | 3 | 0 |
| «Anfänger»: Matt in 1, sonst schlagen, sonst zufällig | 18 | 6 | 0 |
| Stockfish Stufe 0, Tiefe 1 | 4 | 13 | 7 |

Alle 22 Remis waren **dreifache Wiederholungen**, 13 davon mit Matt in Reichweite
und bis zu 37 Bauerneinheiten Vorsprung. Und in den nicht gewonnenen Partien
stand **871-mal ein Matt in 1** auf dem Brett — gespielt hat v5 es 7-mal.

Zwei Fehler in der Suche, keiner im Training:

1. **Haushoch vorne war mehr wert als Matt.** `V` liegt in [-1, 1], Φ in
   [-0.5, 0.5]; zusammen kann eine laufende Stellung bis 1.5 wert sein, ein
   Matt ist 1.0. In der Diagnosestellung
   `1q2QQ2/2k4p/4p2r/p1p1N1p1/2P2p2/NP1P3P/PB3PP1/1R3RK1 w` bewertet v5 die
   Folgestellungen mit bis zu 1.25 und spielt `Sb5` statt `Db8#`. Korrektur:
   Die Gesamtbewertung wird zu `0.9 · tanh(x / 0.9)` gestaucht. Das ist streng
   monoton, die Reihenfolge der laufenden Stellungen bleibt gleich; nur ein Matt
   in Reichweite gewinnt jetzt immer.
2. **Keine Wiederholungsregel.** Die Suche wusste nicht, dass eine wiederholte
   Stellung Richtung Remis führt. Korrektur: Ein Zug in eine schon dagewesene
   Stellung gilt in der Suche als Remis, wie in üblichen Schachprogrammen schon
   bei der ersten Wiederholung. Wer vorne steht, meidet sie; wer hinten steht,
   sucht sie. Das wirkt dort, wo der Server die Zugfolge kennt (`/cheat`,
   Training, Prüfstand), nicht bei einer nackten FEN.

Dieselben Partien mit beiden Korrekturen: gegen Zufall und «Anfänger» je **24
von 24** gewonnen, gegen Stockfish Stufe 0 9 Siege, 11 Remis, 4 Niederlagen
statt 4/13/7.

| Messung (200 Partien, Protokoll wie oben) | v5 | **v6** |
|---|---|---|
| gegen Stockfish (Elo 1320) | 38.8 Punkteprozent | **48.0 Punkteprozent** |
| direkt gegeneinander | 45.0 Punkteprozent | **55.0 Punkteprozent** |
| Taktik-Test | 73.3 % gelöst | 72.7 % gelöst |

Gegen Stockfish 41 Prozent Siege statt 27.5 — ohne eine einzige neue
Trainingspartie. Der Taktik-Test bleibt gleich, wie erwartet: Er misst einzelne
Stellungen ohne Vorgeschichte und kaum Matt-in-1-Fälle mit grossem Vorsprung.

Was die Diagnose ausserdem zeigt: Die übrigen Patzer sind Taktik — 86-mal eine
Drohung mit einem ruhigen Zug übersehen (Gabel, Fesselung, Spiess), 54-mal eine
Figur hängen gelassen. Mit 3 statt 2 Halbzügen holte v5 samt Wiederholungsregel
gegen Stockfish Stufe 0 73 statt 48 Punkteprozent, rechnet aber rund 14-mal so
lange. Für render.com (0.1 CPU) ist das zu viel.

### Training so tief wie das Spiel: v8

v8 ist das Netz von v6 (also von v5), auf Azure ML mit TD-Leaf weitertrainiert —
diesmal mit **2 Halbzügen Vorausschau im Training**, genau so tief, wie die
Engine spielt. Sonst wie bei v5: Lernrate `5e-4`, epsilon 0.1 bis 0.05, dazu die
Wiederholungsregel im Training. 1000 Partien in 15 Minuten auf 16 Kernen.
Gespielt wird wie v6, mit 2 Halbzügen, Deckel und Wiederholungsregel; jeder
Unterschied kommt also aus dem Netz.

Entstanden ist v8 in einer Ausscheidung. Vier Varianten liefen gleichzeitig auf
je einem Azure-Rechner, und jede mass ihre vier Zwischenstände mit 400 Partien
gegen v6 (Ablauf, Kosten und Startskript in
[`azure_ml/TRAINING_AZURE.md`](azure_ml/TRAINING_AZURE.md)):

| Variante | Zwischenstände gegen v6, Punkteprozent |
|---|---|
| 4 Halbzüge, Lernrate `1e-4`, 100 Partien | 50.2, 49.0, 43.6, 45.1 |
| **2 Halbzüge, Lernrate `5e-4`, 1000 Partien** | 63.9, 60.4, 51.6, **76.0** (= v8) |
| 2 Halbzüge, Lernrate `1e-4`, 1000 Partien | 54.1, 53.9, 64.0, 56.4 |
| 4 Halbzüge, Lernrate `5e-4`, 100 Partien (Rezept von v5) | 53.2, 56.2, 51.6, 53.5 |

| Messung | v6 | **v8** |
|---|---|---|
| gegen Stockfish (Elo 1320), 200 Partien (Protokoll wie oben) | 48.0 Punkteprozent | **55.0 Punkteprozent** |
| gegen Stockfish (Elo 1320), 400 Partien | 42.1 Punkteprozent | **57.5 Punkteprozent** |
| direkt gegeneinander, 200 Partien | 21.0 Punkteprozent | **79.0 Punkteprozent** |
| Taktik-Test | 72.7 % gelöst | **77.3 % gelöst** |
| Prüfstand: Teststellungen | 41 von 50 | **45 von 50** |
| Prüfstand: Turnier gegen alle Versionen | 40.0 von 60 | **54.5 von 60** |
| Prüfstand: Genauigkeit laut Stockfish | 88.2 | **91.7** |

Gegen Stockfish gewinnt die Engine damit erstmals mehr, als sie verliert: 49.5
Prozent Siege, 11 Prozent Remis, 39.5 Prozent Niederlagen. Die 400 Partien
enthalten die 200 aus dem Protokoll und 200 weitere Eröffnungen, die schwerer
sind; verglichen wird darum immer auf denselben Eröffnungen.

- **Warum es diesmal wirkt.** Beim Rezept von v5 rechnet das Training 4
  Halbzüge voraus, die Engine spielt mit 2. Vom schon trainierten Netz aus
  führte das nicht weiter (v7, v7b und die gleiche Variante oben). Mit 2
  Halbzügen lernt das Netz genau die Stellungen zu bewerten, bei denen die Suche
  im Spiel ankommt — derselbe Gedanke wie bei TD-Leaf selbst. Und eine Partie
  kostet rund 30-mal weniger Rechenzeit: Auf demselben Rechner haben in 15
  Minuten 1000 Partien Platz statt rund 30.
- **Zur Frage aus der Diskussion mit dem Dozenten** (siehe
  [v5](#lernen-mit-vorausrechnen-v5)): Für das Weitertrainieren eines schon
  guten Netzes gewinnen viele Partien mit flacher Suche klar gegen wenige mit
  tiefer.
- **Auswahl mit Vorbehalt.** v8 ist der beste von 16 Zwischenständen im
  direkten Vergleich mit v6; dieser Wert kann darum etwas zu günstig sein (siehe
  v5). Die Messungen gegen Stockfish und der Taktik-Test flossen nicht in die
  Auswahl ein und zeigen unabhängig denselben Vorsprung.
- **Die Zwischenstände schwanken stark**, im selben Lauf von 51.6 bis 76.0
  Punkteprozent. Ein nächster Lauf sollte nur übernehmen, was sich in mehreren
  Messungen bestätigt.

```bash
python azure_ml/training/starte_training.py starten --lauf r1b --vm Standard_F16s_v2
```

### Weitertrainieren ab v8: v9

v9 ist das Netz von v8, auf Azure ML mit dem Rezept von v8 um 3000 Partien
weitertrainiert (Seed 3, 48 Minuten auf 16 Kernen). Gespielt wird wie bei v8;
jeder Unterschied kommt also wieder aus dem Netz.

Auch v9 stammt aus einer Ausscheidung, diesmal mit sechs Varianten
gleichzeitig. Jede legte alle 500 Partien einen Zwischenstand ab und mass ihn
mit 400 Partien gegen v8. Runde 2 kostete rund 5.80 CHF (Einzelheiten in
[`azure_ml/TRAINING_AZURE.md`](azure_ml/TRAINING_AZURE.md)):

| Variante (Start: Netz von v8) | Zwischenstände gegen v8, Punkteprozent |
|---|---|
| Rezept von v8, Seed 1 | 56.4, 53.1, 47.4, 54.4, 59.7, 52.6 |
| Rezept von v8, Seed 2 | 45.5, 46.0, 62.1, 45.8, 52.5, 65.5 |
| **Rezept von v8, Seed 3** | 61.2, 56.6, 42.5, 48.6, 43.6, **66.0** (= v9) |
| Lernrate `2.5e-4` | 62.4, 51.3, 56.8, 51.7, 57.5, 67.6 |
| Deckel 0.9 auch im Training | 21.4, 23.1, 25.2, 37.8, 38.1, 42.5 |
| mehr Erkundung (epsilon ab 0.2) | 50.5, 55.0, 47.4, 61.2, 36.2, 54.0 |

Weil der beste von 36 Ständen schon durch Zufall zu gut aussehen kann, wurden
die drei besten **auf 400 neuen Eröffnungen nachgemessen**
(`python -m Code.rl.evaluate ... --first-game 400`). Alle drei hielten
(65.0, 66.0 und 65.5 Punkteprozent). Den Ausschlag gab danach Stockfish, das
in die Auswahl nicht eingeflossen war.

| Messung | v8 | **v9** |
|---|---|---|
| gegen Stockfish (Elo 1320), 200 Partien (Protokoll wie oben) | 55.0 Punkteprozent | **68.0 Punkteprozent** |
| gegen Stockfish (Elo 1320), 400 Partien | 57.5 Punkteprozent | **70.8 Punkteprozent** |
| direkt gegeneinander, 400 Partien | 34.0 Punkteprozent | **66.0 Punkteprozent** |
| direkt gegeneinander, 400 neue Eröffnungen | 34.0 Punkteprozent | **66.0 Punkteprozent** |
| Taktik-Test | **77.3 % gelöst** | 76.7 % gelöst |
| Prüfstand: Teststellungen | 45 von 50 | **46 von 50** |
| Prüfstand: Turnier gegen alle Versionen | 58.5 von 70 | **61.0 von 70** |
| Prüfstand: Genauigkeit laut Stockfish | 91.5 | **91.9** |

Gegen Stockfish gewinnt v9 60.5 Prozent der Partien, 15 Prozent enden remis,
24.5 Prozent gehen verloren. Die Prüfstand-Werte stammen aus dem Bericht mit
v9; weil nun acht Versionen gegeneinander spielen, sind es 70 statt 60
Turnierpunkte, und auch die Werte von v8 haben sich leicht verschoben.

- **Weitertrainieren lohnt sich weiter.** Drei von vier Läufen ohne Deckel
  schlagen v8 nach 3000 Partien mit 65 bis 68 Punkteprozent.
- **Der Deckel gehört nur ins Spiel.** Mit Deckel auch im Training fällt das
  Netz weit unter v8, wie schon bei v7.
- **Taktik nicht besser.** Im Taktik-Test löst v9 eine Stellung weniger als
  v8 (115 statt 116 von 150). Das liegt im Rahmen der Schwankung; die
  Mehrstärke zeigt sich in ganzen Partien.
- **Der Zufall bleibt gross.** Dasselbe Rezept endet je nach Seed bei 52.6,
  65.5 oder 66.0 Punkteprozent. Wie in Runde 1 war oft der letzte Stand der
  beste; ob das mehr als Zufall ist, zeigen diese Läufe nicht.

```bash
python azure_ml/training/starte_training.py starten --lauf r2c --vm Standard_F16s_v2
```

### Schachtheorie: v10, v10.1 und v10.2

Diese drei Versionen behalten Netz und Suche von v9 und schlagen zusätzlich
Theorie nach (`Code/rl/theorie.py`, Feld `theorie` im Manifest). Steht die
Stellung im Eröffnungsbuch oder hat sie höchstens fünf Steine, spielt die
Version den Theoriezug, sonst rechnet sie wie v9:

- **v10:** Eröffnungsbuch, selbst gebaut mit `python -m Code.rl.buch` aus
  280 246 Partien der Lichess Elite Database (Spieler ab 2500 gegen ab 2300,
  November 2025). Ins Buch kommen die ersten 20 Halbzüge, nur Züge aus
  mindestens 20 Partien mit mindestens 45 Prozent Punkten: 15 530 Einträge in
  11 290 Stellungen. Gespielt wird der häufigste Zug; die Hauptlinie ist
  Nimzo-Indisch (1.d4 Sf6 2.c4 e6 3.Sc3 Lb4).
- **v10.1:** Endspieltabellen (Syzygy, alle Stellungen bis fünf Steine, 290
  Dateien, 984 MB von tablebase.lichess.ovh). Dort spielt die Version perfekt.
- **v10.2:** beides.

Die Dateien liegen nur lokal in `theorie/` (nicht im Repo); render.com blendet
die drei Versionen deshalb aus.

| Messung | v9 | v10 (Buch) | v10.1 (Tabellen) | v10.2 (beides) |
|---|---|---|---|---|
| direkt gegen v9, 400 Zufallseröffnungen | 50 | 48.9 | 48.1 | 49.5 |
| gegen Stockfish 1320, 400 Zufallseröffnungen | 61.6 / 62.9 | 60.8 | 60.7 | 61.6 |
| gegen Stockfish 1320, 200 Partien aus der Grundstellung | 72.0 | 70.5 | 69.8 | 69.5 |
| Prüfstand: Teststellungen | 46 von 50 | 46 | 47 | 47 |
| Prüfstand: Turnier gegen alle Versionen | 70.5 von 100 | **81.0** | 73.5 | 79.5 |
| Prüfstand: direkt gegen v9, 10 Partien | – | 6.5 | 6.0 | 8.0 |
| Prüfstand: Genauigkeit laut Stockfish | 91.3 | 90.9 | 91.1 | 90.9 |

Punkteprozent bzw. Punkte; alle Stockfish-Werte stammen aus derselben
Messreihe vom 16. und 17. November.

- **In den grossen Messungen kein Unterschied.** Mit Zufallseröffnungen
  verlässt die Partie das Buch fast sofort, und aus der Grundstellung gegen
  Stockfish bringt das Buch ebenfalls nichts Messbares.
- **Im Turnier des Prüfstands liegen die Theorie-Versionen vorne.** Dort
  beginnen die Partien mit fünf bekannten Eröffnungen, in denen das Buch
  weiterführt. Mit nur zehn Partien je Paar ist das aber ein Hinweis, kein
  Beleg.
- **Warum nicht mehr?** Die Engine verliert ihre Partien im Mittelspiel, wo sie
  mit zwei Halbzügen Drohungen zu spät sieht. Dort hilft weder Buch noch Tabelle.
- **Die Stockfish-Messung streut stärker als gedacht.** Dieselbe Messung von
  v9 auf denselben 400 Partien ergab am 13. November 70.8, am 17. November
  61.6 und 62.9 Punkteprozent; Netz, Stockfish und Befehl waren gleich.
  Vergleiche gegen Stockfish gelten darum nur innerhalb einer Messreihe.

Keine der drei Versionen wird aktiviert.

```bash
python -m Code.rl.buch --pgn theorie/quellen/lichess_elite_2025-11.zip --out theorie/buch.bin
python -m Code.rl.evaluate --task full --model models/full_v9.npz --depth 2 --cap 0.9 \
    --repetition-draw --eroeffnung --endspiel --opponent stockfish --games 400 --max-plies 400
```

### Messlatte und mehr Tiefe: v11 und v11.1

**Messlatte.** Die bisherige Zahl «gegen Stockfish 1320» ist keine Elo:
Stockfish rechnet dort nur einen Halbzug, und dieselbe Messung von v9 streute
zwischen 62 und 71 Punkteprozent. `python -m Code.rl.messlatte --version v9`
misst darum anders: Stockfish 19 ohne Tiefenbegrenzung mit 0.2 Sekunden pro
Zug, auf den Stufen 1400, 1600, 1800 und 2000 (`UCI_Elo`), je 200 Partien auf
denselben Zufallseröffnungen, jede Partie mit leerem Speicher. Aus allen Stufen
zusammen wird die Elo geschätzt, die die Ergebnisse am besten erklärt
(Maximum Likelihood). Grenzen: Stockfish ist für längere Bedenkzeit geeicht und
spielt mit 0.2 Sekunden eher schwächer; die Schätzung ist darum eher zu hoch,
und sie ist keine FIDE-Elo. Ergebnisse stehen in `messlatte/ergebnisse.json`.

**Schnelle Suche.** Für mehr Tiefe gibt es eine zweite Suche
(`Code/rl/suche2.py`, Schalter `schnelle_suche` im Manifest). Sie bewertet
Stellungen genau wie bisher, aber jede nur einmal (Zwischenspeicher), sortiert
die Züge in inneren Knoten ohne Vorab-Bewertung (Tabellenzug, Schlagzüge,
Killerzüge, Erfolgsgeschichte), merkt sich Ergebnisse in einer
Transpositionstabelle und verkürzt aussichtslose Äste (Nullzug, späte Züge).
Ohne Tabelle und Verkürzungen liefert sie exakt den Wert der alten Suche
(`tests/test_suche2.py`). Mit 3 Halbzügen bewertet sie gut die Hälfte weniger
Stellungen und braucht etwa halb so lange (1.2 statt 2.4 Sekunden pro Zug,
gemessen neben anderen Rechnungen), 4 Halbzüge kosten rund 6 Sekunden.

**v11 und v11.1** behalten das Netz von v9 und rechnen mit der schnellen Suche
3 bzw. 4 Halbzüge voraus. Sie laufen nur lokal; render.com rechnet höchstens 2
Halbzüge und blendet sie aus.

| Version | Vorausschau | gegen 1400 | 1600 | 1800 | 2000 | Elo laut Messlatte |
|---|---|---|---|---|---|---|
| v9 | 2 Halbzüge | 34.8 | 7.2 | 3.5 | 1.2 | 1250 ± 20 |
| v11 | 3 Halbzüge | 52.8 | 19.0 | 6.5 | 2.0 | 1381 ± 17 |
| v11.1 | 4 Halbzüge | 66.5 | 23.8 | 8.5 | 8.2 | **1463 ± 16** |

Punkteprozent gegen Stockfish auf der jeweiligen Stufe, gemessen am
17. November 2026.

Im Prüfstand (jetzt 13 Versionen, 120 Turnierpartien je Version) führt
v11.1 klar: Turnier **119 von 120** Punkten, Teststellungen 47 von 50,
Genauigkeit 92.1. v11 folgt mit 98 von 120 (46 von 50, 91.3), v9 hat 73 von
120 (46 von 50, 90.5). Direkt gegen v9 holen v11 8 und v11.1 9.5 von 10
Punkten; v11.1 gewinnt alle zehn Partien gegen v11.

- **v9 liegt bei rund 1250 Elo**, deutlich unter dem, was die alte Messung
  nahelegte.
- **Jeder Halbzug bringt viel:** der dritte rund 130 Elo, der vierte rund 80.
  Das bestätigt, dass die Engine vor allem an der Tiefe scheitert.
- **Bis 2000 fehlen noch gut 500 Elo.** Mehr Tiefe braucht eine viel
  schnellere Bewertung; der grösste Teil der Rechenzeit steckt in Φ
  (Abtausch- und Zentrumsrechnung) und den Merkmalen, nicht im Netz.
  Ausserdem ist das Netz mit 2 Halbzügen trainiert; nach v8 sollte Training in
  der Tiefe, in der gespielt wird, noch einmal helfen.

```bash
python -m Code.rl.messlatte --version v11.1 --stufen 1400 1600 1800 2000 --partien 200 --sf-zeit 0.2
```

## Grenzen und nächste Schritte

- Auf der Messlatte liegt v9 bei rund 1250 Elo, mit 4 Halbzügen (v11.1) bei
  rund 1460 (siehe [Messlatte](#messlatte-und-mehr-tiefe-v11-und-v111)). Die
  ältere Angabe «68 Punkteprozent gegen Stockfish 1320» bezieht sich auf einen
  Stockfish, der nur einen Halbzug rechnet, und ist keine Elo.
- Die meisten verbliebenen Fehler sind Drohungen, die erst nach drei oder mehr
  Halbzügen sichtbar werden. Mehr Tiefe hilft messbar (v11, v11.1), kostet in
  Python aber viel Zeit: Schon 4 Halbzüge brauchen mit der schnellen Suche
  mehrere Sekunden pro Zug. Für noch mehr Tiefe müsste vor allem Φ schneller
  werden, etwa in kompiliertem Code.
- Weitertrainieren von v5 mit demselben Rezept macht das Netz nicht besser:
  mit Deckel im Training klar schwächer, ohne Deckel je nach Lauf schwächer
  oder gleich stark (siehe [v7 und v7b](#v7-und-v7b-weitertrainieren-macht-v6-nicht-besser)).
  Weiter kam erst das Training mit 2 Halbzügen, so tief wie das Spiel (v8, v9).
- Die Stärke von v5 hängt an der Suche: Mit nur einem Halbzug spielt das Netz
  nicht besser als v3 (siehe [v5](#lernen-mit-vorausrechnen-v5)). Auf render.com
  ist die Tiefe auf 2 begrenzt; v5 wurde mit 4 trainiert, v8 und v9 mit 2.
- Der Vergleich «wenige Partien, tiefe Suche» gegen «viele Partien, flache
  Suche» ist nur für das Weitertrainieren gerechnet (v8, v9). Ob ein untrainiertes
  Netz wie v3 ebenfalls mehr von flacher Suche hätte, ist offen.
- Die Zwischenstände schwanken stark, auch zwischen Seeds desselben Rezepts.
  v9 wurde deshalb auf neuen Eröffnungen nachgemessen. Ein nächster Lauf vom
  Netz von v9 aus liegt nahe, am besten wieder mit mehreren Seeds und der
  kleineren Lernrate, die in Runde 2 am stetigsten war.
- Die Ruhesuche darf auch im Schach stehen bleiben. Ein Matt genau am Horizont
  kann ihr dadurch entgehen.
- Die Material-Heuristik kommt nur noch zum Zug, wenn gar kein Modell zuständig
  ist. Sie bleibt trotzdem im Code, weil erst sie die Resultate einordnet.
- Beim Shaping ist ein Teil der Spielstärke handgeschrieben (Material, Zentrum,
  Abtausch, Schach); `V` lernt nur noch die Korrektur darüber hinaus. Für die
  Endspielmodelle gilt das nicht — die sind ohne Shaping trainiert.
- Training mit mehreren Prozessen ist nicht exakt wiederholbar, weil die
  Reihenfolge der Lernschritte von der Rechenzeit abhängt (`--workers 1` ist es).
- Naheliegende Ausbauschritte: gemeinsames Modell für mehrere Endspiele,
  Gymnasium-Wrapper für Vergleiche mit DQN/PPO aus stable-baselines3, und
  Lernkurven-Plots aus den CSV-Dateien für die Dokumentation.


## Modellversionen

Die Vollpartien-Modelle sind versioniert, jede Version ist eine eigene Datei und
wird nie überschrieben. Das Manifest `models/registry.json` hält fest, was eine
Version ausmacht: Episodenzahl, Elternversion, Datum und gemessene Resultate.

```bash
python -m Code.rl.registry                  # Versionen anzeigen
python -m Code.rl.registry --activate v1    # Rollback auf eine ältere Version
```

Umgeschaltet wird auf zwei Ebenen. Global über den Eintrag `active` im Manifest,
und **pro Anfrage** über das Feld `version`. Das zweite erlaubt den direkten
Vergleich: dieselbe Stellung von v1 und v2 rechnen lassen, ohne Neustart. In der
Grundstellung empfiehlt v1 `b3`, v2 dagegen `e4` — der Lernfortschritt ist so
unmittelbar sichtbar.

**Eine Version ist Netz und Suchtiefe.** Jeder Eintrag hat das Feld
`search_depth`: wie viele Halbzüge die Engine mit diesem Netz vorausrechnet.
Erst beides zusammen legt fest, wie eine Version spielt.

| Version | Netz | Vorausschau | Was sie zeigt |
|---|---|---|---|
| v1 | `full_v1.npz` | 1 Halbzug | erster Lauf mit Reward Shaping |
| v2 | `full_v2.npz` | 1 Halbzug | längeres Training, Zufallseröffnungen |
| v3 | `full_v3.npz` | 1 Halbzug | breiteres Netz, längere Partien |
| v4 | `full_v3.npz` | **2 Halbzüge** + Ruhesuche | was die Suche **allein** bringt, ohne neues Training |
| v5 | `full_v5.npz` | **2 Halbzüge** + Ruhesuche | was **Lernen mit Suche** (TD-Leaf) bringt: Netz von v3, 200 Partien mit 4 Halbzügen weitertrainiert |
| v6 | `full_v5.npz` | 2 Halbzüge + Ruhesuche, **korrigierte Suche** | was zwei Fehlerkorrekturen allein bringen: Matt gewinnt immer, Wiederholung gilt als Remis (siehe [v6](#matt-und-wiederholung-v6)) |
| v8 | `full_v8.npz` | 2 Halbzüge + Ruhesuche, korrigierte Suche | was **Training so tief wie das Spiel** bringt: Netz von v6, auf Azure ML 1000 Partien mit 2 Halbzügen weitertrainiert (siehe [v8](#training-so-tief-wie-das-spiel-v8)) |
| v9 | `full_v9.npz` | 2 Halbzüge + Ruhesuche, korrigierte Suche | was **längeres Training mit Ausscheidung** bringt: Netz von v8, auf Azure ML 3000 weitere Partien, Sieger aus sechs Varianten, auf neuen Eröffnungen nachgemessen (siehe [v9](#weitertrainieren-ab-v8-v9)) |
| v10 | `full_v9.npz` | wie v9, dazu **Eröffnungsbuch** | was Eröffnungstheorie bringt; nur lokal (siehe [Schachtheorie](#schachtheorie-v10-v101-und-v102)) |
| v10.1 | `full_v9.npz` | wie v9, dazu **Endspieltabellen** | was perfektes Endspiel bis fünf Steine bringt; nur lokal |
| v10.2 | `full_v9.npz` | wie v9, dazu Buch und Tabellen | beides zusammen; nur lokal |
| v11 | `full_v9.npz` | **3 Halbzüge**, schnelle Suche | was ein Halbzug mehr bringt; nur lokal (siehe [Messlatte](#messlatte-und-mehr-tiefe-v11-und-v111)) |
| v11.1 | `full_v9.npz` | **4 Halbzüge**, schnelle Suche | was zwei Halbzüge mehr bringen; nur lokal |

Eine Version v7 gibt es nicht: Der Name gehört zu den Versuchen, die schwächer
waren als v6 (siehe [v7 und v7b](#v7-und-v7b-weitertrainieren-macht-v6-nicht-besser)).

Ab v6 gehören auch die **Korrekturen der Suche** zur Version (Felder `cap` und
`repetition_draw` im Manifest). Fehlen sie, rechnet die Suche bitgenau wie bei
v1 bis v5. v6 verwendet absichtlich dieselbe Netzdatei wie v5 — wie v4 und v3.

v1 bis v3 rechnen fest einen Halbzug voraus und spielen damit **genau wie vor
dem Einbau der Suche** — abgesichert durch einen Test gegen eine vorher
aufgenommene Referenz (siehe [Tests](#tests)). Einen freien Tiefe-Regler gibt es
deshalb bewusst nicht: Eine Version soll einen festen, nachvollziehbaren Stand
des Projekts zeigen. v4 verwendet absichtlich dieselbe Netzdatei wie v3; so
trennt der Vergleich v3 gegen v4 sauber, was die Suche beiträgt und was das
Lernen.

Eine neue Version wird eingetragen mit

```bash
python -m Code.rl.registry --register v5 --file full_v5.npz --episodes 3000 \
    --parent v3 --depth 2 --keep-active --notes "..."
```

`--keep-active` trägt nur ein, ohne umzuschalten — aktiviert wird erst, wenn
die Messung zeigt, dass die neue Version besser spielt.

**Aktiv ist seit dem 16. November 2026 v9.** Es schlägt v8 direkt (66
Punkteprozent, auch auf 400 neuen Eröffnungen), holt gegen Stockfish 68 statt
55 Punkteprozent und führt im Prüfstand in allen drei Teilen (siehe
[v9](#weitertrainieren-ab-v8-v9)). Davor war vom 11. November an v8 aktiv
(siehe [Training so tief wie das Spiel](#training-so-tief-wie-das-spiel-v8)),
vom 27. Oktober an v6, vom 15. Oktober an v5. Alle älteren Versionen bleiben
über den Versionswähler erreichbar.

Die Endspielmodelle sind bewusst **nicht** versioniert. Sie lösen eine feste
Aufgabe und ändern sich nicht mehr; bei genau drei Figuren antworten immer sie,
mit einem Halbzug Vorausschau wie im Training.

---

## Prüfstand (`/test`)

Jede Version durchläuft vor dem Release dieselbe Prüfung, und das Ergebnis ist
öffentlich unter `/test` einsehbar. Die Seite beantwortet drei Fragen: Wie gut
löst eine Version taktische Aufgaben? Wie schneidet sie gegen die anderen
Versionen ab? Und wo genau macht sie ihre Fehler?

**Teststellungen.** 50 Stellungen mit genau einem klar besten Zug
(`testbench/stellungen.json`): 15 Matt, 20 Gewinn, 15 Verteidigung, gemischt
aus Eröffnung, Mittelspiel und Endspiel. Sie stammen aus Partien von Stockfish
gegen sich selbst auf Elo 1320 — bewusst nicht aus eigenen Partien, damit keine
Version im Vorteil ist — und wurden von Stockfish ohne Begrenzung mit Tiefe 18
bestätigt: Der beste Zug liegt mindestens 25 Prozentpunkte Gewinnerwartung vor
dem zweitbesten. Die Stellungen wurden einmal erzeugt und werden nie mehr
verändert; jede Version bekommt dieselben.

**Turnier.** Jede Version spielt gegen jede 10 Partien: 5 feste Eröffnungen
(Italienisch, Sizilianisch, Französisch, Damengambit, Englisch), je einmal mit
jeder Farbe. Gezogen wird über dieselbe Funktion wie auf der Webseite
(`main.choose_move`), also mit der Suchtiefe der Version und den
Endspiel-Spezialisten. Abbruch nach 300 Halbzügen, dreifacher Wiederholung oder
der 50-Züge-Regel.

**Zugbewertung wie bei chess.com.** Stockfish 19 analysiert jede Stellung jeder
Partie mit Tiefe 14. Die Bewertung wird in die Gewinnerwartung der Partei am Zug
umgerechnet (0 bis 1, Formel von Lichess), und was ein Zug davon verliert,
bestimmt seine Klasse — mit den Schwellen, die chess.com für sein
Expected-Points-Modell nennt:

| Klasse | Bedingung |
|---|---|
| Brillant `!!` | bester Zug, der eine Figur opfert; danach nicht verloren, vorher nicht ohnehin gewonnen |
| Grossartig `!` | bester Zug, und jeder andere wäre mindestens 20 Punkte schlechter |
| Bester Zug `★` | Stockfishs erste Wahl |
| Ausgezeichnet | Verlust unter 2 Prozentpunkten |
| Gut | unter 5 |
| Ungenauigkeit `?!` | 5 bis 10 |
| Verpasst `✗` | ab 10, obwohl ein Matt möglich war oder der Gegner eben einen Fehler gemacht hatte |
| Fehler `?` | 10 bis 20 |
| Patzer `??` | ab 20 |
| Erzwungen, Eröffnung | nur ein legaler Zug bzw. vorgegebener Eröffnungszug |

Pro Partie und Seite kommt eine Genauigkeit dazu (Formel von Lichess je Zug,
gemittelt). Die exakten Formeln von chess.com sind nicht öffentlich; die
Schwellen sind übernommen, die Umrechnung in Gewinnerwartung und die Genauigkeit
folgen den veröffentlichten Formeln von Lichess.

**Die Seite.** Übersicht mit Rangliste, Kreuztabelle und Legende; eine Tabelle
der Teststellungen (Klick zeigt Stellung, Lösung und die Antwort jeder Version);
die Partienliste mit Filter nach Paarung. Ein Klick auf eine Partie öffnet die
Analyse: Brett mit Bewertungsbalken, jeder Zug mit seiner Klasse, der bessere
Zug als Pfeil, Gewinnerwartung vorher und nachher. Durch die Partie geht es mit
den Pfeiltasten, `Pos1`/`Ende` oder per Klick in die Zugliste. Jede Ansicht hat
eine eigene Adresse (`/test#partie=v5-v4-1&zug=23`), lässt sich also verlinken,
und die Zurück-Taste des Browsers funktioniert.

#### Ablauf vor jedem Release

Stockfish läuft nicht auf render.com — er ist über 100 MB gross und viel zu
rechenintensiv für 0.1 CPU. Der Prüfstand rechnet deshalb lokal, und der Dienst
liefert nur den fertigen Bericht aus (`testbench/bericht.json`, gzip-komprimiert).

```bash
python -m Code.rl.testbench                        # vor jedem Release
python -m Code.rl.testbench --generate-positions   # nur einmal, hat schon stattgefunden
```

Gerechnet wird nur, was fehlt. Jedes Ergebnis trägt einen Schlüssel aus dem
Fingerabdruck der Netzdatei und der Suchtiefe; kommt eine Version dazu, laufen
nur ihre 50 Teststellungen und ihre Partien gegen die anderen.

Damit das nicht vergessen geht, gibt es eine **Release-Sperre**: Der Test
`test_pruefbericht_passt_zur_registry` schlägt fehl, sobald eine Version in der
Registry steht, die der Bericht nicht abdeckt — oder deren Netz oder Suchtiefe
sich seit der Prüfung geändert hat. Eine neue Version lässt sich so nicht
unbemerkt ohne Prüfung ausliefern. In der Sprache des DevOps-Zyklus ist der
Prüfstand die Stufe **Test** zwischen Build und Release.

---

# Teil C: Gemeinsam genutzt

## Oberflächen

| Adresse | Zweck |
|---|---|
| `/` | Stellung von Hand setzen und den besten Zug berechnen lassen. Eine Figur antippen zeigt ihre regelkonformen Züge — inklusive Fesselung und der Regel, dass der König nicht ins Schach ziehen darf. |
| `/spielen` | Eine ganze Partie gegen die gewählte Modellversion spielen, mit Farbwahl, Zugliste und Zurücknehmen. |
| `/test` | Prüfstand: Teststellungen, Turnier aller Versionen und jede Partie mit Stockfish-Bewertung jedes Zuges (siehe [Prüfstand](#prüfstand-test)). |
| `/cheat` | Engine-Test: Die Engine spielt eine Farbe, die Gegenzüge gibt man von Hand ein (Ziehen oder Klicken). Ihren Zug kann man zurücknehmen und selbst einen anderen setzen. Unter dem Brett die Bewertung von Stockfish (nur lokal) und von Azure ML. Die ganze Zugfolge geht an den Server, deshalb greift hier auch die Wiederholungsregel ab v6. |
| `/docs` | Automatisch erzeugte API-Dokumentation |

Der Versionswähler zeigt zu jeder Version, wie viele Halbzüge sie vorausrechnet.
Ab Tiefe 2 erscheint im Ergebnis zusätzlich die **erwartete Folge**, also womit
die Engine nach ihrem Zug rechnet. Das macht nachvollziehbar, warum sie einen
Zug spielt — etwa ein Schach, das erst zwei Halbzüge später einen Turm gewinnt.

Der Server hält dabei **keine Partie im Speicher**. Der Browser schickt die
Stellung als FEN mit und bekommt die neue zurück. Dadurch braucht es weder
Sitzungen noch eine Datenbank, und der Dienst verträgt Neustarts und mehrere
Instanzen — Voraussetzung für render.com und später Azure.

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest tests/ -q
```

294 Tests, rund eine Minute, ohne Netzzugriff. Sie laufen bei jedem Push auch
in GitHub Actions unter Linux (siehe [Supply-Chain-Prüfung](#supply-chain-prüfung-aufgabe-31)). Geprüft wird bewusst **nicht**
die Spielstärke — die schwankt und lässt sich nicht sinnvoll festnageln.
Die Tests für AI Operations prüfen die Guardrail-Regeln
(`test_guardrail_regeln.py`), die Prüfsummen (`test_hashes.py`) und die
Anbindung an Azure ML (`test_azure_lage.py`). Die übrigen prüfen die Engine aus
Teil B und die Stellungserkennung.
Bei der Engine werden die Rechenregeln geprüft, bei denen ein Fehler **still** passiert:

- Vorzeichen und Perspektive (Negamax, gespiegelte Brettkodierung)
- Φ ist an Endstellungen null und bleibt betragsmässig unter dem Siegwert
- die statische Abtauschbewertung an bekannten Fällen
- Net2Net verbreitert funktionserhaltend
- die Kachelreihenfolge beginnt oben links — sonst steht jede FEN auf dem Kopf
- die Erkennung auf **beiden** Brettstilen, mit und ohne Rand
- **v1 bis v3 antworten wie vor dem Einbau der Suche** (siehe unten)
- die Suche rechnet wie eine Minimax-Suche ohne jede Abkürzung
- der Suchwert passt zur Stellung am Ende der Hauptvariante — darauf baut
  TD-Leaf auf
- Matt in zwei wird mit drei Halbzügen gefunden, die Springergabel mit zwei
- ein Training lässt sich anhalten und fortsetzen, ohne dass Optimierer oder
  Protokoll etwas verlieren
- ab v6: ein vorhandenes Matt gewinnt immer (an der Diagnosestellung, in der v5
  es übersah), eine Wiederholung gilt als exaktes Remis, und v1 bis v5 rechnen
  weiterhin ohne diese Korrekturen (`tests/test_korrekturen.py`)

Der Test zu v1 bis v3 ist der wichtigste der neuen. Vor jeder Änderung an der
Zugwahl wurden zwei Referenzen aufgenommen (`tests/fixtures/`): die Antworten
von v1, v2 und v3 auf 40 Stellungen — Zug **und** Bewertung — sowie Φ auf 611
Stellungen. Züge werden exakt verglichen, Bewertungen bis auf Rundungsrauschen
(höchstens 1e-6 Abweichung): Die Referenzen stammen von Windows, und unter Linux
in GitHub Actions rechnen NumPy und die Mathe-Bibliothek je nach Prozessor in
anderer Reihenfolge, gemessen bis 7e-9 beim Netz und 2e-17 bei Φ. Eine echte
Änderung läge um Grössenordnungen darüber. Wer in der Oberfläche v3 wählt, bekommt also nachweislich dieselbe
Engine wie vorher, obwohl Φ und die Brettkodierung darunter neu geschrieben
wurden.

Bei der Erkennung schlägt der Test auf beiden Brettstilen an, wenn ein
Nachtraining die ursprüngliche Fähigkeit zerstört hat. Das wäre sonst erst
aufgefallen, wenn jemand einen Lichess-Screenshot einfügt.

## Stellungserkennung

Auf der Analyseseite genügt **Strg+V**: Screenshot einfügen, die Stellung landet
im Brett, der Zug wird vorgeschlagen. Ziehen und Dateiauswahl gehen auch.

### Das Modell

Der Figurenerkenner stammt aus
[linrock/chessboard-recognizer](https://github.com/linrock/chessboard-recognizer)
(MIT) und klassifiziert jedes der 64 Felder einzeln:

```
32×32×1 Graustufen
Conv2D(32, 3×3) + ReLU  →  MaxPool 2×2
Conv2D(64, 3×3) + ReLU  →  MaxPool 2×2
Conv2D(64, 3×3) + ReLU
Flatten → Dense(64) + ReLU → Dense(13) + Softmax
```

122 189 Parameter, 13 Klassen (`1RNBQKPrnbqkp`, Index 0 = leer).

**Ausgeliefert wird es in reinem NumPy**, aus demselben Grund wie beim
Value-Netz: TensorFlow installiert wäre rund 600 MB und würde die 512-MB-Instanz
sprengen, die Gewichte allein sind 0.46 MB. TensorFlow kam genau einmal zum
Einsatz, um die Gewichte aus dem Checkpoint zu lesen, und ist weder im
Repository noch im Deployment.

Die Faltung läuft über `as_strided` als eine einzige Matrixmultiplikation; eine
Schleife über Pixel wäre in NumPy um Grössenordnungen langsamer.

Ehrliche Einordnung: Das ist eine **dritte Kategorie** neben dem selbst
gelernten `V(s)` und dem handgeschriebenen Φ — ein übernommenes Modell, das wir
anschliessend auf die eigene Domäne nachgezogen haben.

### Das Brett im Bild finden

Ohne diesen Schritt ist die Erkennung unbrauchbar. Die Kacheln entstehen durch
stures Achteln des Bildes; sobald Rand, Koordinaten oder eine Seitenleiste mit
drauf sind, liegen die Kachelgrenzen mitten in den Feldern. Gemessen fiel die
Sicherheit dann von 1.000 auf 0.65, und die Stellung war Unsinn.

Ein erster Versuch über **gleichmässig verteilte Kanten** — ein Brett hat neun
Gitterlinien je Richtung — scheiterte: Figuren erzeugen zu viele konkurrierende
Kanten, nur einer von sechs Testfällen stimmte.

Was funktioniert, ist die **Farbe**: Ein digitales Brett besteht aus zwei
abwechselnden Flächenfarben und ist meist das grösste solche Farbpaar im Bild.
Das allein genügt aber nicht, weil ein dunkler Rahmen in ähnlicher Farbe den
Ausschnitt mitwachsen lässt. Deshalb wird jeder Kandidat zusätzlich geprüft, ob
seine 8×8-Unterteilung wirklich abwechselnd hell und dunkel ist — abgetastet
wird die **Ecke** jeder Zelle, nicht die Mitte, dort stehen die Figuren.

Damit: 8 von 8 Testfällen, Abweichung 0 bis 1 Pixel, auch bei einem echten
Screenshot mit 1460×1434 Pixeln.

### Nachtrainiert auf die eigene Domäne

Das übernommene Modell erkannte Lichess-Bretter fehlerfrei, scheiterte aber an
einem chess.com-Screenshot: 13 von 64 Feldern falsch. Die Fehler waren
systematisch — 10 davon weisse Figuren, 9 davon auf hellen Feldern. Eine weisse
Figur auf einem cremefarbenen Feld verschwindet in Graustufen fast.

Besonders unangenehm: Das Modell war **selbstsicher falsch**, Sicherheit 1.00
für ein leeres Feld, auf dem ein Turm stand. Die Warnschwelle greift dort nicht.

Kontrastnormierung half nicht, andere Farbkanäle auch nicht. Die Information
fehlte dem Modell, nicht dem Bild.

**Die Trainingsdaten entstanden aus einem einzigen Screenshot.** Die
Feldhintergründe sind einfarbig, also lassen sich die Figuren als Maske
freistellen — alle zwölf Typen waren in der Stellung vorhanden. Daraus 500
Bretter mit zufälligen Belegungen gerendert, Labels per Konstruktion richtig.
Dazu 220 gerenderte Lichess-Bretter mit bekannten Stellungen. Macht 48 896
beschriftete Kacheln, ohne eine einzige von Hand zu beschriften.

Drei Entscheidungen gaben den Ausschlag:

**Zufällige statt realistischer Stellungen.** Der Klassifikator sieht jede
Kachel einzeln, ohne Zusammenhang — Gleichverteilung der zwölf Figurentypen
hilft ihm mehr als Realismus. Der erste Versuch mit realistischen Stellungen
lieferte 5 weisse Damen gegen 2467 leere Felder.

**Beide Stile gemischt** gegen katastrophales Vergessen.

**Störungen**: wechselnde Bildgrössen, versetzte Zuschnitte, zufällig markierte
Felder wie nach einem Zug.

Ergebnis nach 12 Epochen und 90 Sekunden Training:

| | übernommenes Modell | nachtrainiert |
|---|---|---|
| chess.com-Screenshot | 51/64 Felder, falsch | **64/64, richtig**, Sicherheit 1.00 |
| Lichess, 12 Bretter | 12/12, 768/768 Felder | **12/12, 768/768 Felder** |
| Prüfdatensatz | 76.5 % | **99.74 %** |

Die alte Fassung liegt als `models/tile_classifier_v1.npz` daneben.

### Grenzen

Zwei Dinge kann ein Bild nicht hergeben, sie werden deshalb abgefragt: **wer am
Zug ist** und ob das Brett **aus Sicht von Schwarz** dargestellt ist. Letzteres
wird durch Umkehren der 64 Felder gelöst, nicht durch Drehen der
FEN-Zeichenkette — das wäre wegen der Zifferncodierung subtil fehleranfällig.

Erkennung und Zugberechnung sind **getrennte Endpunkte**. Liefert die Erkennung
eine unspielbare Stellung, gibt `/recognize` sie trotzdem zurück, mit einem
Hinweis statt eines Fehlers. Ein Fehler würde die erkannte Stellung verwerfen
und den Nutzer bei null anfangen lassen; so landet sie im Brett und ist
nachbesserbar.

Andere Brettdesigns als die beiden trainierten sind ungetestet. Das Verfahren
lässt sich aber wiederholen: ein Screenshot mit bekannter Stellung genügt, um
einen weiteren Stil nachzuziehen.

---
