# Lichess-Bot

`Code/lichess_bot.py` spielt mit der lokalen Engine über die offizielle Bot-API von Lichess. Kein Browser, keine Stellungserkennung; Bot-Konten sind auf Lichess ausdrücklich vorgesehen. Jede beendete Partie wird wie beim Autoplay archiviert (`games/*.pgn`, `records/*.json`, `training/*.npz`), aber unter `data/lichess` und mit `"source": "lichess"`.

## Einrichten (einmalig)

1. Ein neues Lichess-Konto anlegen, auf dem noch keine Partie gespielt wurde. Lichess wandelt nur solche Konten um.
2. Unter `lichess.org/account/oauth/token` ein Token mit dem Recht `bot:play` erzeugen und als `lichess_token.txt` in den Projektordner legen (steht in `.gitignore`) oder in `LICHESS_BOT_TOKEN` setzen.
3. `python -m Code.lichess_bot --upgrade` macht aus dem Konto ein Bot-Konto. Das lässt sich nicht rückgängig machen.
4. `python -m Code.lichess_bot --status` zeigt Konto, Engine-Version und ob Theorie-Dateien gefunden wurden.

## Spielen und Daten sammeln

- `python -m Code.lichess_bot` nimmt eingehende Herausforderungen an (Standard-Schach, ungewertet, mindestens rund 3 Minuten).
- `python -m Code.lichess_bot --gegner ai:3 --partien 20` fordert die Lichess-KI (Stufe 1 bis 8) heraus, bis 20 Partien beendet sind.
- `python -m Code.lichess_bot --gegner maia1 --partien 10 --zeit 300+3` fordert einen anderen Bot heraus. Lehnt er ab, folgt nach 30 Sekunden ein neuer Versuch.
- `--rated` erlaubt gewertete Partien, `--version v9` wählt die Modellversion, `--tiefe` begrenzt die Suchtiefe.

Gespielt wird immer nur eine Partie gleichzeitig; weitere Herausforderungen werden in der Zeit abgelehnt. Die Bedenkzeit pro Zug ist ein Vierzigstel der Restzeit plus 80 Prozent des Inkrements, höchstens 15 Sekunden. Liegen `theorie/buch.bin` oder `theorie/syzygy` vor, haben Buch- und Tabellenzüge Vorrang.

Offline-Training auf den gesammelten Partien wie bisher, nur mit anderem Ordner: `python -m Code.rl.recorded_games --data-dir data/lichess --train ...` (Monte-Carlo-Ziele aus dem Partieausgang).

## Grenzen

- Abgebrochene Partien und solche ohne eindeutiges Ergebnis werden nicht archiviert.
- Remisangebote und Chat werden ignoriert; der Bot gibt nie auf.
- Die erste Suchrunde lässt sich nicht abbrechen. Unter etwa einer Sekunde Restzeit kann der Bot auf Zeit verlieren.
- Getestet ist der Ablauf mit einem nachgebauten Client (`tests/test_lichess_bot.py`), nicht mit einer echten Lichess-Partie.
