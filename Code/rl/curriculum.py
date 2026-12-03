"""
Curriculum aus dem Prüfstand: dort üben, wo die Engine Fehler macht.

Der Prüfstand (testbench.py) lässt Stockfish jeden Zug der Turnierpartien
bewerten. Züge der Klassen Fehler, Patzer und Verpasst markieren Stellungen, in
denen eine Version falsch gespielt hat. Zufallseröffnungen führen selten genau
dorthin; als Startstellungen fürs Self-Play tun es diese Stellungen direkt.

Stockfish liefert dabei nur die Auswahl der Stellungen, kein Lernziel: Gelernt
wird weiterhin aus den eigenen Partien ab dieser Stellung (TD-Leaf). Der beste
Zug laut Stockfish wird zum Gruppieren benutzt und gelangt nicht ins Training.

Gruppierung nach Motiv
----------------------
Jede Fehlstellung bekommt genau ein Motiv, das erste zutreffende dieser Liste.
Die Regeln schauen nur auf die Stellung, den gespielten und den besten Zug:

    matt          Matt war möglich oder wurde zugelassen (Stockfish meldet Matt
                  vor oder nach dem Zug)
    endspiel      höchstens 12 Steine auf dem Brett
    eingestellt   der gespielte Zug verliert laut Abtauschrechnung Material,
                  oder er lässt eine Figur hängen, die vorher nicht hing
    schlagzug     der beste Zug war ein Schlagzug oder eine Umwandlung, gespielt
                  wurde etwas anderes
    schach        der beste Zug bot Schach
    abwehr        die Zugpartei stand unter Druck (Gewinnerwartung unter 0.4, im
                  Schach, oder der Gegner drohte Materialgewinn)
    stellung      alles Übrige: ruhige Stellungen, in denen der Plan nicht stimmt

Damit ein häufiges Motiv die seltenen nicht verdrängt, wird beim Start einer
Partie erst das Motiv gleichverteilt gezogen und dann die Stellung; die Datei
hält dafür jede Stellung so oft, dass die Motive ähnlich viel Gewicht haben
(Feld "gewicht", höchstens 4, damit eine einzelne Stellung nicht dominiert).

Aufruf:
    python -m Code.rl.curriculum --version v11.1 --out testbench/curriculum_v11.1.json
    python -m Code.rl.train ... --start-stellungen testbench/curriculum_v11.1.json --start-anteil 0.3
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import chess

from .shaping import best_exchange, loses_material

BERICHT = Path(__file__).resolve().parents[2] / "testbench" / "bericht.json"
FEHLERKLASSEN = ("fehler", "patzer", "verpasst")
# Ein Motiv mit nur einer Handvoll Stellungen soll nicht jede zehnte Partie stellen.
MAX_GEWICHT = 4
MOTIVE = ("matt", "endspiel", "eingestellt", "schlagzug", "schach", "abwehr", "stellung")


def motiv(vorher: chess.Board, gespielt: chess.Move, bester: chess.Move | None,
          erwartung_vorher: float, matt_im_spiel: bool) -> str:
    """Motiv einer Fehlstellung nach den Regeln oben."""
    if matt_im_spiel:
        return "matt"
    if chess.popcount(vorher.occupied) <= 12:
        return "endspiel"
    ich = vorher.turn
    haengt_vorher = best_exchange(vorher, not ich)
    danach = vorher.copy(stack=False)
    danach.push(gespielt)
    if loses_material(vorher, gespielt) or best_exchange(danach, not ich) > haengt_vorher:
        return "eingestellt"
    if bester is not None and (vorher.is_capture(bester) or bester.promotion):
        return "schlagzug"
    if bester is not None and vorher.gives_check(bester):
        return "schach"
    if erwartung_vorher < 0.4 or vorher.is_check() or haengt_vorher > 0:
        return "abwehr"
    return "stellung"


def fehlstellungen(bericht: dict, version: str) -> list[dict]:
    """Alle Stellungen, in denen 'version' im Turnier einen Fehler, Patzer oder Verpasst gespielt hat."""
    gefunden: dict[str, dict] = {}
    for partie in bericht["partien"]:
        for name, farbe in ((partie["weiss"], "w"), (partie["schwarz"], "b")):
            if name != version:
                continue
            board = chess.Board(partie["start_fen"])
            vorige_bewertung = partie.get("start_bewertung") or {}
            for nummer, zug in enumerate(partie["zuege"]):
                gespielt = chess.Move.from_uci(zug["uci"])
                if zug["farbe"] == farbe and zug["klasse"] in FEHLERKLASSEN:
                    bester = chess.Move.from_uci(zug["beste_uci"]) if zug.get("beste_uci") else None
                    matt = "matt" in vorige_bewertung or "matt" in (zug.get("bewertung") or {})
                    fen = board.fen()
                    # Dieselbe Stellung aus mehreren Partien zählt einmal (die mit dem grössten Verlust).
                    if fen not in gefunden or zug["verlust"] > gefunden[fen]["verlust"]:
                        gefunden[fen] = {
                            "fen": fen,
                            "motiv": motiv(board, gespielt, bester, zug["vorher"], matt),
                            "klasse": zug["klasse"],
                            "verlust": zug["verlust"],
                            "partie": partie["id"],
                            "halbzug": nummer + 1,
                        }
                board.push(gespielt)
                vorige_bewertung = zug.get("bewertung") or {}
    return [eintrag for eintrag in gefunden.values()
            if not chess.Board(eintrag["fen"]).is_game_over()]


def erzeuge(version: str, bericht_pfad: Path = BERICHT) -> dict:
    bericht = json.loads(Path(bericht_pfad).read_text(encoding="utf-8"))
    stellungen = sorted(fehlstellungen(bericht, version), key=lambda e: (MOTIVE.index(e["motiv"]), e["partie"], e["halbzug"]))
    anzahl = Counter(eintrag["motiv"] for eintrag in stellungen)
    groesste = max(anzahl.values()) if anzahl else 0
    for eintrag in stellungen:
        eintrag["gewicht"] = min(MAX_GEWICHT, max(1, round(groesste / anzahl[eintrag["motiv"]])))
    return {
        "beschreibung": f"Fehlstellungen von {version} aus dem Prüfstand ({bericht['erstellt']}), nach Motiv "
                        "gruppiert. Startstellungen fürs Self-Play; Stockfish wählt nur aus, Lernziele "
                        "kommen aus den eigenen Partien.",
        "version": version,
        "motive": {name: anzahl.get(name, 0) for name in MOTIVE},
        "stellungen": stellungen,
    }


def lade_startstellungen(pfad: str | Path) -> list[str]:
    """
    FEN-Liste aus einer JSON-Datei: entweder eine Liste oder {"stellungen": [{"fen": ...}, ...]}.
    Ein Feld "gewicht" wiederholt die Stellung entsprechend oft; gleichverteiltes Ziehen aus der
    Liste gewichtet damit die Motive gleich.
    """
    daten = json.loads(Path(pfad).read_text(encoding="utf-8"))
    eintraege = daten["stellungen"] if isinstance(daten, dict) else daten
    fens: list[str] = []
    for eintrag in eintraege:
        fen = eintrag["fen"] if isinstance(eintrag, dict) else str(eintrag)
        board = chess.Board(fen)
        if board.is_valid() and not board.is_game_over():
            fens.extend([fen] * (int(eintrag.get("gewicht", 1)) if isinstance(eintrag, dict) else 1))
    return fens


def main() -> None:
    parser = argparse.ArgumentParser(description="Curriculum aus den Fehlstellungen des Prüfstands")
    parser.add_argument("--version", required=True)
    parser.add_argument("--bericht", default=str(BERICHT))
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    daten = erzeuge(args.version, Path(args.bericht))
    Path(args.out).write_text(json.dumps(daten, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"{len(daten['stellungen'])} Fehlstellungen von {args.version} -> {args.out}")
    for name, anzahl in daten["motive"].items():
        print(f"  {name:<12} {anzahl}")


if __name__ == "__main__":
    main()
