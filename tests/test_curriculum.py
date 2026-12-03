"""Tests für das Curriculum aus dem Prüfstand (Code/rl/curriculum.py)."""
import json
from pathlib import Path

import chess
import numpy as np

from Code.rl import curriculum
from Code.rl.positions import sample_start

DATEI = Path(__file__).resolve().parents[1] / "testbench" / "curriculum_v11.1.json"


def test_motivregeln():
    # Dame hängt nach dem Zug: eingestellt.
    board = chess.Board("r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3")
    assert curriculum.motiv(board, chess.Move.from_uci("d1e2"), None, 0.5, False) == "stellung"
    haengt = chess.Board("rnbqkbnr/ppp1pppp/8/3p4/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2")
    assert curriculum.motiv(haengt, chess.Move.from_uci("d1g4"), chess.Move.from_uci("e4d5"), 0.5, False) == "eingestellt"
    # Der Bauer e4 hing schon vorher; ihn hängen zu lassen ist kein neues Einstellen.
    assert curriculum.motiv(haengt, chess.Move.from_uci("a2a3"), chess.Move.from_uci("e4d5"), 0.5, False) == "schlagzug"
    assert curriculum.motiv(haengt, chess.Move.from_uci("b1c3"), chess.Move.from_uci("e4d5"), 0.5, False) == "schlagzug"
    assert curriculum.motiv(haengt, chess.Move.from_uci("b1c3"), None, 0.5, True) == "matt"
    endspiel = chess.Board("8/8/p7/2KPk3/5p1p/P7/1P4P1/8 w - - 0 48")
    assert curriculum.motiv(endspiel, chess.Move.from_uci("b2b4"), None, 0.5, False) == "endspiel"


def test_fehlstellungen_aus_einem_bericht():
    bericht = {"erstellt": "x", "partien": [{
        "id": "a-b-1", "weiss": "a", "schwarz": "b", "start_fen": chess.STARTING_FEN,
        "start_bewertung": {"cp": 20},
        "zuege": [
            {"uci": "e2e4", "farbe": "w", "klasse": "eroeffnung", "verlust": 0.0, "vorher": 0.5, "bewertung": {"cp": 30}},
            {"uci": "d7d5", "farbe": "b", "klasse": "gut", "verlust": 0.0, "vorher": 0.5, "bewertung": {"cp": 40}},
            {"uci": "d1g4", "farbe": "w", "klasse": "patzer", "verlust": 0.4, "vorher": 0.55,
             "bewertung": {"cp": -700}, "beste_uci": "e4d5"},
            {"uci": "c8g4", "farbe": "b", "klasse": "bester", "verlust": 0.0, "vorher": 0.9, "bewertung": {"cp": -800}},
        ],
    }]}
    gefunden = curriculum.fehlstellungen(bericht, "a")
    assert len(gefunden) == 1
    assert gefunden[0]["fen"] == "rnbqkbnr/ppp1pppp/8/3p4/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2"
    assert gefunden[0]["motiv"] == "eingestellt" and gefunden[0]["halbzug"] == 3
    assert curriculum.fehlstellungen(bericht, "b") == []


def test_datei_und_gewichte():
    daten = json.loads(DATEI.read_text(encoding="utf-8"))
    assert sum(daten["motive"].values()) == len(daten["stellungen"]) > 100
    assert set(e["motiv"] for e in daten["stellungen"]) <= set(curriculum.MOTIVE)
    fens = curriculum.lade_startstellungen(DATEI)
    assert len(fens) == sum(e["gewicht"] for e in daten["stellungen"])
    assert all(1 <= e["gewicht"] <= curriculum.MAX_GEWICHT for e in daten["stellungen"])
    seltenstes = min((n for n in daten["motive"].values() if n), default=0)
    assert any(e["gewicht"] > 1 for e in daten["stellungen"]) or seltenstes == max(daten["motive"].values())


def test_sample_start_mit_stellungen():
    fens = ["8/8/p7/2KPk3/5p1p/P7/1P4P1/8 w - - 0 48"]
    immer = sample_start("full", np.random.default_rng(0), stellungen=fens, stellungen_anteil=1.0)
    assert immer.fen() == fens[0]
    # Ohne Anteil wird kein Zufall verbraucht: dieselbe Eröffnung wie ohne die Angabe.
    a = sample_start("full", np.random.default_rng(3), stellungen=fens, stellungen_anteil=0.0)
    b = sample_start("full", np.random.default_rng(3))
    assert a.fen() == b.fen()
