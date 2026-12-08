"""Tests für die Annahmeregel (Code/rl/sprt.py) und die Schach-Verlängerung der Ruhesuche."""
import json
from pathlib import Path

import chess
import pytest

from Code.rl import sprt
from Code.rl.search import SearchOptions, search
from Code.rl.valuenet import ValueNet

MODELS = Path(__file__).resolve().parents[1] / "models"


@pytest.fixture(scope="module")
def netz() -> ValueNet:
    return ValueNet.load(MODELS / "full_v9.npz")


def test_schranken_und_llr():
    unten, oben = sprt.schranken(0.05, 0.05)
    assert unten == pytest.approx(-2.944, abs=1e-3) and oben == pytest.approx(2.944, abs=1e-3)
    # Klar stärker: LLR wächst über die obere Schranke; klar gleich stark: unter die untere.
    stark = [1.0, 0.75, 0.5, 1.0, 0.75] * 12
    gleich = [0.5, 0.25, 0.75, 0.5, 0.5, 0.75, 0.25, 0.5] * 40
    assert sprt.llr(stark, 0, 40) > oben
    assert sprt.llr(gleich, 0, 40) < unten
    assert sprt.llr([0.5], 0, 40) == 0.0
    # Lauter gleiche Ergebnisse dürfen nicht durch null teilen.
    assert sprt.llr([1.0] * 10, 0, 40) > 0


def test_elo_aus_paaren():
    elo, fehler = sprt.elo_aus_paaren([0.5, 0.75, 0.25, 0.5] * 25)
    assert elo == pytest.approx(0.0, abs=1e-9) and fehler > 0
    elo, _ = sprt.elo_aus_paaren([0.75] * 50 + [0.5] * 50)
    assert elo == pytest.approx(-400 * __import__("math").log10(1 / 0.625 - 1))


def test_frische_eroeffnungen(tmp_path):
    protokoll = tmp_path / "sprt.jsonl"
    assert sprt.naechste_eroeffnung(protokoll) == sprt.ERSTE_FRISCHE_EROEFFNUNG
    protokoll.write_text(
        json.dumps({"eroeffnung_start": 10000, "eroeffnung_ende": 10120}) + "\n"
        + json.dumps({"eroeffnung_start": 10120, "eroeffnung_ende": 10300}) + "\n", encoding="utf-8",
    )
    assert sprt.naechste_eroeffnung(protokoll) == 10300


def test_sprt_spielt_paare_und_entscheidet(netz, tmp_path):
    """Dasselbe Netz gegen sich selbst mit Tiefe 2 gegen 1: Die tiefere Seite wird angenommen."""
    datei = str(MODELS / "full_v9.npz")
    optionen = SearchOptions(cap=0.9, repetition_draw=True)
    ergebnis = sprt.teste(
        (datei, 2, optionen), (datei, 1, optionen), workers=1, elo0=0, elo1=200,
        max_partien=40, erste_eroeffnung=90_000, max_plies=120,
    )
    assert ergebnis["partien"] % 2 == 0 and ergebnis["partien"] <= 40
    assert ergebnis["sieg"] + ergebnis["remis"] + ergebnis["niederlage"] == ergebnis["partien"]
    assert sum(ergebnis["paare"].values()) == ergebnis["partien"] // 2
    assert ergebnis["eroeffnung_ende"] - ergebnis["eroeffnung_start"] == ergebnis["partien"] // 2
    assert ergebnis["angenommen"] and ergebnis["elo_differenz"] > 0
    assert ergebnis["partien"] >= 2 * sprt.MIN_PAARE


# --------------------------------------------------------------------------- #
# Schach in der Ruhesuche
# --------------------------------------------------------------------------- #
def test_ruhe_schach_muss_ausweichen(netz):
    """
    Schwarz steht im Schach und hat keinen Schlagzug, nur Kf7. Ohne den Schalter
    bleibt die Ruhesuche stehen (leere Variante, Wert = Bewertung der
    Schachstellung); mit ihm spielt sie den Ausweichzug und bewertet danach.
    """
    from Code.rl.search import INF, _Searcher

    board = chess.Board("4R1k1/6pp/8/8/8/8/8/6K1 b - - 0 1")
    assert board.is_check() and [zug.uci() for zug in board.legal_moves] == ["g8f7"]
    ohne = _Searcher(netz, 0.99, 6, SearchOptions(cap=0.9, repetition_draw=True))
    wert_ohne, variante_ohne = ohne.quiesce(board, 0.123, -INF, INF, 6)
    assert (wert_ohne, variante_ohne) == (0.123, [])
    mit = _Searcher(netz, 0.99, 6, SearchOptions(cap=0.9, repetition_draw=True, ruhe_schach=True))
    wert_mit, variante_mit = mit.quiesce(board, 0.123, -INF, INF, 6)
    assert variante_mit and variante_mit[0].uci() == "g8f7"
    assert wert_mit != 0.123
    # An der Grenze der Ruhesuche bleibt es beim alten Verhalten.
    assert mit.quiesce(board, 0.123, -INF, INF, 0) == (0.123, [])


@pytest.mark.parametrize("schnell", [False, True])
def test_ruhe_schach_kein_stehenbleiben_im_schach(netz, schnell):
    """Im Schach endet die Variante der Ruhesuche nie in der Schachstellung selbst."""
    from Code.rl.search import leaf_of

    optionen = SearchOptions(cap=0.9, repetition_draw=True, schnell=schnell, volle_variante=schnell,
                             ruhe_schach=True)
    stellungen = [
        "r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4",
        "r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQK2R b KQkq - 0 5",
        "6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1",
        "r3k2r/ppp2ppp/2n5/3qp3/1b1P4/2N1BN2/PP3PPP/R2QK2R w KQkq - 0 10",
    ]
    for fen in stellungen:
        board = chess.Board(fen)
        for tiefe in (1, 2, 3):
            ergebnis = search(board, netz, tiefe, 0.99, options=optionen)
            blatt = leaf_of(board, ergebnis.pv)
            # Erlaubt: Matt am Ende, oder die Grenze der Ruhesuche ist erreicht.
            ruhe_zuege = len(ergebnis.pv) - tiefe
            assert not blatt.is_check() or blatt.is_checkmate() or ruhe_zuege >= 6, (fen, tiefe)


def test_ohne_schalter_bleibt_alles_gleich(netz):
    """SearchOptions ohne ruhe_schach rechnet wie vorher (gleiches Objekt wie die Vorgabe)."""
    assert SearchOptions(cap=0.9, repetition_draw=True, schnell=True) == SearchOptions(
        cap=0.9, repetition_draw=True, schnell=True, volle_variante=False, ruhe_schach=False
    )


def test_modelldatei_als_vorversion():
    """Eine Modelldatei tritt mit Tiefe und Suche der Vorlage an, als neue wie als alte Seite."""
    datei = str(MODELS / "full_v9.npz")
    pfad, tiefe, optionen, name, rust = sprt._seite(datei, "v14", None)
    assert (pfad, name) == (datei, datei)
    assert rust is not None and rust.modell == datei
    eingetragen = sprt._seite("v14", None, None)
    assert (tiefe, optionen, rust.tiefe, rust.cap) == (eingetragen[1], eingetragen[2], eingetragen[4].tiefe,
                                                      eingetragen[4].cap)
    with pytest.raises(SystemExit):
        sprt._seite(datei, None, None)
