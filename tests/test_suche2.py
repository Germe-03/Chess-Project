from pathlib import Path
import time

import chess
import pytest

from Code.rl.suche2 import schnellsuche
from Code.rl.search import search, SearchOptions, CLASSIC
from Code.rl.valuenet import ValueNet


OPTS = [SearchOptions(cap=0.9, repetition_draw=True), CLASSIC]

STELLUNGEN = [
    (
        "Startstellung",
        chess.STARTING_FEN,
    ),
    (
        "Spanische Partie",
        "r1bqk1nr/pppp1ppp/2n5/1B2p3/4P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 3 3",
    ),
    (
        "Italienisch",
        "r1bqk1nr/pppp1ppp/2n5/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
    ),
    (
        "Damengambit",
        "rnbqkbnr/ppp1pppp/8/3p4/2PP4/8/PP2PPPP/RNBQKBNR b KQkq - 0 2",
    ),
    (
        "Mittelspiel mit Schlagzug eins",
        "r1bq1rk1/ppp2ppp/2n2n2/3pp3/1bPP4/2N1PN2/PP3PPP/R1BQKB1R w KQ - 0 7",
    ),
    (
        "Mittelspiel mit Schlagzug zwei",
        "r2q1rk1/pp2bppp/2n1pn2/3p4/3P1B2/2NBPN2/PP3PPP/R2Q1RK1 w - - 0 10",
    ),
    (
        "Mittelspiel mit Schlagzug drei",
        "r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQK2R b KQkq - 0 5",
    ),
    (
        "Endspiel mit Bauern",
        "8/5pk1/6p1/8/3K4/8/5PPP/8 w - - 0 1",
    ),
    (
        "Endspiel mit Freibauer",
        "8/8/4k3/8/8/4K3/4P3/8 w - - 0 1",
    ),
    (
        "Matt in eins",
        "6k1/5ppp/8/8/8/8/8/R3K3 w - - 0 1",
    ),
    (
        "Matt in zwei",
        "7k/8/5K2/8/8/8/8/6R1 w - - 0 1",
    ),
    (
        "Patt-Falle",
        "7k/5Q2/8/8/8/8/8/K7 w - - 0 1",
    ),
]

MITTELSPIELE = [
    "r1bq1rk1/ppp2ppp/2n2n2/3pp3/1bPP4/2N1PN2/PP3PPP/R1BQKB1R w KQ - 0 7",
    "r2q1rk1/pp2bppp/2n1pn2/3p4/3P1B2/2NBPN2/PP3PPP/R2Q1RK1 w - - 0 10",
    "r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQK2R b KQkq - 0 5",
]

TIEFE3_NAMEN = {
    "Endspiel mit Bauern",
    "Endspiel mit Freibauer",
    "Matt in eins",
    "Matt in zwei",
}

VERGLEICHSFAELLE = [
    (opts, fen, depth)
    for opts in OPTS
    for name, fen in STELLUNGEN
    for depth in (1, 2, 3)
    if depth < 3 or name in TIEFE3_NAMEN
]


@pytest.fixture(scope="module")
def netz() -> ValueNet:
    return ValueNet.load(Path(__file__).parent.parent / "models/full_v9.npz")


def _vergleichs_id(fall) -> str:
    opts, fen, depth = fall
    options_name = "cap-und-wiederholung" if opts is OPTS[0] else "classic"
    name = next(name for name, stellungs_fen in STELLUNGEN if stellungs_fen == fen)
    return f"{options_name}-{name}-tiefe-{depth}"


@pytest.mark.parametrize(
    "opts, fen, depth",
    VERGLEICHSFAELLE,
    ids=[_vergleichs_id(fall) for fall in VERGLEICHSFAELLE],
)
def test_gleichwertig_ohne_abkuerzungen(netz, opts, fen, depth):
    board = chess.Board(fen)
    assert board.is_valid(), fen

    schnell = schnellsuche(
        board,
        netz,
        depth,
        options=opts,
        tt=False,
        reduktionen=False,
    )
    referenz = search(board.copy(), netz, depth, options=opts)

    assert abs(schnell.value - referenz.value) < 1e-5
    assert schnell.move is not None
    assert board.is_legal(schnell.move)


@pytest.mark.parametrize(
    "opts, fen, depth",
    VERGLEICHSFAELLE,
    ids=[_vergleichs_id(fall) for fall in VERGLEICHSFAELLE],
)
def test_gleichwertig_mit_tt(netz, opts, fen, depth):
    board = chess.Board(fen)
    assert board.is_valid(), fen

    schnell = schnellsuche(
        board,
        netz,
        depth,
        options=opts,
        tt=True,
        reduktionen=False,
    )
    referenz = search(board.copy(), netz, depth, options=opts)

    assert abs(schnell.value - referenz.value) < 1e-5
    assert schnell.move is not None
    assert board.is_legal(schnell.move)


@pytest.mark.parametrize(
    "opts",
    OPTS,
    ids=["cap-und-wiederholung", "classic"],
)
@pytest.mark.parametrize("depth", [2, 3], ids=["tiefe-2", "tiefe-3"])
def test_matt_in_1(netz, opts, depth):
    board = chess.Board("6k1/5ppp/8/8/8/8/8/R3K3 w - - 0 1")
    ergebnis = schnellsuche(
        board,
        netz,
        depth,
        options=opts,
        tt=True,
        reduktionen=True,
    )

    assert ergebnis.move is not None
    assert board.is_legal(ergebnis.move)
    nach_dem_zug = board.copy()
    nach_dem_zug.push(ergebnis.move)
    assert nach_dem_zug.is_checkmate()
    assert abs(ergebnis.value - 1.0) < 1e-6


def test_keine_zuege(netz):
    board = chess.Board("R5k1/5ppp/8/8/8/8/8/4K3 b - - 0 1")
    assert board.is_valid()
    assert not any(board.legal_moves)

    ergebnis = schnellsuche(board, netz, 3)

    assert ergebnis.move is None
    assert ergebnis.value == 0.0


def test_brett_unveraendert(netz):
    board = chess.Board()
    for san in ("e4", "e5", "Nf3", "Nc6"):
        board.push_san(san)

    vorher_fen = board.fen()
    vorher_zuege = list(board.move_stack)

    schnellsuche(board, netz, 3)

    assert board.fen() == vorher_fen
    assert board.move_stack == vorher_zuege


def test_zeitgrenze(netz):
    board = chess.Board(MITTELSPIELE[0])
    assert board.is_valid()

    start = time.perf_counter()
    ergebnis = schnellsuche(board, netz, 6, zeit=0.5)
    dauer = time.perf_counter() - start

    assert dauer < 2.0
    assert ergebnis.move is not None
    assert board.is_legal(ergebnis.move)


def test_aufwand(netz):
    leaves_schnell = 0
    leaves_referenz = 0

    for fen in MITTELSPIELE:
        board = chess.Board(fen)
        assert board.is_valid()

        schnell = schnellsuche(
            board,
            netz,
            3,
            tt=True,
            reduktionen=True,
        )
        referenz = search(board.copy(), netz, 3)

        leaves_schnell += schnell.leaves
        leaves_referenz += referenz.leaves

    assert leaves_schnell < 0.6 * leaves_referenz


# --------------------------------------------------------------------------- #
# Volle Hauptvariante für TD-Leaf
# --------------------------------------------------------------------------- #
def _endspiele(anzahl: int, seed: int) -> list[chess.Board]:
    """Stellungen mit wenigen Steinen: dort sind Zugumstellungen (Tabellentreffer) häufig."""
    import random

    rnd = random.Random(seed)
    stellungen: list[chess.Board] = []
    while len(stellungen) < anzahl:
        board = chess.Board()
        for _ in range(rnd.randint(120, 300)):
            zuege = list(board.legal_moves)
            if not zuege:
                break
            schlaege = [zug for zug in zuege if board.is_capture(zug)]
            board.push(rnd.choice(schlaege) if schlaege and rnd.random() < 0.5 else rnd.choice(zuege))
        if board.is_game_over() or chess.popcount(board.occupied) > 12:
            continue
        frisch = chess.Board(board.fen())
        frisch.halfmove_clock = 0
        stellungen.append(frisch)
    return stellungen


def _wert_des_blatts(board: chess.Board, ergebnis, netz: ValueNet, opts: SearchOptions, gamma: float) -> float:
    """Was der Suchwert laut Hauptvariante sein müsste: (-gamma)^k mal Bewertung des Blatts."""
    import numpy as np

    from Code.rl import shaping
    from Code.rl.engine import terminal_value
    from Code.rl.features import board_to_features
    from Code.rl.search import leaf_of

    blatt = leaf_of(board, ergebnis.pv)
    k = len(ergebnis.pv)
    ende = terminal_value(blatt)
    if ende is not None:
        return ende * (-gamma) ** (k - 1)
    if opts.repetition_draw and blatt.is_repetition(2):
        return 0.0
    gesamt = float(netz.value(board_to_features(blatt)[None, :])[0])
    if netz.shaped:
        gesamt += shaping.potential_open(blatt)
    return float(opts.squash(np.array([gesamt], dtype=np.float32))[0]) * (-gamma) ** k


def test_volle_variante_endet_im_bewerteten_blatt(netz):
    """
    Mit volle_variante bestimmt das Blatt der Hauptvariante den Suchwert, auch
    wo Tabellentreffer sie sonst kürzen. Ohne den Schalter waren auf solchen
    Stellungen bei Tiefe 5 rund 3 Prozent der Varianten gekürzt.
    """
    opts = SearchOptions(cap=0.9, repetition_draw=True, schnell=True, volle_variante=True)
    for board in _endspiele(25, seed=11):
        ergebnis = search(board, netz, 4, 0.99, options=opts)
        assert ergebnis.pv and ergebnis.pv[0] == ergebnis.move
        assert ergebnis.value == pytest.approx(_wert_des_blatts(board, ergebnis, netz, opts, 0.99), abs=2e-5), board.fen()


def test_volle_variante_im_mittelspiel(netz):
    opts = SearchOptions(cap=0.9, repetition_draw=True, schnell=True, volle_variante=True)
    for _, fen in STELLUNGEN:
        board = chess.Board(fen)
        if board.is_game_over():
            continue
        ergebnis = search(board, netz, 3, 0.99, options=opts)
        assert ergebnis.value == pytest.approx(_wert_des_blatts(board, ergebnis, netz, opts, 0.99), abs=2e-5), fen


def test_bewertungscache_aendert_das_ergebnis_nicht(netz):
    """Mit gemeinsamem Cache über mehrere Suchen: gleicher Zug, gleicher Wert, weniger Bewertungen."""
    from Code.rl.suche2 import Bewertungscache

    opts = SearchOptions(cap=0.9, repetition_draw=True, schnell=True, volle_variante=True)
    board = chess.Board("r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQK2R b KQkq - 0 5")
    cache = Bewertungscache()
    ohne_blaetter = mit_blaetter = 0
    for _ in range(4):
        ohne = search(board, netz, 3, 0.99, options=opts)
        mit = search(board, netz, 3, 0.99, options=opts, cache=cache)
        assert (mit.move, mit.value, mit.pv) == (ohne.move, ohne.value, ohne.pv)
        ohne_blaetter += ohne.leaves
        mit_blaetter += mit.leaves
        board.push(mit.move)
    assert mit_blaetter < ohne_blaetter


def test_tdleaf_mit_schneller_suche(netz):
    """TD-Leaf läuft mit der schnellen Suche und verlangt dafür die volle Variante."""
    import numpy as np

    from Code.rl.tdleaf import play_episode_tdleaf

    opts = SearchOptions(cap=0.9, repetition_draw=True, schnell=True, volle_variante=True)
    X, ziele, _, halbzuege = play_episode_tdleaf(
        netz, np.random.default_rng(1), 0.99, 0.0, 6, 0.9, 3, start=chess.Board(), options=opts
    )
    assert halbzuege == 6 and len(X) == len(ziele) and 0 < len(X) <= 6
    assert np.all(np.abs(ziele) <= 1.0)
    with pytest.raises(ValueError):
        play_episode_tdleaf(
            netz, np.random.default_rng(1), 0.99, 0.0, 2, 0.9, 3, start=chess.Board(),
            options=SearchOptions(cap=0.9, repetition_draw=True, schnell=True),
        )
