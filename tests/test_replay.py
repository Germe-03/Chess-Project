"""Tests für den Replay-Puffer (Code/rl/replay.py) und die Rohdaten aus TD-Leaf."""
import json
import sys
from pathlib import Path

import chess
import numpy as np
import pytest

from Code.rl import train
from Code.rl.features import FEATURE_SIZE, board_to_features
from Code.rl.replay import Replaypuffer, entpacken, lernziele, packen
from Code.rl.search import SearchOptions
from Code.rl.tdleaf import play_episode_tdleaf, play_episode_tdleaf_roh
from Code.rl.valuenet import ValueNet

MODELS = Path(__file__).resolve().parents[1] / "models"
OPTS = SearchOptions(cap=0.9, repetition_draw=True, schnell=True, volle_variante=True)


@pytest.fixture(scope="module")
def netz() -> ValueNet:
    return ValueNet.load(MODELS / "full_v9.npz")


def _roh(n: int, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    X = np.zeros((n, FEATURE_SIZE), dtype=np.float32)
    X[:, :768] = rng.integers(0, 2, size=(n, 768))
    X[:, 768:] = rng.random((n, 6))
    return {
        "X": X, "phi": rng.uniform(-0.5, 0.5, n).astype(np.float32),
        "faktor": rng.choice([0.99 ** 4, -(0.99 ** 5)], n).astype(np.float32),
        "td": rng.uniform(-0.8, 0.8, n).astype(np.float32), "mc": rng.uniform(-0.8, 0.8, n).astype(np.float32),
    }


def test_packen_ist_verlustfrei():
    board = chess.Board("r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQK2R b KQkq - 3 5")
    X = np.stack([board_to_features(board), board_to_features(chess.Board())])
    assert np.array_equal(entpacken(*packen(X)), X)


def test_ringpuffer_verdraengt_die_aeltesten():
    puffer = Replaypuffer(10)
    erste, zweite = _roh(7, 1), _roh(6, 2)
    puffer.aufnehmen(erste)
    puffer.aufnehmen(zweite)
    assert len(puffer) == 10 and puffer.gesamt == 13
    # Plätze 7, 8, 9, 0, 1, 2 tragen die zweite Partie, 3 bis 6 den Rest der ersten.
    assert np.array_equal(puffer.td[[7, 8, 9, 0, 1, 2]], zweite["td"])
    assert np.array_equal(puffer.td[3:7], erste["td"][3:7])


def test_sichern_und_laden(tmp_path):
    puffer = Replaypuffer(10)
    puffer.aufnehmen(_roh(7, 1))
    puffer.aufnehmen(_roh(6, 2))
    puffer.save(tmp_path / "puffer.npz")
    geladen = Replaypuffer.load(tmp_path / "puffer.npz", 10)
    assert len(geladen) == 10 and geladen.gesamt == 13
    # Gesichert wird in zeitlicher Reihenfolge; der Inhalt ist derselbe.
    assert sorted(geladen.td.tolist()) == sorted(puffer.td.tolist())
    kleiner = Replaypuffer.load(tmp_path / "puffer.npz", 4)
    assert np.array_equal(kleiner.td[:4], _roh(6, 2)["td"][-4:])   # die jüngsten vier


def test_lernziel_mischt_suchwert_und_ausgang():
    roh = _roh(50, 3)
    nur_td = lernziele(roh["td"], roh["mc"], roh["faktor"], roh["phi"], 0.0, OPTS)
    nur_mc = lernziele(roh["td"], roh["mc"], roh["faktor"], roh["phi"], 1.0, OPTS)
    halb = lernziele(roh["td"], roh["mc"], roh["faktor"], roh["phi"], 0.5, OPTS)
    erwartet = np.clip(
        0.9 * np.arctanh(np.clip(0.5 * (roh["td"] + roh["mc"]).astype(np.float64) / roh["faktor"] / 0.9, -0.999, 0.999))
        - roh["phi"], -1, 1,
    )
    assert np.allclose(halb, erwartet, atol=1e-6)
    assert not np.allclose(nur_td, nur_mc)
    assert np.all(np.abs(halb) <= 1.0)


def test_rohdaten_ergeben_dieselben_ziele_wie_tdleaf(netz):
    """Ohne Schnitt und mit Ausgang-Anteil 0 lernt der Puffer genau die Ziele von TD-Leaf."""
    argumente = (0.99, 0.2, 14, 0.9, 2)
    X, ziele, ausgang, halbzuege = play_episode_tdleaf(
        netz, np.random.default_rng(5), *argumente, start=chess.Board(), options=OPTS
    )
    roh, ausgang_roh, halbzuege_roh = play_episode_tdleaf_roh(
        netz, np.random.default_rng(5), *argumente, start=chess.Board(), options=OPTS
    )
    assert (ausgang, halbzuege) == (ausgang_roh, halbzuege_roh)
    assert np.array_equal(X, roh["X"])
    aus_puffer = lernziele(roh["td"], roh["mc"], roh["faktor"], roh["phi"], 0.0, OPTS)
    assert np.allclose(aus_puffer, ziele, atol=1e-5)


def test_schnitt_nach_zufallszug(netz):
    """Mit lauter Zufallszügen bleibt nichts zu lernen; ohne Zufall ändert der Schnitt nichts."""
    alles_zufall, _, _ = play_episode_tdleaf_roh(
        netz, np.random.default_rng(2), 0.99, 1.0, 8, 0.9, 2, start=chess.Board(), options=OPTS, schnitt=True
    )
    # Ein Zufallszug kann zufällig der beste sein; dann zählt er nicht als Zufall.
    assert len(alles_zufall["X"]) <= 2
    ohne, _, _ = play_episode_tdleaf_roh(
        netz, np.random.default_rng(2), 0.99, 0.0, 8, 0.9, 2, start=chess.Board(), options=OPTS, schnitt=False
    )
    mit, _, _ = play_episode_tdleaf_roh(
        netz, np.random.default_rng(2), 0.99, 0.0, 8, 0.9, 2, start=chess.Board(), options=OPTS, schnitt=True
    )
    assert np.array_equal(ohne["td"], mit["td"]) and np.array_equal(ohne["mc"], mit["mc"])


def test_ausgang_ist_der_return_mit_lambda_eins(netz):
    roh_mc, _, _ = play_episode_tdleaf_roh(
        netz, np.random.default_rng(4), 0.99, 0.0, 10, 0.9, 2, start=chess.Board(), options=OPTS
    )
    roh_l1, _, _ = play_episode_tdleaf_roh(
        netz, np.random.default_rng(4), 0.99, 0.0, 10, 1.0, 2, start=chess.Board(), options=OPTS
    )
    assert np.allclose(roh_mc["mc"], roh_l1["td"], atol=1e-7)


def test_feste_quelle_stellt_ihren_anteil():
    puffer = Replaypuffer(100)
    puffer.aufnehmen(_roh(60, 1))
    fest = _roh(20, 9)
    puffer.feste_quelle(fest["X"], np.full(20, 0.77, dtype=np.float32))
    X, y = puffer.ziehen(np.random.default_rng(0), 40, 0.25, OPTS, fest_anteil=0.25)
    assert X.shape == (40, FEATURE_SIZE)
    assert int(np.sum(np.isclose(y, 0.77))) == 10
    X, y = puffer.ziehen(np.random.default_rng(0), 8, 0.25, OPTS)
    assert len(y) == 8 and not np.any(np.isclose(y, 0.77))


def test_training_mit_replay_und_fortsetzen(tmp_path, monkeypatch):
    """Ein kurzer Lauf mit Puffer lernt in Minibatches, sichert den Puffer und setzt fort."""
    stellungen = tmp_path / "start.json"
    stellungen.write_text(json.dumps({"stellungen": [
        {"fen": "r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQK2R b KQkq - 0 5"},
    ]}), encoding="utf-8")
    befehl = [
        "train", "--task", "full", "--episodes", "3", "--eval-every", "0", "--log-every", "1",
        "--resume", str(MODELS / "full_v9.npz"), "--search-depth", "2", "--cap", "0.9", "--repetition-draw",
        "--schnelle-suche", "--replay", "--puffer", "500", "--puffer-start", "10", "--batch", "8",
        "--durchgaenge", "2", "--max-plies", "12", "--eps-start", "0.1", "--eps-end", "0.1",
        "--partien-ordner", str(tmp_path / "gibt-es-nicht"),
        "--start-stellungen", str(stellungen), "--start-anteil", "0.5",
        "--run-dir", str(tmp_path / "lauf"), "--out", str(tmp_path / "modell.npz"),
    ]
    monkeypatch.setattr(sys, "argv", befehl)
    aufrufe = {"n": 0}

    def stopp_nach_zwei(self):
        aufrufe["n"] += 1
        return aufrufe["n"] > 2

    monkeypatch.setattr(train.RunDir, "stop_requested", stopp_nach_zwei)
    train.main()
    assert (tmp_path / "lauf" / "puffer.npz").exists()
    erste = Replaypuffer.load(tmp_path / "lauf" / "puffer.npz", 500)
    assert 0 < len(erste) <= 24

    monkeypatch.setattr(train.RunDir, "stop_requested", lambda self: False)
    train.main()
    zustand = json.loads((tmp_path / "lauf" / "state.json").read_text(encoding="utf-8"))
    assert zustand["finished"] and zustand["episodes_done"] == 3
    zweite = Replaypuffer.load(tmp_path / "lauf" / "puffer.npz", 500)
    assert len(zweite) > len(erste)
    netz_neu = ValueNet.load(tmp_path / "lauf" / "checkpoint.npz")
    assert netz_neu._step_count >= 2          # mehrere Minibatch-Schritte
    assert not np.array_equal(netz_neu.W2, ValueNet.load(MODELS / "full_v9.npz").W2)
