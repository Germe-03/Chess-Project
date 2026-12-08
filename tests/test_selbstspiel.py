"""
Selbstspiel mit der Rust-Engine und Lernen auf den gespeicherten Partien
(Code/rl/selbstspiel.py, Code/rl/lernen.py).

Geprüft wird vor allem die Blattausgabe der Engine: Sie darf die Suche nicht
verändern, und das gemeldete Blatt muss die Stellung sein, deren Bewertung den
Suchwert bestimmt hat.
"""
from __future__ import annotations

import re

import chess
import numpy as np
import pytest

from Code.rl import lernen, selbstspiel
from Code.rl.features import board_to_features
from Code.rl.replay import lernziele
from Code.rl.search import SearchOptions
from Code.rl.shaping import potential_open
from Code.rl.tdleaf import lambda_returns
from Code.rl.uci_engine import ENGINE_PFAD
from test_rust_engine import MODELL, _Rust, _zufallsstellungen, gewichte, netz  # noqa: F401

pytestmark = pytest.mark.skipif(not ENGINE_PFAD.exists(), reason="Rust-Engine nicht gebaut")

GAMMA, CAP = 0.99, 0.9


def _ohne_zeit(zeilen: list[str]) -> list[str]:
    return [re.sub(r" time \d+", "", z) for z in zeilen if not z.startswith("info string blatt")]


def _blatt(zeilen: list[str]):
    text = next(z for z in zeilen if z.startswith("info string blatt"))
    return selbstspiel.lies_blatt(text.removeprefix("info string "))


@pytest.mark.parametrize("tiefe, anzahl", [(1, 30), (3, 30), (5, 12), (6, 6)])
def test_blattausgabe_aendert_die_suche_nicht_und_trifft_das_blatt(gewichte, netz, tiefe, anzahl):
    ohne = _Rust(gewichte, ("Pythontreu", "false"))
    mit = _Rust(gewichte, ("Pythontreu", "false"), ("Blattausgabe", "true"))
    offen = 0
    try:
        for board in _zufallsstellungen(anzahl, seed=100 + tiefe):
            for engine in (ohne, mit):
                engine.stellung(board)
                engine.sende(f"go depth {tiefe}")
            alt, neu = ohne.bis("bestmove"), mit.bis("bestmove")
            # Ohne die Option keine Zeile mehr, mit ihr genau eine; alles andere gleich bis auf die Zeitangabe.
            assert not any(z.startswith("info string blatt") for z in alt)
            assert _ohne_zeit(alt) == _ohne_zeit(neu)

            wert, exakt, luecke, variante = _blatt(neu)
            assert not luecke
            assert variante[0] == neu[-1].split()[1]
            assert wert == pytest.approx(float(next(z for z in neu if z.startswith("info string wert")).split()[3]),
                                         abs=1e-9)
            blatt = board.copy(stack=True)
            for zug in variante:
                blatt.push_uci(zug)   # wirft bei einem illegalen Zug
            if exakt:
                continue
            offen += 1
            gesamt = float(netz.value(board_to_features(blatt)[None, :])[0]) + potential_open(blatt)
            assert wert == pytest.approx((-GAMMA) ** len(variante) * CAP * np.tanh(gesamt / CAP), abs=2e-6)
    finally:
        ohne.schliessen()
        mit.schliessen()
    assert offen >= anzahl // 2


def test_partie_und_lernziele(tmp_path, netz):
    """Eine kurze Partie spielen, speichern, laden; die Ziele gleichen der Rechnung von Hand."""
    engine, net = selbstspiel._engine(str(ENGINE_PFAD), str(MODELL), CAP, GAMMA, 8)
    try:
        partien = []
        for nummer in range(2):
            rng = np.random.default_rng([5, nummer])
            partie = selbstspiel.spiele_partie(engine, net, rng, 2, GAMMA, CAP, epsilon=0.1, max_plies=30)
            zeilen = partie["zeilen"]
            assert len(zeilen["wert"]) == 30 and np.isnan(partie["ausgang"]) and not np.isnan(partie["schluss"])
            assert max(zeilen["abweichung"]) < 2e-6 and not any(zeilen["luecke"])
            zeilen["bits"], zeilen["extra"] = selbstspiel.packen(np.stack(zeilen.pop("X")))
            partien.append((nummer, {**partie, "sekunden": 0.0}))
    finally:
        from Code.rl.parallel import close_opponents

        close_opponents()
        selbstspiel._offen.clear()
    assert selbstspiel.schreibe_block(tmp_path / "block_00000.npz", partien) == 60
    assert selbstspiel.bestand(tmp_path)[:2] == (1, 2) and selbstspiel.bestand(tmp_path)[3] == 2

    daten = lernen.lade(tmp_path)
    y, maske = lernen.ziele(daten, GAMMA, 0.8, 0.0, CAP)
    assert maske.sum() > 30 and not maske[daten["zufall"]].any()
    # Zweite Partie von Hand: λ-Returns, zurück auf das Blatt, minus Φ.
    zeilen = partien[1][1]["zeilen"]
    td, mc = lambda_returns(zeilen["wert"], [None] * 30, zeilen["zufall"], partien[1][1]["schluss"], GAMMA, 0.8, True)
    faktor = (-GAMMA) ** np.array(zeilen["laenge"], dtype=np.float64)
    erwartet = lernziele(td, mc, faktor, np.array(zeilen["phi"], dtype=np.float32), 0.0, SearchOptions(cap=CAP))
    assert np.array_equal(y[30:], erwartet)


def test_lernen_senkt_den_fehler(tmp_path):
    """Auf erfundenen Daten mit lernbarem Ziel fällt der Prüffehler unter den des Netzes mit V = 0."""
    rng = np.random.default_rng(0)
    partien, laenge = 200, 50
    n = partien * laenge
    bits = rng.integers(0, 256, size=(n, 96), dtype=np.uint8)
    signal = np.unpackbits(bits, axis=1)[:, :64].mean(axis=1) - 0.5   # Ziel hängt an den ersten Feldern
    # Mit λ = 0 ist das Ziel -gamma * W_(t+1): Der nächste Suchwert trägt das Signal dieser Zeile.
    wert = np.zeros(n)
    wert[1:] = -3.0 * signal[:-1] / GAMMA
    daten = {
        "bits": bits, "extra": np.zeros((n, 6), dtype=np.float32), "phi": np.zeros(n, dtype=np.float32),
        "laenge": np.zeros(n, dtype=np.int16), "wert": wert, "exakt": np.zeros(n, dtype=bool),
        "luecke": np.zeros(n, dtype=bool), "zufall": np.zeros(n, dtype=bool),
        "abweichung": np.zeros(n, dtype=np.float32), "p_zeilen": np.full(partien, laenge, dtype=np.int32),
        "p_ausgang": np.full(partien, np.nan), "p_schluss": np.zeros(partien),
    }
    from Code.rl.valuenet import ValueNet

    net = ValueNet(hidden_size=32, seed=1, shaped=True)
    protokoll = lernen.lerne(daten, net, tmp_path / "netz", lr=1e-3, td_lambda=0.0, epochen=3, batch=64,
                             cap=None, melde=lambda _: None)
    assert protokoll[-1]["fehler"] < 0.7 * protokoll[-1]["fehler_0"]
    assert (tmp_path / "netz_e3.npz").exists()
