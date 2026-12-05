"""
Rust-Engine (engine/) gegen den Python-Pfad: gleiche Zugfolge, gleiche Bewertung,
gleicher Suchwert und gleicher Zug.

Läuft nur, wenn die Engine gebaut ist (cd engine && cargo build --release);
sonst werden die Tests übersprungen.
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import chess
import numpy as np
import pytest

from Code.rl import features, registry, shaping
from Code.rl.export_gewichte import exportiere
from Code.rl.suche2 import schnellsuche
from Code.rl.uci_engine import ENGINE_PFAD
from Code.rl.valuenet import ValueNet

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = Path(__file__).resolve().parent / "fixtures"
MODELL = ROOT / "models" / "full_v13.npz"

pytestmark = pytest.mark.skipif(not ENGINE_PFAD.exists(), reason="Rust-Engine nicht gebaut")


class _Rust:
    def __init__(self, gewichte: Path, *optionen: tuple[str, str]):
        self.prozess = subprocess.Popen(
            [str(ENGINE_PFAD), str(gewichte)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1
        )
        # Bewertungs-Cache wie in Python, sonst wären die Werte nur fast gleich (siehe search.rs, Bewerter).
        for name, wert in (("Pythontreu", "true"), *optionen):
            self.sende(f"setoption name {name} value {wert}")

    def sende(self, zeile: str) -> None:
        self.prozess.stdin.write(zeile + "\n")
        self.prozess.stdin.flush()

    def bis(self, anfang: str) -> list[str]:
        zeilen = []
        while True:
            zeile = self.prozess.stdout.readline()
            if not zeile:
                raise RuntimeError("Engine hat sich beendet")
            zeilen.append(zeile.strip())
            if zeilen[-1].startswith(anfang):
                return zeilen

    def stellung(self, board: chess.Board) -> None:
        zuege = " ".join(move.uci() for move in board.move_stack)
        self.sende(f"position fen {board.root().fen(en_passant='fen')} moves {zuege}")

    def suche(self, board: chess.Board, tiefe: int) -> tuple[str, float]:
        self.stellung(board)
        self.sende(f"go depth {tiefe}")
        zeilen = self.bis("bestmove")
        wert = float(next(z for z in zeilen if z.startswith("info string wert")).split()[3])
        return zeilen[-1].split()[1], wert

    def schliessen(self) -> None:
        self.sende("quit")
        self.prozess.wait(timeout=5)


@pytest.fixture(scope="module")
def gewichte(tmp_path_factory) -> Path:
    return exportiere(MODELL, tmp_path_factory.mktemp("gewichte") / "v13.bin")


@pytest.fixture(scope="module")
def netz() -> ValueNet:
    return ValueNet.load(MODELL)


def _zufallsstellungen(anzahl: int, seed: int) -> list[chess.Board]:
    """Stellungen samt Zugfolge, mit gehäuften Schlagzügen, damit auch dünne Bretter vorkommen."""
    rng = np.random.default_rng(seed)
    stellungen: list[chess.Board] = []
    while len(stellungen) < anzahl:
        board = chess.Board()
        for _ in range(int(rng.integers(4, 120))):
            zuege = list(board.legal_moves)
            if not zuege:
                break
            schlaege = [zug for zug in zuege if board.is_capture(zug)]
            if schlaege and rng.random() < 0.4:
                board.push(schlaege[int(rng.integers(len(schlaege)))])
            else:
                board.push(zuege[int(rng.integers(len(zuege)))])
        if not board.is_game_over():
            stellungen.append(board)
    return stellungen


def test_zugfolge_und_bewertung_wie_python(gewichte, netz):
    referenz = json.loads((FIXTURES / "referenz_potential.json").read_text(encoding="utf-8"))["fälle"]
    # Eine Referenzstellung ist nicht legal (Weiss im Schach, Schwarz am Zug); die Engine lehnt sie ab.
    boards = [board for board in (chess.Board(fall["fen"]) for fall in referenz) if board.is_valid()]
    boards += _zufallsstellungen(300, seed=1)
    rust = _Rust(gewichte)
    try:
        for board in boards:
            rust.stellung(board)
            rust.sende("zuege")
            assert rust.bis("zuege")[-1].split()[1:] == [zug.uci() for zug in board.legal_moves], board.fen()
            rust.sende("bewertung")
            teile = rust.bis("bewertung")[-1].split()
            v = float(netz.value(np.stack([features.board_to_features(board)]))[0])
            # V: float32 mit anderer Summenreihenfolge; Φ: float64, gleiche Rechenschritte.
            assert abs(v - float(teile[2])) < 1e-6, board.fen()
            assert abs(shaping._potential(board) - float(teile[4])) < 1e-12, board.fen()
    finally:
        rust.schliessen()


def test_ungueltige_stellung_wird_gemeldet(gewichte):
    rust = _Rust(gewichte)
    try:
        rust.sende("position fen 4k3/8/8/8/8/5n2/8/2B1K2R b K - 0 1")
        assert "Fehler" in rust.bis("info string")[-1]
    finally:
        rust.schliessen()


@pytest.mark.parametrize("voll, tiefe, anzahl", [(False, 2, 25), (False, 3, 8), (True, 3, 25), (True, 4, 8)])
def test_suche_wie_python(gewichte, netz, voll, tiefe, anzahl):
    """Ohne Tabelle und Reduktionen (reines Minimax) und mit beidem: gleicher Wert, gleicher Zug."""
    optionen = registry.search_options("v13")
    schalter = () if voll else (("Suchtabelle", "false"), ("Reduktionen", "false"))
    rust = _Rust(gewichte, *schalter)
    try:
        for board in _zufallsstellungen(anzahl, seed=7 + tiefe):
            erwartet = schnellsuche(board, netz, tiefe, options=optionen, tt=voll, reduktionen=voll)
            zug, wert = rust.suche(board, tiefe)
            assert abs(wert - erwartet.value) < 1e-5, board.fen()
            assert zug == erwartet.move.uci(), board.fen()
    finally:
        rust.schliessen()


def test_matt_und_zeitbudget(gewichte):
    rust = _Rust(gewichte)
    try:
        # Matt in 1 wird gespielt und als +1 bewertet.
        zug, wert = rust.suche(chess.Board("6k1/5ppp/8/8/8/8/8/R3K3 w - - 0 1"), 3)
        assert (zug, wert) == ("a1a8", 1.0)
        # Mit Zeitbudget kommt rechtzeitig ein legaler Zug.
        board = chess.Board()
        rust.stellung(board)
        rust.sende("go movetime 100")
        assert chess.Move.from_uci(rust.bis("bestmove")[-1].split()[1]) in board.legal_moves
    finally:
        rust.schliessen()


def test_registry_feld_uci(tmp_path, monkeypatch):
    """Das Feld "uci" beschreibt die Engine; Tiefe und Zeitbudget lassen sich ersetzen, v1 bis v13 haben es nicht."""
    manifest = tmp_path / "registry.json"
    manifest.write_text(json.dumps({"active": "a", "versions": [
        {"name": "a", "file": "full_v13.npz", "search_depth": 4, "cap": 0.9, "results": {}},
        {"name": "b", "file": "full_v13.npz", "search_depth": 6, "cap": 0.9, "results": {},
         "uci": {"programm": "engine/target/release/schach-engine"}},
        {"name": "c", "file": "full_v13.npz", "search_depth": 6, "cap": 0.9, "results": {},
         "uci": {"programm": "engine/target/release/schach-engine", "zeit": 0.1}},
    ]}), encoding="utf-8")
    monkeypatch.setattr(registry, "REGISTRY_PATH", manifest)
    assert registry.uci_version("a") is None
    b = registry.uci_version("b")
    assert (b.tiefe, b.zeit, b.cap, Path(b.programm)) == (6, None, 0.9, ENGINE_PFAD)
    assert registry.uci_version("b", tiefe=5).tiefe == 5
    assert (registry.uci_version("c").zeit, registry.uci_version("c").tiefe) == (0.1, None)
    assert (registry.uci_version("c", tiefe=5).zeit, registry.uci_version("c", tiefe=5).tiefe) == (None, 5)
    assert registry.uci_version("b", zeit=0.05).zeit == 0.05
    assert [v["name"] for v in registry.sichtbare_versionen()] == ["a"]


def test_alle_echten_versionen_bis_v13_ohne_uci():
    for version in registry.versions():
        nummer = float(version["name"].lstrip("v"))
        if nummer < 14:
            assert "uci" not in version, version["name"]


def test_sprt_rust_gegen_python_spielt_dieselben_partien():
    """
    Bei gleicher Tiefe wählen Rust und Python dieselben Züge. Die zwei Partien
    eines Paares (Farben getauscht) sind dann dieselbe Partie, jedes Paar
    endet 1:1.
    """
    from Code.rl import sprt

    optionen = registry.search_options("v13")
    from dataclasses import replace

    rust = replace(registry.uci_beschreibung(registry.find("v13"), tiefe=2), python_treu=True)
    ergebnis = sprt.teste((str(MODELL), 2, optionen, rust), (str(MODELL), 2, optionen), workers=1,
                          max_partien=6, erste_eroeffnung=20_000, max_plies=120)
    assert ergebnis["partien"] == 6
    assert ergebnis["paare"]["0.5"] == 3
    assert ergebnis["sieg"] == ergebnis["niederlage"]


def test_schaukampf_schreibt_abspielbare_seite(tmp_path):
    """Eine kurze Partie Rust gegen Rust landet samt Stellungen und Suchdaten in der HTML-Datei."""
    from Code.rl import schaukampf

    if registry.uci_version("v14") is None:
        pytest.skip("v14 nicht eingetragen")
    partie = schaukampf.spiele("v14", "v14", nummer=40_000, a_weiss=True, max_plies=6)
    gespielt = [s for s in partie["schritte"] if s.get("seite")]
    assert len(gespielt) == 6 and all(s["tiefe"] == 8 and s["stellungen"] > 0 for s in gespielt)
    seite = schaukampf.schreibe_html([partie], "v14 gegen v14", tmp_path / "probe.html").read_text(encoding="utf-8")
    assert "/*DATEN*/null" not in seite and gespielt[-1]["fen"] in seite
