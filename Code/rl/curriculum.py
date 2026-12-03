"""Startstellungen fürs Curriculum laden (Erzeugung folgt in Schritt 6)."""
from __future__ import annotations

import json
from pathlib import Path

import chess


def lade_startstellungen(pfad: str | Path) -> list[str]:
    """FEN-Liste aus einer JSON-Datei: entweder eine Liste oder {"stellungen": [{"fen": ...}, ...]}."""
    daten = json.loads(Path(pfad).read_text(encoding="utf-8"))
    eintraege = daten["stellungen"] if isinstance(daten, dict) else daten
    fens = [eintrag["fen"] if isinstance(eintrag, dict) else str(eintrag) for eintrag in eintraege]
    gueltig = []
    for fen in fens:
        board = chess.Board(fen)
        if board.is_valid() and not board.is_game_over():
            gueltig.append(fen)
    return gueltig
