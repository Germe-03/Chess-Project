"""
Anbindung der Rust-Engine (engine/) über UCI, so wie Stockfish.

Ab v14 rechnen Suche und Bewertung in einem eigenen Programm (siehe
docs/rust-suche.md). Eine solche Version trägt im Manifest das Feld "uci":

    "uci": {"programm": "engine/target/release/schach-engine"}             feste Tiefe (search_depth)
    "uci": {"programm": "...", "zeit": 0.1}                                festes Zeitbudget je Zug in Sekunden

Netz ("file"), Deckel ("cap") und Tiefe ("search_depth") stehen wie bisher im
Eintrag. Wiederholung = Remis und Schach in der Ruhesuche sind in der Engine
fest eingebaut. Die Gewichte exportiert export_gewichte.py bei Bedarf aus der
.npz-Datei.

Bauen: cd engine && cargo build --release
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import chess
import chess.engine

from .export_gewichte import gewichte_fuer

ROOT = Path(__file__).resolve().parents[2]
ENGINE_PFAD = ROOT / "engine" / "target" / "release" / "schach-engine"


@dataclass(frozen=True)
class UciVersion:
    """Beschreibung einer UCI-Version; unveränderlich, damit sie sich an Prozesse schicken lässt."""
    programm: str                  # Pfad der Engine
    modell: str                    # .npz-Datei mit den Gewichten
    tiefe: int | None = None       # feste Tiefe in Halbzügen ...
    zeit: float | None = None      # ... oder Zeitbudget je Zug in Sekunden (hat Vorrang)
    cap: float | None = 0.9
    gamma: float = 0.99
    hash_mb: int = 32
    # Bewertungs-Cache genau wie die Python-Suche (je Suche neu, ohne das
    # En-passant-Merkmal im Schlüssel). Nur für den Vergleich Zug für Zug.
    python_treu: bool = False

    def kennung(self) -> str:
        return f"{self.zeit:g} s/Zug" if self.zeit is not None else f"Tiefe {self.tiefe}"


def programm_pfad(angabe: str | None) -> Path:
    """Pfad aus dem Manifest (relativ zum Projekt) oder die übliche Stelle."""
    pfad = ENGINE_PFAD if not angabe else Path(angabe)
    pfad = pfad if pfad.is_absolute() else ROOT / pfad
    # Unter Windows baut cargo schach-engine.exe.
    exe = pfad.with_name(pfad.name + ".exe")
    return exe if not pfad.is_file() and exe.is_file() else pfad


def verfuegbar(version: UciVersion) -> bool:
    return Path(version.programm).is_file()


@contextmanager
def uci_policy(version: UciVersion):
    """Liefert eine Zugfunktion wie die anderen Strategien; der Engine-Prozess endet mit dem Kontext."""
    if not verfuegbar(version):
        raise FileNotFoundError(
            f"Rust-Engine nicht gefunden: {version.programm}. Bauen mit: cd engine && cargo build --release"
        )
    if version.zeit is None and version.tiefe is None:
        raise ValueError("Eine UCI-Version braucht eine Tiefe oder ein Zeitbudget.")
    # Ohne Zeitgrenze für die Antwort, aus demselben Grund wie bei Stockfish (Rechner schläft).
    engine = chess.engine.SimpleEngine.popen_uci(version.programm, timeout=None)
    try:
        engine.configure({
            "Gewichte": str(gewichte_fuer(version.modell)),
            "Hash": version.hash_mb,
            "Deckel": "0" if version.cap is None else repr(version.cap),
            "Gamma": repr(version.gamma),
            "Pythontreu": version.python_treu,
        })
        limit = (
            chess.engine.Limit(time=version.zeit) if version.zeit is not None
            else chess.engine.Limit(depth=version.tiefe)
        )

        def policy(board: chess.Board) -> chess.Move | None:
            # Wie die Python-Suche: Nur ohne legalen Zug gibt es keinen. Fünffache
            # Wiederholung und die 75-Züge-Regel beenden die Messpartien nicht.
            if not any(board.legal_moves):
                return None
            return engine.play(board, limit).move

        yield policy
    finally:
        engine.quit()
