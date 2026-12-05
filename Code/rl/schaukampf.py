"""
Schaukampf: Partien aufzeichnen und als HTML-Seite zum Abspielen ausgeben.

Für Präsentationen und Videos. Die Messlatte und der SPRT spielen hunderte
Partien ohne Bild; dieses Werkzeug spielt dieselbe Art Partie (gleiche
Eröffnungen, gleiche Gegner) und schreibt jede Stellung samt Suchdaten in eine
einzige HTML-Datei. Die Seite braucht kein Netz und keinen Server:

    eine Partie      grosses Brett, Bewertungsbalken, Zugliste, Tiefe und
                     bewertete Stellungen je Zug
    mehrere Partien  Raster kleiner Bretter, die gleichzeitig laufen, mit
                     laufendem Punktestand - so arbeitet die Messlatte

Seiten:
    v14, v13, ...    Version aus der Registry (Rust-Engine oder Python-Suche)
    sf1600           Stockfish mit UCI_Elo 1600 und 0.2 s pro Zug

Aufruf:
    python -m Code.rl.schaukampf --a v14 --b sf1800
    python -m Code.rl.schaukampf --a v14 --b v13 --partien 2
    python -m Code.rl.schaukampf --a v14 --b sf1600 --partien 12 --workers 4

Nicht während einer Messlatte starten: Das Aufzeichnen braucht Rechenzeit.
Die Ausgabe liegt in runs/schaukampf/ (nicht im Repo).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack, contextmanager
from pathlib import Path

import chess
import chess.engine
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
AUSGABE = ROOT / "runs" / "schaukampf"


@contextmanager
def _seite(name: str, sf_zeit: float):
    """
    Name -> (Bezeichnung, Zugfunktion). Die Zugfunktion liefert (Zug, Daten);
    Daten: wert (aus Sicht der Zugpartei, None bei Stockfish), tiefe, stellungen, ms.
    """
    from . import registry
    from .stockfish import find_stockfish

    if name.startswith("sf") and name[2:].isdigit():
        pfad = find_stockfish(None)
        if pfad is None:
            raise SystemExit("Stockfish nicht gefunden.")
        engine = chess.engine.SimpleEngine.popen_uci(pfad, timeout=None)
        try:
            engine.configure({"Threads": 1, "Hash": 16, "UCI_LimitStrength": True, "UCI_Elo": int(name[2:])})
            limit = chess.engine.Limit(time=sf_zeit)

            def zug_sf(board: chess.Board):
                start = time.perf_counter()
                ergebnis = engine.play(board, limit, info=chess.engine.INFO_BASIC)
                return ergebnis.move, {
                    "wert": None, "tiefe": ergebnis.info.get("depth"), "stellungen": ergebnis.info.get("nodes"),
                    "ms": round((time.perf_counter() - start) * 1000),
                }

            yield f"Stockfish {name[2:]}", zug_sf
        finally:
            engine.quit()
        return

    eintrag = registry.find(name)
    if eintrag is None:
        raise SystemExit(f"Unbekannte Seite: {name} (Version aus der Registry oder sfELO)")
    rust = registry.uci_version(name)
    if rust is not None:
        from .export_gewichte import gewichte_fuer

        engine = chess.engine.SimpleEngine.popen_uci(rust.programm, timeout=None)
        try:
            engine.configure({"Gewichte": str(gewichte_fuer(rust.modell)), "Hash": rust.hash_mb,
                              "Deckel": "0" if rust.cap is None else repr(rust.cap)})
            limit = (chess.engine.Limit(time=rust.zeit) if rust.zeit is not None
                     else chess.engine.Limit(depth=rust.tiefe))

            def zug_rust(board: chess.Board):
                start = time.perf_counter()
                ergebnis = engine.play(board, limit, info=chess.engine.INFO_ALL)
                score = ergebnis.info.get("score")
                # Die Engine meldet ihren Wert mal 1000 als "cp".
                wert = score.relative.score(mate_score=1000) / 1000 if score is not None else None
                return ergebnis.move, {
                    "wert": wert, "tiefe": ergebnis.info.get("depth"), "stellungen": ergebnis.info.get("nodes"),
                    "ms": round((time.perf_counter() - start) * 1000),
                }

            yield f"{name} (Rust, {rust.kennung()})", zug_rust
        finally:
            engine.quit()
        return

    from .search import search
    from .valuenet import ValueNet

    netz = ValueNet.load(registry.MODELS_DIR / eintrag["file"])
    tiefe, optionen = registry.search_depth(name), registry.search_options(name)
    if tiefe < 2:
        raise SystemExit(f"{name}: Der Schaukampf zeigt Versionen mit Suche (ab 2 Halbzügen).")

    def zug_python(board: chess.Board):
        start = time.perf_counter()
        ergebnis = search(board, netz, tiefe, 0.99, options=optionen)
        return ergebnis.move, {
            "wert": float(ergebnis.value), "tiefe": tiefe, "stellungen": ergebnis.leaves,
            "ms": round((time.perf_counter() - start) * 1000),
        }

    yield f"{name} (Python, Tiefe {tiefe})", zug_python


def spiele(a: str, b: str, nummer: int, a_weiss: bool, sf_zeit: float = 0.2, max_plies: int = 400) -> dict:
    """Eine Partie aus der Zufallseröffnung 'nummer', wie in Messlatte und SPRT. Rückgabe: alles zum Abspielen."""
    from .engine import terminal_value
    from .positions import sample_start

    with ExitStack() as stack:
        name_a, zug_a = stack.enter_context(_seite(a, sf_zeit))
        name_b, zug_b = stack.enter_context(_seite(b, sf_zeit))
        board = sample_start("full", np.random.default_rng(nummer)).copy()
        # Die Eröffnungszüge gehören zur Partie und werden mit abgespielt.
        start = chess.Board()
        schritte = [{"fen": start.board_fen(), "san": None, "von": None, "nach": None}]
        for zug in board.move_stack:
            san = start.san(zug)
            start.push(zug)
            schritte.append({"fen": start.board_fen(), "san": san, "von": zug.from_square, "nach": zug.to_square,
                             "buch": True})
        ergebnis, grund = "1/2-1/2", "Zuggrenze"
        plies = 0
        while plies < max_plies:
            am_zug_a = (board.turn == chess.WHITE) == a_weiss
            zug, daten = (zug_a if am_zug_a else zug_b)(board)
            if zug is None:
                break
            san = board.san(zug)
            weiss_zieht = board.turn == chess.WHITE
            board.push(zug)
            plies += 1
            schritt = {"fen": board.board_fen(), "san": san, "von": zug.from_square, "nach": zug.to_square,
                       "seite": "a" if am_zug_a else "b", **daten}
            if daten.get("wert") is not None:
                # Für den Balken: Wert aus Sicht von Weiss.
                schritt["weiss"] = daten["wert"] if weiss_zieht else -daten["wert"]
            schritte.append(schritt)
            if terminal_value(board) is not None:
                if board.is_checkmate():
                    ergebnis, grund = ("0-1" if board.turn == chess.WHITE else "1-0"), "Matt"
                else:
                    grund = ("Patt" if board.is_stalemate() else
                             "zu wenig Material" if board.is_insufficient_material() else "50-Züge-Regel")
                break
    return {
        "weiss": name_a if a_weiss else name_b, "schwarz": name_b if a_weiss else name_a,
        "a_weiss": a_weiss, "eroeffnung": nummer, "ergebnis": ergebnis, "grund": grund, "schritte": schritte,
    }


def _spiele_job(job: tuple) -> dict:
    return spiele(*job)


def schreibe_html(partien: list[dict], titel: str, ziel: Path) -> Path:
    vorlage = (Path(__file__).with_name("schaukampf.html")).read_text(encoding="utf-8")
    daten = json.dumps({"titel": titel, "partien": partien}, ensure_ascii=False, separators=(",", ":"))
    ziel.parent.mkdir(parents=True, exist_ok=True)
    ziel.write_text(vorlage.replace("/*DATEN*/null", daten.replace("</", "<\\/")), encoding="utf-8")
    return ziel


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Partien aufzeichnen und als HTML zum Abspielen ausgeben")
    parser.add_argument("--a", required=True, help="Erste Seite: Version (v14, v13, ...) oder sfELO (sf1600)")
    parser.add_argument("--b", required=True, help="Zweite Seite")
    parser.add_argument("--partien", type=int, default=1, help="Anzahl Partien; Farben wechseln, je Paar eine Eröffnung")
    parser.add_argument("--eroeffnung", type=int, default=40_000,
                        help="Erste Eröffnungsnummer (ausserhalb der Bereiche von Messlatte und SPRT)")
    parser.add_argument("--sf-zeit", type=float, default=0.2)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--name", default=None, help="Dateiname ohne Endung")
    args = parser.parse_args()

    jobs = [(args.a, args.b, args.eroeffnung + i // 2, i % 2 == 0, args.sf_zeit) for i in range(args.partien)]
    start = time.perf_counter()
    if args.workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(min(args.workers, len(jobs))) as pool:
            partien = list(pool.map(_spiele_job, jobs))
    else:
        partien = [_spiele_job(job) for job in jobs]
    for partie in partien:
        print(f"{partie['weiss']} - {partie['schwarz']}: {partie['ergebnis']} ({partie['grund']}, "
              f"{len(partie['schritte']) - 1} Halbzüge)")
    name = args.name or f"{args.a}_gegen_{args.b}_{args.partien}"
    ziel = schreibe_html(partien, f"{args.a} gegen {args.b}", AUSGABE / f"{name}.html")
    print(f"{len(partien)} Partien in {time.perf_counter() - start:.0f} s aufgezeichnet.")
    print(f"Öffnen: open {ziel}")


if __name__ == "__main__":
    main()
