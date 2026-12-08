"""Validated PGN archives and offline training for recorded chess games."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import io
import json
import math
import os
from pathlib import Path
import tempfile

import chess
import chess.pgn
import numpy as np

from .features import FEATURE_SIZE, board_to_features
from .shaping import potential
from .valuenet import ValueNet


RESULTS = {"1-0", "0-1", "1/2-1/2"}
IDENTIFYING_HEADERS = ("Date", "White", "Black", "Round", "Event", "UTCDate", "UTCTime", "Link")


def _default_root() -> Path:
    return Path(__file__).resolve().parents[2] / "data" / "autoplay"


def _normalized_fen(fen: str) -> str:
    fields = chess.Board(fen).fen().split()
    return " ".join(fields[:4])


def _result_value(result: str, turn: chess.Color) -> float:
    if result == "1/2-1/2":
        return 0.0
    white_value = 1.0 if result == "1-0" else -1.0
    return white_value if turn == chess.WHITE else -white_value


def _check_natural_outcome(board: chess.Board, result: str) -> None:
    outcome = board.outcome(claim_draw=False)
    if outcome is None:
        return
    natural_result = "1/2-1/2" if outcome.winner is None else (
        "1-0" if outcome.winner == chess.WHITE else "0-1"
    )
    if result != natural_result:
        raise ValueError("Das Partieergebnis widerspricht dem erzwungenen Brettausgang.")


def _identity(headers: dict, start_fen: str, moves: list[str], result: str) -> str:
    identity = {
        "headers": {key: headers.get(key, "?") for key in IDENTIFYING_HEADERS},
        "start_fen": start_fen,
        "moves": moves,
        "result": result,
    }
    canonical = json.dumps(identity, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _canonical_pgn(headers: dict, start_board: chess.Board, moves: list[chess.Move]) -> str:
    game = chess.pgn.Game()
    game.setup(start_board)
    canonical_headers = dict(headers)
    if start_board.fen() == chess.Board().fen():
        canonical_headers.pop("SetUp", None)
        canonical_headers.pop("FEN", None)
    else:
        canonical_headers["SetUp"] = "1"
        canonical_headers["FEN"] = start_board.fen()
    game.headers.clear()
    for key in sorted(canonical_headers):
        game.headers[key] = canonical_headers[key]
    node = game
    for move in moves:
        node = node.add_variation(move)
    return game.accept(chess.pgn.StringExporter(headers=True, variations=False, comments=False))


def _atomic_write(path: Path, writer) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".tmp-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            writer(handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _features_and_targets(
    start_fen: str, moves: list[str], result: str, gamma: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    board = chess.Board(start_fen)
    states: list[np.ndarray] = []
    targets: list[float] = []
    potentials: list[float] = []
    for index, uci in enumerate(moves):
        move = chess.Move.from_uci(uci)
        if move not in board.legal_moves:
            raise ValueError("Die gespeicherte Partie enthält einen illegalen Zug.")
        states.append(board_to_features(board))
        potentials.append(potential(board))
        remaining_plies = len(moves) - index
        targets.append(_result_value(result, board.turn) * gamma ** (remaining_plies - 1))
        board.push(move)
    return (
        np.asarray(states, dtype=np.float32),
        np.asarray(targets, dtype=np.float32),
        np.asarray(potentials, dtype=np.float32),
    )


def archive_pgn(
    pgn: str,
    root: Path,
    expected_fen: str | None = None,
    expected_result: str | None = None,
    source: str = "browser",
) -> dict:
    """Validate and archive exactly one complete PGN game."""
    if not isinstance(pgn, str):
        raise ValueError("PGN muss Text sein.")
    stream = io.StringIO(pgn)
    game = chess.pgn.read_game(stream)
    if game is None or game.errors:
        raise ValueError("PGN fehlt oder enthält Parserfehler.")
    extra = chess.pgn.read_game(stream)
    if extra is not None or (extra is not None and extra.errors):
        raise ValueError("Die PGN-Datei muss genau eine Partie enthalten.")

    headers = dict(game.headers)
    if headers.get("Variant", "Standard") not in ("Standard", "Chess"):
        raise ValueError("Nur Standard-Schachpartien werden unterstützt.")
    result = headers.get("Result", "*")
    if result not in RESULTS:
        raise ValueError("Die Partie muss mit einem gültigen Ergebnis beendet sein.")
    if expected_result is not None and result != expected_result:
        raise ValueError("Das Partieergebnis stimmt nicht mit dem erwarteten Ergebnis überein.")

    start_board = game.board()
    if not isinstance(start_board, chess.Board) or not start_board.is_valid():
        raise ValueError("Die Startstellung ist ungültig.")
    start_fen = start_board.fen()

    moves: list[chess.Move] = []
    board = start_board.copy()
    for move in game.mainline_moves():
        if move not in board.legal_moves:
            raise ValueError("Die PGN enthält einen illegalen Hauptlinienzug.")
        moves.append(move)
        board.push(move)
    if not moves:
        raise ValueError("Eine Partie muss mindestens einen Halbzug enthalten.")
    if board.is_valid() is False:
        raise ValueError("Die Endstellung ist ungültig.")
    if headers.get("Result", result) != result:
        raise ValueError("Ungültiges Partieergebnis.")
    _check_natural_outcome(board, result)

    final_fen = board.fen()
    if expected_fen is not None and _normalized_fen(final_fen) != _normalized_fen(expected_fen):
        raise ValueError("Die Endstellung stimmt nicht mit der erwarteten FEN überein.")
    game_id = _identity(headers, start_fen, [move.uci() for move in moves], result)
    root = Path(root)
    record_path = root / "records" / f"{game_id}.json"
    captured_at = datetime.now(timezone.utc).isoformat()
    if record_path.exists():
        try:
            previous = json.loads(record_path.read_text(encoding="utf-8"))
            if previous.get("game_id") == game_id and previous.get("captured_at"):
                captured_at = previous["captured_at"]
        except (OSError, ValueError, TypeError):
            pass

    uci_moves = [move.uci() for move in moves]
    X, targets, phis = _features_and_targets(start_fen, uci_moves, result, 0.99)
    record = {
        "schema_version": 1,
        "game_id": game_id,
        "result": result,
        "start_fen": start_fen,
        "final_fen": final_fen,
        "moves": uci_moves,
        "headers": headers,
        "source": source,
        "captured_at": captured_at,
    }
    record_bytes = (json.dumps(record, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8")
    pgn_text = _canonical_pgn(headers, start_board, moves)
    if not pgn_text.endswith("\n"):
        pgn_text += "\n"

    _atomic_write(root / "games" / f"{game_id}.pgn", lambda handle: handle.write(pgn_text.encode("utf-8")))
    _atomic_write(record_path, lambda handle: handle.write(record_bytes))

    def write_npz(handle) -> None:
        np.savez_compressed(
            handle,
            X=X,
            targets=targets,
            game_id=np.asarray(game_id),
            phi=phis,
            gamma=np.asarray(0.99),
            plies=np.arange(len(moves), dtype=np.int32),
        )

    _atomic_write(root / "training" / f"{game_id}.npz", write_npz)
    return record


def _validate_record(record: dict, gamma: float, shaped: bool) -> tuple[np.ndarray, np.ndarray, str]:
    if record.get("schema_version") != 1 or record.get("result") not in RESULTS:
        raise ValueError("Ungültiger oder nicht unterstützter Trainingsdatensatz.")
    start_fen = record.get("start_fen")
    moves = record.get("moves")
    headers = record.get("headers")
    if not isinstance(start_fen, str) or not isinstance(moves, list) or not moves:
        raise ValueError("Trainingsdatensatz ohne gültige Startstellung oder Züge.")
    if not isinstance(headers, dict):
        raise ValueError("Trainingsdatensatz ohne Header.")
    board = chess.Board(start_fen)
    if not board.is_valid():
        raise ValueError("Ungültige gespeicherte Startstellung.")
    if headers.get("Result", record["result"]) != record["result"]:
        raise ValueError("Ergebnis im Datensatz widerspricht den Headern.")
    uci_moves = [str(move) for move in moves]
    game_id = _identity(headers, board.fen(), uci_moves, record["result"])
    if record.get("game_id") != game_id:
        raise ValueError("Die Spiel-ID des Datensatzes ist ungültig.")
    X, targets, phis = _features_and_targets(start_fen, uci_moves, record["result"], gamma)
    if board.fen() != start_fen:
        raise ValueError("Ungültige gespeicherte Startstellung.")
    for uci in uci_moves:
        board.push_uci(uci)
    if not board.is_valid() or _normalized_fen(board.fen()) != _normalized_fen(record.get("final_fen", "")):
        raise ValueError("Die gespeicherte Endstellung stimmt nicht mit den Zügen überein.")
    _check_natural_outcome(board, record["result"])
    if shaped:
        targets = targets - phis
    # ValueNet hat eine tanh-Ausgabe; geklippte Ziele bleiben in ihrem Wertebereich.
    targets = np.clip(targets, -1.0, 1.0).astype(np.float32)
    return X, targets, game_id


def load_training_data(
    root: Path, gamma: float = 0.99, shaped: bool = False
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load verified pre-move positions; each group ID identifies its game."""
    if not math.isfinite(gamma) or not 0.0 <= gamma <= 1.0:
        raise ValueError("gamma muss endlich und zwischen 0 und 1 liegen.")
    root = Path(root)
    features: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    groups: list[np.ndarray] = []
    for path in sorted((root / "records").glob("*.json")):
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
            X, y, game_id = _validate_record(record, gamma, shaped)
        except (OSError, ValueError, TypeError, KeyError) as exc:
            raise ValueError(f"Ungültiger Trainingsdatensatz {path.name}: {exc}") from exc
        if path.stem != game_id:
            raise ValueError(f"Dateiname stimmt nicht mit Spiel-ID überein: {path.name}")
        features.append(X)
        targets.append(y)
        groups.append(np.full(len(y), game_id, dtype=f"<U{len(game_id)}"))
    if not features:
        return (
            np.empty((0, FEATURE_SIZE), dtype=np.float32),
            np.empty((0,), dtype=np.float32),
            np.empty((0,), dtype="<U64"),
        )
    return np.concatenate(features), np.concatenate(targets), np.concatenate(groups)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="PGN-Partien validieren und offline trainieren.")
    parser.add_argument("--data-dir", type=Path, default=_default_root())
    parser.add_argument("--import-pgn", type=Path)
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=0.0001)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--gamma", type=float, default=0.99)
    return parser


def main() -> int:
    args = _parser().parse_args()
    if args.epochs < 1 or not math.isfinite(args.lr) or args.lr <= 0:
        raise SystemExit("Fehler: Epochen müssen positiv und die Lernrate endlich und positiv sein.")
    if not math.isfinite(args.gamma) or not 0.0 <= args.gamma <= 1.0:
        raise SystemExit("Fehler: gamma muss endlich und zwischen 0 und 1 liegen.")
    if args.train and (args.resume is None or args.out is None):
        raise SystemExit("Fehler: --train benötigt --resume und --out.")
    if not args.train and (args.resume is not None or args.out is not None):
        raise SystemExit("Fehler: --resume und --out sind nur mit --train zulässig.")

    if args.import_pgn is not None:
        try:
            record = archive_pgn(args.import_pgn.read_text(encoding="utf-8"), args.data_dir)
        except (OSError, ValueError) as exc:
            raise SystemExit(f"Fehler beim Import: {exc}") from exc
        print(f"Partie archiviert: {record['game_id']}")

    if not args.train:
        games = len(list((args.data_dir / "records").glob("*.json")))
        print(f"Archiv: {games} Partien, {len(list((args.data_dir / 'training').glob('*.npz')))} Trainingsdateien.")
        return 0

    output = args.out
    if output.suffix.lower() != ".npz":
        output = Path(str(output) + ".npz")
    provenance_path = Path(str(output) + ".json")
    if output.resolve() == args.resume.resolve():
        raise SystemExit("Fehler: Ausgabemodell und Fortsetzungsmodell müssen verschieden sein.")
    if output.exists() or provenance_path.exists():
        raise SystemExit("Fehler: Das Ausgabemodell oder seine Provenienzdatei existiert bereits.")

    try:
        net = ValueNet.load(args.resume)
        X, y, groups = load_training_data(args.data_dir, gamma=args.gamma, shaped=net.shaped)
    except (OSError, ValueError, KeyError) as exc:
        raise SystemExit(f"Fehler beim Laden: {exc}") from exc
    if len(X) == 0:
        raise SystemExit("Fehler: Keine gültigen Trainingsstellungen vorhanden.")

    rng = np.random.default_rng(args.seed)
    for _ in range(args.epochs):
        order = rng.permutation(len(X))
        for start in range(0, len(order), 128):
            batch = order[start:start + 128]
            net.update(X[batch], y[batch], args.lr)
    net.save(output, optimizer=True)
    provenance = {
        "game_ids": sorted(set(groups.tolist())),
        "gamma": args.gamma,
        "epochs": args.epochs,
        "samples": len(X),
    }
    _atomic_write(
        provenance_path,
        lambda handle: handle.write(
            (json.dumps(provenance, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8")
        ),
    )
    print(f"Training abgeschlossen: {len(X)} Stellungen aus {len(provenance['game_ids'])} Partien.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
