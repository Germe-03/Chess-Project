import json

import chess
import numpy as np
import pytest

from Code.rl import recorded_games
from Code.rl.features import FEATURE_SIZE, board_to_features
from Code.rl.valuenet import ValueNet


FOOLSMATE = """[Event "Offline test"]
[Date "2024.01.01"]
[White "Alice"]
[Black "Bob"]
[Result "0-1"]

1. f3 e5 2. g4 Qh4# 0-1
"""
RESIGNATION = """[Event "Offline test"]
[Date "2024.01.01"]
[White "Alice"]
[Black "Bob"]
[Result "0-1"]

1. e4 e6 0-1
"""
DRAW = """[Event "Offline test"]
[Date "2024.01.02"]
[White "Carol"]
[Black "Dave"]
[Result "1/2-1/2"]

1. d4 d5 1/2-1/2
"""


def _final_fen(pgn):
    game = chess.pgn.read_game(__import__("io").StringIO(pgn))
    board = game.board()
    for move in game.mainline_moves():
        board.push(move)
    return board.fen()


def test_archive_creates_pgn_json_npz_and_only_premove_samples(tmp_path):
    record = recorded_games.archive_pgn(FOOLSMATE, tmp_path)
    game_id = record["game_id"]
    assert (tmp_path / "games" / f"{game_id}.pgn").is_file()
    assert (tmp_path / "records" / f"{game_id}.json").is_file()
    npz_path = tmp_path / "training" / f"{game_id}.npz"
    assert npz_path.is_file()

    with np.load(npz_path, allow_pickle=False) as data:
        assert {"X", "targets", "game_id", "phi", "gamma", "plies"} <= set(data.files)
        X = data["X"]
        targets = data["targets"]
        assert X.shape == (4, FEATURE_SIZE)
        assert data["plies"].tolist() == [0, 1, 2, 3]
        assert data["gamma"].item() == pytest.approx(0.99)
        assert data["game_id"].item() == game_id
        assert targets[0] == pytest.approx(-(0.99**3))
        assert targets[-1] == pytest.approx(1.0)

    board = chess.Board()
    for move in chess.pgn.read_game(__import__("io").StringIO(FOOLSMATE)).mainline_moves():
        board.push(move)
    assert not np.array_equal(X[-1], board_to_features(board))


def test_hash_ignores_comments_but_identifies_players_and_date(tmp_path):
    commented = FOOLSMATE.replace("1. f3", "1. f3 {a different comment}")
    original = recorded_games.archive_pgn(FOOLSMATE, tmp_path)
    same_game = recorded_games.archive_pgn(commented, tmp_path)
    other_players = recorded_games.archive_pgn(
        FOOLSMATE.replace("Alice", "Eve"), tmp_path
    )
    other_date = recorded_games.archive_pgn(
        FOOLSMATE.replace("2024.01.01", "2024.01.03"), tmp_path
    )
    assert original["game_id"] == same_game["game_id"]
    assert original["game_id"] != other_players["game_id"]
    assert original["game_id"] != other_date["game_id"]


def test_expected_fen_and_result_validation_leave_no_artifacts(tmp_path):
    accepted = recorded_games.archive_pgn(
        FOOLSMATE, tmp_path / "accepted", expected_fen=_final_fen(FOOLSMATE)
    )
    assert accepted["final_fen"] == _final_fen(FOOLSMATE)

    for kwargs in (
        {"expected_fen": chess.Board().fen()},
        {"expected_result": "1-0"},
    ):
        root = tmp_path / str(len(list(tmp_path.iterdir())))
        with pytest.raises(ValueError):
            recorded_games.archive_pgn(FOOLSMATE, root, **kwargs)
        assert not list(root.rglob("*"))


@pytest.mark.parametrize(
    "pgn",
    [
        FOOLSMATE.replace('[Result "0-1"]', '[Result "*"]').replace("0-1", "*"),
        """[Result "1-0"]

1. e5 1-0
""",
        """[Result "1-0"]

1-0
""",
        FOOLSMATE + RESIGNATION,
        FOOLSMATE.replace('[Result "0-1"]', '[Result "1-0"]').replace(
            "Qh4# 0-1", "Qh4# 1-0"
        ),
    ],
)
def test_rejects_incomplete_illegal_empty_multiple_or_wrong_forced_result(pgn, tmp_path):
    with pytest.raises(ValueError):
        recorded_games.archive_pgn(pgn, tmp_path)
    assert not list(tmp_path.rglob("*"))


def test_load_empty_archive_has_feature_width(tmp_path):
    X, y, groups = recorded_games.load_training_data(tmp_path)
    assert X.shape == (0, FEATURE_SIZE)
    assert y.shape == (0,)
    assert groups.shape == (0,)


def test_shaped_targets_subtract_phi_and_clip_and_corrupt_ids_reject(tmp_path):
    record = recorded_games.archive_pgn(RESIGNATION, tmp_path)
    npz_path = tmp_path / "training" / f"{record['game_id']}.npz"
    with np.load(npz_path, allow_pickle=False) as data:
        raw_targets, phi = data["targets"].copy(), data["phi"].copy()
    _, shaped, _ = recorded_games.load_training_data(tmp_path, shaped=True)
    np.testing.assert_allclose(shaped, np.clip(raw_targets - phi, -1.0, 1.0))

    record_path = tmp_path / "records" / f"{record['game_id']}.json"
    corrupted = json.loads(record_path.read_text(encoding="utf-8"))
    corrupted["game_id"] = "0" * 64
    record_path.write_text(json.dumps(corrupted), encoding="utf-8")
    with pytest.raises(ValueError):
        recorded_games.load_training_data(tmp_path)


def test_offline_training_saves_output_provenance_and_preserves_resume(
    tmp_path, monkeypatch
):
    data_dir = tmp_path / "data"
    record = recorded_games.archive_pgn(RESIGNATION, data_dir)
    resume = tmp_path / "resume.npz"
    ValueNet(hidden_size=4).save(resume)
    original_bytes = resume.read_bytes()
    output = tmp_path / "trained.npz"

    monkeypatch.setattr(
        "sys.argv",
        [
            "recorded_games",
            "--data-dir",
            str(data_dir),
            "--train",
            "--resume",
            str(resume),
            "--out",
            str(output),
            "--epochs",
            "1",
        ],
    )
    assert recorded_games.main() == 0
    assert output.is_file()
    provenance_path = tmp_path / "trained.npz.json"
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    assert provenance == {
        "game_ids": [record["game_id"]],
        "gamma": 0.99,
        "epochs": 1,
        "samples": 2,
    }
    assert resume.read_bytes() == original_bytes

    with pytest.raises(SystemExit):
        recorded_games.main()
    monkeypatch.setattr(
        "sys.argv",
        [
            "recorded_games",
            "--data-dir",
            str(data_dir),
            "--train",
            "--resume",
            str(resume),
            "--out",
            str(resume),
        ],
    )
    with pytest.raises(SystemExit):
        recorded_games.main()
    assert resume.read_bytes() == original_bytes
