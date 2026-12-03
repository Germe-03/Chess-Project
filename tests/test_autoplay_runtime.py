import ctypes
from types import SimpleNamespace

import chess
import numpy as np
import pytest
from PIL import Image

from Code import autoplay


def test_run_keeps_flipped_auto_black_turn_for_dry_run(monkeypatch, capsys):
    board = chess.Board()
    board.push_uci("e2e4")
    initial = autoplay.Observation(board.board_fen(), 1.0, (0, 0, 800, 800))
    monkeypatch.setattr(autoplay, "_wait_start", lambda *args: (initial, True))
    monkeypatch.setattr(autoplay, "load_model", lambda version: None)

    selected = []

    def choose(board, model, seconds):
        selected.append((board.turn, board.legal_moves.count()))
        return chess.Move.from_uci("e7e5")

    monkeypatch.setattr(autoplay, "choose_local_move", choose)
    args = autoplay._parser().parse_args(["--dry-run"])

    assert autoplay._run(args, object(), object()) == 0
    assert selected[0][0] == chess.BLACK
    assert chess.Move.from_uci("e7e5") in board.legal_moves
    assert "e7e5" in capsys.readouterr().out


def test_position_tracker_accepts_checking_move_and_checked_fen():
    board = chess.Board("7k/8/8/8/8/8/8/KR6 w - - 0 1")
    move = chess.Move.from_uci("b1b8")
    tracker = autoplay.PositionTracker(board, chess.WHITE)

    tracker.mark_sent(move)
    checked = board.copy()
    checked.push(move)

    assert checked.is_check()
    assert tracker.observe(checked.board_fen()) == "confirmed"
    assert tracker.board.fen() == checked.fen()
    restored = autoplay.initial_board(
        checked.board_fen(), chess.BLACK, checked.fen()
    )
    assert restored.fen() == checked.fen()


def test_run_once_confirms_sent_move_after_send(monkeypatch):
    initial_board = chess.Board()
    initial = autoplay.Observation(
        initial_board.board_fen(), 1.0, (0, 0, 800, 800)
    )
    after_move = initial_board.copy()
    move = chess.Move.from_uci("e2e4")
    after_move.push(move)
    events = []

    class FakeReader:
        current = initial

        def __init__(self, classifier, desktop):
            pass

        def read(self, flipped=False):
            return self.current

    class FakeDesktop:
        def stop_requested(self):
            return False

    monkeypatch.setattr(autoplay, "ScreenReader", FakeReader)
    monkeypatch.setattr(autoplay, "_wait_start", lambda *args: (initial, False))
    monkeypatch.setattr(autoplay, "load_model", lambda version: None)
    monkeypatch.setattr(autoplay, "choose_local_move", lambda *args: move)
    monkeypatch.setattr(autoplay.time, "sleep", lambda seconds: None)

    original_mark_sent = autoplay.PositionTracker.mark_sent

    def mark_sent(tracker, sent_move):
        events.append("marked")
        original_mark_sent(tracker, sent_move)

    def send_move(*args):
        events.append("sent")
        FakeReader.current = autoplay.Observation(
            after_move.board_fen(), 1.0, initial.box
        )

    monkeypatch.setattr(autoplay.PositionTracker, "mark_sent", mark_sent)
    monkeypatch.setattr(autoplay, "_send_move", send_move)
    args = autoplay._parser().parse_args(["--once", "--orientation", "white"])

    assert autoplay._run(args, FakeDesktop(), object()) == 0
    assert events == ["marked", "sent"]


@pytest.mark.parametrize("stale", ["placement", "geometry"])
def test_safe_click_rejects_stale_observation_without_clicks(stale):
    expected = autoplay.Observation("expected", 1.0, (0, 0, 800, 800))
    fresh = (
        autoplay.Observation("different", 1.0, expected.box)
        if stale == "placement"
        else autoplay.Observation(expected.placement, 1.0, (1, 0, 801, 800))
    )

    class FakeReader:
        def read(self, flipped=False):
            return fresh

    class FakeDesktop:
        clicks = []

        def stop_requested(self):
            return False

        def click(self, x, y):
            self.clicks.append((x, y))

    desktop = FakeDesktop()
    with pytest.raises(RuntimeError, match="Brett änderte sich"):
        autoplay._safe_click(
            10, 20, expected, False, FakeReader(), desktop,
            SimpleNamespace(confidence=0.85),
        )
    assert desktop.clicks == []


def test_mouse_button_is_released_if_focus_is_lost_after_press():
    class Point(ctypes.Structure):
        _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]

    class FakeUser32:
        def __init__(self):
            self.foreground_checks = 0
            self.mouse_events = []

        def GetForegroundWindow(self):
            self.foreground_checks += 1
            return 1 if self.foreground_checks <= 4 else 2

        def GetAsyncKeyState(self, key):
            return 0

        def GetCursorPos(self, pointer):
            point = ctypes.cast(pointer, ctypes.POINTER(Point)).contents
            point.x, point.y = 100, 100
            return True

        def SetCursorPos(self, x, y):
            return True

        def mouse_event(self, flags, *args):
            self.mouse_events.append(flags)

    desktop = object.__new__(autoplay.WindowsDesktop)
    desktop.user32 = FakeUser32()
    desktop.wintypes = SimpleNamespace(POINT=Point)
    desktop.hwnd = 1
    desktop._rect = lambda: (0, 0, 800, 800)

    with pytest.raises(RuntimeError, match="Vordergrund"):
        desktop.click(100, 100)
    assert desktop.user32.mouse_events == [0x0002, 0x0004]


def test_negative_cursor_coordinates_do_not_trigger_stop_corner():
    class Point(ctypes.Structure):
        _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]

    class FakeUser32:
        def GetForegroundWindow(self):
            return 1

        def GetAsyncKeyState(self, key):
            return 0

        def GetCursorPos(self, pointer):
            point = ctypes.cast(pointer, ctypes.POINTER(Point)).contents
            point.x, point.y = -10, -10
            return True

    desktop = object.__new__(autoplay.WindowsDesktop)
    desktop.user32 = FakeUser32()
    desktop.wintypes = SimpleNamespace(POINT=Point)
    desktop.hwnd = 1

    assert desktop.stop_requested() is False


@pytest.mark.parametrize(
    "pieces",
    [
        ["Q", "R", "B", "N"],
        ["Q", "Q", "B", "N"],
        ["Q", "R", "B", "P"],
        ["q", "r", "b", "n"],
    ],
)
def test_promotion_choice_requires_unique_same_color_choices(monkeypatch, pieces):
    image = Image.new("RGB", (800, 800))
    monkeypatch.setattr(autoplay, "find_board", lambda image: (0, 0, 800, 800))

    class FakeDesktop:
        def capture(self):
            return image, (100, 50)

    class FakeClassifier:
        def __init__(self):
            self.index = 0

        def predict(self, tiles):
            piece = pieces[self.index]
            self.index += 1
            return np.array([autoplay.FEN_CHARS.index(piece)]), np.array([0.99])

    reader = autoplay.ScreenReader(FakeClassifier(), FakeDesktop())
    result = reader.promotion_choice(
        False, chess.WHITE, chess.Move.from_uci("a7a8n"), 0.85,
        (100, 50, 900, 850),
    )

    if pieces == ["Q", "R", "B", "N"]:
        assert result == (150, 400)
    else:
        assert result is None


def test_image_cli_does_not_construct_desktop(monkeypatch, tmp_path):
    image_path = tmp_path / "board.png"
    Image.new("RGB", (64, 64)).save(image_path)

    class FakeClassifier:
        def predict(self, tiles):
            return np.zeros(64, dtype=np.int64), np.ones(64)

    def forbidden_desktop():
        raise AssertionError("desktop should not be constructed for --image")

    monkeypatch.setattr(autoplay, "WindowsDesktop", forbidden_desktop)
    monkeypatch.setattr(autoplay, "_load_classifier", lambda: FakeClassifier())
    monkeypatch.setattr(autoplay, "find_board", lambda image: (0, 0, 64, 64))
    monkeypatch.setattr(autoplay, "board_to_tiles", lambda crop: object())
    monkeypatch.setattr(
        autoplay, "tiles_to_fen", lambda classes: chess.STARTING_BOARD_FEN
    )

    assert autoplay.main(["--image", str(image_path)]) == 0
