from pathlib import Path

import chess
import pytest
from PIL import Image

from Code.autoplay import (
    PositionTracker,
    ScreenReader,
    infer_flipped,
    initial_board,
    square_center,
)


def test_square_center_normal_flipped_and_offset_boxes():
    box = (-90, -80, -10, 0)
    assert square_center(chess.A8, box) == (-85, -75)
    assert square_center(chess.H1, box) == (-15, -5)
    assert square_center(chess.A8, box, flipped=True) == (-15, -5)
    assert square_center(chess.H1, box, flipped=True) == (-85, -75)

    for square in (-1, 64):
        with pytest.raises(ValueError):
            square_center(square, box)
    for bad_box in ((0, 0, 0, 10), (0, 5, 10, 5)):
        with pytest.raises(ValueError):
            square_center(chess.A1, bad_box)


def test_infer_flipped_for_initial_and_rotated_placements():
    assert infer_flipped(chess.STARTING_BOARD_FEN) is False
    rotated = "RNBKQBNR/PPPPPPPP/8/8/8/8/pppppppp/rnbkqbnr"
    assert infer_flipped(rotated) is True


def test_initial_board_standard_and_arbitrary_positions():
    standard = initial_board(chess.STARTING_BOARD_FEN, chess.BLACK)
    assert standard.turn == chess.WHITE
    assert standard.castling_xfen() == "KQkq"

    placement = "4k3/8/8/8/8/8/8/4K3"
    arbitrary = initial_board(placement, chess.BLACK)
    assert arbitrary.turn == chess.BLACK
    assert arbitrary.castling_rights == 0
    assert arbitrary.ep_square is None

    explicit = chess.Board()
    assert initial_board(chess.STARTING_BOARD_FEN, chess.BLACK, explicit.fen()).fen() == explicit.fen()


def test_initial_board_rejects_mismatched_fen_and_invalid_boards():
    with pytest.raises(ValueError):
        initial_board("4k3/8/8/8/8/8/8/4K3", chess.WHITE, chess.STARTING_FEN)
    with pytest.raises(ValueError):
        initial_board("8/8/8/8/8/8/8/8", chess.WHITE)
    with pytest.raises(ValueError):
        initial_board("not-a-placement", chess.WHITE)


@pytest.mark.parametrize(
    ("fen", "uci"),
    [
        ("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", "e1g1"),
        ("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1", "e5d6"),
        ("4k3/P7/8/8/8/8/8/4K3 w - - 0 1", "a7a8n"),
    ],
)
def test_tracker_confirms_castling_en_passant_and_underpromotion(fen, uci):
    board = chess.Board(fen)
    tracker = PositionTracker(board, chess.WHITE)
    move = chess.Move.from_uci(uci)
    tracker.mark_sent(move)

    successor = board.copy()
    successor.push(move)
    assert tracker.observe(successor.board_fen()) == "confirmed"
    assert tracker.board.fen() == successor.fen()
    assert tracker.board.move_stack == [move]


def test_tracker_confirms_own_move_and_immediate_opponent_reply():
    board = chess.Board()
    tracker = PositionTracker(board, chess.WHITE)
    own_move = chess.Move.from_uci("e2e4")
    tracker.mark_sent(own_move)

    successor = board.copy()
    successor.push_uci("e2e4")
    successor.push_uci("e7e5")
    assert tracker.observe(successor.board_fen()) == "confirmed_reply"
    assert tracker.board.move_stack == [
        chess.Move.from_uci("e2e4"),
        chess.Move.from_uci("e7e5"),
    ]
    assert tracker.pending is None


def test_tracker_does_not_confirm_a_missing_move_or_accept_unrelated_changes():
    board = chess.Board()
    tracker = PositionTracker(board, chess.WHITE)
    move = chess.Move.from_uci("e2e4")
    tracker.mark_sent(move)

    assert tracker.observe(board.board_fen()) == "unchanged"
    assert tracker.pending == move
    assert tracker.board.fen() == board.fen()

    unrelated = board.copy()
    unrelated.push_uci("d2d4")
    with pytest.raises(ValueError):
        tracker.observe(unrelated.board_fen())
    assert tracker.board.fen() == board.fen()
    assert tracker.pending == move


def test_tracker_rejects_illegal_wrong_turn_and_duplicate_sends():
    board = chess.Board()
    tracker = PositionTracker(board, chess.WHITE)
    with pytest.raises(ValueError):
        tracker.mark_sent(chess.Move.from_uci("e2e5"))

    tracker.mark_sent(chess.Move.from_uci("e2e4"))
    with pytest.raises(ValueError):
        tracker.mark_sent(chess.Move.from_uci("d2d4"))

    black_to_move = chess.Board()
    wrong_turn_tracker = PositionTracker(black_to_move, chess.BLACK)
    with pytest.raises(ValueError):
        wrong_turn_tracker.mark_sent(chess.Move.from_uci("e7e5"))


def test_tracker_does_not_push_an_already_confirmed_board_twice():
    board = chess.Board()
    tracker = PositionTracker(board, chess.WHITE)
    move = chess.Move.from_uci("e2e4")
    tracker.mark_sent(move)

    successor = board.copy()
    successor.push(move)
    assert tracker.observe(successor.board_fen()) == "confirmed"
    assert tracker.observe(successor.board_fen()) == "unchanged"
    assert tracker.board.move_stack == [move]


def test_tracker_observes_opponent_move_and_preserves_castling_rights():
    board = chess.Board("r3k2r/ppp2ppp/8/3pp3/8/8/PPP2PPP/R3K2R b KQkq - 0 1")
    tracker = PositionTracker(board, chess.WHITE)
    successor = board.copy()
    successor.push_uci("a7a6")

    assert tracker.observe(successor.board_fen()) == "opponent"
    assert tracker.board.fen() == successor.fen()
    assert tracker.board.castling_rights == board.castling_rights
    assert tracker.board.move_stack == [chess.Move.from_uci("a7a6")]


def test_tracker_copy_preserves_repetition_history():
    board = chess.Board()
    cycle = ("g1f3", "g8f6", "f3g1", "f6g8")
    for uci in cycle * 2:
        board.push_uci(uci)

    tracker = PositionTracker(board, chess.WHITE)
    assert tracker.board.move_stack == board.move_stack
    assert tracker.board.can_claim_threefold_repetition()


class StubDesktop:
    def __init__(self, image, origin=(37, -11)):
        self.image = image
        self.origin = origin

    def capture(self):
        return self.image, self.origin


def _load_tile_classifier():
    tiles = pytest.importorskip("Code.vision.recognizer")
    try:
        return tiles.TileClassifier.load()
    except FileNotFoundError:
        pytest.skip("Tile classifier model is not installed")


def test_screen_reader_recognizes_fixture_in_screen_coordinates():
    fixture = Path(__file__).parent / "fixtures" / "brett_chesscom.png"
    if not fixture.is_file():
        pytest.skip("Chess.com recognition fixture is not installed")

    classifier = _load_tile_classifier()
    with Image.open(fixture) as source:
        image = source.copy()
    observation = ScreenReader(classifier, StubDesktop(image)).read()

    assert observation is not None
    assert observation.placement == (
        "r3kb1r/pppqpppp/2n2n2/3p1b2/3P1B2/3BPN2/PPP2PPP/RN1QK2R"
    )
    assert 0 <= observation.confidence <= 1
    left, top, right, bottom = observation.box
    assert left >= 37
    assert top >= -11
    assert right > left
    assert bottom > top


def test_screen_reader_returns_none_for_uniform_image():
    classifier = _load_tile_classifier()
    image = Image.new("RGB", (512, 512), (128, 128, 128))
    assert ScreenReader(classifier, StubDesktop(image)).read() is None
