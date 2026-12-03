import chess
import pytest

from Code import autoplay


def placement(board):
    return board.board_fen()


def after(board, uci):
    result = board.copy()
    result.push_uci(uci)
    return result


def tracker_state(tracker):
    return (
        tracker.board.fen(en_passant="fen"),
        tuple(tracker.board.move_stack),
        tracker.pending,
    )


def test_square_center_normal_flipped_and_negative_offsets():
    box = (-80, 20, 720, 820)

    assert autoplay.square_center(chess.A1, box) == (-30, 770)
    assert autoplay.square_center(chess.H8, box) == (670, 70)
    assert autoplay.square_center(chess.E4, box) == (370, 470)
    assert autoplay.square_center(chess.E4, box, flipped=True) == (270, 370)


@pytest.mark.parametrize(
    "square, box",
    [
        (-1, (0, 0, 800, 800)),
        (64, (0, 0, 800, 800)),
        (chess.E4, (0, 0, 0, 800)),
        (chess.E4, (0, 800, 800, 0)),
    ],
)
def test_square_center_rejects_invalid_inputs(square, box):
    with pytest.raises((TypeError, ValueError)):
        autoplay.square_center(square, box)


def test_initial_board_standard_position_preserves_rights_and_white_turn():
    board = autoplay.initial_board(placement(chess.Board()), chess.BLACK)

    assert board.fen() == chess.STARTING_FEN
    assert board.turn == chess.WHITE
    assert board.castling_xfen() == "KQkq"


def test_initial_board_arbitrary_position_uses_player_turn_without_rights():
    position = "7k/8/8/8/8/8/8/K7"
    board = autoplay.initial_board(position, chess.BLACK)

    assert board.board_fen() == position
    assert board.turn == chess.BLACK
    assert board.castling_xfen() == "-"
    assert board.ep_square is None


def test_initial_board_accepts_matching_fen_and_rejects_mismatches():
    source = chess.Board()
    fen = source.fen()
    assert autoplay.initial_board(source.board_fen(), chess.WHITE, fen=fen).fen() == fen

    with pytest.raises(ValueError):
        autoplay.initial_board("7k/8/8/8/8/8/8/K7", chess.WHITE, fen=fen)


@pytest.mark.parametrize(
    "position",
    [
        "8/8/8/8/8/8/8/8",
        "8/8/8/8/8/8/8/K7",
    ],
)
def test_initial_board_rejects_positions_without_both_kings(position):
    with pytest.raises(ValueError):
        autoplay.initial_board(position, chess.WHITE)


def test_infer_flipped_for_standard_and_rotated_initial_positions():
    board = chess.Board()
    rotated = board.transform(chess.flip_vertical).transform(chess.flip_horizontal)

    assert autoplay.infer_flipped(board.board_fen()) is False
    assert autoplay.infer_flipped(rotated.board_fen()) is True


def test_tracker_copies_board_history():
    source = chess.Board()
    source.push_uci("e2e4")
    source.push_uci("e7e5")

    tracker = autoplay.PositionTracker(source, chess.WHITE)

    assert tracker.board is not source
    assert tracker.board.move_stack == source.move_stack
    tracker.board.push_uci("g1f3")
    assert len(source.move_stack) == 2


def test_tracker_pending_move_is_confirmed_without_double_push():
    board = chess.Board()
    tracker = autoplay.PositionTracker(board, chess.WHITE)
    move = board.parse_uci("e2e4")

    assert tracker.observe(placement(board)) == "unchanged"
    tracker.mark_sent(move)
    assert tracker.pending == move
    assert tracker.board.fen() == board.fen()
    assert tracker.board.move_stack == []

    expected = after(board, "e2e4")
    assert tracker.observe(placement(expected)) == "confirmed"
    assert tracker.pending is None
    assert tracker.board.fen() == expected.fen()
    assert tracker.board.move_stack == [move]


def test_tracker_confirms_own_move_and_fast_opponent_reply():
    board = chess.Board()
    tracker = autoplay.PositionTracker(board, chess.WHITE)
    move = board.parse_uci("e2e4")
    tracker.mark_sent(move)

    expected = after(after(board, "e2e4"), "e7e5")
    assert tracker.observe(placement(expected)) == "confirmed_reply"
    assert tracker.pending is None
    assert tracker.board.fen() == expected.fen()
    assert [move.uci() for move in tracker.board.move_stack] == ["e2e4", "e7e5"]


def test_tracker_observes_legal_opponent_move():
    board = after(chess.Board(), "e2e4")
    tracker = autoplay.PositionTracker(board, chess.WHITE)
    expected = after(board, "e7e5")

    assert tracker.observe(placement(expected)) == "opponent"
    assert tracker.board.fen() == expected.fen()
    assert [move.uci() for move in tracker.board.move_stack] == ["e2e4", "e7e5"]


def test_tracker_rejects_repeated_mark_sent_and_wrong_turn_atomically():
    board = chess.Board()
    tracker = autoplay.PositionTracker(board, chess.WHITE)
    move = board.parse_uci("e2e4")
    tracker.mark_sent(move)
    state = tracker_state(tracker)

    with pytest.raises(ValueError):
        tracker.mark_sent(move)
    assert tracker_state(tracker) == state

    black_to_move = after(board, "e2e4")
    wrong_turn = autoplay.PositionTracker(black_to_move, chess.WHITE)
    state = tracker_state(wrong_turn)
    with pytest.raises(ValueError):
        wrong_turn.mark_sent(black_to_move.parse_uci("e7e5"))
    assert tracker_state(wrong_turn) == state


def test_tracker_rejects_manual_own_move_without_mutation():
    board = chess.Board()
    tracker = autoplay.PositionTracker(board, chess.WHITE)
    state = tracker_state(tracker)

    with pytest.raises(ValueError):
        tracker.observe(placement(after(board, "e2e4")))
    assert tracker_state(tracker) == state


def test_tracker_rejects_unrelated_and_illegal_positions_atomically():
    board = chess.Board()
    tracker = autoplay.PositionTracker(board, chess.WHITE)
    tracker.mark_sent(board.parse_uci("e2e4"))
    state = tracker_state(tracker)

    with pytest.raises(ValueError):
        tracker.observe(placement(after(board, "d2d4")))
    assert tracker_state(tracker) == state

    with pytest.raises(ValueError):
        tracker.observe("8/8/8/8/8/8/8/8")
    assert tracker_state(tracker) == state


def test_tracker_rejects_illegal_opponent_move_atomically():
    board = after(chess.Board(), "e2e4")
    tracker = autoplay.PositionTracker(board, chess.WHITE)
    state = tracker_state(tracker)

    with pytest.raises(ValueError):
        tracker.observe(placement(after(board, "e7e4")))
    assert tracker_state(tracker) == state


def test_tracker_castling_confirmation():
    board = chess.Board("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1")
    tracker = autoplay.PositionTracker(board, chess.WHITE)
    tracker.mark_sent(board.parse_uci("e1g1"))

    expected = after(board, "e1g1")
    assert tracker.observe(placement(expected)) == "confirmed"
    assert tracker.board.fen() == expected.fen()
    assert tracker.board.piece_at(chess.F1) == chess.Piece(chess.ROOK, chess.WHITE)


def test_tracker_en_passant_confirmation_after_legal_sequence():
    board = chess.Board()
    tracker = autoplay.PositionTracker(board, chess.WHITE)

    tracker.mark_sent(board.parse_uci("e2e4"))
    board = after(board, "e2e4")
    assert tracker.observe(placement(board)) == "confirmed"

    board = after(board, "a7a6")
    assert tracker.observe(placement(board)) == "opponent"
    tracker.mark_sent(board.parse_uci("e4e5"))
    board = after(board, "e4e5")
    assert tracker.observe(placement(board)) == "confirmed"

    board = after(board, "d7d5")
    assert tracker.observe(placement(board)) == "opponent"
    tracker.mark_sent(board.parse_uci("e5d6"))
    expected = after(board, "e5d6")

    assert tracker.observe(placement(expected)) == "confirmed"
    assert tracker.board.fen() == expected.fen()
    assert tracker.board.piece_at(chess.D5) is None
    assert tracker.board.piece_at(chess.D6) == chess.Piece(chess.PAWN, chess.WHITE)


def test_tracker_underpromotion_confirmation():
    board = chess.Board("7k/P7/8/8/8/8/8/7K w - - 0 1")
    tracker = autoplay.PositionTracker(board, chess.WHITE)
    move = board.parse_uci("a7a8n")
    tracker.mark_sent(move)

    expected = after(board, "a7a8n")
    assert tracker.observe(placement(expected)) == "confirmed"
    assert tracker.board.piece_at(chess.A8) == chess.Piece(chess.KNIGHT, chess.WHITE)
    assert tracker.board.fen() == expected.fen()
