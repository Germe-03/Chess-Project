from argparse import Namespace
from pathlib import Path

import pytest

from Code import autoplay_background as background
from Code.rl import recorded_games


def args(**overrides):
    values = dict(
        archive_only=False,
        dry_run=False,
        next_only=False,
        once=False,
        no_auto_next=False,
        data_dir=Path("unused"),
        fen="start",
        color="white",
        orientation="white",
    )
    values.update(overrides)
    return Namespace(**values)


class FakeDesktop:
    def __init__(self, ready=False):
        self.ready = ready

    def result_ready(self):
        return self.ready


def install_desktops(monkeypatch, readiness=()):
    desktops = iter(FakeDesktop(value) for value in readiness)
    created = []

    def factory(connection):
        desktop = next(desktops, FakeDesktop())
        created.append(desktop)
        return desktop

    monkeypatch.setattr(background, "ChromeDesktop", factory)
    return created


def test_initial_overlay_archives_before_click_and_propagates_interrupt(monkeypatch):
    events = []
    install_desktops(monkeypatch, [True, False])
    monkeypatch.setattr(
        background, "export_current_game", lambda *args: events.append("archive")
    )
    monkeypatch.setattr(
        background,
        "start_next_round",
        lambda *args, **kwargs: events.append("click"),
    )

    def run(*args):
        events.append("run")
        raise KeyboardInterrupt

    monkeypatch.setattr(background.autoplay, "_run", run)
    with pytest.raises(KeyboardInterrupt):
        background.run_rounds(object(), args(), None)

    assert events == ["archive", "click", "run"]


def test_round_finished_archives_before_next_and_uses_fresh_round_state(monkeypatch):
    events = []
    desktops = install_desktops(monkeypatch, [False, False, False])
    original = args()
    seen_args = []
    seen_desktops = []

    monkeypatch.setattr(
        background, "export_current_game", lambda *args: events.append("archive")
    )
    monkeypatch.setattr(
        background,
        "start_next_round",
        lambda *args, **kwargs: events.append("click"),
    )

    def run(round_args, desktop, classifier):
        seen_args.append(round_args)
        seen_desktops.append(desktop)
        if len(seen_args) == 1:
            events.append("finished")
            raise background.RoundFinished()
        raise KeyboardInterrupt

    monkeypatch.setattr(background.autoplay, "_run", run)
    with pytest.raises(KeyboardInterrupt):
        background.run_rounds(object(), original, None)

    assert events == ["finished", "archive", "click"]
    assert seen_args[0] is original
    assert seen_args[1] is not original
    assert (seen_args[1].fen, seen_args[1].color, seen_args[1].orientation) == (
        None,
        "auto",
        "auto",
    )
    assert seen_desktops[0] is not seen_desktops[1]
    assert len(desktops) == 4


def test_generic_runtime_error_stops_without_archive_or_next(monkeypatch):
    events = []
    install_desktops(monkeypatch, [False])
    monkeypatch.setattr(
        background, "export_current_game", lambda *args: events.append("archive")
    )
    monkeypatch.setattr(
        background,
        "start_next_round",
        lambda *args, **kwargs: events.append("click"),
    )
    monkeypatch.setattr(
        background.autoplay, "_run", lambda *args: (_ for _ in ()).throw(RuntimeError())
    )

    with pytest.raises(RuntimeError):
        background.run_rounds(object(), args(), None)

    assert events == []


def test_archive_failure_prevents_next_round(monkeypatch):
    events = []
    install_desktops(monkeypatch, [False])
    monkeypatch.setattr(
        background,
        "export_current_game",
        lambda *args: (_ for _ in ()).throw(RuntimeError("archive failed")),
    )
    monkeypatch.setattr(
        background,
        "start_next_round",
        lambda *args, **kwargs: events.append("click"),
    )
    monkeypatch.setattr(
        background.autoplay,
        "_run",
        lambda *args: (_ for _ in ()).throw(background.RoundFinished()),
    )

    with pytest.raises(RuntimeError, match="archive failed"):
        background.run_rounds(object(), args(), None)

    assert events == []


def test_once_normal_return_without_completion_does_not_archive_or_advance(monkeypatch):
    events = []
    install_desktops(monkeypatch, [False])
    monkeypatch.setattr(background, "_game_is_completed", lambda connection: False)
    monkeypatch.setattr(
        background, "export_current_game", lambda *args: events.append("archive")
    )
    monkeypatch.setattr(
        background,
        "start_next_round",
        lambda *args, **kwargs: events.append("click"),
    )
    monkeypatch.setattr(background.autoplay, "_run", lambda *args: 7)

    assert background.run_rounds(object(), args(once=True), None) == 7
    assert events == []


def test_dry_run_never_archives_or_advances(monkeypatch):
    events = []
    install_desktops(monkeypatch, [True])
    monkeypatch.setattr(
        background, "export_current_game", lambda *args: events.append("archive")
    )
    monkeypatch.setattr(
        background,
        "start_next_round",
        lambda *args, **kwargs: events.append("click"),
    )
    monkeypatch.setattr(
        background.autoplay, "_run", lambda *args: events.append("run")
    )

    assert background.run_rounds(object(), args(dry_run=True), None) == 0
    assert events == []


def test_no_auto_next_archives_completed_round_once(monkeypatch):
    events = []
    install_desktops(monkeypatch, [False])
    monkeypatch.setattr(background, "_game_is_completed", lambda connection: True)
    monkeypatch.setattr(
        background, "export_current_game", lambda *args: events.append("archive")
    )
    monkeypatch.setattr(
        background,
        "start_next_round",
        lambda *args, **kwargs: events.append("click"),
    )
    monkeypatch.setattr(background.autoplay, "_run", lambda *args: 4)

    assert background.run_rounds(object(), args(no_auto_next=True), None) == 4
    assert events == ["archive"]


def test_start_next_round_clicks_once_and_waits_for_disappearance(monkeypatch):
    events = []
    clock = [0.0]
    monkeypatch.setattr(background.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(background.time, "sleep", lambda delay: clock.__setitem__(0, clock[0] + delay))

    def evaluate(connection, expression):
        if expression == background.CLICK_NEXT_ROUND_EXPRESSION:
            events.append("click")
            return True
        if expression == background.RESULT_BUTTON_PRESENT_EXPRESSION:
            events.append("present")
            return len([event for event in events if event == "present"]) == 1
        if expression == background.BOARD_VISIBLE_EXPRESSION:
            return True
        raise AssertionError(expression)

    monkeypatch.setattr(background, "_evaluate_bool", evaluate)
    desktop = FakeDesktop(True)
    desktop.connection = object()
    desktop._result_check_at = 1.0

    assert background.start_next_round(desktop)
    assert events == ["click", "present", "present"]
    assert desktop._result_check_at == 0.0


def test_start_next_round_never_repeats_click_if_button_stays_present(monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(background.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(background.time, "sleep", lambda delay: clock.__setitem__(0, clock[0] + delay))
    clicks = []

    def evaluate(connection, expression):
        if expression == background.CLICK_NEXT_ROUND_EXPRESSION:
            clicks.append("click")
            return True
        if expression == background.RESULT_BUTTON_PRESENT_EXPRESSION:
            return True
        raise AssertionError(expression)

    monkeypatch.setattr(background, "_evaluate_bool", evaluate)
    desktop = FakeDesktop(True)
    desktop.connection = object()

    with pytest.raises(RuntimeError, match="verschwand"):
        background.start_next_round(desktop)

    assert clicks == ["click"]


@pytest.mark.parametrize(
    "value",
    [
        {"pgn": "", "fen": "fen", "result": "1-0"},
        {"pgn": "pgn", "fen": None, "result": "1-0"},
        {"pgn": "pgn", "fen": "fen", "result": ""},
    ],
)
def test_export_rejects_malformed_game_without_archiving(monkeypatch, value):
    archived = []
    monkeypatch.setattr(background, "_evaluate_value", lambda *args: value)
    monkeypatch.setattr(recorded_games, "archive_pgn", lambda *args, **kwargs: archived.append(args))

    with pytest.raises(RuntimeError):
        background.export_current_game(object(), Path("unused"))

    assert archived == []


def test_export_rejects_javascript_exception(monkeypatch):
    archived = []
    monkeypatch.setattr(
        background,
        "_evaluate_value",
        lambda *args: (_ for _ in ()).throw(RuntimeError("JavaScript error")),
    )
    monkeypatch.setattr(
        recorded_games, "archive_pgn", lambda *args, **kwargs: archived.append(args)
    )

    with pytest.raises(RuntimeError, match="JavaScript error"):
        background.export_current_game(object(), Path("unused"))

    assert archived == []


def test_export_passes_pgn_fen_and_result_to_archive(monkeypatch):
    game = {"pgn": "pgn data", "fen": "fen data", "result": "1-0"}
    calls = []
    monkeypatch.setattr(background, "_evaluate_value", lambda *args: game)
    monkeypatch.setattr(
        recorded_games,
        "archive_pgn",
        lambda *args, **kwargs: calls.append((args, kwargs)) or {"game_id": "game-1"},
    )

    result = background.export_current_game(object(), Path("data"))

    assert result == {"game_id": "game-1"}
    assert calls == [
        (
            ("pgn data", Path("data")),
            {"expected_fen": "fen data", "expected_result": "1-0"},
        )
    ]
