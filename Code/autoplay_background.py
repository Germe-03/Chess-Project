"""Visueller Schach-Autoplayer über Chrome DevTools Protocol."""
from __future__ import annotations

import base64
import copy
import json
import math
import time
import urllib.request
from contextlib import contextmanager
from io import BytesIO
from pathlib import Path
from urllib.parse import urlsplit

from PIL import Image

from . import autoplay


TIMEOUT = 10.0
BOARD_EXPRESSION = "!!document.querySelector('chess-board,wc-chess-board')"
BOARD_VISIBLE_EXPRESSION = (
    "(() => { const board=document.querySelector('chess-board,wc-chess-board'); "
    "if (!board || board.getClientRects().length === 0) return false; "
    "if (!board.game || typeof board.game.getResult !== 'function' "
    "|| ['1-0','0-1','1/2-1/2'].includes(board.game.getResult())) return false; "
    "const style=getComputedStyle(board); "
    "return style.visibility !== 'hidden' && style.visibility !== 'collapse' "
    "&& style.display !== 'none'; })()"
)
RESULT_READY_EXPRESSION = (
    "(() => { const game=document.querySelector('wc-chess-board,chess-board')?.game; "
    "return !!game && typeof game.getResult === 'function' "
    "&& ['1-0','0-1','1/2-1/2'].includes(game.getResult()); })()"
)
RESULT_BUTTON_PRESENT_EXPRESSION = (
    "Array.from(document.querySelectorAll("
    "'.game-over-secondary-actions-row-component button')).some("
    "button => button.innerText.trim() === 'Neue 10 Minuten')"
)
CLICK_NEXT_ROUND_EXPRESSION = (
    "(() => { const game=document.querySelector('wc-chess-board,chess-board')?.game; "
    "if (!game || !['1-0','0-1','1/2-1/2'].includes(game.getResult())) return false; "
    "const scope=document.querySelector('.game-over-secondary-actions-row-component') "
    "|| document.querySelector('.new-game-buttons-buttons'); if (!scope) return false; "
    "const buttons=Array.from(scope.querySelectorAll('button')).filter("
    "button => button.innerText.trim() === 'Neue 10 Minuten'); "
    "const visible=button => button.getClientRects().length > 0 "
    "&& getComputedStyle(button).visibility !== 'hidden' "
    "&& getComputedStyle(button).visibility !== 'collapse' "
    "&& getComputedStyle(button).display !== 'none'; "
    "const enabled=button => !button.disabled "
    "&& !button.hasAttribute('disabled') "
    "&& button.getAttribute('data-disabled') !== 'true'; "
    "const matches=buttons.filter(button => visible(button) && enabled(button)); "
    "if (matches.length !== 1) return false; "
    "matches[0].click(); return true; })()"
)
CURRENT_GAME_EXPRESSION = (
    "(() => { const board=document.querySelector('wc-chess-board,chess-board'); "
    "const game=board && board.game; "
    "if (!game || typeof game.getPGN !== 'function' "
    "|| typeof game.getFEN !== 'function' "
    "|| typeof game.getResult !== 'function') "
    "throw new Error('Die aktuelle Partie-API ist nicht verfügbar.'); "
    "return {pgn:game.getPGN(),fen:game.getFEN(),result:game.getResult()}; })()"
)
CURRENT_RESULT_EXPRESSION = (
    "(() => { const board=document.querySelector('wc-chess-board,chess-board'); "
    "const game=board && board.game; "
    "if (!game || typeof game.getResult !== 'function') "
    "throw new Error('Die aktuelle Partie-API ist nicht verfügbar.'); "
    "return game.getResult(); })()"
)
COMPLETED_RESULTS = {"1-0", "0-1", "1/2-1/2"}


class RoundFinished(RuntimeError):
    """Raised when the exact next-round result button becomes available."""


class CDPConnection:
    """Synchroner CDP-Client; nicht zugehörige Events werden ignoriert."""

    def __init__(self, transport, timeout: float = TIMEOUT):
        self.transport = transport
        self.timeout = timeout
        self._next_id = 0
        if hasattr(transport, "settimeout"):
            transport.settimeout(timeout)

    def call(self, method: str, params: dict | None = None):
        self._next_id += 1
        command_id = self._next_id
        try:
            self.transport.send(
                json.dumps(
                    {"id": command_id, "method": method, "params": params or {}}
                )
            )
            while True:
                response = json.loads(self.transport.recv())
                if response.get("id") != command_id:
                    continue
                if "error" in response:
                    raise RuntimeError(
                        f"Chrome DevTools Protocol: {response['error'].get('message', response['error'])}"
                    )
                return response.get("result", {})
        except RuntimeError:
            raise
        except Exception as exc:
            raise RuntimeError(
                "Chrome-Tab getrennt oder CDP-Zeitlimit überschritten."
            ) from exc

    def close(self) -> None:
        self.transport.close()


def screenshot_to_css(
    x: float,
    y: float,
    screenshot_size: tuple[int, int],
    viewport_size: tuple[float, float],
    device_pixel_ratio: float,
) -> tuple[float, float]:
    """Ordnet Screenshot-Pixel anhand der tatsächlichen Größen CSS-Koordinaten zu."""
    image_width, image_height = screenshot_size
    viewport_width, viewport_height = viewport_size
    if (
        image_width <= 0
        or image_height <= 0
        or viewport_width <= 0
        or viewport_height <= 0
        or not math.isfinite(device_pixel_ratio)
        or device_pixel_ratio <= 0
    ):
        raise ValueError("Ungültige Screenshot- oder Viewport-Abmessungen.")
    return (
        x * viewport_width / image_width,
        y * viewport_height / image_height,
    )


def _connect(target: dict, timeout: float = TIMEOUT) -> CDPConnection:
    endpoint = urlsplit(target["webSocketDebuggerUrl"])
    if endpoint.scheme != "ws" or endpoint.hostname not in (
        "localhost",
        "127.0.0.1",
        "::1",
    ):
        raise RuntimeError("Chrome-CDP muss über localhost erreichbar sein.")
    import websocket

    transport = websocket.create_connection(
        target["webSocketDebuggerUrl"], timeout=timeout, suppress_origin=True
    )
    return CDPConnection(transport, timeout)


def _has_board(connection: CDPConnection) -> bool:
    result = connection.call(
        "Runtime.evaluate",
        {"expression": BOARD_EXPRESSION, "returnByValue": True},
    )
    return bool(result.get("result", {}).get("value"))


def _evaluate_bool(connection: CDPConnection, expression: str) -> bool:
    result = connection.call(
        "Runtime.evaluate",
        {"expression": expression, "returnByValue": True},
    )
    return result.get("result", {}).get("value") is True


def _evaluate_value(connection: CDPConnection, expression: str):
    response = connection.call(
        "Runtime.evaluate",
        {"expression": expression, "returnByValue": True},
    )
    if response.get("exceptionDetails"):
        raise RuntimeError("Die aktuelle Partie-API lieferte einen Fehler.")
    remote_object = response.get("result")
    if not isinstance(remote_object, dict) or "value" not in remote_object:
        raise RuntimeError("Chrome lieferte keine gültigen Partie-Daten.")
    return remote_object["value"]


def _current_game(connection: CDPConnection) -> dict:
    game = _evaluate_value(connection, CURRENT_GAME_EXPRESSION)
    if not isinstance(game, dict) or any(
        not isinstance(game.get(key), str) for key in ("pgn", "fen", "result")
    ):
        raise RuntimeError("Chrome lieferte ungültige PGN-, FEN- oder Ergebnisdaten.")
    if not game["pgn"] or not game["fen"] or not game["result"]:
        raise RuntimeError("Chrome lieferte unvollständige Partie-Daten.")
    return game


def _game_is_completed(connection: CDPConnection) -> bool:
    result = _evaluate_value(connection, CURRENT_RESULT_EXPRESSION)
    if not isinstance(result, str):
        raise RuntimeError("Chrome lieferte ein ungültiges Partie-Ergebnis.")
    return result in COMPLETED_RESULTS


def export_current_game(connection: CDPConnection, data_dir: Path) -> dict:
    """Liest die aktuelle Partie aus und archiviert sie mit erwarteter FEN und Ergebnis."""
    from .rl.recorded_games import archive_pgn

    game = _current_game(connection)
    archive = archive_pgn(
        game["pgn"],
        data_dir,
        expected_fen=game["fen"],
        expected_result=game["result"],
    )
    if not isinstance(archive, dict):
        raise RuntimeError("Das Partie-Archiv lieferte keine gültigen Archivdaten.")
    game_id = archive.get("game_id")
    if not game_id:
        raise RuntimeError("Das Partie-Archiv lieferte keine game_id.")
    print(f"Partie archiviert: {game_id}")
    directories = {
        key: value
        for key, value in archive.items()
        if ("dir" in key.lower() or "path" in key.lower())
        and isinstance(value, (str, Path))
    }
    if directories:
        print(f"Archivverzeichnisse: {directories}")
    return archive


@contextmanager
def _selected_target(port: int, target_id: str | None):
    request = urllib.request.Request(f"http://localhost:{port}/json/list")
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT) as response:  # nosec B310 # feste Adresse http://localhost, nur lokales Chrome
            targets = json.load(response)
    except Exception as exc:
        raise RuntimeError(
            f"Chrome-CDP auf localhost:{port} nicht erreichbar. "
            "Chrome muss bereits mit aktiviertem Remote-Debugging laufen."
        ) from exc

    pages = [
        target for target in targets
        if target.get("type") == "page"
        and (target_id is None or target.get("id") == target_id)
    ]
    if target_id is not None and not pages:
        raise RuntimeError("Chrome-Tab mit dieser Target-ID nicht gefunden.")

    matches = []
    for target in pages:
        connection = _connect(target)
        try:
            if _has_board(connection):
                matches.append(connection)
            else:
                connection.close()
        except Exception:
            connection.close()
            raise

    if len(matches) != 1:
        for connection in matches:
            connection.close()
        if target_id is not None:
            raise RuntimeError("Im angegebenen Chrome-Tab wurde kein Schachbrett gefunden.")
        raise RuntimeError(
            "Kein eindeutiges Schachbrett gefunden; bitte --target-id angeben."
        )
    connection = matches[0]
    try:
        yield connection
    finally:
        connection.close()


class ChromeDesktop:
    """Screenshot- und Mausklick-Adapter für einen ausgewählten Chrome-Tab."""

    def __init__(self, connection: CDPConnection):
        self.connection = connection
        self._result_check_at = 0.0
        self._result_check_value = False

    def initial_fen(self) -> str:
        return _current_game(self.connection)["fen"]

    def result_ready(self) -> bool:
        """Prüft gedrosselt und ohne Seiteneingriffe den bekannten Ergebnisbutton."""
        now = time.monotonic()
        if now - self._result_check_at < 0.25:
            return self._result_check_value
        self._result_check_value = _evaluate_bool(
            self.connection, RESULT_READY_EXPRESSION
        )
        self._result_check_at = time.monotonic()
        return self._result_check_value

    def capture(self):
        if self.result_ready():
            raise RoundFinished("Neue 10 Minuten ist verfügbar.")
        shot = self.connection.call(
            "Page.captureScreenshot",
            {
                "format": "png",
                "captureBeyondViewport": False,
                "fromSurface": True,
            },
        )
        image = Image.open(BytesIO(base64.b64decode(shot["data"]))).convert("RGB")
        metrics = self.connection.call(
            "Runtime.evaluate",
            {
                "expression": "({dpr:devicePixelRatio,width:innerWidth,height:innerHeight})",
                "returnByValue": True,
            },
        ).get("result", {}).get("value", {})
        self._metrics = (
            float(metrics.get("dpr", 0)),
            (float(metrics.get("width", 0)), float(metrics.get("height", 0))),
        )
        if not all(math.isfinite(value) and value > 0 for value in self._metrics[0:1]):
            raise RuntimeError("Chrome lieferte ungültige Viewport-Daten.")
        self._last_size = image.size
        return image, (0, 0)

    def stop_requested(self) -> bool:
        if self.result_ready():
            raise RoundFinished("Neue 10 Minuten ist verfügbar.")
        return False

    def click(self, x: int, y: int) -> None:
        if not hasattr(self, "_metrics"):
            raise RuntimeError("Vor dem Klick muss ein Screenshot aufgenommen werden.")
        image_width, image_height = self._last_size
        dpr, viewport = self._metrics
        css_x, css_y = screenshot_to_css(
            x, y, (image_width, image_height), viewport, dpr
        )
        pressed = False
        try:
            self.connection.call(
                "Input.dispatchMouseEvent",
                {
                    "type": "mousePressed",
                    "x": css_x,
                    "y": css_y,
                    "button": "left",
                    "clickCount": 1,
                },
            )
            pressed = True
        finally:
            if pressed:
                self.connection.call(
                    "Input.dispatchMouseEvent",
                    {
                        "type": "mouseReleased",
                        "x": css_x,
                        "y": css_y,
                        "button": "left",
                        "clickCount": 1,
                    },
                )


def start_next_round(
    desktop: ChromeDesktop,
    timeout: float = 15.0,
    wait_for_board: bool = True,
) -> bool:
    """Klickt genau einmal auf den bekannten Ergebnisbutton und wartet auf den Neustart."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if desktop.result_ready():
            clicked = _evaluate_bool(
                desktop.connection, CLICK_NEXT_ROUND_EXPRESSION
            )
            if clicked:
                desktop._result_check_at = 0.0
                transition_deadline = time.monotonic() + 60.0
                while time.monotonic() < transition_deadline:
                    if not _evaluate_bool(
                        desktop.connection, RESULT_BUTTON_PRESENT_EXPRESSION
                    ):
                        break
                    time.sleep(0.1)
                else:
                    raise RuntimeError(
                        "Der Ergebnisbutton verschwand nach dem Klick nicht; "
                        "es wird kein weiterer Klick versucht."
                    )

                if wait_for_board:
                    while time.monotonic() < transition_deadline:
                        if _evaluate_bool(
                            desktop.connection, BOARD_VISIBLE_EXPRESSION
                        ):
                            return True
                        time.sleep(0.1)
                    raise RuntimeError(
                        "Nach dem Neustart wurde innerhalb von 60 Sekunden "
                        "kein sichtbares Schachbrett gefunden."
                    )
                return True
        time.sleep(0.1)
    raise RuntimeError(
        "Innerhalb von 15 Sekunden wurde der eindeutige aktive "
        "Button „Neue 10 Minuten“ nicht gefunden."
    )


def _wait_for_result(desktop: ChromeDesktop, timeout: float = 15.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if desktop.result_ready():
            return
        time.sleep(0.1)
    raise RuntimeError(
        "Innerhalb von 15 Sekunden wurde der eindeutige aktive "
        "Button „Neue 10 Minuten“ nicht gefunden."
    )


def _fresh_round_args(args):
    new_args = copy.copy(args)
    new_args.fen = None
    new_args.color = "auto"
    new_args.orientation = "auto"
    return new_args


def run_rounds(connection: CDPConnection, args, classifier) -> int:
    """Spielt fortlaufend Runden auf derselben CDP-Verbindung und mit demselben Modell."""
    if getattr(args, "archive_only", False):
        export_current_game(connection, args.data_dir)
        return 0

    desktop = ChromeDesktop(connection)
    if getattr(args, "dry_run", False) and desktop.result_ready():
        return 0

    if getattr(args, "next_only", False):
        print("Warte auf die abgeschlossene Partie vor dem Start der nächsten Runde.")
        _wait_for_result(desktop)
        export_current_game(connection, args.data_dir)
        print("Starte die nächste Runde über den Ergebnisbutton.")
        start_next_round(desktop, wait_for_board=False)
        print("Neue Runde gestartet; Engine wird nicht ausgeführt.")
        return 0

    round_number = 1
    round_args = args
    if desktop.result_ready():
        if getattr(args, "dry_run", False):
            return 0
        export_current_game(connection, args.data_dir)
        if (
            getattr(args, "once", False)
            or getattr(args, "no_auto_next", False)
        ):
            return 0
        print(f"Runde {round_number}: Ergebnis erkannt; starte die nächste Runde.")
        start_next_round(desktop)
        round_args = _fresh_round_args(args)

    while True:
        print(f"Runde {round_number} gestartet.")
        completed = False
        try:
            result = autoplay._run(
                round_args, ChromeDesktop(connection), classifier
            )
        except RoundFinished:
            result = 0
            completed = True

        if getattr(round_args, "dry_run", False):
            return result

        if not completed:
            completed = _game_is_completed(connection)

        if completed:
            export_current_game(connection, args.data_dir)
        elif not (
            getattr(round_args, "once", False)
            or getattr(round_args, "no_auto_next", False)
        ):
            _wait_for_result(ChromeDesktop(connection))
            export_current_game(connection, args.data_dir)

        if (
            getattr(round_args, "once", False)
            or getattr(round_args, "no_auto_next", False)
        ):
            return result

        print(f"Runde {round_number} beendet; starte die nächste Runde.")
        start_next_round(ChromeDesktop(connection))
        round_number += 1
        round_args = _fresh_round_args(round_args)


def _parser():
    parser = autoplay._parser()
    parser.add_argument("--cdp-port", type=int, default=9222)
    parser.add_argument("--target-id", help="Chrome DevTools Target-ID des Brett-Tabs.")
    parser.add_argument("--confirmation-timeout", type=float, default=30.0)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "data" / "autoplay",
        help="Verzeichnis für archivierte Partien.",
    )
    parser.add_argument(
        "--archive-only",
        action="store_true",
        help="Die aktuelle abgeschlossene Partie archivieren und beenden.",
    )
    parser.add_argument(
        "--no-auto-next",
        action="store_true",
        help="Nach der Runde nicht automatisch „Neue 10 Minuten“ anklicken.",
    )
    parser.add_argument(
        "--next-only",
        action="store_true",
        help="Eine sichtbare Ergebnisrunde starten und ohne Engine beenden.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        autoplay._validate_args(args)
        if not math.isfinite(args.confirmation_timeout) or args.confirmation_timeout <= 0:
            raise ValueError("--confirmation-timeout muss positiv und endlich sein.")
        if not 1 <= args.cdp_port <= 65535:
            raise ValueError("--cdp-port muss zwischen 1 und 65535 liegen.")
        if args.next_only and args.image is not None:
            raise ValueError("--next-only kann nicht mit --image kombiniert werden.")
        if args.archive_only and args.image is not None:
            raise ValueError("--archive-only kann nicht mit --image kombiniert werden.")
        if args.archive_only and args.next_only:
            raise ValueError("--archive-only kann nicht mit --next-only kombiniert werden.")
        if args.next_only and (args.dry_run or args.once):
            raise ValueError("--next-only kann nicht mit --dry-run oder --once kombiniert werden.")
        if args.image is not None:
            image_args = ["--image", str(args.image)]
            return autoplay.main(image_args)

        if not args.archive_only:
            print(
                "Hinweis: Der Tab darf im Hintergrund sein. Chrome muss weiterlaufen; "
                "der Tab darf nicht verworfen werden."
            )
        classifier = (
            None
            if args.next_only or args.archive_only
            else autoplay._load_classifier()
        )
        with _selected_target(args.cdp_port, args.target_id) as connection:
            return run_rounds(connection, args, classifier)
    except KeyboardInterrupt:
        print("Abbruch durch Tastatur.")
        return 130
    except Exception as exc:
        print(f"Fehler: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
