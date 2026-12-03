"""Eigenständiger visueller Schach-Autoplayer für ein geöffnetes Chrome-Brett."""
from __future__ import annotations

import os

# Begrenze BLAS-Threads, bevor NumPy oder Module mit NumPy importiert werden.
for _thread_var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_thread_var] = "1"

import argparse
import ctypes
import math
import time
from dataclasses import dataclass
from pathlib import Path

import chess
import numpy as np
from PIL import Image, ImageGrab

from .rl.engine import material_move
from .rl.registry import load_model
from .rl.search import SearchOptions
from .rl.suche2 import schnellsuche
from .vision.finder import find_board
from .vision.recognizer import FEN_CHARS, TileClassifier, tiles_to_fen
from .vision.tiles import board_to_tiles


@dataclass(frozen=True)
class Observation:
    """Erkannte Stellung, Sicherheit und Brettkasten in Bildschirmkoordinaten."""

    placement: str
    confidence: float
    box: tuple[int, int, int, int]


def square_center(
    square: int, box: tuple[int, int, int, int], flipped: bool = False
) -> tuple[int, int]:
    """Bildschirmmitte eines Feldes; box ist (links, oben, rechts, unten)."""
    if not isinstance(square, int) or not 0 <= square < 64:
        raise ValueError("Ungültiges Schachfeld.")
    left, top, right, bottom = box
    if right <= left or bottom <= top:
        raise ValueError("Der Brettkasten muss positive Abmessungen haben.")
    file, rank = chess.square_file(square), chess.square_rank(square)
    col, row = (7 - file, rank) if flipped else (file, 7 - rank)
    return (
        int(left + (col + 0.5) * (right - left) / 8),
        int(top + (row + 0.5) * (bottom - top) / 8),
    )


def infer_flipped(placement: str) -> bool:
    """Ermittelt die Brettdrehung; außerhalb der Anfangsstellung anhand der Könige."""
    if placement == chess.STARTING_BOARD_FEN:
        return False
    rotated_start = "RNBKQBNR/PPPPPPPP/8/8/8/8/pppppppp/rnbkqbnr"
    if placement == rotated_start:
        return True

    board = _placement_board(placement)
    white_king = board.king(chess.WHITE)
    black_king = board.king(chess.BLACK)
    if white_king is None or black_king is None:
        raise ValueError("Die Brettstellung enthält keinen gültigen König beider Farben.")
    white_row = 7 - chess.square_rank(white_king)
    black_row = 7 - chess.square_rank(black_king)
    return white_row < black_row


def _placement_board(placement: str) -> chess.Board:
    """Liest einen Figurenteil streng als gültige Schachstellung ein."""
    try:
        board = chess.Board(f"{placement} w - - 0 1")
    except (TypeError, ValueError) as exc:
        raise ValueError("Ungültiger Brett-Figurenteil.") from exc
    if not board.is_valid():
        board.turn = chess.BLACK
    if board.board_fen() != placement or not board.is_valid():
        raise ValueError("Ungültige Brettstellung.")
    return board


def initial_board(
    placement: str, color: bool, fen: str | None = None
) -> chess.Board:
    """Erzeugt eine gültige Startstellung, ohne Rechte aus Pixeln abzuleiten."""
    observed = _placement_board(placement)
    if fen is not None:
        try:
            board = chess.Board(fen)
        except (TypeError, ValueError) as exc:
            raise ValueError("Die angegebene FEN ist ungültig.") from exc
        if not board.is_valid() or board.board_fen() != placement:
            raise ValueError("Die FEN ist ungültig oder passt nicht zum erkannten Brett.")
        return board

    if placement == chess.STARTING_BOARD_FEN:
        return chess.Board()

    board = chess.Board(None)
    board.set_piece_map(observed.piece_map())
    board.turn = color
    board.castling_rights = chess.BB_EMPTY
    board.ep_square = None
    board.halfmove_clock = 0
    board.fullmove_number = 1
    if not board.is_valid():
        raise ValueError("Die erkannte Brettstellung ist ungültig.")
    return board


class PositionTracker:
    """Verfolgt Züge vollständig und bestätigt gesendete Züge erst am Bildschirm."""

    def __init__(self, board: chess.Board, color: bool):
        self.board = board.copy(stack=True)
        self.color = color
        self.pending: chess.Move | None = None

    def mark_sent(self, move: chess.Move) -> None:
        """Merkt einen eigenen Zug vor; die Stellung wird dabei nicht verändert."""
        if self.pending is not None:
            raise ValueError("Ein eigener Zug wartet bereits auf Bestätigung.")
        if self.board.turn != self.color or move not in self.board.legal_moves:
            raise ValueError("Der eigene Zug ist in dieser Stellung nicht legal.")
        self.pending = move

    @staticmethod
    def _after(board: chess.Board, moves: tuple[chess.Move, ...]) -> chess.Board:
        result = board.copy(stack=True)
        for move in moves:
            result.push(move)
        return result

    def observe(self, placement: str) -> str:
        """Ordnet eine neue Pixelstellung genau einem legalen Zugverlauf zu."""
        _placement_board(placement)
        if placement == self.board.board_fen():
            return "unchanged"

        if self.pending is not None:
            own_after = self._after(self.board, (self.pending,))
            if own_after.board_fen() == placement:
                self.board.push(self.pending)
                self.pending = None
                return "confirmed"

            replies = [
                move
                for move in own_after.legal_moves
                if self._after(own_after, (move,)).board_fen() == placement
            ]
            if len(replies) == 1:
                self.board.push(self.pending)
                self.board.push(replies[0])
                self.pending = None
                return "confirmed_reply"
            raise ValueError("Das erkannte Brett passt nicht zum ausstehenden Zug.")

        if self.board.turn == self.color:
            raise ValueError("Das Brett änderte sich, obwohl der eigene Zug erwartet wird.")

        matches = [
            move
            for move in self.board.legal_moves
            if self._after(self.board, (move,)).board_fen() == placement
        ]
        if len(matches) != 1:
            raise ValueError("Das erkannte Brett entspricht keinem eindeutigen legalen Zug.")
        self.board.push(matches[0])
        return "opponent"


class ScreenReader:
    """Liest ein Brett aus einem Screenshot; identische Ausschnitte werden wiederverwendet."""

    def __init__(self, classifier: TileClassifier, desktop):
        self.classifier = classifier
        self.desktop = desktop
        self._cached_bytes: bytes | None = None
        self._cached_classes: np.ndarray | None = None
        self._cached_confidence: float | None = None

    def read(self, flipped: bool = False) -> Observation | None:
        image, offset = self.desktop.capture()
        box = find_board(image)
        if box is None:
            return None
        left, top, right, bottom = box
        crop = image.crop(box)
        raw = crop.tobytes()
        if raw != self._cached_bytes:
            classes, confidence = self.classifier.predict(board_to_tiles(crop))
            self._cached_bytes = raw
            self._cached_classes = np.asarray(classes, dtype=np.int64)
            self._cached_confidence = float(np.min(confidence))
        classes = self._cached_classes
        if classes is None:
            return None
        if flipped:
            classes = classes[::-1]
        screen_box = (
            left + offset[0],
            top + offset[1],
            right + offset[0],
            bottom + offset[1],
        )
        return Observation(
            tiles_to_fen(classes),
            float(self._cached_confidence or 0.0),
            screen_box,
        )

    def promotion_choice(
        self,
        flipped: bool,
        color: bool,
        move: chess.Move,
        confidence_limit: float,
        expected_box: tuple[int, int, int, int],
    ) -> tuple[int, int] | None:
        """Erkennt ein eindeutiges Q/R/B/N-Auswahlmenü im Zielfilett."""
        image, offset = self.desktop.capture()
        board_box = find_board(image)
        if board_box is None:
            return None
        current_box = (
            board_box[0] + offset[0],
            board_box[1] + offset[1],
            board_box[2] + offset[0],
            board_box[3] + offset[1],
        )
        if current_box != expected_box:
            return None

        left, top, right, bottom = board_box
        tile_w, tile_h = (right - left) / 8, (bottom - top) / 8
        target_rank = chess.square_rank(move.to_square)
        edge_row = target_rank if flipped else 7 - target_rank
        inward = 1 if edge_row == 0 else -1
        target_file = chess.square_file(move.to_square)
        col = 7 - target_file if flipped else target_file
        wanted = {
            chess.QUEEN: "Q",
            chess.ROOK: "R",
            chess.BISHOP: "B",
            chess.KNIGHT: "N",
        }
        found: dict[str, tuple[int, int]] = {}
        seen: set[str] = set()

        for distance in range(4):
            row = edge_row + inward * distance
            if not 0 <= row < 8:
                return None
            x0 = int(left + col * tile_w)
            y0 = int(top + row * tile_h)
            cell = image.crop(
                (
                    x0,
                    y0,
                    int(left + (col + 1) * tile_w),
                    int(top + (row + 1) * tile_h),
                )
            )
            classes, probabilities = self.classifier.predict(_single_tile(cell))
            piece = FEN_CHARS[int(classes[0])]
            if float(probabilities[0]) < confidence_limit:
                return None
            if color:
                if piece not in ("Q", "R", "B", "N"):
                    return None
            elif piece not in ("q", "r", "b", "n"):
                return None
            name = piece.upper()
            if name in seen:
                return None
            seen.add(name)
            found[name] = (
                int(left + (col + 0.5) * tile_w + offset[0]),
                int(top + (row + 0.5) * tile_h + offset[1]),
            )

        if seen != {"Q", "R", "B", "N"}:
            return None
        return found.get(wanted.get(move.promotion, ""))


def _single_tile(image: Image.Image) -> np.ndarray:
    """Ein ganzes Auswahlfeld als einzelnes 32x32-Klassifikationsbild."""
    resized = image.convert("RGB").resize((32, 32), Image.BILINEAR)
    gray = np.asarray(
        resized.convert("L", (0.2989, 0.5870, 0.1140, 0.0)),
        dtype=np.float32,
    ) / 255.0
    return gray[None, :, :, None]


class WindowsDesktop:
    """Windows-Ein-/Ausgabe für ein ausgewähltes, sichtbares Chrome-Fenster."""

    def __init__(self):
        if os.name != "nt":
            raise RuntimeError("Die Bildschirmsteuerung ist nur unter Windows verfügbar.")
        from ctypes import wintypes

        self.wintypes = wintypes
        self.user32 = ctypes.WinDLL("user32", use_last_error=True)
        self.kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        self._set_signatures()
        try:
            self.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
        except (AttributeError, OSError):
            try:
                self.user32.SetProcessDPIAware()
            except (AttributeError, OSError):
                pass
        self.hwnd = self._choose_window()
        if not self.user32.SetForegroundWindow(self.hwnd):
            raise RuntimeError("Chrome konnte nicht fokussiert werden; bitte zum Fenster wechseln.")
        time.sleep(0.15)
        if self.user32.GetForegroundWindow() != self.hwnd:
            raise RuntimeError("Chrome ließ sich nicht fokussieren; bitte zum Fenster wechseln.")
        self._rect()

    def _set_signatures(self) -> None:
        w = self.wintypes
        self.user32.GetForegroundWindow.restype = w.HWND
        self.user32.SetForegroundWindow.argtypes = [w.HWND]
        self.user32.SetForegroundWindow.restype = w.BOOL
        self.user32.IsWindowVisible.argtypes = [w.HWND]
        self.user32.IsWindowVisible.restype = w.BOOL
        self.user32.IsIconic.argtypes = [w.HWND]
        self.user32.IsIconic.restype = w.BOOL
        self.user32.GetClassNameW.argtypes = [w.HWND, w.LPWSTR, ctypes.c_int]
        self.user32.GetClassNameW.restype = ctypes.c_int
        self.user32.GetWindowThreadProcessId.argtypes = [w.HWND, ctypes.POINTER(w.DWORD)]
        self.user32.GetWindowThreadProcessId.restype = w.DWORD
        self.user32.EnumWindows.argtypes = [
            ctypes.WINFUNCTYPE(w.BOOL, w.HWND, w.LPARAM),
            w.LPARAM,
        ]
        self.user32.EnumWindows.restype = w.BOOL
        self.user32.GetWindowTextW.argtypes = [w.HWND, w.LPWSTR, ctypes.c_int]
        self.user32.GetWindowTextW.restype = ctypes.c_int
        self.user32.GetWindowRect.argtypes = [w.HWND, ctypes.POINTER(w.RECT)]
        self.user32.GetWindowRect.restype = w.BOOL
        self.user32.GetAsyncKeyState.argtypes = [ctypes.c_int]
        self.user32.GetAsyncKeyState.restype = ctypes.c_short
        self.user32.GetCursorPos.argtypes = [ctypes.POINTER(w.POINT)]
        self.user32.GetCursorPos.restype = w.BOOL
        self.user32.SetCursorPos.argtypes = [ctypes.c_int, ctypes.c_int]
        self.user32.SetCursorPos.restype = w.BOOL
        self.user32.mouse_event.argtypes = [
            w.DWORD,
            w.DWORD,
            w.DWORD,
            w.DWORD,
            ctypes.c_size_t,
        ]
        self.user32.mouse_event.restype = None
        self.user32.SetProcessDpiAwarenessContext.argtypes = [ctypes.c_void_p]
        self.user32.SetProcessDpiAwarenessContext.restype = w.BOOL
        self.user32.SetProcessDPIAware.argtypes = []
        self.user32.SetProcessDPIAware.restype = w.BOOL
        self.kernel32.OpenProcess.argtypes = [w.DWORD, w.BOOL, w.DWORD]
        self.kernel32.OpenProcess.restype = w.HANDLE
        self.kernel32.QueryFullProcessImageNameW.argtypes = [
            w.HANDLE,
            w.DWORD,
            w.LPWSTR,
            ctypes.POINTER(w.DWORD),
        ]
        self.kernel32.QueryFullProcessImageNameW.restype = w.BOOL
        self.kernel32.CloseHandle.argtypes = [w.HANDLE]
        self.kernel32.CloseHandle.restype = w.BOOL

    def _process_path(self, hwnd) -> str | None:
        pid = self.wintypes.DWORD()
        self.user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        handle = self.kernel32.OpenProcess(0x1000, False, pid.value)
        if not handle:
            return None
        try:
            size = self.wintypes.DWORD(32768)
            buffer = ctypes.create_unicode_buffer(size.value)
            if not self.kernel32.QueryFullProcessImageNameW(
                handle, 0, buffer, ctypes.byref(size)
            ):
                return None
            return buffer.value
        finally:
            self.kernel32.CloseHandle(handle)

    def _choose_window(self):
        candidates = []
        callback_type = ctypes.WINFUNCTYPE(
            self.wintypes.BOOL,
            self.wintypes.HWND,
            self.wintypes.LPARAM,
        )

        def visit(hwnd, _):
            if not self.user32.IsWindowVisible(hwnd) or self.user32.IsIconic(hwnd):
                return True
            class_name = ctypes.create_unicode_buffer(256)
            if self.user32.GetClassNameW(hwnd, class_name, len(class_name)) == 0:
                return True
            if class_name.value != "Chrome_WidgetWin_1":
                return True
            path = self._process_path(hwnd)
            if not path or Path(path).name.lower() != "chrome.exe":
                return True
            title = ctypes.create_unicode_buffer(1024)
            self.user32.GetWindowTextW(hwnd, title, len(title))
            candidates.append((hwnd, title.value.lower()))
            return True

        if not self.user32.EnumWindows(callback_type(visit), 0):
            raise RuntimeError("Chrome-Fenster konnten nicht aufgelistet werden.")
        if not candidates:
            raise RuntimeError("Kein sichtbares Chrome-Fenster gefunden.")

        titled = [
            item for item in candidates
            if "chess" in item[1] or "schach" in item[1]
        ]
        foreground = self.user32.GetForegroundWindow()
        active_titled = [item for item in titled if item[0] == foreground]
        if active_titled:
            return active_titled[0][0]
        if len(titled) == 1:
            return titled[0][0]
        if len(titled) > 1:
            raise RuntimeError("Mehrere Schachfenster gefunden; bitte eines fokussieren.")

        active = [item for item in candidates if item[0] == foreground]
        if active:
            return active[0][0]
        if len(candidates) == 1:
            return candidates[0][0]
        raise RuntimeError("Mehrere Chrome-Fenster gefunden; bitte das Brettfenster fokussieren.")

    def _rect(self) -> tuple[int, int, int, int]:
        rect = self.wintypes.RECT()
        if not self.user32.GetWindowRect(self.hwnd, ctypes.byref(rect)):
            raise RuntimeError("Chrome-Fensterkoordinaten konnten nicht gelesen werden.")
        return rect.left, rect.top, rect.right, rect.bottom

    def _check_foreground(self) -> None:
        if self.user32.GetForegroundWindow() != self.hwnd:
            raise RuntimeError("Chrome ist nicht mehr im Vordergrund; Autoplay beendet.")

    def capture(self):
        self._check_foreground()
        rect = self._rect()
        if rect[2] <= rect[0] or rect[3] <= rect[1]:
            raise RuntimeError("Das Chrome-Fenster ist minimiert oder hat keine Größe.")
        try:
            return ImageGrab.grab(bbox=rect, all_screens=True), (rect[0], rect[1])
        except Exception as exc:
            raise RuntimeError(f"Chrome-Bildschirm konnte nicht aufgenommen werden: {exc}") from exc

    def stop_requested(self) -> bool:
        self._check_foreground()
        if self.user32.GetAsyncKeyState(0x1B) & 0x8000:
            return True
        point = self.wintypes.POINT()
        if not self.user32.GetCursorPos(ctypes.byref(point)):
            raise RuntimeError("Mausposition konnte nicht gelesen werden.")
        return 0 <= point.x <= 1 and 0 <= point.y <= 1

    def click(self, x: int, y: int) -> None:
        self._check_foreground()
        if self.stop_requested():
            raise RuntimeError("Abbruch durch ESC oder Maus in der linken oberen Bildschirmecke.")
        left, top, right, bottom = self._rect()
        if not (left <= x < right and top <= y < bottom):
            raise RuntimeError("Klickziel liegt außerhalb des Chrome-Fensters.")
        if not self.user32.SetCursorPos(x, y):
            raise RuntimeError("Maus konnte nicht positioniert werden.")
        self._check_foreground()
        if self.stop_requested():
            raise RuntimeError("Abbruch vor dem Mausklick.")
        self.user32.mouse_event(0x0002, 0, 0, 0, 0)
        try:
            self._check_foreground()
            if self.stop_requested():
                raise RuntimeError("Abbruch während des Mausklicks.")
        finally:
            self.user32.mouse_event(0x0004, 0, 0, 0, 0)


def choose_local_move(
    board: chess.Board, model, seconds: float = 0.4, depth: int = 4
) -> chess.Move | None:
    """Wählt einen lokalen Enginezug innerhalb eines kooperativen Zeitbudgets."""
    if model is None:
        return material_move(board)
    result = schnellsuche(
        board,
        model,
        depth=depth,
        zeit=seconds,
        options=SearchOptions(cap=0.9, repetition_draw=True),
    )
    return result.move


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Spielt ein geöffnetes Chrome-Schachbrett.")
    parser.add_argument("--image", type=Path, help="Nur dieses Bild erkennen; keine Desktop-Steuerung.")
    parser.add_argument("--dry-run", action="store_true", help="Einen Zug erkennen und ausgeben, nicht klicken.")
    parser.add_argument("--seconds", type=float, default=0.4, help="Suchzeitbudget in Sekunden.")
    parser.add_argument("--poll", type=float, default=0.15, help="Abfrageintervall in Sekunden.")
    parser.add_argument("--confidence", type=float, default=0.85, help="Mindestvertrauen der Erkennung.")
    parser.add_argument("--fen", help="FEN für Zugrechte und Zähler der Startstellung.")
    parser.add_argument("--color", choices=("auto", "white", "black"), default="auto")
    parser.add_argument(
        "--orientation",
        choices=("auto", "white", "black"),
        default="auto",
        help="Farbe am unteren Brettrand.",
    )
    parser.add_argument("--version", help="Lokale Registry-Modellversion.")
    parser.add_argument("--once", action="store_true", help="Nach Bestätigung des eigenen Zugs beenden.")
    return parser


def _validate_args(args) -> None:
    for name in ("seconds", "poll", "confidence"):
        value = getattr(args, name)
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"--{name} muss eine positive endliche Zahl sein.")
    if args.confidence > 1:
        raise ValueError("--confidence darf höchstens 1 sein.")
    if args.image is not None and args.dry_run:
        raise ValueError("--image und --dry-run können nicht kombiniert werden.")


def _load_classifier() -> TileClassifier:
    try:
        return TileClassifier.load()
    except Exception as exc:
        raise RuntimeError(f"Tile-Modell konnte nicht geladen werden: {exc}") from exc


def _read_image(args, classifier: TileClassifier) -> int:
    try:
        image = Image.open(args.image).convert("RGB")
    except Exception as exc:
        raise RuntimeError(f"Bild konnte nicht geöffnet werden: {exc}") from exc
    box = find_board(image)
    if box is None:
        raise RuntimeError("Auf dem Bild wurde kein Schachbrett gefunden.")
    classes, confidence = classifier.predict(board_to_tiles(image.crop(box)))
    placement = tiles_to_fen(classes)
    print(f"Stellung: {placement}")
    print(f"Sicherheit: {float(np.min(confidence)):.3f}; Bildkasten: {box}")
    return 0


def _color_and_orientation(args, placement: str) -> tuple[bool, bool]:
    flipped = infer_flipped(placement) if args.orientation == "auto" else args.orientation == "black"
    if args.color == "auto":
        color = chess.BLACK if flipped else chess.WHITE
    else:
        color = chess.WHITE if args.color == "white" else chess.BLACK
    return color, flipped


def _wait_start(
    reader: ScreenReader, desktop: WindowsDesktop, args
) -> tuple[Observation, bool]:
    deadline = time.monotonic() + 20.0
    flipped: bool | None = None
    stable_key = None
    stable_count = 0
    while time.monotonic() < deadline:
        if desktop.stop_requested():
            raise RuntimeError("Abbruch durch ESC oder Maus in der linken oberen Bildschirmecke.")
        if flipped is None and args.orientation == "auto":
            observation = reader.read(flipped=False)
            if observation is not None and observation.confidence >= args.confidence:
                flipped = infer_flipped(observation.placement)
                stable_key = None
                stable_count = 0
        else:
            if flipped is None:
                flipped = args.orientation == "black"
            observation = reader.read(flipped=flipped)
            if observation is not None and observation.confidence >= args.confidence:
                key = (observation.placement, observation.box)
                stable_count = stable_count + 1 if key == stable_key else 1
                stable_key = key
                if stable_count >= 2:
                    return observation, flipped
            else:
                stable_count = 0
                stable_key = None
        time.sleep(args.poll)
    raise RuntimeError("Innerhalb von 20 Sekunden wurde kein stabiles Brett erkannt.")


def _safe_click(
    x: int,
    y: int,
    expected: Observation,
    flipped: bool,
    reader: ScreenReader,
    desktop: WindowsDesktop,
    args,
) -> None:
    if desktop.stop_requested():
        raise RuntimeError("Abbruch durch ESC oder Maus in der linken oberen Bildschirmecke.")
    fresh = reader.read(flipped=flipped)
    if (
        fresh is None
        or fresh.confidence < args.confidence
        or fresh.placement != expected.placement
        or fresh.box != expected.box
    ):
        raise RuntimeError("Brett änderte sich oder ist unklar; kein weiterer Klick.")
    desktop.click(x, y)


def _send_move(
    move: chess.Move,
    board: chess.Board,
    observation: Observation,
    flipped: bool,
    desktop: WindowsDesktop,
    reader: ScreenReader,
    color: bool,
    args,
) -> None:
    source = square_center(move.from_square, observation.box, flipped)
    target = square_center(move.to_square, observation.box, flipped)
    _safe_click(*source, observation, flipped, reader, desktop, args)
    time.sleep(0.06)
    _safe_click(*target, observation, flipped, reader, desktop, args)

    if move.promotion is None:
        return

    confirmation = PositionTracker(board, color)
    confirmation.mark_sent(move)
    deadline = time.monotonic() + 0.8
    while time.monotonic() < deadline:
        if desktop.stop_requested():
            raise RuntimeError("Abbruch durch ESC oder Maus in der linken oberen Bildschirmecke.")
        current = reader.read(flipped=flipped)
        if current is not None and current.confidence >= args.confidence:
            try:
                if confirmation.observe(current.placement) in ("confirmed", "confirmed_reply"):
                    return
            except ValueError:
                pass
        time.sleep(args.poll)

    choice = reader.promotion_choice(
        flipped,
        color,
        move,
        max(0.85, args.confidence),
        observation.box,
    )
    if choice is None:
        raise RuntimeError("Umwandlungsmenü nicht eindeutig erkannt; kein weiterer Klick.")
    desktop.click(*choice)


def _run(args, desktop: WindowsDesktop, classifier: TileClassifier) -> int:
    reader = ScreenReader(classifier, desktop)
    initial, flipped = _wait_start(reader, desktop, args)
    # _wait_start hat die Figuren bereits normalisiert; die Bildschirmdrehung behalten.
    color = (not flipped) if args.color == "auto" else args.color == "white"

    start_fen = desktop.initial_fen() if hasattr(desktop, "initial_fen") else args.fen
    board = initial_board(initial.placement, color, start_fen)
    if start_fen is None and initial.placement != chess.STARTING_BOARD_FEN:
        print(
            "Warnung: Mittelspielstellung ohne FEN; Zugrecht wird aus --color "
            "abgeleitet, Sonderrechte und en passant werden nicht angenommen."
        )

    model_started = time.perf_counter()
    model = load_model(args.version)
    print(f"Modell-Ladezeit: {time.perf_counter() - model_started:.3f} s")
    if model is None:
        print("Kein lokales RL-Modell verfügbar; Material-Engine wird verwendet.")
    else:
        print(f"Lokales Modell geladen{f' ({args.version})' if args.version else ''}.")

    if args.dry_run:
        if board.turn != color:
            raise RuntimeError("Dry-run: Die erkannte Stellung ist nicht am Zug.")
        started = time.perf_counter()
        move = choose_local_move(board, model, args.seconds)
        if move is None:
            raise RuntimeError("Kein legaler Zug vorhanden.")
        print(
            f"Zug: {board.san(move)} ({move.uci()}); "
            f"Suche: {time.perf_counter() - started:.3f} s"
        )
        return 0

    tracker = PositionTracker(board, color)
    last_valid = time.monotonic()
    stable_key = (initial.placement, initial.box)
    stable_count = 2
    handled_key = None
    unknown_key = None
    unknown_since = 0.0
    sent_move: chess.Move | None = None
    sent_san: str | None = None
    sent_at = 0.0

    while True:
        if desktop.stop_requested():
            raise RuntimeError("Abbruch durch ESC oder Maus in der linken oberen Bildschirmecke.")
        if tracker.board.is_game_over(claim_draw=False):
            print("Partie beendet.")
            return 0
        if tracker.pending is not None and time.monotonic() - sent_at > getattr(args, "confirmation_timeout", 8):
            raise RuntimeError("Eigener Zug wurde innerhalb des Bestätigungszeitfensters nicht bestätigt.")

        observation = reader.read(flipped=flipped)
        if observation is None or observation.confidence < args.confidence:
            stable_count = 0
            stable_key = None
            if time.monotonic() - last_valid > getattr(args, "confirmation_timeout", 5):
                raise RuntimeError("Brett fünf Sekunden lang nicht zuverlässig erkennbar.")
            time.sleep(args.poll)
            continue

        last_valid = time.monotonic()
        key = (observation.placement, observation.box)
        stable_count = stable_count + 1 if key == stable_key else 1
        stable_key = key
        if stable_count < 2 or key == handled_key:
            time.sleep(args.poll)
            continue

        try:
            status = tracker.observe(observation.placement)
        except ValueError:
            if unknown_key != key:
                unknown_key, unknown_since = key, time.monotonic()
            if time.monotonic() - unknown_since > 5:
                raise RuntimeError("Unerwartete stabile Brettstellung; Autoplay beendet.")
            time.sleep(args.poll)
            continue

        unknown_key = None
        handled_key = key
        if status in ("confirmed", "confirmed_reply") and sent_move is not None:
            print(f"Bestätigt: {sent_san} ({sent_move.uci()})")
            sent_move = None
            sent_san = None
            if args.once:
                return 0

        if tracker.pending is not None or tracker.board.turn != color:
            time.sleep(args.poll)
            continue

        if tracker.board.is_game_over(claim_draw=False):
            print("Partie beendet.")
            return 0

        search_started = time.perf_counter()
        move = choose_local_move(tracker.board, model, args.seconds)
        search_time = time.perf_counter() - search_started
        if move is None:
            raise RuntimeError("Die Engine fand keinen legalen Zug.")
        print(
            f"Suche: {search_time:.3f} s; "
            f"Zug: {tracker.board.san(move)} ({move.uci()})"
        )

        fresh = reader.read(flipped=flipped)
        if (
            fresh is None
            or fresh.confidence < args.confidence
            or fresh.placement != tracker.board.board_fen()
            or fresh.box != observation.box
        ):
            raise RuntimeError("Brett änderte sich während der Suche; kein Zug wurde gesendet.")

        sent_san = tracker.board.san(move)
        tracker.mark_sent(move)
        _send_move(move, tracker.board, fresh, flipped, desktop, reader, color, args)
        sent_move = move
        sent_at = time.monotonic()
        handled_key = (fresh.placement, fresh.box)
        print("Zug gesendet; warte auf Bestätigung.")
        time.sleep(args.poll)


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        _validate_args(args)
        if args.image is not None:
            return _read_image(args, _load_classifier())
        desktop = WindowsDesktop()
        classifier = _load_classifier()
        return _run(args, desktop, classifier)
    except KeyboardInterrupt:
        print("Abbruch durch Tastatur.")
        return 130
    except Exception as exc:
        print(f"Fehler: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
