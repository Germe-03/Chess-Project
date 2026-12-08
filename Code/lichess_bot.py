"""
Lichess-Bot: spielt mit der lokalen Engine über die offizielle Bot-API.

Anders als der Bildschirm-Autoplayer (autoplay.py) braucht dieser Weg weder
Browser noch Stellungserkennung: Lichess schickt die Züge als Text, und
Bot-Konten sind dort ausdrücklich vorgesehen. Jede beendete Partie landet im
selben Archivformat wie bisher (recorded_games.archive_pgn), aber unter
data/lichess, damit die Herkunft getrennt bleibt.

Voraussetzungen
---------------
1. Ein eigenes Lichess-Konto, auf dem noch KEINE Partie gespielt wurde.
2. Ein Token mit dem Recht "bot:play" (lichess.org/account/oauth/token).
   Abgelegt in der Umgebungsvariablen LICHESS_BOT_TOKEN oder in der Datei
   lichess_token.txt im Projektordner (steht in .gitignore).
3. Einmalig: python -m Code.lichess_bot --upgrade
   Das macht aus dem Konto ein Bot-Konto und lässt sich nicht rückgängig machen.

Aufruf
------
    python -m Code.lichess_bot --status
    python -m Code.lichess_bot                       Herausforderungen annehmen
    python -m Code.lichess_bot --gegner ai:3 --partien 20
    python -m Code.lichess_bot --gegner <botname> --partien 10 --zeit 300+3

Bewusst nur die Standardbibliothek (urllib) statt eines HTTP-Pakets: Die API
besteht aus wenigen Aufrufen und zeilenweisem JSON.
"""
from __future__ import annotations

import os

# Die Suche rechnet viele kleine Matrizen; mehrere BLAS-Threads bremsen dabei nur.
for _thread_var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_thread_var, "1")

import argparse
import json
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

import chess
import chess.pgn

from .rl import registry
from .rl.engine import material_move
from .rl.recorded_games import archive_pgn
from .rl.search import SearchOptions
from .rl.suche2 import schnellsuche
from .rl.theorie import TheorieOptionen, theorie_fuer, verfuegbar

BASE_URL = "https://lichess.org"
ROOT = Path(__file__).resolve().parents[1]
TOKEN_FILE = ROOT / "lichess_token.txt"
ARCHIVE_ROOT = ROOT / "data" / "lichess"
USER_AGENT = "chess-project-bot"

# Status, bei denen eine Partie ein verwertbares Ergebnis hat.
_ENTSCHIEDEN = {"mate", "resign", "outoftime", "timeout", "stalemate", "draw"}
_LAUFEND = {"created", "started"}


def read_token() -> str | None:
    token = os.environ.get("LICHESS_BOT_TOKEN", "").strip()
    if token:
        return token
    if TOKEN_FILE.exists():
        return TOKEN_FILE.read_text(encoding="utf-8").strip() or None
    return None


class LichessError(RuntimeError):
    def __init__(self, status: int, message: str):
        super().__init__(f"Lichess antwortet mit {status}: {message}")
        self.status = status


class LichessClient:
    """Dünne Hülle um die wenigen benötigten Endpunkte."""

    def __init__(self, token: str, base_url: str = BASE_URL, opener=urllib.request.urlopen):
        self._token = token
        self._base = base_url.rstrip("/")
        self._open = opener

    def _request(self, method: str, path: str, form: dict | None = None, timeout: float = 30.0):
        data = urllib.parse.urlencode(form).encode() if form is not None else (b"" if method == "POST" else None)
        request = urllib.request.Request(self._base + path, data=data, method=method)
        request.add_header("Authorization", f"Bearer {self._token}")
        request.add_header("User-Agent", USER_AGENT)
        request.add_header("Accept", "application/json")
        try:
            return self._open(request, timeout=timeout)
        except urllib.error.HTTPError as error:
            body = error.read().decode("utf-8", "replace")[:300]
            raise LichessError(error.code, body) from None

    def _json(self, method: str, path: str, form: dict | None = None) -> dict:
        with self._request(method, path, form) as response:
            text = response.read().decode("utf-8")
        return json.loads(text) if text.strip() else {}

    def _stream(self, path: str, keepalive: bool = False) -> Iterator[dict]:
        # Lichess schickt alle paar Sekunden eine Leerzeile; bleibt sie aus,
        # ist die Verbindung tot und der Aufrufer verbindet neu. Mit
        # 'keepalive' kommt die Leerzeile als {} an, als Takt für den Aufrufer.
        with self._request("GET", path, timeout=90.0) as response:
            for raw in response:
                line = raw.strip()
                if line:
                    yield json.loads(line)
                elif keepalive:
                    yield {}

    def account(self) -> dict:
        return self._json("GET", "/api/account")

    def upgrade(self) -> dict:
        return self._json("POST", "/api/bot/account/upgrade")

    def events(self) -> Iterator[dict]:
        return self._stream("/api/stream/event", keepalive=True)

    def game(self, game_id: str) -> Iterator[dict]:
        return self._stream(f"/api/bot/game/stream/{game_id}")

    def move(self, game_id: str, uci: str) -> None:
        self._json("POST", f"/api/bot/game/{game_id}/move/{uci}")

    def accept(self, challenge_id: str) -> None:
        self._json("POST", f"/api/challenge/{challenge_id}/accept")

    def decline(self, challenge_id: str, reason: str = "generic") -> None:
        self._json("POST", f"/api/challenge/{challenge_id}/decline", {"reason": reason})

    def challenge_ai(self, level: int, limit: int, increment: int) -> dict:
        return self._json("POST", "/api/challenge/ai", {
            "level": level, "clock.limit": limit, "clock.increment": increment,
            "color": "random", "variant": "standard",
        })

    def challenge(self, username: str, limit: int, increment: int, rated: bool) -> dict:
        return self._json("POST", f"/api/challenge/{urllib.parse.quote(username)}", {
            "rated": "true" if rated else "false", "clock.limit": limit, "clock.increment": increment,
            "color": "random", "variant": "standard",
        })


@dataclass(frozen=True)
class Zeitkontrolle:
    limit: int       # Sekunden
    increment: int   # Sekunden pro Zug

    @classmethod
    def parse(cls, text: str) -> "Zeitkontrolle":
        limit, _, increment = text.partition("+")
        return cls(int(limit), int(increment or 0))


def think_time(remaining_ms: float, increment_ms: float, reserve: float = 2.0) -> float:
    """
    Suchbudget in Sekunden: ein Vierzigstel der Restzeit plus der grösste Teil
    des Inkrements. Die Reserve fängt Netzlaufzeit und die nicht abbrechbare
    erste Suchrunde auf.
    """
    remaining = max(0.0, remaining_ms / 1000.0 - reserve)
    budget = remaining / 40.0 + 0.8 * increment_ms / 1000.0
    return max(0.15, min(budget, 0.25 * remaining if remaining > 0 else 0.15, 15.0))


def result_of(state: dict) -> str | None:
    """Lichess-Status -> PGN-Ergebnis; None, wenn die Partie nicht verwertbar ist."""
    status = state.get("status")
    if status not in _ENTSCHIEDEN:
        return None
    winner = state.get("winner")
    if winner == "white":
        return "1-0"
    if winner == "black":
        return "0-1"
    # Ohne Sieger: Remis, Patt oder Zeitablauf bei ungenügendem Material.
    return "1/2-1/2" if status in ("draw", "stalemate", "outoftime") else None


def board_from(initial_fen: str, moves: str) -> chess.Board:
    board = chess.Board() if initial_fen in ("startpos", "", None) else chess.Board(initial_fen)
    for uci in moves.split():
        board.push_uci(uci)
    return board


def _player_name(player: dict) -> str:
    if player.get("aiLevel") is not None:
        return f"Lichess AI Stufe {player['aiLevel']}"
    return player.get("name") or player.get("id") or "?"


def build_pgn(game_id: str, full: dict, moves: str, result: str, status: str) -> str:
    board = board_from(full.get("initialFen", "startpos"), "")
    game = chess.pgn.Game()
    if board.fen() != chess.STARTING_FEN:
        game.setup(board)
    created = datetime.fromtimestamp(full.get("createdAt", time.time() * 1000) / 1000, tz=timezone.utc)
    game.headers["Event"] = "Lichess Bot"
    game.headers["Site"] = f"{BASE_URL}/{game_id}"
    game.headers["Link"] = f"{BASE_URL}/{game_id}"
    game.headers["Date"] = created.strftime("%Y.%m.%d")
    game.headers["UTCDate"] = created.strftime("%Y.%m.%d")
    game.headers["UTCTime"] = created.strftime("%H:%M:%S")
    game.headers["Round"] = "-"
    for color in ("white", "black"):
        player = full.get(color, {})
        game.headers[color.capitalize()] = _player_name(player)
        if player.get("rating") is not None:
            game.headers[f"{color.capitalize()}Elo"] = str(player["rating"])
    clock = full.get("clock") or {}
    if clock:
        game.headers["TimeControl"] = f"{clock.get('initial', 0) // 1000}+{clock.get('increment', 0) // 1000}"
    game.headers["Termination"] = status
    game.headers["Result"] = result
    node = game
    for uci in moves.split():
        node = node.add_variation(chess.Move.from_uci(uci))
    return str(game) + "\n"


class Engine:
    """Zugwahl: Theorie, wo vorhanden, sonst die schnelle Suche mit Zeitbudget."""

    def __init__(self, version: str | None = None, max_depth: int = 8):
        self.version = version or registry.active_name()
        self.model = registry.load_model(self.version)
        base = registry.search_options(self.version)
        self.options = SearchOptions(cap=base.cap if base.cap is not None else 0.9, repetition_draw=True, schnell=True)
        self.max_depth = max_depth
        beides = TheorieOptionen(eroeffnung=True, endspiel=True)
        optionen = next(
            (o for o in (beides, TheorieOptionen(eroeffnung=True, endspiel=False),
                         TheorieOptionen(eroeffnung=False, endspiel=True)) if verfuegbar(o)),
            None,
        )
        self.theorie = theorie_fuer(optionen) if optionen else None

    def choose(self, board: chess.Board, seconds: float) -> tuple[chess.Move | None, str]:
        if self.theorie is not None:
            treffer = self.theorie.zug(board)
            if treffer is not None:
                return treffer[0], f"theorie {treffer[1]}"
        # Die Suche findet ein Matt in 1 auch, rechnet aber ihr Zeitbudget weiter ab.
        for move in board.legal_moves:
            board.push(move)
            matt = board.is_checkmate()
            board.pop()
            if matt:
                return move, "matt"
        if self.model is None:
            return material_move(board), "material"
        found = schnellsuche(board, self.model, depth=self.max_depth, zeit=seconds, options=self.options)
        return found.move, f"suche {found.value:+.2f}, {found.leaves} Stellungen"


class Bot:
    def __init__(
        self,
        client: LichessClient,
        engine: Engine,
        archive_root: Path = ARCHIVE_ROOT,
        rated: bool = False,
        min_limit: int = 180,
        log=print,
    ):
        self.client = client
        self.engine = engine
        self.archive_root = archive_root
        self.rated = rated
        self.min_limit = min_limit
        self.log = log
        self.me: str = ""
        self.busy = threading.Event()
        self.finished = 0
        self.archived = 0
        self.score = 0.0
        self._lock = threading.Lock()
        self._after_game = lambda: None

    # --- Herausforderungen -------------------------------------------------

    def acceptable(self, challenge: dict) -> str | None:
        """None = annehmen, sonst der Ablehnungsgrund laut Lichess-API."""
        if challenge.get("variant", {}).get("key") != "standard":
            return "standard"
        if challenge.get("rated") and not self.rated:
            return "casual"
        control = challenge.get("timeControl", {})
        if control.get("type") != "clock":
            return "timeControl"
        # Die Suche läuft in Python; unter drei Minuten verliert sie auf Zeit.
        if control.get("limit", 0) + 40 * control.get("increment", 0) < self.min_limit:
            return "tooFast"
        if self.busy.is_set():
            return "later"
        return None

    def on_challenge(self, challenge: dict) -> None:
        if challenge.get("challenger", {}).get("id") == self.me:
            return
        reason = self.acceptable(challenge)
        try:
            if reason is None:
                self.client.accept(challenge["id"])
                self.log(f"Herausforderung von {challenge.get('challenger', {}).get('name')} angenommen")
            else:
                self.client.decline(challenge["id"], reason)
        except LichessError as error:
            self.log(f"Herausforderung {challenge.get('id')}: {error}")

    # --- Partie ------------------------------------------------------------

    def play(self, game_id: str) -> str | None:
        """Spielt eine Partie bis zum Ende. Rückgabe: PGN-Ergebnis oder None."""
        full: dict = {}
        my_color: chess.Color | None = None
        answered = -1
        state: dict = {}
        for event in self.client.game(game_id):
            kind = event.get("type")
            if kind == "gameFull":
                full = event
                state = event.get("state", {})
                white_id = (event.get("white") or {}).get("id")
                my_color = chess.WHITE if white_id == self.me else chess.BLACK
                gegner = _player_name(event.get("black" if my_color == chess.WHITE else "white") or {})
                self.log(f"Partie {game_id}: {'Weiss' if my_color else 'Schwarz'} gegen {gegner}")
            elif kind == "gameState":
                state = event
            else:
                continue
            if my_color is None:
                continue

            if state.get("status") not in _LAUFEND:
                break
            moves = state.get("moves", "")
            board = board_from(full.get("initialFen", "startpos"), moves)
            ply = len(board.move_stack)
            if board.turn != my_color or ply == answered or board.is_game_over(claim_draw=False):
                continue
            answered = ply
            remaining = state.get("wtime" if my_color == chess.WHITE else "btime", 60000)
            increment = state.get("winc" if my_color == chess.WHITE else "binc", 0)
            move, how = self.engine.choose(board, think_time(remaining, increment))
            if move is None:
                continue
            try:
                self.client.move(game_id, move.uci())
            except LichessError as error:
                # 400 kommt, wenn die Partie zwischen Stellung und Zug geendet hat.
                self.log(f"Zug {move.uci()} abgelehnt: {error}")
                continue
            self.log(f"  {ply + 1:>3}. {board.san(move):<7} ({how})")

        return self._finish(game_id, full, state, my_color)

    def _finish(self, game_id: str, full: dict, state: dict, my_color: chess.Color | None) -> str | None:
        result = result_of(state)
        with self._lock:
            self.finished += 1
        if result is None or not state.get("moves") or my_color is None:
            self.log(f"Partie {game_id} ohne verwertbares Ergebnis ({state.get('status')}), nicht archiviert")
            return None
        punkte = 0.5 if result == "1/2-1/2" else float((result == "1-0") == (my_color == chess.WHITE))
        try:
            pgn = build_pgn(game_id, full, state["moves"], result, state.get("status", "?"))
            record = archive_pgn(pgn, self.archive_root, expected_result=result, source="lichess")
        except (ValueError, OSError) as error:
            self.log(f"Partie {game_id} nicht archiviert: {error}")
            return result
        with self._lock:
            self.archived += 1
            self.score += punkte
        self.log(
            f"Partie {game_id} beendet: {result} ({state.get('status')}), "
            f"archiviert als {record['game_id'][:12]}; Stand {self.score:g} aus {self.archived}"
        )
        return result

    # --- Hauptschleife -----------------------------------------------------

    def _play_async(self, game_id: str) -> None:
        def run() -> None:
            try:
                self.play(game_id)
            except Exception as error:  # eine kaputte Partie darf den Bot nicht beenden
                self.log(f"Partie {game_id} abgebrochen: {error!r}")
            finally:
                self.busy.clear()
                self._after_game()

        self.busy.set()
        threading.Thread(target=run, name=f"partie-{game_id}", daemon=True).start()

    def run(self, opponent: str | None = None, games: int = 0, control: Zeitkontrolle = Zeitkontrolle(300, 3)) -> None:
        """
        Ohne 'opponent' nimmt der Bot nur Herausforderungen an. Mit 'opponent'
        ("ai:<Stufe>" oder ein Benutzername) fordert er selbst heraus, bis
        'games' Partien beendet sind.
        """
        account = self.client.account()
        self.me = account["id"]
        if account.get("title") != "BOT":
            raise SystemExit(f"{account.get('username')} ist kein Bot-Konto. Einmalig: python -m Code.lichess_bot --upgrade")
        self.log(f"Angemeldet als {account.get('username')}, Engine {self.engine.version}")

        pending = threading.Event()   # eigene Herausforderung offen

        def challenge() -> None:
            if opponent is None or pending.is_set() or self.busy.is_set():
                return
            if games and self.finished >= games:
                return
            pending.set()
            try:
                if opponent.startswith("ai:"):
                    self.client.challenge_ai(int(opponent[3:]), control.limit, control.increment)
                else:
                    self.client.challenge(opponent, control.limit, control.increment, self.rated)
                self.log(f"Herausforderung an {opponent} ({control.limit}+{control.increment})")
            except LichessError as error:
                pending.clear()
                wait = 60 if error.status == 429 else 15
                self.log(f"Herausforderung fehlgeschlagen: {error}; neuer Versuch in {wait} s")
                threading.Timer(wait, challenge).start()

        def done() -> bool:
            return bool(opponent and games and self.finished >= games and not self.busy.is_set())

        self._after_game = challenge
        while not done():
            challenge()
            try:
                for event in self.client.events():
                    if done():
                        break
                    kind = event.get("type")
                    if kind == "challenge":
                        self.on_challenge(event["challenge"])
                    elif kind in ("challengeDeclined", "challengeCanceled"):
                        if event["challenge"].get("challenger", {}).get("id") == self.me:
                            self.log(f"Herausforderung abgelehnt: {event['challenge'].get('declineReason', '')}")
                            pending.clear()
                            threading.Timer(30, challenge).start()
                    elif kind == "gameStart":
                        pending.clear()
                        game_id = event["game"].get("gameId") or event["game"]["id"]
                        if not self.busy.is_set():
                            self._play_async(game_id)
            except (TimeoutError, urllib.error.URLError, ConnectionError, OSError) as error:
                self.log(f"Verbindung unterbrochen ({error!r}), verbinde neu")
                time.sleep(5)
        self.log(f"Fertig: {self.archived} Partien archiviert, {self.score:g} Punkte")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Spielt als Bot auf Lichess und archiviert die Partien.")
    parser.add_argument("--status", action="store_true", help="Konto und Engine prüfen, nichts spielen")
    parser.add_argument("--upgrade", action="store_true",
                        help="Konto einmalig in ein Bot-Konto umwandeln (nicht umkehrbar)")
    parser.add_argument("--gegner", help="Selbst herausfordern: ai:<1-8> oder ein Lichess-Benutzername")
    parser.add_argument("--partien", type=int, default=0, help="Mit --gegner: nach so vielen Partien beenden")
    parser.add_argument("--zeit", default="300+3", help="Zeitkontrolle für eigene Herausforderungen, Sekunden+Inkrement")
    parser.add_argument("--rated", action="store_true", help="Gewertete Partien annehmen und anbieten")
    parser.add_argument("--version", help="Modellversion aus der Registry; sonst die aktive")
    parser.add_argument("--tiefe", type=int, default=8, help="Höchste Suchtiefe; die Uhr begrenzt meist früher")
    parser.add_argument("--archiv", type=Path, default=ARCHIVE_ROOT)
    return parser


def main() -> int:
    args = _parser().parse_args()
    token = read_token()
    if not token:
        print("Kein Token: LICHESS_BOT_TOKEN setzen oder lichess_token.txt im Projektordner anlegen.")
        return 2
    client = LichessClient(token)

    if args.upgrade:
        account = client.account()
        if account.get("title") == "BOT":
            print(f"{account['username']} ist bereits ein Bot-Konto.")
            return 0
        if (account.get("count") or {}).get("all", 0) > 0:
            print("Auf dem Konto wurden schon Partien gespielt; Lichess wandelt es nicht mehr um.")
            return 1
        answer = input(f"Konto {account['username']} dauerhaft in ein Bot-Konto umwandeln? Zum Bestätigen 'bot' eingeben: ")
        if answer.strip().lower() != "bot":
            print("Abgebrochen.")
            return 1
        client.upgrade()
        print("Umgewandelt.")
        return 0

    engine = Engine(args.version, max_depth=args.tiefe)
    if args.status:
        account = client.account()
        print(f"Konto: {account.get('username')} (Titel: {account.get('title') or 'keiner'})")
        print(f"Engine: {engine.version}, Theorie: {'ja' if engine.theorie else 'nein'}")
        return 0

    bot = Bot(client, engine, archive_root=args.archiv, rated=args.rated)
    try:
        bot.run(args.gegner, args.partien, Zeitkontrolle.parse(args.zeit))
    except KeyboardInterrupt:
        print(f"\nBeendet: {bot.archived} Partien archiviert.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
