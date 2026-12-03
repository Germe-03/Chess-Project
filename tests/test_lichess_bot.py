"""
Lichess-Bot ohne Netz: Ein nachgebauter Client liefert die Ereignisse, die
Lichess schicken würde, und merkt sich, was der Bot zurückschickt.
"""
import json
import time

import chess
import pytest

from Code import lichess_bot
from Code.lichess_bot import Bot, Zeitkontrolle, board_from, build_pgn, result_of, think_time
from Code.rl.recorded_games import load_training_data


class FesteEngine:
    """Spielt eine vorgegebene Zugfolge; die Suche ist hier nicht das Thema."""

    version = "test"

    def __init__(self, zuege):
        self.zuege = iter(zuege)

    def choose(self, board, seconds):
        assert seconds > 0
        return chess.Move.from_uci(next(self.zuege)), "fest"


class FalscherClient:
    """Gegner mit festen Antworten; die Partie endet mit dem Status am Schluss."""

    def __init__(self, bot_farbe, antworten, schluss, title="BOT"):
        self.bot_farbe = bot_farbe
        self.antworten = list(antworten)
        self.schluss = schluss
        self.title = title
        self.gesendet = []
        self.angenommen, self.abgelehnt, self.gefordert = [], [], []
        self.partien_gestartet = 0

    def account(self):
        return {"id": "meinbot", "username": "MeinBot", "title": self.title}

    def _full(self, moves=""):
        ich = {"id": "meinbot", "name": "MeinBot", "rating": 1500}
        gegner = {"aiLevel": 3}
        return {
            "type": "gameFull", "id": "abcd1234", "initialFen": "startpos", "createdAt": 1764800000000,
            "clock": {"initial": 300000, "increment": 3000},
            "white": ich if self.bot_farbe == chess.WHITE else gegner,
            "black": gegner if self.bot_farbe == chess.WHITE else ich,
            "state": self._state(moves),
        }

    @staticmethod
    def _state(moves, status="started", winner=None):
        state = {"type": "gameState", "moves": moves, "wtime": 300000, "btime": 300000,
                 "winc": 3000, "binc": 3000, "status": status}
        if winner:
            state["winner"] = winner
        return state

    def game(self, game_id):
        antworten = list(self.antworten)
        moves = []
        gesehen = len(self.gesendet)
        if self.bot_farbe == chess.BLACK:
            moves.append(antworten.pop(0))
        yield self._full(" ".join(moves))
        yield {"type": "chatLine", "text": "hallo"}
        # Der Bot antwortet, bevor der Generator weiterläuft.
        while len(self.gesendet) > gesehen:
            gesehen = len(self.gesendet)
            moves.append(self.gesendet[-1])
            yield self._state(" ".join(moves))          # Echo des eigenen Zugs
            if not antworten:
                break
            moves.append(antworten.pop(0))
            yield self._state(" ".join(moves))
        yield self._state(" ".join(moves), **self.schluss)

    def move(self, game_id, uci):
        self.gesendet.append(uci)

    def accept(self, challenge_id):
        self.angenommen.append(challenge_id)

    def decline(self, challenge_id, reason="generic"):
        self.abgelehnt.append((challenge_id, reason))

    def challenge_ai(self, level, limit, increment):
        self.gefordert.append(("ai", level, limit, increment))
        return {}

    def events(self):
        while True:
            if self.partien_gestartet < len(self.gefordert):
                self.partien_gestartet += 1
                yield {"type": "gameStart", "game": {"gameId": "abcd1234"}}
            else:
                time.sleep(0.01)
                yield {}


def _bot(client, engine, tmp_path, **kwargs):
    protokoll = []
    bot = Bot(client, engine, archive_root=tmp_path, log=protokoll.append, **kwargs)
    bot.me = "meinbot"
    return bot, protokoll


def test_weiss_setzt_matt_und_archiviert(tmp_path):
    # Schäfermatt: Der Bot zieht als Weiss, der Gegner antwortet.
    client = FalscherClient(chess.WHITE, ["e7e5", "b8c6", "g8f6"], {"status": "mate", "winner": "white"})
    bot, _ = _bot(client, FesteEngine(["e2e4", "d1h5", "f1c4", "h5f7"]), tmp_path)

    assert bot.play("abcd1234") == "1-0"
    assert client.gesendet == ["e2e4", "d1h5", "f1c4", "h5f7"]
    assert (bot.archived, bot.score) == (1, 1.0)

    record = json.loads(next((tmp_path / "records").glob("*.json")).read_text(encoding="utf-8"))
    assert record["source"] == "lichess"
    assert record["result"] == "1-0"
    assert record["headers"]["Black"] == "Lichess AI Stufe 3"
    assert record["headers"]["Link"].endswith("/abcd1234")
    assert len(record["moves"]) == 7
    assert len(list((tmp_path / "training").glob("*.npz"))) == 1


def test_schwarz_wartet_auf_den_ersten_zug_und_verliert_durch_aufgabe(tmp_path):
    client = FalscherClient(chess.BLACK, ["e2e4", "g1f3"], {"status": "resign", "winner": "white"})
    bot, _ = _bot(client, FesteEngine(["e7e5", "b8c6"]), tmp_path)

    assert bot.play("abcd1234") == "1-0"
    assert client.gesendet == ["e7e5", "b8c6"]
    assert (bot.archived, bot.score) == (1, 0.0)


def test_archiv_ist_als_training_lesbar(tmp_path):
    client = FalscherClient(chess.WHITE, ["e7e5", "b8c6", "g8f6"], {"status": "mate", "winner": "white"})
    bot, _ = _bot(client, FesteEngine(["e2e4", "d1h5", "f1c4", "h5f7"]), tmp_path)
    bot.play("abcd1234")

    geladen = load_training_data(tmp_path)
    X, targets = geladen[0], geladen[1]
    assert len(X) == len(targets) == 7
    # Weiss gewinnt: aus Sicht der Zugpartei wechseln die Vorzeichen.
    assert targets[0] > 0 > targets[1]


def test_abgebrochene_partie_wird_nicht_archiviert(tmp_path):
    client = FalscherClient(chess.WHITE, [], {"status": "aborted"})
    bot, _ = _bot(client, FesteEngine(["e2e4"]), tmp_path)

    assert bot.play("abcd1234") is None
    assert bot.archived == 0
    assert not (tmp_path / "records").exists()


@pytest.mark.parametrize("state, erwartet", [
    ({"status": "mate", "winner": "black"}, "0-1"),
    ({"status": "outoftime", "winner": "white"}, "1-0"),
    ({"status": "outoftime"}, "1/2-1/2"),
    ({"status": "draw"}, "1/2-1/2"),
    ({"status": "stalemate"}, "1/2-1/2"),
    ({"status": "aborted"}, None),
    ({"status": "noStart", "winner": "white"}, None),
    ({"status": "started"}, None),
])
def test_ergebnis_aus_status(state, erwartet):
    assert result_of(state) == erwartet


def _herausforderung(**aenderungen):
    challenge = {
        "id": "c1", "variant": {"key": "standard"}, "rated": False,
        "timeControl": {"type": "clock", "limit": 300, "increment": 3},
        "challenger": {"id": "anderer", "name": "Anderer"},
    }
    challenge.update(aenderungen)
    return challenge


@pytest.mark.parametrize("aenderungen, grund", [
    ({}, None),
    ({"variant": {"key": "chess960"}}, "standard"),
    ({"rated": True}, "casual"),
    ({"timeControl": {"type": "correspondence"}}, "timeControl"),
    ({"timeControl": {"type": "clock", "limit": 60, "increment": 0}}, "tooFast"),
    ({"timeControl": {"type": "clock", "limit": 60, "increment": 3}}, None),
])
def test_welche_herausforderungen_angenommen_werden(tmp_path, aenderungen, grund):
    client = FalscherClient(chess.WHITE, [], {"status": "aborted"})
    bot, _ = _bot(client, FesteEngine([]), tmp_path)

    bot.on_challenge(_herausforderung(**aenderungen))
    if grund is None:
        assert client.angenommen == ["c1"]
    else:
        assert client.abgelehnt == [("c1", grund)]


def test_waehrend_einer_partie_wird_vertroestet_und_gewertet_nur_auf_wunsch(tmp_path):
    client = FalscherClient(chess.WHITE, [], {"status": "aborted"})
    bot, _ = _bot(client, FesteEngine([]), tmp_path, rated=True)
    bot.on_challenge(_herausforderung(rated=True))
    assert client.angenommen == ["c1"]

    bot.busy.set()
    bot.on_challenge(_herausforderung(id="c2"))
    assert client.abgelehnt == [("c2", "later")]


def test_eigene_herausforderung_wird_ignoriert(tmp_path):
    client = FalscherClient(chess.WHITE, [], {"status": "aborted"})
    bot, _ = _bot(client, FesteEngine([]), tmp_path)
    bot.on_challenge(_herausforderung(challenger={"id": "meinbot"}))
    assert client.angenommen == [] and client.abgelehnt == []


def test_sammellauf_fordert_heraus_bis_die_partien_gespielt_sind(tmp_path):
    client = FalscherClient(chess.WHITE, ["e7e5", "b8c6", "g8f6"], {"status": "mate", "winner": "white"})

    class Wiederholt(FesteEngine):
        def choose(self, board, seconds):
            return chess.Move.from_uci(["e2e4", "d1h5", "f1c4", "h5f7"][len(board.move_stack) // 2]), "fest"

    def game(game_id, original=client.game):
        client.gesendet.clear()
        yield from original(game_id)

    client.game = game
    bot, protokoll = _bot(client, Wiederholt([]), tmp_path)
    bot.run("ai:3", games=2, control=Zeitkontrolle(300, 3))

    assert bot.finished == 2
    assert client.gefordert == [("ai", 3, 300, 3)] * 2
    # Zweimal dieselbe Partie: das Archiv kennt sie nur einmal.
    assert len(list((tmp_path / "records").glob("*.json"))) == 1
    assert protokoll[-1].startswith("Fertig")


def test_ohne_bot_titel_wird_nicht_gespielt(tmp_path):
    client = FalscherClient(chess.WHITE, [], {"status": "aborted"}, title=None)
    bot, _ = _bot(client, FesteEngine([]), tmp_path)
    with pytest.raises(SystemExit):
        bot.run()


def test_zeitbudget():
    # Viel Zeit: Vierzigstel der Restzeit plus Inkrement-Anteil.
    assert think_time(300_000, 3_000) == pytest.approx(298 / 40 + 2.4)
    # Fast keine Zeit: nie mehr als ein Viertel des Rests, nie unter dem Minimum.
    assert think_time(3_000, 0) == pytest.approx(0.15)
    assert think_time(500, 0) == pytest.approx(0.15)
    assert think_time(6_000, 5_000) == pytest.approx(1.0)
    assert think_time(10_000_000, 60_000) == 15.0


def test_stellung_und_pgn_aus_startfen():
    fen = "8/8/8/8/8/4k3/8/R3K3 w Q - 0 1"
    assert board_from(fen, "a1a3").piece_at(chess.A3).symbol() == "R"
    full = {"initialFen": fen, "white": {"name": "A"}, "black": {"name": "B"}, "createdAt": 1764800000000}
    pgn = build_pgn("xy", full, "a1a3", "1/2-1/2", "draw")
    assert f'[FEN "{fen}"]' in pgn and "Ra3+" in pgn


def test_token_aus_umgebung_vor_datei(tmp_path, monkeypatch):
    datei = tmp_path / "lichess_token.txt"
    datei.write_text("aus-datei\n", encoding="utf-8")
    monkeypatch.setattr(lichess_bot, "TOKEN_FILE", datei)
    monkeypatch.delenv("LICHESS_BOT_TOKEN", raising=False)
    assert lichess_bot.read_token() == "aus-datei"
    monkeypatch.setenv("LICHESS_BOT_TOKEN", "aus-umgebung")
    assert lichess_bot.read_token() == "aus-umgebung"


def test_engine_spielt_matt_in_eins_sofort_und_sonst_einen_legalen_zug():
    engine = lichess_bot.Engine()
    matt = chess.Board("r1bqkbnr/pppp1ppp/2n5/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4")
    assert engine.choose(matt, 5.0) == (chess.Move.from_uci("h5f7"), "matt")
    board = chess.Board()
    move, _ = engine.choose(board, 0.2)
    assert move in board.legal_moves
