"""
Vorausrechnen: Alpha-Beta-Suche über die gelernte Bewertung.

Bis v3 schaut die Engine genau einen Halbzug voraus: eigenen Zug ausführen,
Folgestellung bewerten, den besten nehmen (engine.value_move). Was der Gegner
darauf antwortet, sieht sie nicht. Eine Springergabel, die erst nach dem
Ausweichen des Königs eine Figur gewinnt, bleibt so unsichtbar.

Diese Suche rechnet mehrere Halbzüge tief. Die Bewertung an den Blättern ist
dieselbe wie bisher, nämlich V(s) bzw. V(s) + Φ(s) bei Modellen mit Shaping
(engine.evaluate_children). Neu ist nur, wie weit vorausgeschaut wird.

Negamax mit Diskont
-------------------
Wie im Training gilt jeder Wert aus Sicht der Partei, die am Zug ist. Der Wert
eines Zuges ist

    Ende der Partie:   der terminale Reward (+1 Matt, 0 Remis)
    sonst:             -gamma * W(s')

und W(s) ist das Maximum über alle Züge. Mit Tiefe 1 ist das exakt die Formel
von score_moves(); die Suche ist also deren Verallgemeinerung, keine zweite
Bewertungslogik. gamma < 1 sorgt dafür, dass ein schnelles Matt mehr zählt als
ein langsames.

Alpha-Beta
----------
Ein Zug muss nicht fertig gerechnet werden, sobald feststeht, dass er schlechter
ist als ein bereits gefundener. Das spart je nach Zugsortierung den grössten Teil
der Arbeit, ohne das Ergebnis zu verändern. Damit es greift, werden die Züge in
jedem Knoten nach ihrer Ein-Zug-Bewertung sortiert — die starken zuerst.

Ruhesuche (Quiescence)
----------------------
Eine Suche mit fester Tiefe hat einen blinden Fleck, den Horizonteffekt: Endet
die Rechnung mitten in einem Schlagabtausch, wird eine Stellung bewertet, in der
gerade eine Figur hängt. Deshalb rechnet die Suche an den Blättern weiter, aber
nur noch Schlagzüge (und Umwandlungen zur Dame), die nach der statischen
Abtauschbewertung kein Material verschenken. Die Partei am Zug darf jederzeit
aufhören ("stand pat"), wenn kein Schlagzug ihre Lage verbessert.

Beispiel Springergabel Sc7+: Mit Tiefe 2 sieht die Suche Sc7+ und das Ausweichen
des Königs. In der Stellung danach hängt der Turm; das erfasst schon die
Abtauschbewertung in Φ, und die Ruhesuche prüft Sxa8 nach. Mit einem Halbzug
Vorausschau bleibt die Gabel dagegen unsichtbar, weil der König noch im Weg
steht.

Bekannte Vereinfachung: Auch im Schach darf die Ruhesuche stehen bleiben, statt
alle Ausweichzüge zu prüfen. Das hält sie klein; ein Matt am Horizont kann ihr
dadurch entgehen. Φ enthält ohnehin einen Abzug für das Stehen im Schach.

Hauptvariante
-------------
Die Suche liefert neben dem Zug die erwartete Zugfolge (principal variation).
Sie endet in der Stellung, deren Bewertung den Suchwert bestimmt hat:

    Suchwert = (-gamma)^k * Gesamtbewertung(Blatt),   k = Länge der Variante

Genau diese Blattstellung trainiert TD-Leaf (tdleaf.py), und die Oberfläche
zeigt die Variante als "die Engine rechnet mit ..." an.

Korrekturen ab v6 (SearchOptions)
---------------------------------
Eine Diagnose von v5 gegen sehr schwache Gegner deckte zwei Fehler auf, die
nichts mit dem Training zu tun haben:

1. Deckel. V liegt in [-1, 1], Φ in [-0.5, 0.5]; die Gesamtbewertung einer
   laufenden Stellung kann also bis 1.5 steigen — über den Wert eines Matts
   (1.0). Bei grossem Vorsprung war "weiter haushoch vorne" damit mehr wert als
   das Matt selbst: In den nicht gewonnenen Partien stand 871-mal ein Matt in
   1 auf dem Brett, gespielt wurde es 7-mal. Mit 'cap' wird die Gesamtbewertung
   zu cap · tanh(x / cap) gestaucht. Das ist streng monoton, die Reihenfolge
   laufender Stellungen bleibt also gleich; nur ein Matt gewinnt jetzt immer.

2. Wiederholung. Die Suche kannte keine Stellungswiederholung und lief auch
   mit einer Dame mehr in die dreifache Wiederholung. Mit 'repetition_draw'
   gilt ein Zug, der eine schon dagewesene Stellung wiederholt, als Remis
   (exakt 0) — wie in üblichen Schachprogrammen schon bei der ersten
   Wiederholung. Wer vorne steht, meidet sie; wer hinten steht, sucht sie.
   Das wirkt nur, wenn das Brett seine Zugfolge kennt (/partie, Training,
   Prüfstand), nicht bei einer nackten FEN.

Beides ist je Version im Manifest eingeschaltet (registry.py). Ohne Optionen
rechnet die Suche bitgenau wie bei v1 bis v5.

Schach in der Ruhesuche ab v12 (SearchOptions.ruhe_schach)
---------------------------------------------------------
Die Vereinfachung von oben ("auch im Schach darf die Ruhesuche stehen bleiben")
fällt mit diesem Schalter weg. Steht die Zugpartei in der Ruhesuche im Schach,
gibt es kein Stehenbleiben: Sie muss einen ihrer legalen Züge spielen, und
zwar alle werden geprüft, nicht nur Schlagzüge. Ein Matt direkt hinter dem
Horizont wird so gesehen (kein Ausweichzug heisst Matt, das meldet schon die
Bewertung der Kinder), und eine Stellung im Schach wird nicht mehr statisch
bewertet, obwohl sie alles andere als ruhig ist. Die Verlängerung zählt gegen
dieselbe Grenze QUIESCENCE_PLIES; ist sie erreicht, bleibt es beim alten
Verhalten.

Eine Folge für die Abkürzung "Ein-Zug-Bewertung nicht besser als alpha, also
abbrechen": Sie stimmt nur, solange der Gegner stehen bleiben darf. Nach einem
Schachgebot darf er das nicht mehr; solche Züge werden deshalb immer
ausgerechnet.

Schnelle Suche ab v11 (SearchOptions.schnell)
---------------------------------------------
Für mehr Tiefe gibt es eine zweite Suche mit Transpositionstabelle, iterativer
Vertiefung, Zugsortierung ohne Vorab-Bewertung und Reduktionen (suche2.py).
Sie bewertet Stellungen genau wie diese hier, rechnet aber deutlich weniger
davon. Eingeschaltet wird sie je Version ("schnelle_suche" im Manifest); ohne
den Schalter bleibt alles wie oben.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import chess
import numpy as np

from .engine import evaluate_children
from .shaping import loses_material
from .valuenet import ValueNet

# Wie viele Halbzüge die Ruhesuche höchstens an ein Blatt anhängt. Längere
# Schlagfolgen sind selten; die Grenze verhindert, dass eine wilde Stellung die
# Rechenzeit sprengt.
QUIESCENCE_PLIES = 6

INF = float("inf")

_PROMOTION_RANKS = {chess.WHITE: chess.BB_RANK_7, chess.BLACK: chess.BB_RANK_2}


@dataclass(frozen=True)
class SearchOptions:
    """Korrekturen ab v6, siehe oben. Unveränderlich, damit sie sich an Prozesse schicken lassen."""
    cap: float | None = None           # Gesamtbewertung unter diesen Wert stauchen
    repetition_draw: bool = False      # Wiederholung gilt als Remis
    schnell: bool = False              # schnelle Suche aus suche2.py (ab v11)
    volle_variante: bool = False       # schnelle Suche: Hauptvariante bis zum Blatt, für TD-Leaf
    ruhe_schach: bool = False          # Ruhesuche: im Schach alle Ausweichzüge statt Stehenbleiben (ab v12)

    def squash(self, totals: np.ndarray) -> np.ndarray:
        """Gesamtbewertung laufender Stellungen, gestaucht auf (-cap, cap)."""
        if self.cap is None:
            return totals
        return (self.cap * np.tanh(totals.astype(np.float64) / self.cap)).astype(np.float32)

    def unsquash(self, value: float) -> float:
        """Umkehrung von squash() für die Lernziele. Werte am Deckel werden knapp darunter gehalten."""
        if self.cap is None:
            return value
        return self.cap * float(np.arctanh(np.clip(value / self.cap, -0.999, 0.999)))


CLASSIC = SearchOptions()


@dataclass
class SearchResult:
    move: chess.Move | None                     # bester Zug, None ohne legale Züge
    value: float                                # Suchwert aus Sicht der Zugpartei
    pv: list[chess.Move] = field(default_factory=list)   # Hauptvariante, beginnt mit move
    leaves: int = 0                             # bewertete Stellungen, Mass für den Aufwand


def search(
    board: chess.Board,
    net: ValueNet,
    depth: int,
    gamma: float = 0.99,
    quiescence_plies: int = QUIESCENCE_PLIES,
    options: SearchOptions = CLASSIC,
    cache=None,
) -> SearchResult:
    """
    Besten Zug mit 'depth' Halbzügen Vorausschau bestimmen.

    'cache' (suche2.Bewertungscache) wirkt nur mit der schnellen Suche: Die
    Bewertungen bleiben über mehrere Aufrufe mit demselben Netz erhalten.

    Das Brett wird während der Suche verändert, ist danach aber wieder im
    Ausgangszustand. Bei gleich guten Zügen gewinnt derjenige, der in der
    Sortierung zuerst kommt — die Suche ist damit deterministisch.
    """
    if depth < 1:
        raise ValueError("Die Suchtiefe muss mindestens 1 sein.")
    if options.schnell:
        from .suche2 import schnellsuche   # hier importiert: suche2 baut auf diesem Modul auf

        return schnellsuche(board, net, depth, gamma, quiescence_plies, options, cache=cache)
    if not any(board.legal_moves):
        return SearchResult(None, 0.0)
    searcher = _Searcher(net, gamma, quiescence_plies, options)
    value, line = searcher.negamax(board, depth, -INF, INF)
    return SearchResult(line[0], value, line, searcher.leaves)


class _Searcher:
    def __init__(self, net: ValueNet, gamma: float, quiescence_plies: int, options: SearchOptions = CLASSIC):
        self.net = net
        self.gamma = gamma
        self.quiescence_plies = quiescence_plies
        self.options = options
        self.leaves = 0
        self.killers: dict[int, chess.Move] = {}   # Halbzug ab Wurzel -> letzter Widerlegungszug

    def _children(self, board: chess.Board, moves: list[chess.Move]):
        """
        Ein-Zug-Bewertung aller Züge (wie score_moves) und die Gesamtbewertung
        der Folgestellung, die die Ruhesuche als Ausgangswert braucht. None
        heisst: Der Zug beendet die Partie, sein Wert ist exakt.
        """
        outcomes, open_indices, totals = evaluate_children(board, self.net, moves)
        self.leaves += len(moves)
        if self.options.repetition_draw and open_indices:
            keep = []
            for position, index in enumerate(open_indices):
                if not board.is_irreversible(moves[index]):   # Schlag- und Bauernzüge wiederholen nie
                    board.push(moves[index])
                    repeated = board.is_repetition(2)
                    board.pop()
                    if repeated:
                        outcomes[index] = 0.0
                        continue
                keep.append(position)
            open_indices = [open_indices[position] for position in keep]
            totals = totals[keep]
        totals = self.options.squash(totals)
        scores = np.zeros(len(moves), dtype=np.float32)
        child_totals: list[float | None] = [None] * len(moves)
        for index, outcome in enumerate(outcomes):
            if outcome is not None:
                scores[index] = outcome
        if open_indices:
            scores[open_indices] = -self.gamma * totals
            for position, index in enumerate(open_indices):
                child_totals[index] = float(totals[position])
        # Stabil sortieren: Bei Gleichstand bleibt die Reihenfolge von
        # python-chess erhalten, wie bei value_move().
        order = np.argsort(-scores, kind="stable")
        return scores, child_totals, order

    def negamax(self, board: chess.Board, depth: int, alpha: float, beta: float, ply: int = 0):
        """
        Wert und Hauptvariante einer laufenden Stellung, aus Sicht der Zugpartei.

        Liegt der Wert ausserhalb des Fensters (alpha, beta), ist das Ergebnis
        nur eine Schranke — für die Entscheidung im Elternknoten reicht das.
        """
        best_value, best_line = -INF, []
        tried = None

        # Killer-Heuristik, nur im letzten Halbzug vor den Blättern: Gemessen
        # schneidet dort in über 90 Prozent der Knoten schon der erste
        # Antwortzug ab, und oft ist es derselbe, der eben einen Nachbarzug
        # widerlegt hat. Dann genügt es, diesen einen Zug zu bewerten, statt
        # alle rund 30. Am Ergebnis ändert das nichts, nur an der Arbeit.
        killer = self.killers.get(ply) if depth == 1 else None
        if killer is not None and board.is_legal(killer):
            tried = killer
            scores, totals, _ = self._children(board, [killer])
            best_value, best_line = self._frontier_value(
                board, killer, float(scores[0]), totals[0], alpha, beta
            )
            if best_value >= beta:
                return best_value, best_line
            alpha = max(alpha, best_value)

        moves = [move for move in board.legal_moves if move != tried]
        scores, totals, order = self._children(board, moves)

        for index in order:
            move, static = moves[index], float(scores[index])
            if totals[index] is None:
                value, line = static, [move]
            elif depth == 1:
                # Mehr als die Ein-Zug-Bewertung kann dieser Zug nicht wert sein:
                # Die Ruhesuche kann die Lage des Gegners nur verbessern. Ist
                # also schon die Ein-Zug-Bewertung nicht besser als alpha, gilt
                # das für alle folgenden Züge auch, denn sie sind absteigend
                # sortiert.
                if static <= alpha:
                    if static > best_value:
                        best_value, best_line = static, [move]
                    break
                value, line = self._frontier_value(board, move, static, totals[index], alpha, beta)
            else:
                board.push(move)
                reply, reply_line = self.negamax(
                    board, depth - 1, -beta / self.gamma, -alpha / self.gamma, ply + 1
                )
                board.pop()
                value, line = -self.gamma * reply, [move] + reply_line

            if value > best_value:
                best_value, best_line = value, line
            if best_value >= beta:
                self.killers[ply] = move
                break
            alpha = max(alpha, best_value)
        return best_value, best_line

    def _frontier_value(self, board, move, static: float, total: float | None, alpha: float, beta: float):
        """Wert eines Zuges im letzten Halbzug: Ein-Zug-Bewertung plus Ruhesuche."""
        if total is None or static <= alpha:
            return static, [move]
        board.push(move)
        reply, reply_line = self.quiesce(
            board, total, -beta / self.gamma, -alpha / self.gamma, self.quiescence_plies
        )
        board.pop()
        # Ohne Schlagfolge bleibt es exakt beim Wert von score_moves().
        value = static if not reply_line else -self.gamma * reply
        return value, [move] + reply_line

    def quiesce(self, board: chess.Board, stand_pat: float, alpha: float, beta: float, plies: int):
        """
        Ruhesuche: nur noch lohnende Schlagzüge, bis die Stellung ruhig ist.

        'stand_pat' ist die Gesamtbewertung der Stellung selbst, also der Wert,
        wenn die Zugpartei auf weitere Schlagzüge verzichtet.
        """
        if self.options.ruhe_schach and plies > 0:
            return self._quiesce_mit_schach(board, stand_pat, alpha, beta, plies)
        best_value, best_line = stand_pat, []
        if plies == 0 or best_value >= beta:
            return best_value, best_line
        alpha = max(alpha, best_value)

        moves = [move for move in self._tactical_moves(board) if not loses_material(board, move)]
        if not moves:
            return best_value, best_line
        scores, totals, order = self._children(board, moves)

        for index in order:
            move, static = moves[index], float(scores[index])
            if static <= alpha:
                break
            if totals[index] is None:
                value, line = static, [move]
            else:
                board.push(move)
                reply, reply_line = self.quiesce(
                    board, totals[index], -beta / self.gamma, -alpha / self.gamma, plies - 1
                )
                board.pop()
                value = static if not reply_line else -self.gamma * reply
                line = [move] + reply_line
            if value > best_value:
                best_value, best_line = value, line
            if best_value >= beta:
                break
            alpha = max(alpha, best_value)
        return best_value, best_line

    def _quiesce_mit_schach(self, board: chess.Board, stand_pat: float, alpha: float, beta: float, plies: int):
        """
        Ruhesuche mit SearchOptions.ruhe_schach: wie quiesce(), aber im Schach
        ohne Stehenbleiben und mit allen Ausweichzügen. Züge, die Schach bieten,
        entgehen der Abkürzung über die Ein-Zug-Bewertung.
        """
        im_schach = board.is_check()
        if im_schach:
            best_value, best_line = -INF, []
            moves = list(board.legal_moves)
        else:
            best_value, best_line = stand_pat, []
            if best_value >= beta:
                return best_value, best_line
            alpha = max(alpha, best_value)
            moves = [move for move in self._tactical_moves(board) if not loses_material(board, move)]
        if not moves:
            return best_value, best_line
        scores, totals, order = self._children(board, moves)

        for index in order:
            move, static = moves[index], float(scores[index])
            if totals[index] is None:
                value, line = static, [move]
            elif static <= alpha and not board.gives_check(move):
                # Der Gegner darf stehen bleiben, mehr als 'static' ist der Zug nicht wert.
                if static > best_value:
                    best_value, best_line = static, [move]
                continue
            else:
                board.push(move)
                reply, reply_line = self.quiesce(
                    board, totals[index], -beta / self.gamma, -alpha / self.gamma, plies - 1
                )
                board.pop()
                value = static if not reply_line else -self.gamma * reply
                line = [move] + reply_line
            if value > best_value:
                best_value, best_line = value, line
            if best_value >= beta:
                break
            alpha = max(alpha, best_value)
        return best_value, best_line

    @staticmethod
    def _tactical_moves(board: chess.Board):
        """Schlagzüge und Umwandlungen; Unterverwandlungen bleiben draussen."""
        for move in board.generate_legal_captures():
            if move.promotion in (None, chess.QUEEN):
                yield move
        pawns = board.pawns & board.occupied_co[board.turn] & _PROMOTION_RANKS[board.turn]
        if pawns:
            for move in board.generate_legal_moves(pawns, ~board.occupied):
                if move.promotion == chess.QUEEN:
                    yield move


def leaf_of(board: chess.Board, line: list[chess.Move]) -> chess.Board:
    """Stellung am Ende einer Variante, als Kopie."""
    leaf = board.copy(stack=True)
    for move in line:
        leaf.push(move)
    return leaf
