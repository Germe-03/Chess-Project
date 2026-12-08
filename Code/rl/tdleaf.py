"""
TD-Leaf(λ): Lernen mit Vorausrechnen.

Bis v3 lernt das Netz mit TD(λ) aus Ein-Zug-Werten: Für jede Stellung s_t der
Partie wird V(s_t) an den λ-Return herangezogen (train.play_episode). Spielt die
Engine aber mit Suche, ist das nicht mehr ganz passend — sie bewertet dann gar
nicht s_t, sondern die Stellungen am Ende ihrer Varianten, meist ruhige
Stellungen nach einem Schlagabtausch. Genau dort sollte das Netz gut sein.

TD-Leaf (Baxter, Tridgell & Weaver 1998, Schachprogramm KnightCap) zieht deshalb
nicht V(s_t) nach, sondern V(Blatt_t): die Stellung am Ende der Hauptvariante,
deren Bewertung den Suchwert W_t bestimmt hat (siehe search.py):

    W_t = (-gamma)^k * Gesamtbewertung(Blatt_t),   k = Länge der Variante

Ablauf einer Episode
--------------------
1. Zufallseröffnung wie bisher (positions.py).
2. In jeder Stellung s_t rechnet die Suche mit Tiefe d: Suchwert W_t,
   Hauptvariante, Blatt_t.
3. Gezogen wird der beste Zug, mit Wahrscheinlichkeit epsilon ein zufälliger.
4. Ein-Schritt-Ziel wie bisher, nur mit Suchwerten statt Ein-Zug-Werten:

       Ziel_t = r                    wenn der Zug die Partie beendet
       Ziel_t = -gamma * W_(t+1)     sonst

   Wird die Partie am Zuglimit abgebrochen, liefert eine letzte Suche W_T —
   abgebrochen ist nicht beendet (truncated vs. terminated).
5. λ-Return mit derselben Rekursion wie in train.py:

       G_t = (1 - λ) * Ziel_t  -  gamma * λ * G_(t+1)

6. Das Ziel für das Blatt ergibt sich durch Zurückrechnen über den Faktor:

       Gesamtbewertung(Blatt_t) soll G_t / (-gamma)^k  werden
       V(Blatt_t)               soll G_t / (-gamma)^k - Φ(Blatt_t)  werden

   Endet die Hauptvariante in einem Matt oder Remis, ist der Suchwert exakt;
   dann gibt es nichts zu lernen, und das Blatt fällt aus dem Batch. Sein
   Wert fliesst trotzdem über die λ-Returns in die anderen Ziele ein.

Mit Tiefe 1 und ohne Ruhesuche wäre Blatt_t die Stellung nach dem gewählten
Zug. Für Tiefe 1 bleibt das Training aber bewusst beim bisherigen Verfahren in
train.py — so lassen sich v1 bis v3 jederzeit genau nachvollziehen.

Mit den Korrekturen ab v6 (search.SearchOptions)
------------------------------------------------
Mit Deckel bewertet die Suche ein Blatt mit cap · tanh(V + Φ). Das Lernziel
für V wird deshalb zuerst zurückgestaucht:

    V(Blatt_t) soll  unsquash(G_t / (-gamma)^k) - Φ(Blatt_t)  werden

Mit der Wiederholungsregel ist ein Blatt, das eine schon dagewesene Stellung
wiederholt, ein exaktes Remis — es fällt wie Matt und Patt aus dem Batch.

Mit der schnellen Suche (ab Dezember 2026)
------------------------------------------
Mit SearchOptions(schnell=True, volle_variante=True) rechnet das Training mit
suche2.py und kommt damit auf 3 bis 4 Halbzüge. 'volle_variante' ist Pflicht:
Ohne sie endet die Variante an einem Tabellentreffer, und das Blatt wäre nicht
die Stellung, deren Bewertung den Suchwert bestimmt hat.
"""
from __future__ import annotations

import chess
import numpy as np

from .engine import terminal_value
from .features import FEATURE_SIZE, board_to_features
from .positions import sample_start
from .search import CLASSIC, QUIESCENCE_PLIES, SearchOptions, leaf_of, search
from .shaping import potential_open
from .theorie import Theorie
from .valuenet import ValueNet


def play_episode_tdleaf(*args, options: SearchOptions = CLASSIC, **kwargs):
    """
    Eine Self-Play-Partie mit Suche. Rückgabe wie train.play_episode:
    Merkmale der Blätter, Lernziele für V an diesen Blättern, Ausgang, Halbzüge.
    Parameter wie play_episode_tdleaf_roh().
    """
    roh, result, plies = play_episode_tdleaf_roh(*args, options=options, **kwargs)
    if not len(roh["X"]):
        return roh["X"], np.zeros(0, dtype=np.float32), result, plies
    leaf_targets = np.array(
        [options.unsquash(g / factor) - phi for g, factor, phi in zip(roh["td64"], roh["faktor64"], roh["phi64"])],
        dtype=np.float32,
    )
    # V liegt wegen tanh in [-1, 1]. Durch das Zurückrechnen über (-gamma)^k
    # kann ein Ziel knapp darüber liegen; das Netz könnte es nie erreichen.
    np.clip(leaf_targets, -1.0, 1.0, out=leaf_targets)
    return roh["X"], leaf_targets, result, plies


def _leer(result: str, plies: int):
    leer = np.zeros(0, dtype=np.float32)
    roh = {"X": np.zeros((0, FEATURE_SIZE), dtype=np.float32), "phi": leer, "faktor": leer, "td": leer,
           "mc": leer, "td64": [], "faktor64": [], "phi64": []}
    return roh, result, plies


def lambda_returns(
    search_values: list[float],
    outcomes: list[float | None],
    zufall: list[bool],
    schluss_wert: float | None,
    gamma: float,
    td_lambda: float,
    schnitt: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """
    λ-Returns einer Partie aus ihren Suchwerten (Schritte 4 und 5 oben), je
    Halbzug: (Return mit λ, Return mit λ = 1). 'outcomes' ist None, solange
    die Partie weitergeht; 'schluss_wert' ist der Suchwert W_T nach dem letzten
    Zug und nur nötig, wenn die Partie am Zuglimit abgebrochen wurde.
    'zufall' und 'schnitt' wie in play_episode_tdleaf_roh().

    Eigene Funktion, damit das Training auf gespeicherten Partien der
    Rust-Engine (lernen.py) dieselbe Rechnung benutzt.
    """
    following = list(search_values[1:])
    if outcomes[-1] is None:
        following.append(schluss_wert)

    targets = np.array(
        [
            outcome if outcome is not None else -gamma * following[t]
            for t, outcome in enumerate(outcomes)
        ],
        dtype=np.float64,
    )
    returns = targets.copy()
    for t in range(len(returns) - 2, -1, -1):
        returns[t] = (1.0 - td_lambda) * targets[t] - gamma * td_lambda * returns[t + 1]
    monte_carlo = targets.copy()
    for t in range(len(monte_carlo) - 2, -1, -1):
        monte_carlo[t] = -gamma * monte_carlo[t + 1]

    if schnitt and any(zufall):
        # Am Zufallszug enden beide Returns am eigenen Suchwert W_t.
        returns[-1] = monte_carlo[-1] = search_values[-1] if zufall[-1] else targets[-1]
        for t in range(len(returns) - 2, -1, -1):
            if zufall[t]:
                returns[t] = monte_carlo[t] = search_values[t]
            else:
                returns[t] = (1.0 - td_lambda) * targets[t] - gamma * td_lambda * returns[t + 1]
                monte_carlo[t] = -gamma * monte_carlo[t + 1]
    return returns, monte_carlo


def play_episode_tdleaf_roh(
    net: ValueNet,
    rng,
    gamma: float,
    epsilon: float,
    max_plies: int,
    td_lambda: float,
    depth: int,
    quiescence_plies: int = QUIESCENCE_PLIES,
    start: chess.Board | None = None,
    options: SearchOptions = CLASSIC,
    theorie: Theorie | None = None,
    buch_anteil: float = 0.0,
    endspiel: bool = False,
    schnitt: bool = False,
    start_stellungen: list[str] | None = None,
    start_anteil: float = 0.0,
):
    """
    Eine Self-Play-Partie mit Suche, als Rohdaten für den Replay-Puffer
    (replay.py). Rückgabe: (roh, Ausgang, Halbzüge); roh enthält je Blatt die
    Merkmale X, Φ, den Faktor (-gamma)^k, den λ-Return td und den Return mit
    λ = 1 (mc, der diskontierte Partieausgang).

    'schnitt': Nach einem Zufallszug (epsilon) sagt die weitere Partie nichts
    mehr über die Stellungen davor; die Returns enden dort am eigenen Suchwert,
    und das Blatt dieses Halbzugs fällt weg (sein TD-Fehler wäre null). Ohne
    'schnitt' wird wie bis v9 auch über Zufallszüge hinweg gelernt.

    'start_stellungen' (FEN) mit 'start_anteil': Anteil der Partien, die in
    einer dieser Stellungen beginnen statt in einer Zufallseröffnung
    (Curriculum aus dem Prüfstand, siehe curriculum.py).

    'start' ersetzt die Zufallseröffnung, etwa für Tests mit fester Stellung.

    Schachtheorie (Runde 3): 'buch_anteil' ist der Anteil der Partien, die in
    einer Stellung aus dem Eröffnungsbuch starten. Mit 'endspiel' endet die
    Partie, sobald die Endspieltabellen die Stellung kennen (result "tabelle");
    der Ausgang laut Tabelle ersetzt dann die Suche als exaktes Ziel.
    """
    if options.schnell and not options.volle_variante:
        raise ValueError("TD-Leaf mit der schnellen Suche braucht SearchOptions.volle_variante.")
    if start is not None:
        board = start.copy()
    else:
        board = sample_start("full", rng, buch_anteil=buch_anteil, theorie=theorie,
                             stellungen=start_stellungen, stellungen_anteil=start_anteil)
    zufall: list[bool] = []                  # war der gespielte Zug ein Zufallszug?
    search_values: list[float] = []          # W_t
    outcomes: list[float | None] = []        # Reward, falls der Zug die Partie beendet
    leaves: list[tuple[int, np.ndarray, float, float]] = []   # (t, Merkmale, Φ, Faktor)
    result, plies = "truncated", 0
    # Mit der schnellen Suche wird jede Stellung der Partie nur einmal bewertet.
    mit_cache: dict = {}
    if options.schnell:
        from .suche2 import Bewertungscache

        mit_cache = {"cache": Bewertungscache()}

    while plies < max_plies:
        found = search(board, net, depth, gamma, quiescence_plies, options, **mit_cache)
        if found.move is None:
            break
        leaf = leaf_of(board, found.pv)
        exact = terminal_value(leaf) is not None or (options.repetition_draw and leaf.is_repetition(2))
        if not exact:
            phi = potential_open(leaf) if net.shaped else 0.0
            leaves.append((plies, board_to_features(leaf), phi, (-gamma) ** len(found.pv)))
        search_values.append(found.value)

        if rng.random() < epsilon:
            moves = list(board.legal_moves)
            move = moves[int(rng.integers(len(moves)))]
            zufall.append(move != found.move)
        else:
            move = found.move
            zufall.append(False)
        board.push(move)
        plies += 1

        outcome = terminal_value(board)
        outcomes.append(outcome)
        if outcome is not None:
            result = "mate" if outcome == 1.0 else "draw"
            break
        if endspiel and theorie is not None:
            wert = theorie.endspiel_wert(board)
            if wert is not None:
                # wert gilt für die Seite, die jetzt am Zug ist; belohnt wird, wer gezogen hat.
                outcomes[-1] = -wert
                result = "tabelle"
                break

    if not search_values:
        return _leer(result, plies)

    # W_(t+1) für den letzten Schritt: Bei einem Abbruch am Zuglimit geht die
    # Partie eigentlich weiter, also wird mit einer letzten Suche gebootstrappt.
    schluss_wert = None
    if outcomes[-1] is None:
        schluss_wert = search(board, net, depth, gamma, quiescence_plies, options, **mit_cache).value
    returns, monte_carlo = lambda_returns(search_values, outcomes, zufall, schluss_wert, gamma, td_lambda, schnitt)
    if schnitt and any(zufall):
        leaves = [leaf for leaf in leaves if not zufall[leaf[0]]]

    if not leaves:
        return _leer(result, plies)

    roh = {
        "X": np.stack([features for _, features, _, _ in leaves]),
        "phi": np.array([phi for _, _, phi, _ in leaves], dtype=np.float32),
        "faktor": np.array([factor for _, _, _, factor in leaves], dtype=np.float32),
        "td": np.array([returns[t] for t, _, _, _ in leaves], dtype=np.float32),
        "mc": np.array([monte_carlo[t] for t, _, _, _ in leaves], dtype=np.float32),
        # In voller Genauigkeit für play_episode_tdleaf(), damit dessen Ziele bitgenau bleiben.
        "td64": [returns[t] for t, _, _, _ in leaves],
        "faktor64": [factor for _, _, _, factor in leaves],
        "phi64": [phi for _, _, phi, _ in leaves],
    }
    return roh, result, plies
