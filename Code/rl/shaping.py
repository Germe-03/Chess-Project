"""
Φ(s): die handgeschriebene Grundbewertung für das Reward Shaping.

Warum überhaupt? In ganzen Partien gibt es nur am Schluss eine Belohnung. Bis
dahin bekommt der Agent tausende Halbzüge lang kein Signal. Φ liefert eine
Zwischenrückmeldung — aber nicht als direkte Belohnung, sondern als **Differenz**
zwischen zwei Stellungen:

    Belohnung = r_Ende  −  gamma · Φ(s')  −  Φ(s)

Das ist Potential-Based Reward Shaping (Ng, Harada & Russell 1999). Die
Eigenschaft, auf die es ankommt, ist

    V_geshaped(s) = V*(s) - Phi(s)

Weil Phi(s) für alle Züge aus derselben Stellung derselbe Wert ist, verschiebt es
die Reihenfolge der Züge nicht: Die beste Wahl bleibt die beste Wahl.

Achtung, hier lauert ein Irrtum: Das übliche Teleskop-Argument - die Phi-Terme
höben sich über eine Episode paarweise weg - gilt in der Negamax-Form NICHT.
Dort steht -gamma*Phi(s') und im nächsten Halbzug -Phi(s'); beide haben dasselbe
Vorzeichen und addieren sich. An einer echten Partie nachgerechnet summierten
sich die Belohnungen auf +17.35 statt auf null. Die Policy-Invarianz gilt
trotzdem, aber über die Gleichung oben.

Φ wird immer aus Sicht der Partei berechnet, die am Zug ist, und ist an
Endstellungen zwingend 0 — ohne das bricht die Garantie.

Vier Bausteine, alle in Bauerneinheiten:

    M  Material        Bauer 1, Springer 3, Läufer 3, Turm 5, Dame 9
    Z  Zentrum         sättigend, damit das Aufgeben der Oberhand teuer ist,
                       das Verkleinern eines schon bestehenden Vorsprungs aber
                       fast gratis
    T  Abtausch        statische Abtauschbewertung (SEE) beider Seiten, damit
                       "Läufer schlägt Turm" positiv und "Turm schlägt gedeckten
                       Bauern" negativ ist
    S  Schach          kleiner Abzug im Schach, grosser bei Doppelschach
"""
from __future__ import annotations

import math

import chess

# Figurenwerte in Bauerneinheiten. Einzige Quelle im Projekt; engine.py rechnet
# sie für die API in Centipawns um.
PIECE_VALUES = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
    chess.KING: 0,
}

INNER_4 = [chess.D4, chess.E4, chess.D5, chess.E5]
INNER_16 = [chess.square(file, rank) for rank in range(2, 6) for file in range(2, 6)]

CENTER_4_WEIGHT = 0.20
CENTER_16_WEIGHT = 0.05
CENTER_SATURATION = 0.7

OWN_THREAT_WEIGHT = 0.7
OPPONENT_THREAT_WEIGHT = 0.3

CHECK_PENALTY = 0.3
DOUBLE_CHECK_PENALTY = 1.5

SCALE = 8.0
AMPLITUDE = 0.5

# Zentrumsfelder in genau der Reihenfolge, in der sie aufsummiert werden. Die
# Reihenfolge ist nicht beliebig: Fliesskomma-Additionen sind nicht assoziativ,
# und Φ muss für die bereits trainierten Modelle bitgenau gleich bleiben.
_CENTER_SQUARES = [
    (square, weight)
    for squares, weight in ((INNER_4, CENTER_4_WEIGHT), (INNER_16, CENTER_16_WEIGHT))
    for square in squares
]


def potential(board: chess.Board) -> float:
    """Φ(s) im Bereich [-0.5, 0.5], aus Sicht der Zugpartei."""
    if board.is_game_over():
        return 0.0
    return _potential(board)


def potential_open(board: chess.Board) -> float:
    """
    Φ(s) für eine Stellung, von der der Aufrufer schon weiss, dass sie nicht
    durch Matt, Patt, Materialmangel oder die 50-Züge-Regel beendet ist.

    Liefert exakt denselben Wert wie potential(), spart aber die doppelte
    Prüfung auf Partieende: Die Zugbewertung hat sie mit terminal_value() eben
    erst gemacht, und is_game_over() erzeugt dafür noch einmal legale Züge.
    Übrig bleibt die fünffache Wiederholung, die terminal_value() nicht kennt —
    sie wird hier weiterhin geprüft, damit das Ergebnis gleich bleibt.
    """
    if board.is_fivefold_repetition():
        return 0.0
    return _potential(board)


# --------------------------------------------------------------------------- #
# Schnelle Fassung (Dezember 2026)
#
# Bei 4 Halbzügen Vorausschau steckten rund zwei Drittel der Rechenzeit in Φ,
# fast alles davon in der Angreiferabfrage: 20-mal fürs Zentrum und für jede
# gegnerische Figur einmal, im Schnitt 41-mal pro Stellung. Gespart wird an
# vier Stellen, ohne dass sich ein Wert ändert (tests/test_search.py vergleicht
# mit der unveränderten Fassung in tests/shaping_referenz.py):
#
# 1. Zentrum: Die vier innersten Felder gehören auch zu den sechzehn; ihre
#    Angreifer werden einmal statt zweimal bestimmt. Die Bilanz ist eine kleine
#    ganze Zahl, Gewicht mal tanh steht deshalb in einer Tabelle.
# 2. Abtausch: Statt jede gegnerische Figur einzeln nach Angreifern zu fragen,
#    wird pro Seite einmal die Menge aller angegriffenen Felder bestimmt. Nur
#    Figuren auf diesen Feldern bekommen eine Abtauschrechnung.
# 3. Abtauschrechnung: Nach jedem Schlag können nur Linienfiguren nachrücken;
#    König, Springer und Bauern werden nicht neu abgefragt.
# 4. Alle Bitmasken werden einmal aus dem Brett gelesen und weitergereicht.
# --------------------------------------------------------------------------- #
_BB_ALL = chess.BB_ALL
_NOT_FILE_A = ~chess.BB_FILE_A & chess.BB_ALL
_NOT_FILE_H = ~chess.BB_FILE_H & chess.BB_ALL

# Je Feld alles, was die Angreiferabfrage braucht, in einem Tupel.
_FELD = [
    (
        chess.BB_KING_ATTACKS[square],
        chess.BB_KNIGHT_ATTACKS[square],
        chess.BB_RANK_MASKS[square],
        chess.BB_RANK_ATTACKS[square],
        chess.BB_FILE_MASKS[square],
        chess.BB_FILE_ATTACKS[square],
        chess.BB_DIAG_MASKS[square],
        chess.BB_DIAG_ATTACKS[square],
        chess.BB_PAWN_ATTACKS[chess.BLACK][square],
        chess.BB_PAWN_ATTACKS[chess.WHITE][square],
    )
    for square in chess.SQUARES
]
_ZENTRUM_16 = [_FELD[square] for square in INNER_16]
# Stellen der vier innersten Felder in INNER_16, in der Reihenfolge von INNER_4.
_ZENTRUM_4_INDEX = [INNER_16.index(square) for square in INNER_4]

# Gewicht mal tanh für jede mögliche Bilanz. Negative Bilanzen greifen über den
# negativen Listenindex zu. Derselbe Ausdruck wie vorher, also dieselben Zahlen.
_MAX_BILANZ = 16


def _zentrum_tabelle(weight: float) -> list[float]:
    werte = [weight * math.tanh(CENTER_SATURATION * balance) for balance in range(0, _MAX_BILANZ + 1)]
    werte += [weight * math.tanh(CENTER_SATURATION * balance) for balance in range(-_MAX_BILANZ, 0)]
    return werte


_ZENTRUM_4_WERT = _zentrum_tabelle(CENTER_4_WEIGHT)
_ZENTRUM_16_WERT = _zentrum_tabelle(CENTER_16_WEIGHT)


def _potential(board: chess.Board) -> float:
    me = board.turn
    occupied_co = board.occupied_co
    white, black = occupied_co[chess.WHITE], occupied_co[chess.BLACK]
    if me:
        mine, theirs = white, black
    else:
        mine, theirs = black, white
    occupied = board.occupied
    pawns, knights, bishops = board.pawns, board.knights, board.bishops
    rooks, queens, kings = board.rooks, board.queens, board.kings
    minors = knights | bishops
    qr, qb = queens | rooks, queens | bishops
    wp, bp = pawns & white, pawns & black

    material = float(
        (pawns & mine).bit_count() - (pawns & theirs).bit_count()
        + 3 * ((minors & mine).bit_count() - (minors & theirs).bit_count())
        + 5 * ((rooks & mine).bit_count() - (rooks & theirs).bit_count())
        + 9 * ((queens & mine).bit_count() - (queens & theirs).bit_count())
    )

    zentrum = _center(mine, theirs, occupied, kings, knights, qr, qb, wp, bp)

    angriff_weiss = _angriffe(True, white, occupied, wp, knights, bishops, rooks, queens, kings)
    angriff_schwarz = _angriffe(False, black, occupied, bp, knights, bishops, rooks, queens, kings)
    if me:
        angriff_ich, angriff_gegner = angriff_weiss, angriff_schwarz
    else:
        angriff_ich, angriff_gegner = angriff_schwarz, angriff_weiss

    eigene_drohung = (
        _best_exchange(theirs & angriff_ich, mine, theirs, occupied,
                       kings, knights, pawns, minors, rooks, queens, qr, qb, wp, bp)
        if theirs & angriff_ich & ~kings else 0
    )
    gegner_drohung = (
        _best_exchange(mine & angriff_gegner, theirs, mine, occupied,
                       kings, knights, pawns, minors, rooks, queens, qr, qb, wp, bp)
        if mine & angriff_gegner & ~kings else 0
    )
    abtausch = OWN_THREAT_WEIGHT * eigene_drohung - OPPONENT_THREAT_WEIGHT * gegner_drohung

    schach = 0.0
    king_mask = kings & mine & ~board.promoted
    if king_mask & angriff_gegner:
        ka, na, rm, ra, fm, fa, dm, da, pb, pw = _FELD[king_mask.bit_length() - 1]
        checkers = (
            (ka & kings) | (na & knights)
            | (ra[rm & occupied] & qr) | (fa[fm & occupied] & qr) | (da[dm & occupied] & qb)
            | (pb & wp) | (pw & bp)
        ) & theirs
        schach = -DOUBLE_CHECK_PENALTY if checkers.bit_count() >= 2 else -CHECK_PENALTY

    total = material + zentrum + abtausch + schach
    return AMPLITUDE * math.tanh(total / SCALE)


def _angriffe(
    is_white: bool, own: int, occupied: int, own_pawns: int,
    knights: int, bishops: int, rooks: int, queens: int, kings: int,
) -> int:
    """Alle Felder, die eine Seite angreift (auch eigene Figuren zählen als angegriffen = gedeckt)."""
    if is_white:
        attacks = ((own_pawns & _NOT_FILE_A) << 7) | ((own_pawns & _NOT_FILE_H) << 9)
    else:
        attacks = ((own_pawns & _NOT_FILE_A) >> 9) | ((own_pawns & _NOT_FILE_H) >> 7)
    feld = _FELD
    pieces = (knights | kings) & own
    while pieces:
        lowest = pieces & -pieces
        entry = feld[lowest.bit_length() - 1]
        attacks |= entry[1] if lowest & knights else entry[0]
        pieces ^= lowest
    pieces = (rooks | queens) & own
    while pieces:
        lowest = pieces & -pieces
        entry = feld[lowest.bit_length() - 1]
        attacks |= entry[3][entry[2] & occupied] | entry[5][entry[4] & occupied]
        pieces ^= lowest
    pieces = (bishops | queens) & own
    while pieces:
        lowest = pieces & -pieces
        entry = feld[lowest.bit_length() - 1]
        attacks |= entry[7][entry[6] & occupied]
        pieces ^= lowest
    return attacks & _BB_ALL


def _center(
    mine: int, theirs: int, occupied: int, kings: int, knights: int,
    qr: int, qb: int, wp: int, bp: int,
) -> float:
    balances = [
        (attackers & mine).bit_count() - (attackers & theirs).bit_count()
        for attackers in [
            (ka & kings) | (na & knights)
            | (ra[rm & occupied] & qr) | (fa[fm & occupied] & qr) | (da[dm & occupied] & qb)
            | (pb & wp) | (pw & bp)
            for ka, na, rm, ra, fm, fa, dm, da, pb, pw in _ZENTRUM_16
        ]
    ]
    # Reihenfolge der Summe wie in _CENTER_SQUARES: erst die vier, dann die sechzehn.
    score = 0.0
    wert_4 = _ZENTRUM_4_WERT
    for index in _ZENTRUM_4_INDEX:
        score += wert_4[balances[index]]
    wert_16 = _ZENTRUM_16_WERT
    for balance in balances:
        score += wert_16[balance]
    return score


def _best_exchange(
    targets: int, own: int, other: int, occupied: int,
    kings: int, knights: int, pawns: int, minors: int, rooks: int, queens: int,
    qr: int, qb: int, wp: int, bp: int,
) -> int:
    """Wie best_exchange(), aber nur über die Ziele, die überhaupt angegriffen sind."""
    best = 0
    for pieces, value in ((queens, 9), (rooks, 5), (minors, 3), (pawns, 1)):
        if best >= value:
            break
        group = pieces & targets
        while group:
            lowest = group & -group
            group ^= lowest
            gain = _see(lowest.bit_length() - 1, value, own, other, occupied,
                        kings, knights, pawns, minors, rooks, queens, qr, qb, wp, bp)
            if gain > best:
                best = gain
                if best >= value:
                    break
    return best


def _see(
    square: int, captured_value: int, own: int, other: int, occupied: int,
    kings: int, knights: int, pawns: int, minors: int, rooks: int, queens: int,
    qr: int, qb: int, wp: int, bp: int,
) -> int:
    """Abtauschrechnung auf 'square'; 'own' schlägt zuerst, dort steht eine Figur von 'other'."""
    ka, na, rm, ra, fm, fa, dm, da, pb, pw = _FELD[square]
    attackers = (
        (ka & kings) | (na & knights)
        | (ra[rm & occupied] & qr) | (fa[fm & occupied] & qr) | (da[dm & occupied] & qb)
        | (pb & wp) | (pw & bp)
    )
    gains: list[int] = []
    while True:
        available = attackers & own & occupied
        if not available:
            break
        candidates = available & kings
        if candidates:
            value = 0
        else:
            candidates = available & pawns
            if candidates:
                value = 1
            else:
                candidates = available & minors
                if candidates:
                    value = 3
                else:
                    candidates = available & rooks
                    if candidates:
                        value = 5
                    else:
                        candidates = available & queens
                        if not candidates:
                            break
                        value = 9
        gains.append(captured_value)
        captured_value = value
        occupied &= ~(candidates & -candidates)
        # Nachrücken können nur Linienfiguren hinter der eben entfernten Figur.
        attackers |= (ra[rm & occupied] & qr) | (fa[fm & occupied] & qr) | (da[dm & occupied] & qb)
        attackers &= occupied
        own, other = other, own

    value = 0
    for gain in reversed(gains):
        value = max(0, gain - value)
    return value


def material(board: chess.Board, me: chess.Color) -> float:
    """Materialbilanz in Bauerneinheiten, eigene minus gegnerische."""
    return float(
        sum(
            value * (chess.popcount(board.pieces_mask(piece_type, me))
                     - chess.popcount(board.pieces_mask(piece_type, not me)))
            for piece_type, value in PIECE_VALUES.items()
        )
    )


def attackers_both(board: chess.Board, square: chess.Square, occupied: int) -> int:
    """
    Alle Angreifer beider Farben auf ein Feld, bei frei wählbarer Belegung.

    Dasselbe wie attackers_mask(WHITE) | attackers_mask(BLACK) aus python-chess,
    aber in einem Durchgang statt in zweien.
    """
    ka, na, rm, ra, fm, fa, dm, da, pb, pw = _FELD[square]
    queens_and_rooks = board.queens | board.rooks
    queens_and_bishops = board.queens | board.bishops
    return (
        (ka & board.kings)
        | (na & board.knights)
        | (ra[rm & occupied] & queens_and_rooks)
        | (fa[fm & occupied] & queens_and_rooks)
        | (da[dm & occupied] & queens_and_bishops)
        | (pb & board.pawns & board.occupied_co[chess.WHITE])
        | (pw & board.pawns & board.occupied_co[chess.BLACK])
    )


def center(board: chess.Board, me: chess.Color) -> float:
    """
    Zentrumskontrolle, pro Feld sättigend bewertet.

    tanh sorgt dafür, dass der Sprung von "Gleichstand" auf "Oberhand" viel mehr
    zählt als das Ausbauen eines Vorsprungs, den man ohnehin schon hat. Eine
    Figur aus dem Zentrum zu nehmen kostet daher fast nichts, solange die
    Oberhand bleibt — und viel, sobald sie kippt.
    """
    white, black = board.occupied_co[chess.WHITE], board.occupied_co[chess.BLACK]
    return _center(
        board.occupied_co[me], board.occupied_co[not me], board.occupied, board.kings, board.knights,
        board.queens | board.rooks, board.queens | board.bishops, board.pawns & white, board.pawns & black,
    )


def exchange(board: chess.Board, me: chess.Color) -> float:
    """
    Abtauschbilanz: eigene Drohung minus gegnerische.

    Die Zugpartei ist höher gewichtet, weil sie ihre Drohung sofort ausführen
    kann, während die Gegenseite noch einen Zug zum Parieren hat. Genau daraus
    entsteht die Strafe fürs Hängenlassen: Wer eine ungedeckte Figur stehen
    lässt, ist danach nicht mehr am Zug.
    """
    return (
        OWN_THREAT_WEIGHT * best_exchange(board, me)
        - OPPONENT_THREAT_WEIGHT * best_exchange(board, not me)
    )


def check(board: chess.Board) -> float:
    """
    Schachabzug für die Zugpartei.

    Immer null oder negativ, denn im legalen Schach kann nur die Partei am Zug
    im Schach stehen. Belohnt wird dadurch der Übergang ins Schach; pariert der
    Gegner es, fliesst der Betrag wieder ab. Sinnlose Dauerschachs bringen also
    unter dem Strich nichts.
    """
    checkers = len(board.checkers())
    if checkers >= 2:
        return -DOUBLE_CHECK_PENALTY
    if checkers == 1:
        return -CHECK_PENALTY
    return 0.0


def best_exchange(board: chess.Board, side: chess.Color) -> int:
    """
    Grösster Materialgewinn, den 'side' mit einem Schlagzug statisch erzwingt.

    Die Ziele werden von der wertvollsten Figur abwärts geprüft. Ein Abtausch
    kann nie mehr einbringen als die zuerst geschlagene Figur; sobald der beste
    Gewinn diesen Wert erreicht, kann kein weiteres Ziel ihn mehr übertreffen,
    und die Prüfung bricht ab. Am Ergebnis ändert das nichts, denn das Maximum
    hängt nicht von der Reihenfolge ab.
    """
    white, black = board.occupied_co[chess.WHITE], board.occupied_co[chess.BLACK]
    own, other = board.occupied_co[side], board.occupied_co[not side]
    pawns, knights, bishops = board.pawns, board.knights, board.bishops
    rooks, queens, kings = board.rooks, board.queens, board.kings
    attacks = _angriffe(bool(side), own, board.occupied, pawns & own, knights, bishops, rooks, queens, kings)
    return _best_exchange(
        other & attacks, own, other, board.occupied, kings, knights, pawns, knights | bishops,
        rooks, queens, queens | rooks, queens | bishops, pawns & white, pawns & black,
    )


def static_exchange(board: chess.Board, square: int, side: chess.Color) -> int:
    """
    Static Exchange Evaluation: Netto-Gewinn für 'side', wenn auf 'square'
    abgetauscht wird.

    Beide Seiten schlagen immer mit der billigsten verfügbaren Figur, und jede
    Seite darf abbrechen, wenn der Tausch sich nicht mehr lohnt. Dadurch ist
    "Läufer schlägt gedeckten Turm" +2 wert, "Turm schlägt gedeckten Bauern"
    nichts, und "Turm schlägt freien Bauern" +1.

    Gerechnet wird über Belegungsmasken statt über Brettkopien — sonst wäre es
    für den Trainingsloop zu langsam. Weil die Angreiferabfrage die Belegung als
    Parameter nimmt, rücken Röntgenangriffe dabei automatisch korrekt nach.

    Geschlagen wird immer mit der billigsten Figur. Der König zählt mit Wert 0
    als billigste, Springer und Läufer teilen sich den Wert 3; bei gleichem Wert
    entscheidet das niedrigste Feld. Diese Reihenfolge ist festgeschrieben, weil
    die trainierten Modelle mit genau ihr gelernt haben: Wer zuerst den Läufer
    statt des Springers wegnimmt, öffnet unter Umständen eine andere
    Röntgenlinie und bekommt einen anderen Wert.
    """
    other = board.occupied_co[not side]
    if not other & chess.BB_SQUARES[square]:
        return 0       # leeres Feld oder eigene Figur
    white, black = board.occupied_co[chess.WHITE], board.occupied_co[chess.BLACK]
    pawns, knights, bishops = board.pawns, board.knights, board.bishops
    rooks, queens, kings = board.rooks, board.queens, board.kings
    return _see(
        square, PIECE_VALUES[board.piece_type_at(square)], board.occupied_co[side], other, board.occupied,
        kings, knights, pawns, knights | bishops, rooks, queens,
        queens | rooks, queens | bishops, pawns & white, pawns & black,
    )


def loses_material(board: chess.Board, move: chess.Move) -> bool:
    """
    Verschenkt dieser Zug Material? Geschlagenes gegengerechnet.

    Gebraucht an zwei Stellen: bei der Zufallseröffnung (positions.py), damit
    keine Partie mit einer verschenkten Figur beginnt, und in der Ruhesuche
    (search.py), die nur Schlagzüge weiterverfolgt, die sich lohnen.
    """
    captured = board.piece_at(move.to_square)
    if captured is not None:
        gain = PIECE_VALUES[captured.piece_type]
    else:
        gain = PIECE_VALUES[chess.PAWN] if board.is_en_passant(move) else 0
    board.push(move)
    risk = static_exchange(board, move.to_square, board.turn)
    board.pop()
    return risk - gain > 0
