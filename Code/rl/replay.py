"""
Replay-Puffer für TD-Leaf: aus jeder Stellung mehrfach lernen.

Bis v9 macht das Training einen Lernschritt pro Partie und wirft die Stellungen
danach weg. Eine Partie mit 4 Halbzügen Vorausschau kostet aber rund eine halbe
Minute Rechenzeit; jede Stellung nur einmal zu zeigen verschenkt den grössten
Teil davon. Der Puffer behält die letzten Stellungen und zieht daraus zufällige
Minibatches, im Mittel 'durchgaenge'-mal pro Stellung (experience replay).

Gespeichert wird je Blatt der Hauptvariante, was das Lernziel bestimmt, nicht
das fertige Ziel:

    Merkmale   der Blattstellung (gepackt, 120 statt 3096 Bytes)
    Φ, Faktor  Potential des Blatts und (-gamma)^k seiner Variante
    td         λ-Return aus den folgenden Suchwerten (das Ziel von TD-Leaf)
    mc         derselbe Return mit λ = 1: der diskontierte Partieausgang

Das Lernziel ist die Mischung

    G = (1 - anteil) * td + anteil * mc

und wird wie in tdleaf.py auf das Blatt zurückgerechnet:

    V(Blatt) soll  unsquash(G / Faktor) - Φ(Blatt)  werden.

Der Suchwert allein ist eine Schätzung des Netzes über sich selbst und kann
sich aufschaukeln; der Partieausgang ist die einzige Grösse, die nicht vom Netz
kommt, streut aber stark. Die Mischung hält beides in Schach.

Aufgezeichnete Partien (recorded_games.py, etwa data/lichess) kommen als zweite
Quelle dazu. Von ihnen gibt es nur Stellung und Ausgang, keinen Suchwert; sie
liegen in einem eigenen, festen Teil des Puffers und stellen einen festen
Anteil jedes Minibatches.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .features import EXTRA_FEATURES, FEATURE_SIZE, PIECE_FEATURES
from .search import CLASSIC, SearchOptions

_PACKED = PIECE_FEATURES // 8


def packen(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Merkmale platzsparend ablegen: Figurenfelder als Bits, Zusatzmerkmale als float32."""
    bits = np.packbits(X[:, :PIECE_FEATURES].astype(np.uint8), axis=1)
    return bits, X[:, PIECE_FEATURES:].astype(np.float32)


def entpacken(bits: np.ndarray, extra: np.ndarray) -> np.ndarray:
    X = np.empty((len(bits), FEATURE_SIZE), dtype=np.float32)
    X[:, :PIECE_FEATURES] = np.unpackbits(bits, axis=1)
    X[:, PIECE_FEATURES:] = extra
    return X


def lernziele(
    td: np.ndarray, mc: np.ndarray, faktor: np.ndarray, phi: np.ndarray,
    ausgang_anteil: float, options: SearchOptions = CLASSIC,
) -> np.ndarray:
    """Lernziele für V an den Blättern, aus den gespeicherten Bestandteilen."""
    gemischt = (1.0 - ausgang_anteil) * td.astype(np.float64) + ausgang_anteil * mc.astype(np.float64)
    gesamt = gemischt / faktor.astype(np.float64)
    if options.cap is not None:
        gesamt = options.cap * np.arctanh(np.clip(gesamt / options.cap, -0.999, 0.999))
    return np.clip(gesamt - phi, -1.0, 1.0).astype(np.float32)


class Replaypuffer:
    """Ringpuffer fester Grösse; ist er voll, verdrängt die neueste Stellung die älteste."""

    FELDER = ("bits", "extra", "phi", "faktor", "td", "mc")

    def __init__(self, groesse: int):
        if groesse < 1:
            raise ValueError("Der Puffer braucht mindestens einen Platz.")
        self.groesse = groesse
        self.bits = np.zeros((groesse, _PACKED), dtype=np.uint8)
        self.extra = np.zeros((groesse, EXTRA_FEATURES), dtype=np.float32)
        self.phi = np.zeros(groesse, dtype=np.float32)
        self.faktor = np.ones(groesse, dtype=np.float32)
        self.td = np.zeros(groesse, dtype=np.float32)
        self.mc = np.zeros(groesse, dtype=np.float32)
        self.anzahl = 0          # belegte Plätze
        self.naechster = 0       # nächster Schreibplatz
        self.gesamt = 0          # je aufgenommene Stellungen, auch verdrängte
        # Feste zweite Quelle: Stellungen aus aufgezeichneten Partien mit fertigem Ziel für V.
        self.fest_bits = np.zeros((0, _PACKED), dtype=np.uint8)
        self.fest_extra = np.zeros((0, EXTRA_FEATURES), dtype=np.float32)
        self.fest_ziel = np.zeros(0, dtype=np.float32)

    def __len__(self) -> int:
        return self.anzahl

    def aufnehmen(self, roh: dict) -> int:
        """Die Blätter einer Partie aufnehmen (Rohdaten aus tdleaf.play_episode_tdleaf_roh)."""
        X = roh["X"]
        n = len(X)
        if n == 0:
            return 0
        if n > self.groesse:
            raise ValueError("Eine Partie hat mehr Stellungen als der Puffer Plätze.")
        bits, extra = packen(X)
        plaetze = (self.naechster + np.arange(n)) % self.groesse
        self.bits[plaetze], self.extra[plaetze] = bits, extra
        for feld in ("phi", "faktor", "td", "mc"):
            getattr(self, feld)[plaetze] = roh[feld]
        self.naechster = int((self.naechster + n) % self.groesse)
        self.anzahl = min(self.groesse, self.anzahl + n)
        self.gesamt += n
        return n

    def feste_quelle(self, X: np.ndarray, ziele: np.ndarray) -> None:
        """Stellungen aus aufgezeichneten Partien samt fertigem Ziel für V setzen."""
        self.fest_bits, self.fest_extra = packen(X) if len(X) else (self.fest_bits[:0], self.fest_extra[:0])
        self.fest_ziel = np.asarray(ziele, dtype=np.float32)

    def ziehen(
        self, rng, batch: int, ausgang_anteil: float, options: SearchOptions = CLASSIC,
        fest_anteil: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Zufälliger Minibatch: Merkmale und Lernziele für V."""
        if self.anzahl == 0:
            raise ValueError("Der Puffer ist leer.")
        n_fest = int(round(batch * fest_anteil)) if len(self.fest_ziel) else 0
        index = rng.integers(0, self.anzahl, size=batch - n_fest)
        X = entpacken(self.bits[index], self.extra[index])
        y = lernziele(self.td[index], self.mc[index], self.faktor[index], self.phi[index],
                      ausgang_anteil, options)
        if n_fest:
            fest = rng.integers(0, len(self.fest_ziel), size=n_fest)
            X = np.concatenate([X, entpacken(self.fest_bits[fest], self.fest_extra[fest])])
            y = np.concatenate([y, self.fest_ziel[fest]])
        return X, y

    def save(self, path: str | Path) -> None:
        """Belegten Teil sichern (ohne die feste Quelle; die wird beim Start neu gelesen)."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        # In zeitlicher Reihenfolge ablegen, die älteste Stellung zuerst.
        if self.anzahl < self.groesse:
            ordnung = np.arange(self.anzahl)
        else:
            ordnung = (self.naechster + np.arange(self.groesse)) % self.groesse
        temporary = path.with_name(path.stem + ".tmp.npz")
        np.savez_compressed(
            temporary, gesamt=np.array(self.gesamt),
            **{feld: getattr(self, feld)[ordnung] for feld in self.FELDER},
        )
        temporary.replace(path)

    @classmethod
    def load(cls, path: str | Path, groesse: int) -> "Replaypuffer":
        puffer = cls(groesse)
        data = np.load(Path(path))
        n = min(len(data["td"]), groesse)
        for feld in cls.FELDER:
            getattr(puffer, feld)[:n] = data[feld][-n:]
        puffer.anzahl = n
        puffer.naechster = n % groesse
        puffer.gesamt = int(data["gesamt"])
        return puffer


def aufgezeichnete_partien(ordner: list[str | Path], gamma: float, shaped: bool) -> tuple[np.ndarray, np.ndarray, int]:
    """
    Stellungen und Ziele aus Ordnern mit aufgezeichneten Partien (records/*.json),
    etwa data/lichess. Ordner, die es nicht gibt oder die leer sind, werden übergangen.
    Rückgabe: Merkmale, Ziele für V, Anzahl Partien.
    """
    from .recorded_games import load_training_data

    teile_X, teile_y, partien = [], [], 0
    for eintrag in ordner:
        if not (Path(eintrag) / "records").is_dir():
            continue
        X, y, gruppen = load_training_data(Path(eintrag), gamma, shaped)
        if len(y):
            teile_X.append(X)
            teile_y.append(y)
            partien += len(np.unique(gruppen))
    if not teile_X:
        return np.zeros((0, FEATURE_SIZE), dtype=np.float32), np.zeros(0, dtype=np.float32), 0
    return np.concatenate(teile_X), np.concatenate(teile_y), partien
