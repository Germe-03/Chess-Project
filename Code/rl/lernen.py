"""
TD-Leaf auf gespeicherten Selbstspiel-Partien der Rust-Engine (selbstspiel.py).

Gelernt wird wie in tdleaf.py und replay.py, nur nicht mehr während des
Spielens: Die Partien liegen als Rohdaten auf der Platte, und aus denselben
Daten lassen sich Netze mit verschiedenen Einstellungen lernen.

    1. λ-Returns je Partie aus den Suchwerten      tdleaf.lambda_returns
    2. Lernziel für V am Blatt                      replay.lernziele
       V(Blatt) soll  unsquash(G / (-gamma)^k) - Φ(Blatt)  werden
    3. Minibatches, Adam                            ValueNet.update

Ausgelassen werden Zeilen mit exaktem Wert, mit unvollständiger Variante, nach
Zufallszügen ('schnitt', wie im bisherigen Training) und solche, bei denen die
nachgerechnete Bewertung des Blatts nicht zum Suchwert passt.

Die letzten Partien (--pruef-anteil) bleiben dem Lernen entzogen. Auf ihnen
wird nach jeder Epoche gemessen:

    fehler      mittlerer Betrag (V - Ziel)
    fehler_0    derselbe Fehler für V = 0, also ohne Netz; darunter muss das Netz liegen
    v_betrag    mittlerer Betrag von V. Die mit der Python-Suche weitertrainierten
                Netze sind an einer zu grossen Ausgabe gescheitert, nicht an der Richtung.

Aufruf:
    python -m Code.rl.lernen --daten runs/g1/daten --start runs/skala/v9_x000.npz \\
        --aus runs/g1/netze/a --lr 3e-5 --td-lambda 0.8 --epochen 4
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

from .replay import entpacken, lernziele
from .search import SearchOptions
from .tdleaf import lambda_returns
from .valuenet import ValueNet

# Grösste zulässige Abweichung zwischen Suchwert und nachgerechnetem Blatt (float32-Rauschen liegt bei 1e-7).
TOLERANZ = 1e-5


def lade(ordner: str | Path) -> dict[str, np.ndarray]:
    """Alle Blöcke eines Laufs, aneinandergehängt; Partien in der Reihenfolge der Dateien."""
    pfade = sorted(p for p in Path(ordner).glob("block_*.npz") if not p.name.endswith(".tmp.npz"))
    if not pfade:
        raise FileNotFoundError(f"Keine Daten in {ordner}")
    teile: dict[str, list] = {}
    for pfad in pfade:
        with np.load(pfad) as block:
            for name in block.files:
                teile.setdefault(name, []).append(block[name])
    return {name: np.concatenate(werte) for name, werte in teile.items()}


def returns(daten: dict, gamma: float, td_lambda: float, schnitt: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """λ-Return und Return mit λ = 1 je Zeile, Partie für Partie mit tdleaf.lambda_returns."""
    td = np.zeros(len(daten["wert"]), dtype=np.float64)
    mc = np.zeros(len(daten["wert"]), dtype=np.float64)
    anfang = 0
    for zeilen, ausgang, schluss in zip(daten["p_zeilen"], daten["p_ausgang"], daten["p_schluss"]):
        ende = anfang + int(zeilen)
        if zeilen:
            ausgaenge: list[float | None] = [None] * int(zeilen)
            if not np.isnan(ausgang):
                ausgaenge[-1] = float(ausgang)
            td[anfang:ende], mc[anfang:ende] = lambda_returns(
                daten["wert"][anfang:ende].tolist(), ausgaenge, daten["zufall"][anfang:ende].tolist(),
                None if np.isnan(schluss) else float(schluss), gamma, td_lambda, schnitt,
            )
        anfang = ende
    return td, mc


def brauchbar(daten: dict, schnitt: bool = True) -> np.ndarray:
    """Zeilen, aus denen gelernt wird."""
    maske = ~(daten["exakt"] | daten["luecke"]) & (daten["abweichung"] <= TOLERANZ)
    return maske & ~daten["zufall"] if schnitt else maske


def ziele(daten: dict, gamma: float, td_lambda: float, ausgang_anteil: float, cap: float | None,
          schnitt: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Lernziele für V an allen Zeilen und die Maske der brauchbaren Zeilen."""
    td, mc = returns(daten, gamma, td_lambda, schnitt)
    faktor = (-gamma) ** daten["laenge"].astype(np.float64)
    y = lernziele(td, mc, faktor, daten["phi"], ausgang_anteil, SearchOptions(cap=cap))
    return y, brauchbar(daten, schnitt)


def messen(net: ValueNet, bits: np.ndarray, extra: np.ndarray, y: np.ndarray) -> dict:
    """Fehler und Grösse der Netzausgabe auf festen Stellungen."""
    v = np.concatenate([net.value(entpacken(bits[i:i + 8192], extra[i:i + 8192])) for i in range(0, len(y), 8192)])
    return {"fehler": float(np.mean(np.abs(v - y))), "fehler_0": float(np.mean(np.abs(y))),
            "quadrat": float(np.mean((v - y) ** 2)), "quadrat_0": float(np.mean(y ** 2)),
            "v_betrag": float(np.mean(np.abs(v))), "v_max": float(np.max(np.abs(v))),
            "korrelation": float(np.corrcoef(v, y)[0, 1]) if np.std(v) > 0 and np.std(y) > 0 else 0.0}


def lerne(
    daten: dict, net: ValueNet, aus: Path, lr: float, td_lambda: float, epochen: int, batch: int = 256,
    ausgang_anteil: float = 0.0, gamma: float = 0.99, cap: float | None = 0.9, schnitt: bool = True,
    pruef_anteil: float = 0.05, seed: int = 0, melde=print,
) -> list[dict]:
    """Netz auf den Daten lernen; nach jeder Epoche ein Schnappschuss <aus>_eN.npz und eine Zeile im Protokoll."""
    y, maske = ziele(daten, gamma, td_lambda, ausgang_anteil, cap, schnitt)
    # Prüfdaten: die letzten Partien, ganz, damit keine Stellung derselben Partie auf beiden Seiten liegt.
    partien = len(daten["p_zeilen"])
    grenze = int(np.cumsum(daten["p_zeilen"])[max(0, partien - max(1, int(round(partien * pruef_anteil))) - 1)])
    index = np.arange(len(y))
    lern = index[maske & (index < grenze)]
    pruef = index[maske & (index >= grenze)]
    bits, extra = daten["bits"], daten["extra"]
    rng = np.random.default_rng(seed)
    aus.parent.mkdir(parents=True, exist_ok=True)

    protokoll = []
    stand = {"epoche": 0, "schritte": 0, "lern_fehler": float("nan"),
             **messen(net, bits[pruef], extra[pruef], y[pruef])}
    protokoll.append(stand)
    melde(f"  {len(lern)} Lern- und {len(pruef)} Prüfstellungen; ohne Netz: Fehler {stand['fehler_0']:.4f}; "
          f"Start: Fehler {stand['fehler']:.4f}, |V| {stand['v_betrag']:.4f}")
    schritte = 0
    for epoche in range(1, epochen + 1):
        begonnen = time.perf_counter()
        folge = rng.permutation(lern)
        fehler = []
        for anfang in range(0, len(folge) - batch + 1, batch):
            wahl = np.sort(folge[anfang:anfang + batch])
            fehler.append(net.update(entpacken(bits[wahl], extra[wahl]), y[wahl], lr))
            schritte += 1
        net.save(aus.with_name(f"{aus.name}_e{epoche}.npz"))
        stand = {"epoche": epoche, "schritte": schritte, "lern_fehler": float(np.mean(fehler)),
                 **messen(net, bits[pruef], extra[pruef], y[pruef])}
        protokoll.append(stand)
        melde(f"  Epoche {epoche}: Lernfehler {stand['lern_fehler']:.4f}, Prüffehler {stand['fehler']:.4f} "
              f"(ohne Netz {stand['fehler_0']:.4f}), |V| {stand['v_betrag']:.4f}, max {stand['v_max']:.3f}, "
              f"Korrelation {stand['korrelation']:.3f}, {time.perf_counter() - begonnen:.0f} s")
    return protokoll


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="TD-Leaf auf gespeicherten Selbstspiel-Partien")
    parser.add_argument("--daten", required=True, nargs="+", help="Ordner mit block_*.npz (mehrere werden aneinandergehängt)")
    parser.add_argument("--start", required=True, help="Netz, von dem aus gelernt wird")
    parser.add_argument("--aus", required=True, help="Stamm der Ausgabedateien, etwa runs/g1/netze/a")
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--td-lambda", type=float, default=0.8)
    parser.add_argument("--ausgang-anteil", type=float, default=0.0,
                        help="Anteil des Partieausgangs am Ziel (replay.py), 0 = reines TD-Leaf")
    parser.add_argument("--epochen", type=int, default=4)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--cap", type=float, default=0.9)
    parser.add_argument("--kein-schnitt", action="store_true", help="Auch über Zufallszüge hinweg lernen")
    parser.add_argument("--pruef-anteil", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    teile = [lade(ordner) for ordner in args.daten]
    daten = {name: np.concatenate([teil[name] for teil in teile]) for name in teile[0]}
    net = ValueNet.load(args.start)
    aus = Path(args.aus)
    print(f"Lernen: {len(daten['p_zeilen'])} Partien, {len(daten['wert'])} Zeilen aus {', '.join(args.daten)}; "
          f"Start {args.start}, Lernrate {args.lr:g}, lambda {args.td_lambda:g}, "
          f"Ausgang-Anteil {args.ausgang_anteil:g}, {args.epochen} Epochen", flush=True)
    protokoll = lerne(daten, net, aus, args.lr, args.td_lambda, args.epochen, args.batch, args.ausgang_anteil,
                      args.gamma, args.cap, not args.kein_schnitt, args.pruef_anteil, args.seed,
                      melde=lambda text: print(text, flush=True))
    with aus.with_name(f"{aus.name}.csv").open("w", newline="", encoding="utf-8") as datei:
        schreiber = csv.DictWriter(datei, fieldnames=list(protokoll[0]))
        schreiber.writeheader()
        schreiber.writerows(protokoll)
    aus.with_name(f"{aus.name}.json").write_text(
        json.dumps({"aufruf": vars(args), "protokoll": protokoll}, ensure_ascii=False, indent=1) + "\n",
        encoding="utf-8")


if __name__ == "__main__":
    main()
