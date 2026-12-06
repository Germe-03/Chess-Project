"""
Selbstspiel mit der Rust-Engine: Daten für TD-Leaf erzeugen, getrennt vom Lernen.

Bis v13 spielte das Training seine Partien mit der Python-Suche und lernte im
selben Prozess (train.py, tdleaf.py). Mit 3 bis 4 Halbzügen kamen so rund
100 000 Stellungen zusammen. Die Rust-Engine (engine/) rechnet 8 Halbzüge in
einem Viertel der Zeit; hier spielt sie gegen sich selbst, und jede Partie
landet als Rohdaten auf der Platte. Gelernt wird danach in lernen.py, beliebig
oft und mit verschiedenen Einstellungen auf denselben Daten.

Je Halbzug der Partie eine Zeile:

    bits, extra   Merkmale der Blattstellung der Hauptvariante (gepackt wie in replay.py)
    phi           Φ der Blattstellung
    laenge        k, Länge der Hauptvariante samt Ruhesuche
    wert          Suchwert W_t aus Sicht der Zugpartei
    exakt         die Variante endet in Matt, Remis oder Wiederholung (nichts zu lernen)
    luecke        die Engine hat die Variante nicht vollständig geliefert
    zufall        gespielt wurde ein Zufallszug (epsilon), nicht der beste
    abweichung    |W_t - (-gamma)^k * Deckel * tanh(V(Blatt) + Φ(Blatt))|, in Python nachgerechnet

und je Partie: Nummer, Zeilenzahl, Ausgang (Belohnung des letzten Zugs oder
NaN, wenn die Partie am Zuglimit abgebrochen wurde), der Suchwert nach dem
letzten Zug (nur bei Abbruch) und die Rechenzeit.

'abweichung' prüft jede Zeile: Das Blatt ist nur dann die Stellung, deren
Bewertung den Suchwert bestimmt hat, wenn die Rechnung aufgeht. lernen.py
lässt Zeilen aus, bei denen sie nicht aufgeht.

Zufallseröffnung, epsilon und Partieende wie in tdleaf.play_episode_tdleaf_roh.
Die λ-Returns entstehen erst beim Lernen; deshalb steht hier jeder Halbzug,
auch der mit exaktem Wert.

Ablage: runs/<lauf>/daten/block_00000.npz, ... (je 'block' Partien, erst
daneben geschrieben, dann umbenannt), dazu meta.json und protokoll.jsonl.
Ein unterbrochener Lauf setzt mit demselben Aufruf hinter der höchsten
gespeicherten Partienummer fort.

Aufruf:
    python -m Code.rl.selbstspiel --lauf runs/g1 --modell runs/skala/v9_x000.npz --tiefe 8 \\
        --stellungen 1000000 --workers 9
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import chess
import chess.engine
import numpy as np

from .engine import terminal_value
from .features import FEATURE_SIZE, board_to_features
from .positions import sample_start
from .replay import packen
from .shaping import potential_open
from .uci_engine import ENGINE_PFAD
from .valuenet import ValueNet

ZEILEN = ("partie", "t", "bits", "extra", "phi", "laenge", "wert", "exakt", "luecke", "zufall", "abweichung")
PARTIEN = ("p_nummer", "p_zeilen", "p_ausgang", "p_schluss", "p_sekunden")

# Zustand je Prozess: offene Engine und das Netz zum Nachrechnen.
_offen: dict = {}


def lies_blatt(text: str) -> tuple[float, bool, bool, list[str]]:
    """'info string blatt wert W exakt E luecke L pv ZUG ...' -> (W, exakt, luecke, Züge)."""
    teile = text.split()
    if len(teile) < 8 or teile[0] != "blatt":
        raise ValueError(f"Keine Blattausgabe der Engine: {text!r}")
    return float(teile[2]), teile[4] == "1", teile[6] == "1", teile[8:]


def _engine(programm: str, modell: str, cap: float | None, gamma: float, hash_mb: int):
    """Engine und Netz dieses Prozesses; bleiben über die Partien offen."""
    schluessel = (programm, modell, cap, gamma, hash_mb)
    if schluessel not in _offen:
        from .export_gewichte import gewichte_fuer
        from .parallel import _engine_stack

        engine = chess.engine.SimpleEngine.popen_uci(programm, timeout=None)
        _engine_stack().callback(engine.quit)
        engine.configure({
            "Gewichte": str(gewichte_fuer(modell)), "Hash": hash_mb,
            "Deckel": "0" if cap is None else repr(cap), "Gamma": repr(gamma), "Blattausgabe": True,
        })
        _offen[schluessel] = (engine, ValueNet.load(modell))
    return _offen[schluessel]


def spiele_partie(
    engine, net: ValueNet, rng, tiefe: int, gamma: float, cap: float | None, epsilon: float, max_plies: int,
    start: chess.Board | None = None,
) -> dict:
    """Eine Partie der Engine gegen sich selbst; Rückgabe: die Zeilen der Partie und ihr Ende."""
    board = start.copy() if start is not None else sample_start("full", rng)
    limit = chess.engine.Limit(depth=tiefe)
    spiel = object()   # neue Kennung je Partie: python-chess schickt dann ucinewgame

    def suche(stellung: chess.Board):
        antwort = engine.play(stellung, limit, game=spiel, info=chess.engine.INFO_ALL)
        return antwort.move, lies_blatt(antwort.info.get("string", ""))

    zeilen: dict[str, list] = {name: [] for name in ("X", "phi", "laenge", "wert", "exakt", "luecke", "zufall",
                                                     "abweichung")}
    ausgang, schluss, plies = float("nan"), float("nan"), 0
    while plies < max_plies:
        if not any(board.legal_moves):
            break
        bester, (wert, exakt, luecke, variante) = suche(board)
        blatt = board.copy(stack=True)
        for zug in variante:
            blatt.push_uci(zug)
        if exakt or luecke:
            merkmale, phi, abweichung = np.zeros(FEATURE_SIZE, dtype=np.float32), 0.0, 0.0
        else:
            merkmale = board_to_features(blatt)
            phi = potential_open(blatt) if net.shaped else 0.0
            gesamt = float(net.value(merkmale[None, :])[0]) + phi
            if cap is not None:
                gesamt = cap * float(np.tanh(gesamt / cap))
            abweichung = abs(wert - (-gamma) ** len(variante) * gesamt)
        for name, eintrag in (("X", merkmale), ("phi", phi), ("laenge", len(variante)), ("wert", wert),
                              ("exakt", exakt), ("luecke", luecke), ("abweichung", abweichung)):
            zeilen[name].append(eintrag)

        if rng.random() < epsilon:
            zuege = list(board.legal_moves)
            zug = zuege[int(rng.integers(len(zuege)))]
        else:
            zug = bester
        zeilen["zufall"].append(zug != bester)
        board.push(zug)
        plies += 1

        ende = terminal_value(board)
        if ende is not None:
            ausgang = ende
            break
    if plies and np.isnan(ausgang) and any(board.legal_moves):
        # Abgebrochen ist nicht beendet: Der Suchwert der letzten Stellung ersetzt den Ausgang.
        schluss = suche(board)[1][0]
    return {"zeilen": zeilen, "ausgang": ausgang, "schluss": schluss}


def partie_task(params: dict) -> dict:
    """Eine Partie in einem Arbeitsprozess; die Merkmale kommen gepackt zurück."""
    engine, net = _engine(params["programm"], params["modell"], params["cap"], params["gamma"], params["hash_mb"])
    rng = np.random.default_rng(params["seed"])
    begonnen = time.perf_counter()
    partie = spiele_partie(engine, net, rng, params["tiefe"], params["gamma"], params["cap"], params["epsilon"],
                           params["max_plies"])
    zeilen = partie.pop("zeilen")
    X = np.stack(zeilen.pop("X")) if zeilen["wert"] else np.zeros((0, FEATURE_SIZE), dtype=np.float32)
    zeilen["bits"], zeilen["extra"] = packen(X)
    return {**partie, "zeilen": zeilen, "sekunden": time.perf_counter() - begonnen}


def schreibe_block(pfad: Path, partien: list[tuple[int, dict]]) -> int:
    """Partien als einen Block sichern; Rückgabe: Anzahl Zeilen."""
    spalten: dict[str, list] = {name: [] for name in ZEILEN + PARTIEN}
    for nummer, partie in partien:
        zeilen = partie["zeilen"]
        n = len(zeilen["wert"])
        spalten["partie"].append(np.full(n, nummer, dtype=np.int32))
        spalten["t"].append(np.arange(n, dtype=np.int16))
        spalten["bits"].append(zeilen["bits"])
        spalten["extra"].append(zeilen["extra"])
        for name, typ in (("phi", np.float32), ("laenge", np.int16), ("wert", np.float64), ("exakt", bool),
                          ("luecke", bool), ("zufall", bool), ("abweichung", np.float32)):
            spalten[name].append(np.asarray(zeilen[name], dtype=typ))
        spalten["p_nummer"].append(nummer)
        spalten["p_zeilen"].append(n)
        spalten["p_ausgang"].append(partie["ausgang"])
        spalten["p_schluss"].append(partie["schluss"])
        spalten["p_sekunden"].append(partie["sekunden"])
    daten = {name: np.concatenate(spalten[name]) for name in ZEILEN}
    daten.update(p_nummer=np.array(spalten["p_nummer"], dtype=np.int32),
                 p_zeilen=np.array(spalten["p_zeilen"], dtype=np.int32),
                 p_ausgang=np.array(spalten["p_ausgang"], dtype=np.float64),
                 p_schluss=np.array(spalten["p_schluss"], dtype=np.float64),
                 p_sekunden=np.array(spalten["p_sekunden"], dtype=np.float32))
    pfad.parent.mkdir(parents=True, exist_ok=True)
    entwurf = pfad.with_name(pfad.stem + ".tmp.npz")
    np.savez_compressed(entwurf, **daten)
    entwurf.replace(pfad)
    return int(len(daten["wert"]))


def lernbar(block) -> np.ndarray:
    """Zeilen, aus denen gelernt werden kann (ohne Rücksicht auf die Abweichung)."""
    return ~(np.asarray(block["exakt"]) | np.asarray(block["luecke"]) | np.asarray(block["zufall"]))


def bestand(ordner: Path) -> tuple[int, int, int, int]:
    """Schon gespeichert: (Blöcke, Partien, lernbare Zeilen, nächste Partienummer)."""
    bloecke = partien = zeilen = naechste = 0
    for pfad in sorted(ordner.glob("block_*.npz")):
        if pfad.name.endswith(".tmp.npz"):
            continue
        with np.load(pfad) as block:
            bloecke += 1
            partien += len(block["p_nummer"])
            zeilen += int(lernbar(block).sum())
            if len(block["p_nummer"]):
                naechste = max(naechste, int(block["p_nummer"].max()) + 1)
    return bloecke, partien, zeilen, naechste


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Selbstspiel der Rust-Engine als Daten für TD-Leaf")
    parser.add_argument("--lauf", required=True, help="Lauf-Mappe, etwa runs/g1; die Daten kommen nach <lauf>/daten")
    parser.add_argument("--modell", required=True, help=".npz-Datei des Netzes, mit dem gespielt wird")
    parser.add_argument("--tiefe", type=int, default=8)
    parser.add_argument("--partien", type=int, default=None, help="So viele Partien insgesamt (samt gespeicherten)")
    parser.add_argument("--stellungen", type=int, default=None,
                        help="Spielen, bis so viele lernbare Stellungen gespeichert sind")
    parser.add_argument("--epsilon", type=float, default=0.02)
    parser.add_argument("--max-plies", type=int, default=400)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--cap", type=float, default=0.9)
    parser.add_argument("--hash", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--block", type=int, default=100, help="Partien je Datei")
    parser.add_argument("--workers", type=int, default=9)
    parser.add_argument("--programm", default=str(ENGINE_PFAD))
    args = parser.parse_args()
    if (args.partien is None) == (args.stellungen is None):
        parser.error("Genau eines von --partien und --stellungen angeben.")
    if not Path(args.programm).is_file():
        raise SystemExit(f"Rust-Engine nicht gefunden: {args.programm}. Bauen mit: cd engine && cargo build --release")

    from .parallel import Runner

    ordner = Path(args.lauf) / "daten"
    ordner.mkdir(parents=True, exist_ok=True)
    meta = {
        "modell": args.modell, "modell_sha256": hashlib.sha256(Path(args.modell).read_bytes()).hexdigest(),
        "engine_sha256": hashlib.sha256(Path(args.programm).read_bytes()).hexdigest(),
        "tiefe": args.tiefe, "epsilon": args.epsilon, "max_plies": args.max_plies, "gamma": args.gamma,
        "cap": args.cap, "hash_mb": args.hash, "seed": args.seed,
    }
    meta_pfad = ordner / "meta.json"
    if meta_pfad.exists():
        alt = json.loads(meta_pfad.read_text(encoding="utf-8"))
        if alt != meta:
            anders = sorted(name for name in meta if alt.get(name) != meta[name])
            raise SystemExit(f"{meta_pfad} passt nicht zum Aufruf ({', '.join(anders)}). Neue Daten brauchen einen neuen Lauf.")
    else:
        meta_pfad.write_text(json.dumps(meta, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    bloecke, partien_da, zeilen_da, naechste = bestand(ordner)
    print(f"Selbstspiel: {args.modell}, Tiefe {args.tiefe}, epsilon {args.epsilon}, {args.workers} Prozesse; "
          f"vorhanden {partien_da} Partien, {zeilen_da} lernbare Stellungen", flush=True)

    stand = {"partien": partien_da, "lernbar": zeilen_da, "naechste": naechste}

    def fertig() -> bool:
        if args.partien is not None:
            return stand["partien"] >= args.partien
        return stand["lernbar"] >= args.stellungen

    def make_job(_index: int):
        nummer = stand["naechste"]
        stand["naechste"] += 1
        gestartet.append(nummer)
        return ({"programm": args.programm, "modell": args.modell, "cap": args.cap, "gamma": args.gamma,
                 "hash_mb": args.hash, "tiefe": args.tiefe, "epsilon": args.epsilon, "max_plies": args.max_plies,
                 "seed": [args.seed, nummer]},)

    gestartet: list[int] = []
    puffer: list[tuple[int, dict]] = []
    begonnen = time.perf_counter()
    neu = {"partien": 0, "zeilen": 0, "lernbar": 0, "abweichend": 0, "luecke": 0}

    def sichern() -> None:
        nonlocal bloecke
        if not puffer:
            return
        schreibe_block(ordner / f"block_{bloecke:05d}.npz", puffer)
        bloecke += 1
        puffer.clear()
        stunden = (time.perf_counter() - begonnen) / 3600
        zeile = {"zeit": datetime.now().isoformat(timespec="seconds"), "bloecke": bloecke, **stand, **neu,
                 "stunden": round(stunden, 4),
                 "partien_pro_stunde": round(neu["partien"] / stunden), "zeilen_pro_stunde": round(neu["zeilen"] / stunden),
                 "lernbar_pro_stunde": round(neu["lernbar"] / stunden)}
        with (ordner / "protokoll.jsonl").open("a", encoding="utf-8") as datei:
            datei.write(json.dumps(zeile, ensure_ascii=False) + "\n")
        print(f"  Block {bloecke:>4}: {stand['partien']:>6} Partien, {stand['lernbar']:>8} lernbare Stellungen; "
              f"{zeile['partien_pro_stunde']} Partien/h, {zeile['lernbar_pro_stunde']} Stellungen/h; "
              f"abweichend {neu['abweichend']}, Lücken {neu['luecke']}", flush=True)

    if not fertig():
        with Runner(args.workers) as runner:
            # Die Zahl der Aufgaben ist nach oben offen; beendet wird über fertig().
            for index, partie in runner.stream(partie_task, make_job, 10**9, fertig):
                zeilen = partie["zeilen"]
                gut = ~(np.array(zeilen["exakt"], dtype=bool) | np.array(zeilen["luecke"], dtype=bool)
                        | np.array(zeilen["zufall"], dtype=bool))
                stand["partien"] += 1
                stand["lernbar"] += int(gut.sum())
                neu["partien"] += 1
                neu["zeilen"] += len(gut)
                neu["lernbar"] += int(gut.sum())
                neu["abweichend"] += int((np.array(zeilen["abweichung"]) > 1e-5).sum())
                neu["luecke"] += int(np.sum(zeilen["luecke"]))
                puffer.append((gestartet[index], partie))
                if len(puffer) >= args.block:
                    sichern()
                if fertig():
                    break
            sichern()
            runner.terminate()
    print(f"Fertig: {stand['partien']} Partien, {stand['lernbar']} lernbare Stellungen in {ordner}", flush=True)


if __name__ == "__main__":
    main()
