"""
Annahmeregel: Eine neue Version wird nur registriert, wenn sie die Vorversion schlägt.

Warum: Bis v9 wurde der beste von vielen Zwischenständen ausgewählt und danach
auf anderen Eröffnungen nachgemessen. Das ist ehrlich, kostet aber jedes Mal
eine feste Partienzahl und beantwortet die eigentliche Frage nur indirekt. Hier
wird sie direkt gestellt: Ist die neue Version stärker als die alte?

Wie: ein sequenzieller Test (SPRT, Wald 1945), wie ihn Schachprogramme für ihre
Änderungen verwenden. Gespielt wird in Paaren: jede Eröffnung zweimal, mit
vertauschten Farben. Nach jedem Schub wird der Log-Likelihood-Quotient

    LLR = (s1 - s0) * (2 * m - s0 - s1) / (2 * var / N)

aus Mittelwert m und Varianz var der N Paarergebnisse berechnet; s0 und s1 sind
die erwarteten Punkte bei den Elo-Differenzen elo0 (Vorgabe 0: "nicht stärker")
und elo1 (Vorgabe 40: "klar stärker"). Über der oberen Schranke gilt die neue
Version als stärker, unter der unteren nicht. Alpha und Beta (je 5 Prozent)
begrenzen beide Irrtümer. Ist nach max_partien nichts entschieden, gilt die
Version als nicht angenommen. Vor 16 Paaren wird nie entschieden.

Gerechnet wird mit Paaren statt einzelnen Partien, weil beide Engines ohne
Zufall spielen: Die zwei Partien einer Eröffnung hängen zusammen, die Paare
untereinander nicht.

Frische Eröffnungen: Jeder Test nimmt Eröffnungen, die noch kein früherer Test
und keine Messung benutzt hat. Das Protokoll messlatte/sprt.jsonl hält fest,
welche Nummern verbraucht sind (Messungen und Training nutzen 5000 bis 5399).

Aufruf:
    python -m Code.rl.sprt --neu runs/x/snapshots/ep2000.npz --wie v11.1 --alt v11.1
    python -m Code.rl.sprt --neu v11.1 --neu-ruhe-schach --alt v11.1          (nur die Suche ändern)
    python -m Code.rl.sprt ... --registrieren v12 --datei full_v12.npz --notes "..."
    python -m Code.rl.sprt --neu v13 --neu-uci --alt v13                      (Rust-Engine gegen Python-Suche)
    python -m Code.rl.sprt --neu v13 --neu-uci --neu-tiefe 6 --alt v13 --alt-uci ...
    python -m Code.rl.sprt --neu runs/g1/netze/a_e4.npz --wie v14 --alt runs/skala/v9_x000.npz --alt-wie v14
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
from dataclasses import replace
from datetime import datetime
from pathlib import Path

from .search import SearchOptions

PROTOKOLL = Path(__file__).resolve().parents[2] / "messlatte" / "sprt.jsonl"
ERSTE_FRISCHE_EROEFFNUNG = 10_000
# Vor so vielen Paaren wird nichts entschieden: Die Näherung im LLR schätzt die
# Varianz aus den Daten, und aus einer Handvoll Paare ist sie zu klein geschätzt
# (ein Test endete am 4.12.2026 nach 3 Paaren).
MIN_PAARE = 16
_PUNKTE = {"win": 1.0, "draw": 0.5, "loss": 0.0}


def erwartung(elo: float) -> float:
    return 1.0 / (1.0 + 10.0 ** (-elo / 400.0))


def llr(paare: list[float], elo0: float, elo1: float) -> float:
    """Log-Likelihood-Quotient aus Paarergebnissen (je 0, 0.25, 0.5, 0.75 oder 1)."""
    n = len(paare)
    if n < 2:
        return 0.0
    mittel = sum(paare) / n
    varianz = sum((x - mittel) ** 2 for x in paare) / n
    # Lauter gleiche Ergebnisse: Varianz null. Untergrenze, als wäre ein Paar anders ausgegangen.
    varianz = max(varianz, 0.25 * 0.25 / n)
    s0, s1 = erwartung(elo0), erwartung(elo1)
    return (s1 - s0) * (2.0 * mittel - s0 - s1) / (2.0 * varianz / n)


def schranken(alpha: float, beta: float) -> tuple[float, float]:
    return math.log(beta / (1.0 - alpha)), math.log((1.0 - beta) / alpha)


def elo_aus_paaren(paare: list[float]) -> tuple[float, float]:
    """Elo-Differenz und ihr Standardfehler aus den Paarergebnissen."""
    n = len(paare)
    mittel = min(max(sum(paare) / n, 0.005), 0.995)
    varianz = sum((x - mittel) ** 2 for x in paare) / n
    elo = -400.0 * math.log10(1.0 / mittel - 1.0)
    steigung = 400.0 / (math.log(10.0) * mittel * (1.0 - mittel))
    return elo, steigung * math.sqrt(varianz / n)


def naechste_eroeffnung(protokoll: Path = PROTOKOLL) -> int:
    """Erste Eröffnungsnummer, die noch kein Test verbraucht hat."""
    ende = ERSTE_FRISCHE_EROEFFNUNG
    if protokoll.exists():
        for zeile in protokoll.read_text(encoding="utf-8").splitlines():
            if zeile.strip():
                ende = max(ende, int(json.loads(zeile).get("eroeffnung_ende", 0)))
    return ende


def _seite(
    name: str, wie: str | None, tiefe: int | None, uci: bool = False, zeit: float | None = None,
) -> tuple[str, int, SearchOptions, str, object]:
    """
    Version oder Modelldatei -> (Pfad, Tiefe, Suchoptionen, Bezeichnung, UciVersion oder None).

    Die Rust-Engine spielt, wenn die Version das Feld "uci" hat oder 'uci'
    verlangt ist (dann mit Netz und Deckel der Vorlage).
    """
    from . import registry

    if registry.find(name) is not None:
        vorlage = name
        pfad = str(registry.MODELS_DIR / registry.find(name)["file"])
    else:
        if not Path(name).exists():
            raise SystemExit(f"Weder Version noch Datei: {name}")
        if wie is None or registry.find(wie) is None:
            raise SystemExit("Für eine Modelldatei braucht es --wie VERSION (Tiefe und Suche wie diese Version).")
        vorlage, pfad = wie, name
    if registry.theorie_optionen(vorlage):
        raise SystemExit("Der Test vergleicht Netz und Suche; Versionen mit Schachtheorie sind nicht vorgesehen.")
    eintrag = registry.find(vorlage)
    feld = eintrag.get("uci") or {}
    rust = None
    if feld or uci:
        # Vorrang: verlangtes Zeitbudget, verlangte Tiefe, Zeitbudget des Eintrags, Tiefe des Eintrags.
        if zeit is None and tiefe is None:
            zeit = feld.get("zeit")
        rust = registry.uci_beschreibung(eintrag, feld.get("programm"),
                                         tiefe=tiefe if zeit is None else None, zeit=zeit, modell=pfad)
    elif zeit is not None:
        raise SystemExit("Ein Zeitbudget gibt es nur für die Rust-Engine (--neu-uci / --alt-uci).")
    return pfad, tiefe or registry.search_depth(vorlage), registry.search_options(vorlage), name, rust


def teste(
    neu: tuple, alt: tuple, workers: int,
    elo0: float = 0.0, elo1: float = 40.0, alpha: float = 0.05, beta: float = 0.05,
    max_partien: int = 600, erste_eroeffnung: int | None = None, max_plies: int = 400,
    melde=None,
) -> dict:
    """
    Spielt Paare, bis der Test entschieden ist oder max_partien erreicht sind.

    'neu' und 'alt' sind (Modelldatei, Tiefe, Suchoptionen), optional mit einer
    uci_engine.UciVersion als viertem Eintrag: Dann spielt die Rust-Engine.
    """
    from .parallel import Runner, eval_game_task
    from .valuenet import ValueNet

    unten, oben = schranken(alpha, beta)
    start = naechste_eroeffnung() if erste_eroeffnung is None else erste_eroeffnung
    neu_uci = neu[3] if len(neu) > 3 else None
    alt_uci = alt[3] if len(alt) > 3 else None
    gegner = ("uci", alt_uci) if alt_uci is not None else ("modell", alt[0], alt[1], alt[2])
    paare: list[float] = []
    zaehler = {"win": 0, "draw": 0, "loss": 0}
    entscheidung = "offen"
    schub = max(1, workers // 2) if workers > 1 else 1
    with Runner(workers) as runner:
        geteilt = runner.share(ValueNet.load(neu[0]), 0) if neu_uci is None else None
        while len(paare) * 2 < max_partien and entscheidung == "offen":
            nummern = range(start + len(paare), start + len(paare) + min(schub, max_partien // 2 - len(paare)))
            jobs = [
                (geteilt, {"game": farbe, "seed": 0, "gamma": 0.99, "depth": neu[1], "opponent": gegner,
                           "max_plies": max_plies, "options": neu[2], "opening": nummer, "uci": neu_uci})
                for nummer in nummern for farbe in (0, 1)
            ]
            ergebnisse = runner.map(eval_game_task, jobs)
            for i in range(0, len(ergebnisse), 2):
                paare.append((_PUNKTE[ergebnisse[i]] + _PUNKTE[ergebnisse[i + 1]]) / 2.0)
                zaehler[ergebnisse[i]] += 1
                zaehler[ergebnisse[i + 1]] += 1
            wert = llr(paare, elo0, elo1)
            if len(paare) < MIN_PAARE:
                pass
            elif wert >= oben:
                entscheidung = "angenommen"
            elif wert <= unten:
                entscheidung = "abgelehnt"
            if melde is not None:
                melde(len(paare) * 2, zaehler, wert, unten, oben)
    elo, fehler = elo_aus_paaren(paare)
    partien = 2 * len(paare)
    return {
        "entscheidung": entscheidung if entscheidung != "offen" else "nicht entschieden",
        "angenommen": entscheidung == "angenommen",
        "partien": partien, "sieg": zaehler["win"], "remis": zaehler["draw"], "niederlage": zaehler["loss"],
        "punkte": round((zaehler["win"] + 0.5 * zaehler["draw"]) / partien, 4),
        "paare": {str(wert): paare.count(wert) for wert in (0.0, 0.25, 0.5, 0.75, 1.0)},
        "llr": round(llr(paare, elo0, elo1), 3), "schranken": [round(unten, 3), round(oben, 3)],
        "elo0": elo0, "elo1": elo1, "alpha": alpha, "beta": beta,
        "elo_differenz": round(elo, 1), "elo_fehler": round(fehler, 1),
        "eroeffnung_start": start, "eroeffnung_ende": start + len(paare),
    }


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Neue Version per SPRT gegen die Vorversion prüfen")
    parser.add_argument("--neu", required=True, help="Neue Version oder Modelldatei")
    parser.add_argument("--alt", required=True, help="Vorversion (Name aus der Registry) oder Modelldatei mit --alt-wie")
    parser.add_argument("--wie", default=None, help="Tiefe und Suche der neuen Seite wie diese Version")
    parser.add_argument("--alt-wie", default=None,
                        help="Vorversion ist eine Modelldatei: Tiefe und Suche wie diese Version")
    parser.add_argument("--neu-tiefe", type=int, default=None)
    parser.add_argument("--neu-ruhe-schach", action="store_true",
                        help="Neue Seite mit Schach-Verlängerung in der Ruhesuche")
    parser.add_argument("--neu-uci", action="store_true",
                        help="Neue Seite mit der Rust-Engine (Netz und Deckel wie die Version)")
    parser.add_argument("--neu-zeit", type=float, default=None,
                        help="Rust-Engine der neuen Seite: Zeitbudget je Zug in Sekunden statt fester Tiefe")
    parser.add_argument("--alt-uci", action="store_true", help="Vorversion mit der Rust-Engine")
    parser.add_argument("--alt-tiefe", type=int, default=None)
    parser.add_argument("--elo0", type=float, default=0.0)
    parser.add_argument("--elo1", type=float, default=40.0)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--beta", type=float, default=0.05)
    parser.add_argument("--max-partien", type=int, default=600)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    parser.add_argument("--registrieren", default=None, help="Bei Annahme unter diesem Namen eintragen")
    parser.add_argument("--datei", default=None, help="Dateiname in models/ für --registrieren")
    parser.add_argument("--episodes", type=int, default=0)
    parser.add_argument("--notes", default="")
    parser.add_argument("--zweck", default="", help="Kurzer Vermerk fürs Protokoll")
    args = parser.parse_args()

    from . import registry

    neu_pfad, neu_tiefe, neu_optionen, neu_name, neu_rust = _seite(
        args.neu, args.wie, args.neu_tiefe, args.neu_uci, args.neu_zeit)
    if args.neu_ruhe_schach:
        neu_optionen = replace(neu_optionen, ruhe_schach=True)
    alt_pfad, alt_tiefe, alt_optionen, alt_name, alt_rust = _seite(args.alt, args.alt_wie, args.alt_tiefe, args.alt_uci)
    if args.registrieren and registry.find(args.alt) is None:
        raise SystemExit("--registrieren braucht eine eingetragene Vorversion als --alt.")
    for seite, rust, optionen in (("neu", neu_rust, neu_optionen), ("alt", alt_rust, alt_optionen)):
        # Die Engine kennt nur die Suche ab v12; andere Einstellungen würden stillschweigend ignoriert.
        if rust is not None and not (optionen.repetition_draw and optionen.ruhe_schach and optionen.schnell):
            raise SystemExit(f"Seite '{seite}': Die Rust-Engine rechnet immer mit schneller Suche, "
                             "Wiederholung = Remis und Schach in der Ruhesuche (wie ab v12).")
    if args.registrieren:
        if registry.find(args.registrieren) is not None:
            raise SystemExit(f"Version {args.registrieren} gibt es bereits.")
        if not args.datei:
            raise SystemExit("--registrieren braucht --datei")

    neu_text = (f"Rust, {neu_rust.kennung()}" if neu_rust is not None
                else f"Tiefe {neu_tiefe}{', Schach in der Ruhesuche' if neu_optionen.ruhe_schach else ''}")
    alt_text = f"Rust, {alt_rust.kennung()}" if alt_rust is not None else f"Tiefe {alt_tiefe}"
    print(f"SPRT: {neu_name} ({neu_text}) "
          f"gegen {alt_name} ({alt_text}); H0 {args.elo0:+g} Elo, H1 {args.elo1:+g} Elo, "
          f"höchstens {args.max_partien} Partien, Eröffnungen ab {naechste_eroeffnung()}", flush=True)

    def melde(partien, zaehler, wert, unten, oben):
        print(f"  {partien:>4} Partien: +{zaehler['win']} ={zaehler['draw']} -{zaehler['loss']}  "
              f"LLR {wert:+.2f} [{unten:.2f}, {oben:.2f}]", flush=True)

    ergebnis = teste(
        (neu_pfad, neu_tiefe, neu_optionen, neu_rust), (alt_pfad, alt_tiefe, alt_optionen, alt_rust), args.workers,
        args.elo0, args.elo1, args.alpha, args.beta, args.max_partien, melde=melde,
    )
    eintrag = {
        "datum": datetime.now().isoformat(timespec="minutes"), "neu": neu_name, "alt": alt_name,
        "neu_tiefe": neu_tiefe, "alt_tiefe": alt_tiefe, "neu_ruhe_schach": neu_optionen.ruhe_schach,
        "zweck": args.zweck, **ergebnis,
    }
    # Nur eintragen, wenn die Rust-Engine beteiligt ist: Ältere Zeilen bleiben vergleichbar.
    if neu_rust is not None:
        eintrag["neu_uci"] = neu_rust.kennung()
    if alt_rust is not None:
        eintrag["alt_uci"] = alt_rust.kennung()
    PROTOKOLL.parent.mkdir(parents=True, exist_ok=True)
    with PROTOKOLL.open("a", encoding="utf-8") as datei:
        datei.write(json.dumps(eintrag, ensure_ascii=False) + "\n")
    print(f"{ergebnis['entscheidung'].upper()}: {ergebnis['punkte']:.1%} aus {ergebnis['partien']} Partien, "
          f"{ergebnis['elo_differenz']:+.0f} ± {ergebnis['elo_fehler']:.0f} Elo, LLR {ergebnis['llr']:+.2f}")

    if args.registrieren:
        if not ergebnis["angenommen"]:
            raise SystemExit(f"Nicht registriert: {args.registrieren} hat den Test nicht bestanden.")
        ziel = registry.MODELS_DIR / args.datei
        if Path(neu_pfad).resolve() != ziel.resolve():
            if ziel.exists():
                raise SystemExit(f"{ziel} gibt es bereits; Modelle werden nie überschrieben.")
            shutil.copyfile(neu_pfad, ziel)
        registry.register(
            args.registrieren, args.datei, args.episodes, parent=alt_name, notes=args.notes,
            depth=neu_tiefe, activate=False,
            options=replace(neu_optionen, volle_variante=False),
            uci=None if neu_rust is None else {
                "programm": str(Path(neu_rust.programm).relative_to(registry.MODELS_DIR.parent)),
                **({"zeit": neu_rust.zeit} if neu_rust.zeit is not None else {}),
            },
        )
        daten = registry.load_registry()
        for version in daten["versions"]:
            if version["name"] == args.registrieren:
                version["results"][f"sprt_vs_{alt_name}"] = {
                    schluessel: ergebnis[schluessel]
                    for schluessel in ("entscheidung", "partien", "sieg", "remis", "niederlage", "punkte",
                                       "llr", "elo_differenz", "elo_fehler", "eroeffnung_start", "eroeffnung_ende")
                }
        registry.save_registry(daten)
        print(f"Version {args.registrieren} eingetragen (nicht aktiviert).")


if __name__ == "__main__":
    main()
