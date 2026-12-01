"""
Guardrail-Dienst des Moduls (guardrail.romanbrun.ch) von der Kommandozeile aus
bedienen (Projektaufgabe 3.1). Dient auch als Eingabewerkzeug fürs Screenvideo
(die Vorlage erlaubt statt Jan.AI ausdrücklich eine CLI).

Der persönliche ano_…-Schlüssel liegt in security/guardrail/guardrail_key.txt
(in .gitignore) oder in der Umgebungsvariable GUARDRAIL_KEY. Er wird nie
ausgegeben.

    python -m ops.guardrail_dienst status        Zugang und Regeln im Dienst
    python -m ops.guardrail_dienst hochladen     regeln.json in den Dienst laden
    python -m ops.guardrail_dienst beispiele     28 Beispiele im Testfeld des Dienstes
    python -m ops.guardrail_dienst frage "..."   Frage über die Guardrail ans LLM
    python -m ops.guardrail_dienst requests      letzte Anfragen («Meine Requests»)
"""
from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

from ops import guardrail as lokal

BASIS = "https://guardrail.romanbrun.ch"
MODELL = "azure_ai/gpt-oss-120b"
SCHLUESSEL_DATEI = Path(__file__).resolve().parent.parent / "security" / "guardrail" / "guardrail_key.txt"


def schluessel() -> str:
    wert = os.environ.get("GUARDRAIL_KEY", "").strip()
    if not wert and SCHLUESSEL_DATEI.exists():
        wert = SCHLUESSEL_DATEI.read_text(encoding="utf-8-sig").strip()
    if not wert.startswith("ano_"):
        sys.exit(f"Kein ano_…-Schlüssel gefunden ({SCHLUESSEL_DATEI}).")
    return wert


def aufruf(methode: str, pfad: str, daten: dict | None = None, timeout: int = 120):
    key = schluessel()
    kopf = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    roh = json.dumps(daten).encode() if daten is not None else None
    anfrage = urllib.request.Request(BASIS + pfad, data=roh, headers=kopf, method=methode)
    try:
        with urllib.request.urlopen(anfrage, timeout=timeout) as antwort:  # nosec B310 # feste https-Adresse
            return antwort.status, json.loads(antwort.read() or b"null")
    except urllib.error.HTTPError as fehler:
        text = fehler.read().decode("utf-8", "replace").replace(key, "***")
        try:
            return fehler.code, json.loads(text)
        except ValueError:
            return fehler.code, {"detail": text[:300]}


def status() -> int:
    code, ich = aufruf("GET", "/api/me")
    if code != 200:
        print("Zugang:", code, ich.get("detail"))
        return 1
    konfig = ich.get("config") or {}
    print(f"Zugang ok: {ich.get('name')} | Regeln im Dienst: {len(konfig.get('rules', []))} "
          f"| eingebaute Typen: {', '.join(konfig.get('entities', []))}")
    for r in konfig.get("rules", []):
        print(f"  {r['name']:<20} {r['action']:<6} {'aktiv' if r.get('enabled', True) else 'aus'}")
    return 0


def hochladen() -> int:
    konfig = lokal.laden()
    code, antwort = aufruf("PUT", "/api/me/guardrail", konfig)
    if code != 200:
        print("Hochladen fehlgeschlagen:", code, antwort.get("detail"))
        return 1
    print(f"Hochgeladen: {len(antwort['config']['rules'])} Regeln, vom Dienst geprüft und gespeichert.")
    return 0


def beispiele() -> int:
    """Jedes Beispiel durch das Testfeld des Dienstes (ruft kein LLM auf)."""
    falsch = 0
    for art, text, erwartet in lokal.BEISPIELE:
        code, a = aufruf("POST", "/api/me/preview", {"text": text})
        if code != 200:
            print("Fehler:", code, a.get("detail"))
            return 1
        if a.get("blocked"):
            ergebnis = f"BLOCK ({a.get('rule')})"
        else:
            ergebnis = a.get("anonymized", "").replace("\n", " ")[:70]
        # Verglichen wird, was beim LLM ankäme: blockiert ja/nein und der Text mit
        # Platzhaltern. (Treffen zwei Regeln dieselbe Stelle, nennt der Dienst nur
        # die Gewinnerregel, deshalb nicht die Regelnamen vergleichen.)
        lokal_status, lokal_text = lokal.anwenden(lokal.laden(), text)
        if a.get("blocked"):
            ok = lokal_status == "BLOCK" and a.get("rule") == lokal_text
        else:
            ok = lokal_status == "OK" and a.get("anonymized") == lokal_text
        falsch += not ok
        kurz = text.replace("\n", " ")
        kurz = kurz if len(kurz) <= 60 else kurz[:57] + "..."
        print(f"{'ok ' if ok else 'XX '} {art:<12} {kurz}\n      -> Dienst: {ergebnis}")
    print(f"\n{len(lokal.BEISPIELE) - falsch} von {len(lokal.BEISPIELE)} Beispielen im Dienst wie lokal erwartet")
    return 1 if falsch else 0


def frage(text: str) -> int:
    code, a = aufruf("POST", "/v1/chat/completions",
                     {"model": MODELL, "messages": [{"role": "user", "content": text}]})
    if code != 200:
        fehler = a.get("error", a)
        print(f"Abgelehnt ({code}): {fehler.get('message') or fehler.get('detail')}")
        return 0 if fehler.get("type") == "guardrail_blocked" else 1
    print(a["choices"][0]["message"]["content"])
    return 0


def requests_zeigen(anzahl: int = 5) -> int:
    code, liste = aufruf("GET", f"/api/me/requests?limit={anzahl}")
    if code != 200:
        print("Fehler:", code, liste)
        return 1
    for e in liste[:anzahl]:
        print(json.dumps({k: e.get(k) for k in ("created_at", "status", "model", "entities")},
                         ensure_ascii=False)[:400])
    return 0


def main() -> int:
    befehl = sys.argv[1] if len(sys.argv) > 1 else "status"
    if befehl == "status":
        return status()
    if befehl == "hochladen":
        return hochladen()
    if befehl == "beispiele":
        return beispiele()
    if befehl == "frage" and len(sys.argv) > 2:
        return frage(" ".join(sys.argv[2:]))
    if befehl == "requests":
        return requests_zeigen()
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main())
