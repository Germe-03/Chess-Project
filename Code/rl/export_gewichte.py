"""
Gewichte für die Rust-Engine (engine/) exportieren.

Die .npz-Dateien in models/ bleiben die Quelle. Die Engine liest ein flaches
Binärformat, damit sie weder NumPy noch ein Zip-Format braucht:

    8 Byte    Kennung "SNETZ01\\0"
    3 x u32   Eingänge, versteckte Einheiten, shaped (0/1), little-endian
    f32 ...   W1 (Eingänge x versteckt, zeilenweise je Eingang), b1, W2, b2

Die exportierte Datei ist ein abgeleitetes Erzeugnis und liegt in
engine/gewichte/ (nicht im Repo). Ihr Name enthält den Anfang des SHA-256 der
Quelle; ändert sich die .npz, entsteht eine neue Datei.

Aufruf:
    python -m Code.rl.export_gewichte models/full_v13.npz [ziel.bin]
"""
from __future__ import annotations

import hashlib
import os
import struct
import sys
from pathlib import Path

import numpy as np

KENNUNG = b"SNETZ01\0"
GEWICHTE_DIR = Path(__file__).resolve().parents[2] / "engine" / "gewichte"


def exportiere(npz: str | Path, ziel: str | Path) -> Path:
    """Schreibt die Gewichte einer .npz-Datei im Format der Rust-Engine."""
    daten = np.load(Path(npz))
    W1 = daten["W1"].astype("<f4")
    b1, W2, b2 = (daten[name].astype("<f4").ravel() for name in ("b1", "W2", "b2"))
    eingaenge, versteckt = W1.shape
    if b1.size != versteckt or W2.size != versteckt or b2.size != 1:
        raise ValueError(f"{npz}: unerwartete Form der Gewichte")
    shaped = bool(daten["shaped"]) if "shaped" in daten.files else False
    ziel = Path(ziel)
    ziel.parent.mkdir(parents=True, exist_ok=True)
    # Erst daneben schreiben, dann umbenennen: Mehrere Prozesse dürfen dieselbe
    # Datei gleichzeitig anfordern, keiner liest eine halbe.
    entwurf = ziel.with_name(f"{ziel.name}.{os.getpid()}.tmp")
    with entwurf.open("wb") as datei:
        datei.write(KENNUNG)
        datei.write(struct.pack("<3I", eingaenge, versteckt, int(shaped)))
        for teil in (W1, b1, W2, b2):
            datei.write(np.ascontiguousarray(teil).tobytes())
    os.replace(entwurf, ziel)
    return ziel


def gewichte_fuer(npz: str | Path) -> Path:
    """Pfad der exportierten Gewichte zu einer .npz; exportiert, falls sie fehlen."""
    npz = Path(npz)
    kennung = hashlib.sha256(npz.read_bytes()).hexdigest()[:12]
    ziel = GEWICHTE_DIR / f"{npz.stem}-{kennung}.bin"
    if not ziel.exists():
        exportiere(npz, ziel)
    return ziel


def main() -> None:
    if len(sys.argv) not in (2, 3):
        raise SystemExit(__doc__)
    ziel = exportiere(sys.argv[1], sys.argv[2]) if len(sys.argv) == 3 else gewichte_fuer(sys.argv[1])
    print(ziel)


if __name__ == "__main__":
    main()
