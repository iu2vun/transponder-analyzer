#!/usr/bin/env python3
"""
cw1240.py - minimale. Trasmette a 1090 MHz, in CICLICO (lo stesso metodo che sul
tuo banco resta continuo: 'tx_diag' Prova 2), UNA di due cose:

    python cw1240.py [URI] cw        -> portante continua (CW) a 1090 MHz
    python cw1240.py [URI] 1240      -> treno di impulsi Mode A, squawk 1240
    python cw1240.py                 -> default: URI usb:1.6.5, treno 1240

Niente GUI, niente transponder, niente RX, niente thread: un solo contesto verso
la radio, come nel test che hai verificato. Ctrl-C per fermare.

TX solo in conduzione (cavo + attenuatori) o in gabbia schermata.
"""
import sys
import time
import numpy as np

try:
    import adi
except Exception as e:
    print("pyadi-iio (adi) non disponibile:", e); sys.exit(1)

URI = sys.argv[1] if len(sys.argv) > 1 else "usb:1.5.5"
WHAT = (sys.argv[2] if len(sys.argv) > 2 else "1240").lower()

FS = 5e6            # sample rate (come il test che funziona)
LO = 1090e6        # portante
GAIN = -10.0       # attenuazione TX (dB): alza/abbassa secondo il tuo setup
SCALE = 2 ** 14

# --- posizioni impulsi Mode A (us dal framing F1) ---
POS = {"F1": 0.0, "C1": 1.45, "A1": 2.90, "C2": 4.35, "A2": 5.80,
       "C4": 7.25, "A4": 8.70, "X": 10.15, "B1": 11.60, "D1": 13.05,
       "B2": 14.50, "D2": 15.95, "B4": 17.40, "D4": 18.85, "F2": 20.30}


def modeA_pulses(squawk="1240"):
    """Impulsi ON per lo squawk dato (4 cifre ottali) + framing F1/F2."""
    A, B, C, D = (int(c) for c in f"{int(squawk, 8):04o}")
    on = {"F1", "F2"}
    for g, v in (("A", A), ("B", B), ("C", C), ("D", D)):
        if v & 1: on.add(g + "1")
        if v & 2: on.add(g + "2")
        if v & 4: on.add(g + "4")
    return on


def build_buffer(what, fs):
    if what == "cw":
        # portante piena continua = CW a LO (nessuna modulazione)
        n = int(1e-3 * fs)
        return np.ones(n, np.complex64)
    # treno Mode A: un impulso da 0.45 us in ogni posizione attiva
    on = modeA_pulses("1240")
    print("Impulsi ON (Mode A 1240):", " ".join(sorted(on, key=lambda k: POS[k])))
    m = int(round(22e-6 * fs))
    env = np.zeros(m, np.float32)
    w = max(1, int(round(0.45e-6 * fs)))
    for name in on:
        k = int(round(POS[name] * 1e-6 * fs))
        env[k:k + w] = 1.0
    reps = max(1, int(np.ceil(1e-3 * fs / m)))     # >= 1 ms di treni interi
    return np.tile(env, reps).astype(np.complex64)


print(f"URI {URI} | pyadi {getattr(adi, '__version__', '?')} | {WHAT.upper()} @ {LO/1e6:.0f} MHz")
sdr = adi.ad9361(uri=URI)
sdr.sample_rate = int(FS)
sdr.tx_lo = int(LO)
sdr.tx_rf_bandwidth = int(4e6)
sdr.tx_enabled_channels = [0]
sdr.tx_hardwaregain_chan0 = GAIN

buf = build_buffer(WHAT, FS)
buf = np.ascontiguousarray(buf * SCALE, np.complex64)

try:
    sdr.tx_destroy_buffer()
except Exception:
    pass
sdr.tx_cyclic_buffer = True                        # PRIMA di tx()
sdr.tx(buf)
print(f"TX in corso ({len(buf)} campioni, ciclico). Ctrl-C per fermare.")

try:
    while True:
        time.sleep(1)
except KeyboardInterrupt:
    try:
        sdr.tx_destroy_buffer()
    except Exception:
        pass
    print("\nfermato")