#!/usr/bin/env python3
"""
tx_monitor.py - trasmette una CW ciclica a 1090 MHz e, ogni secondo, stampa lo
stato della radio (ensm_mode, tx_lo, gain, temperatura). Serve a vedere COSA
cambia nell'istante in cui la trasmissione muore.

    python tx_monitor.py [URI]      # default usb:1.6.5

Guarda la colonna che cambia quando l'uscita sparisce:
  - ensm_mode passa da 'fdd'/'tx' a 'alert'/'sleep'  -> la macchina a stati cade
    (firmware/driver: va forzato lo stato TX).
  - temp sale molto            -> protezione termica / alimentazione USB debole.
  - tx_lo cambia o si azzera   -> il PLL TX perde l'aggancio.
Ctrl-C per fermare.
"""
import sys
import time
import numpy as np

try:
    import adi
except Exception as e:
    print("pyadi-iio non disponibile:", e); sys.exit(1)

URI = sys.argv[1] if len(sys.argv) > 1 else "usb:1.5.5"
FS = 5e6
LO = 1090e6
GAIN = -10.0

print(f"URI {URI} | pyadi {getattr(adi, '__version__', '?')}")
sdr = adi.ad9361(uri=URI)
sdr.sample_rate = int(FS)
sdr.tx_lo = int(LO)
sdr.tx_rf_bandwidth = int(4e6)
sdr.tx_enabled_channels = [0]
sdr.tx_hardwaregain_chan0 = GAIN

# CW ciclica (portante piena)
buf = np.ascontiguousarray(np.ones(int(1e-3 * FS), np.complex64) * (2 ** 14), np.complex64)
try:
    sdr.tx_destroy_buffer()
except Exception:
    pass
sdr.tx_cyclic_buffer = True
sdr.tx(buf)
print("TX CW avviata (ciclico). Stato ogni secondo. Ctrl-C per fermare.\n")


def temp_c():
    """Temperatura del die AD9361 (gradi C), se leggibile."""
    try:
        ctx = getattr(sdr, "_ctx", None) or getattr(sdr, "ctx", None)
        phy = ctx.find_device("ad9361-phy")
        ch = phy.find_channel("temp0")
        raw = ch.attrs["input"].value
        return f"{float(raw)/1000:.1f}C"
    except Exception:
        return "n/d"


hdr = f"{'t[s]':>5} {'ensm':>6} {'tx_lo[MHz]':>11} {'gain[dB]':>8} {'temp':>7}"
print(hdr); print("-" * len(hdr))
t0 = time.time()
try:
    while True:
        try:
            ensm = sdr.ensm_mode
        except Exception:
            ensm = "?"
        try:
            lo = sdr.tx_lo / 1e6
        except Exception:
            lo = float("nan")
        try:
            g = sdr.tx_hardwaregain_chan0
        except Exception:
            g = float("nan")
        print(f"{time.time()-t0:5.0f} {ensm:>6} {lo:11.3f} {g:8.1f} {temp_c():>7}")
        time.sleep(1)
except KeyboardInterrupt:
    try:
        sdr.tx_destroy_buffer()
    except Exception:
        pass
    print("\nfermato")