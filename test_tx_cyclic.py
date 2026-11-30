#!/usr/bin/env python3
"""
test_tx_cyclic.py - isola il comportamento del TX CICLICO sulla LibreSDR.

Il ciclico e' l'UNICO modo per un treno continuo a spaziatura esatta: il buffer
viene inviato una volta e l'FPGA lo ripete (niente traffico di rete continuo).
Lo stream a 20 Msps x2 non puo' funzionare: il link non regge ~160 MB/s.

Esegue 3 prove in sequenza; a ogni prova guarda lo spettro/zero-span a 1030 MHz
e premi INVIO per passare alla successiva. Ctrl-C per uscire.
  Prova 1: TONO CW ciclico (il test piu' semplice del loop).
  Prova 2: treno di impulsi ciclico, 1 CANALE.
  Prova 3: treno di impulsi ciclico, 2 CANALI.
"""

import time
import numpy as np
import adi

URI = ("usb:1.6.5")
FS = 20e6
LO = 1030e6
GAIN = -20.0

print("pyadi-iio:", getattr(adi, "__version__", "?"))
sdr = adi.ad9361(uri=URI)
sdr.sample_rate = int(FS)
sdr.tx_lo = int(LO)
sdr.tx_rf_bandwidth = int(min(FS, 18e6))
sdr.tx_hardwaregain_chan0 = GAIN
sdr.tx_hardwaregain_chan1 = GAIN


def stop():
    try:
        sdr.tx_destroy_buffer()
    except Exception:
        pass


# ---------- Prova 1: tono CW ciclico, 1 canale ----------
stop()
sdr.tx_enabled_channels = [0]
n = 1024
t = np.arange(n) / FS
tone = np.exp(1j * 2 * np.pi * 1e6 * t)            # tono a +1 MHz
tone = np.ascontiguousarray(tone * (2 ** 14), np.complex64)
sdr.tx_cyclic_buffer = True
print("tx_cyclic_buffer =", sdr.tx_cyclic_buffer)
sdr.tx(tone)
print(">>> PROVA 1: a 1031 MHz deve esserci una PORTANTE CONTINUA (CW).")
input("    [INVIO per la prova 2]\n")

# ---------- Prova 2: treno ciclico, 1 canale ----------
stop()
sdr.tx_enabled_channels = [0]
m = int(1e-3 * FS)                                  # 1 ms
s = np.zeros(m, np.complex64)
w = int(0.8e-6 * FS); step = int(50e-6 * FS)
for k in range(0, m, step):
    s[k:k + w] = 1.0
s = np.ascontiguousarray(s * (2 ** 14), np.complex64)
sdr.tx_cyclic_buffer = True
sdr.tx(s)
print(">>> PROVA 2: zero-span a 1030: treno CONTINUO, impulso ogni 50 us.")
input("    [INVIO per la prova 3]\n")

# ---------- Prova 3: treno ciclico, 2 canali ----------
stop()
sdr.tx_enabled_channels = [0, 1]
sdr.tx_cyclic_buffer = True
sdr.tx([s, np.zeros_like(s)])
print(">>> PROVA 3: come la 2 ma a 2 canali. Deve restare CONTINUO.")
print("    Ctrl-C per fermare.")
try:
    while True:
        time.sleep(1)
except KeyboardInterrupt:
    stop()
    print("fermato")