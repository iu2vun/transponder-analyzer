#!/usr/bin/env python3
"""
tx_diag.py - diagnostica TX autonoma per LibreSDR/AD9361 (SOLO radio, niente GUI,
niente RX, niente thread). Serve a capire perche' la trasmissione non resta
continua. Esegue una prova alla volta e RESTA in trasmissione finche' premi INVIO,
cosi' puoi misurare con calma (spettro/zero-span o rivelatore d'inviluppo).

Uso:
    python tx_diag.py [URI]         # es. python tx_diag.py ip:192.168.2.1
                                    #     python tx_diag.py usb:1.6.5

IMPORTANTE sulla misura: un oscilloscopio NON puo' mostrare direttamente 1090 MHz
(serve banda > 1 GHz). Per vedere se la portante e' continua usa:
  - un analizzatore di spettro in ZERO-SPAN a 1090 MHz (o 1091 per la DDS), oppure
  - un rivelatore d'inviluppo a diodo Schottky sull'ingresso dell'oscilloscopio.
Se guardi 1090 MHz "grezzo" sullo scope, una CW continua puo' apparire piatta/nulla
anche quando c'e': non e' un problema del software.
"""
import sys
import time

import numpy as np

URI = sys.argv[1] if len(sys.argv) > 1 else "ip:192.168.2.1"
LO = 1090e6
GAIN = -10.0            # attenuazione TX (dB); alza/abbassa secondo il tuo setup

try:
    import adi
except Exception as e:
    print("pyadi-iio non disponibile:", e); sys.exit(1)

print("URI:", URI)
print("pyadi-iio:", getattr(adi, "__version__", "?"))
try:
    import iio
    print("libiio:", getattr(iio, "version", getattr(iio, "__version__", "?")))
except Exception as e:
    print("libiio (modulo python) non importabile:", e)

print("Apro ad9361...")
sdr = adi.ad9361(uri=URI)
sdr.sample_rate = int(5e6)
sdr.tx_lo = int(LO)
sdr.tx_rf_bandwidth = int(4e6)
sdr.tx_enabled_channels = [0]
sdr.tx_hardwaregain_chan0 = GAIN
print(f"TX LO {sdr.tx_lo/1e6:.1f} MHz, Fs {sdr.sample_rate/1e6:.1f} Msps, "
      f"gain {sdr.tx_hardwaregain_chan0} dB")


def stop():
    try:
        sdr.dds_single_tone(0, 0.0, 0)
    except Exception:
        pass
    try:
        sdr.tx_destroy_buffer()
    except Exception:
        pass


def wait(msg):
    print(msg)
    try:
        input("    [INVIO per la prova successiva]\n")
    except EOFError:
        time.sleep(4)


# ---------------- Prova 1: DDS CW (nessun buffer/DMA) ----------------
stop()
print("\n=== PROVA 1: DDS CW (portante pura dal FPGA, nessun DMA) ===")
try:
    sdr.dds_single_tone(int(1e6), 0.9, 0)          # tono a +1 MHz -> 1091 MHz
    print("DDS attivata. A 1091 MHz deve esserci una PORTANTE CONTINUA.")
    print("Se NON e' continua qui, il problema e' device/driver/firmware o la misura,")
    print("non il software applicativo.")
except Exception as e:
    print("DDS FALLITA:", repr(e))
wait("")

# ---------------- Prova 2: buffer ciclico (treno di impulsi) ----------------
stop()
print("\n=== PROVA 2: buffer CICLICO (l'FPGA ripete il buffer) ===")
try:
    fs = sdr.sample_rate
    m = int(1e-3 * fs)                              # 1 ms
    s = np.zeros(m, np.complex64)
    w = max(1, int(0.8e-6 * fs)); step = int(50e-6 * fs)
    for k in range(0, m, step):
        s[k:k + w] = 1.0
    s = np.ascontiguousarray(s * (2 ** 14), np.complex64)
    sdr.tx_enabled_channels = [0]
    sdr.tx_cyclic_buffer = True
    print("tx_cyclic_buffer =", sdr.tx_cyclic_buffer)
    sdr.tx(s)
    print("A 1090 MHz (zero-span) deve esserci un TRENO CONTINUO, impulso ogni 50 us.")
    print("Se parte e si ferma -> il ciclico HW non aggancia su questa libiio/firmware.")
except Exception as e:
    print("CICLICO FALLITO:", repr(e))
wait("")

# ---------------- Prova 3: buffer singolo LUNGO (once) ----------------
stop()
print("\n=== PROVA 3: buffer SINGOLO lungo (un push, non ciclico) ===")
try:
    fs = sdr.sample_rate
    secs = 3.0
    m = int(secs * fs)
    s = np.zeros(m, np.complex64)
    w = max(1, int(0.8e-6 * fs)); step = int(50e-6 * fs)
    idx = np.arange(0, m - w, step)
    for k in idx:
        s[k:k + w] = 1.0
    s = np.ascontiguousarray(s * (2 ** 14), np.complex64)
    sdr.tx_cyclic_buffer = False
    print(f"Invio {secs:.0f} s di treno in un solo buffer ({m} campioni). "
          f"Deve trasmettere in modo continuo per ~{secs:.0f} s.")
    sdr.tx(s)
    print("Se questo e' continuo per la durata -> usa 'buffer singolo (once)' nell'app.")
except Exception as e:
    print("BUFFER SINGOLO FALLITO:", repr(e))
wait("")

# ---------------- Prova 4: re-iniezione (stream) ----------------
stop()
print("\n=== PROVA 4: RE-INIEZIONE (ripush continuo dello stesso buffer) ===")
try:
    fs = sdr.sample_rate
    m = int(20e-3 * fs)                             # 20 ms
    s = np.zeros(m, np.complex64)
    w = max(1, int(0.8e-6 * fs)); step = int(50e-6 * fs)
    for k in range(0, m - w, step):
        s[k:k + w] = 1.0
    s = np.ascontiguousarray(s * (2 ** 14), np.complex64)
    sdr.tx_cyclic_buffer = False
    print("Ripush per ~5 s. Deve restare (quasi) continuo.")
    t0 = time.time(); n = 0
    while time.time() - t0 < 5.0:
        sdr.tx(s); n += 1
    print(f"Push effettuati: {n} in 5 s.")
except Exception as e:
    print("STREAM FALLITO:", repr(e))

stop()
print("\nFine diagnostica. Riepilogo utile da riportare:")
print(" - quale prova (1..4) resta CONTINUA e quale no;")
print(" - eventuali eccezioni stampate sopra;")
print(" - versioni pyadi-iio / libiio stampate all'inizio;")
print(" - come misuri 1090 MHz (spettro zero-span? rivelatore a diodo? scope diretto?).")
