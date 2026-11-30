#!/usr/bin/env python3
"""
tx.py - trasmissione su LibreSDR / AD9361 (canali TX).

SdrTx apre l'AD9361 (2 canali: Sigma + Omega) e trasmette la banda base generata
da interrogator.py, con portante a tx_lo (1030 MHz). Tre modalita' d'uscita:
  - 'cyclic' : buffer ciclico hardware (loop nel DMA, continuo e senza giunzioni).
  - 'stream' : un thread ri-inietta il buffer di continuo (garantito anche se il
               ciclico hardware non aggancia su certe versioni libiio/pyadi).
  - 'once'   : un solo passaggio (singolo treno).

Solo banda base in ingresso; lo scaling a int16 lo fa qui.
ATTENZIONE: usare in conduzione (cavo + attenuatori) o in gabbia schermata.
"""

import threading
import time
import numpy as np

try:
    import adi
    _HAVE_ADI = True
except Exception:
    _HAVE_ADI = False

TX_SCALE = 2 ** 14


def tx_available():
    return _HAVE_ADI


class SdrTx:
    def __init__(self, uri="ip:192.168.2.1", fs=20e6, lo=1030e6,
                 gain_db=-20.0, two_channel=True):
        if not _HAVE_ADI:
            raise RuntimeError("pyadi-iio (adi) non disponibile")
        self.two = two_channel
        self.sdr = adi.ad9361(uri=uri)                 # sempre ad9361 (LibreSDR/AD9361)
        self.sdr.sample_rate = int(fs)
        self.sdr.tx_lo = int(lo)
        self.sdr.tx_rf_bandwidth = int(min(fs, 18e6))
        if two_channel:
            self.sdr.tx_enabled_channels = [0, 1]
            self.sdr.tx_hardwaregain_chan0 = float(gain_db)
            self.sdr.tx_hardwaregain_chan1 = float(gain_db)
        else:
            self.sdr.tx_enabled_channels = [0]         # 1 canale: ricetta ciclica validata
            self.sdr.tx_hardwaregain_chan0 = float(gain_db)
        self._stream = False
        self._thr = None
        self._buf = None              # mantiene il riferimento (anti-GC)
        self._tx_on = False

    def set_lo(self, lo):
        self.sdr.tx_lo = int(lo)

    def set_gain(self, gain_db):
        self.sdr.tx_hardwaregain_chan0 = float(gain_db)
        if self.two:
            self.sdr.tx_hardwaregain_chan1 = float(gain_db)

    def set_fs(self, fs):
        self.sdr.sample_rate = int(fs)
        self.sdr.tx_rf_bandwidth = int(min(fs, 18e6))

    def _scaled(self, sum_bb, ctrl_bb):
        s = np.ascontiguousarray(np.asarray(sum_bb, np.complex64) * TX_SCALE, np.complex64)
        if self.two:
            if ctrl_bb is None:
                ctrl_bb = np.zeros_like(sum_bb)
            c = np.ascontiguousarray(np.asarray(ctrl_bb, np.complex64) * TX_SCALE, np.complex64)
            return [s, c]
        return s

    def transmit(self, sum_bb, ctrl_bb=None, mode="cyclic"):
        """mode in {'cyclic','stream','once'}."""
        self.stop()
        data = self._scaled(sum_bb, ctrl_bb)
        self._buf = data
        if mode == "stream":
            self.sdr.tx_cyclic_buffer = False
            self._stream = True

            def worker():
                fails = 0
                while self._stream:
                    try:
                        self.sdr.tx(data)        # ri-inietta in continuo
                        fails = 0
                    except Exception:
                        fails += 1
                        if fails > 50:           # errore persistente: esci
                            break
                        time.sleep(0.002)        # underrun transitorio: ritenta
            self._thr = threading.Thread(target=worker, daemon=True)
            self._thr.start()
        elif mode == "once":
            self.sdr.tx_cyclic_buffer = False
            self.sdr.tx(data)
        else:                                    # cyclic
            self.sdr.tx_enabled_channels = [0, 1] if self.two else [0]
            self.sdr.tx_cyclic_buffer = True     # PRIMA di tx()
            self.sdr.tx(data)
        self._tx_on = True

    def cw(self, freq_offset_hz=1e6, scale=0.9, chan=0):
        """Portante continua PURA via DDS dell'FPGA: nessun buffer/DMA host.
        E' il test decisivo: se questa e' continua, la catena TX funziona e il
        problema e' solo il percorso a buffer (ciclico/stream)."""
        self.stop()
        try:
            self.sdr.dds_single_tone(int(freq_offset_hz), float(scale), int(chan))
            if self.two:
                self.sdr.dds_single_tone(int(freq_offset_hz), float(scale), 1)
        except Exception as e:
            raise RuntimeError(f"DDS non disponibile: {e}")
        self._tx_on = True

    def _dds_off(self):
        try:
            self.sdr.dds_single_tone(0, 0.0, 0)
            if self.two:
                self.sdr.dds_single_tone(0, 0.0, 1)
        except Exception:
            pass

    def stop(self):
        self._stream = False
        if self._thr is not None:
            try:
                self._thr.join(timeout=1.0)
            except Exception:
                pass
            self._thr = None
        self._dds_off()
        try:
            self.sdr.tx_destroy_buffer()
        except Exception:
            pass
        self._tx_on = False

    def close(self):
        self.stop()
        try:
            del self.sdr
        except Exception:
            pass