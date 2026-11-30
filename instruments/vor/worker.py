"""worker.py — acquisizione a finestra scorrevole per misura VOR fluida.

Riusa il decoder Morse robusto del pacchetto ILS (stesso identico modulo).
FS_OUT piu' alto dell'ILS (50 kSPS) per contenere la sottoportante 9960 Hz.
"""
from __future__ import annotations
import numpy as np
from PySide6.QtCore import QThread, Signal

from .vor_dsp import front_end, measure_vor
from ..ils.morse import IdentAccumulator, ident_envelope

FS_OUT = 50_000.0      # fs dopo decimazione (1 MHz / 20)
WINDOW_T = 1.0
IDENT_FS = 100.0


class VORWorker(QThread):
    measurement = Signal(object)
    error = Signal(str)

    def __init__(self, backend, mode="CVOR", cal_offset_deg=0.0, window_t=WINDOW_T):
        super().__init__()
        self.backend = backend
        self.mode = mode
        self.cal_offset_deg = float(cal_offset_deg)
        self.window_t = window_t
        self._ident = IdentAccumulator(fs_env=IDENT_FS, keep_s=25.0)
        self._running = False

    def stop(self):
        self._running = False

    def run(self):
        self._running = True
        ring = np.zeros(0, dtype=np.complex128)
        while self._running:
            try:
                chunk = self.backend.read()
                fs_in = self.backend.sample_rate
                need = int(fs_in * self.window_t)
                ring = np.concatenate((ring, chunk))[-need:]
                if len(ring) < need:
                    continue
                f_if = float(getattr(self.backend, "if_offset", 0.0))
                iq = front_end(ring, fs_in, f_if, FS_OUT)
                m = measure_vor(iq, FS_OUT, self.mode, self.cal_offset_deg)
                m.overload = bool(getattr(self.backend, "overload", False))
                m.peak_dbfs = float(getattr(self.backend, "peak_dbfs", -99.0))
                # ident Morse (1020 Hz keyato) sul tratto piu' recente, accumulato
                new_n = max(1, int(len(chunk) * FS_OUT / fs_in))
                comp_new = np.abs(iq[-new_n:]) - np.mean(np.abs(iq[-new_n:]))
                f_tone = m.ident_freq if 800 < m.ident_freq < 1300 else 1020.0
                amp, _ = ident_envelope(comp_new, FS_OUT, f_tone, hop=1.0 / IDENT_FS)
                self._ident.push(amp)
                m.ident_text = self._ident.decode()
                self.measurement.emit(m)
            except Exception as e:
                self.error.emit(str(e))
                self.msleep(300)
