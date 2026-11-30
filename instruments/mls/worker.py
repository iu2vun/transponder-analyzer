"""worker.py — acquisizione a blocchi e analisi MLS."""
from __future__ import annotations
from PySide6.QtCore import QThread, Signal

from .mls_dsp import measure_mls


class MLSWorker(QThread):
    measurement = Signal(object)
    error = Signal(str)

    def __init__(self, backend):
        super().__init__()
        self.backend = backend
        self._running = False

    def stop(self):
        self._running = False

    def run(self):
        self._running = True
        while self._running:
            try:
                iq = self.backend.read()
                fs = self.backend.sample_rate
                f_if = float(getattr(self.backend, "if_offset", 0.0))
                m = measure_mls(iq, fs, f_if)
                m.overload = bool(getattr(self.backend, "overload", False))
                m.peak_dbfs = float(getattr(self.backend, "peak_dbfs", m.rf_level))
                self.measurement.emit(m)
            except Exception as e:
                self.error.emit(str(e))
                self.msleep(300)
