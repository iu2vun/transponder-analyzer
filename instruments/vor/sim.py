"""sim.py — backend simulato VOR (IF sintetico con spur DC e rumore).
I backend reali (PyadiBackend/UhdBackend) e lo scan sono quelli del pacchetto ILS,
che sono indipendenti dallo strumento (sintonizzano e catturano IQ e basta)."""
from __future__ import annotations
import numpy as np
from .vor_gen import gen_vor, ident_buffer_dur


class VorSimBackend:
    def __init__(self, bearing=123.0, mode="CVOR", ident="VOR", snr_db=30.0,
                 sample_rate=1_000_000, chunk_time=0.25):
        self.bearing = bearing; self.mode = mode; self.ident = ident
        self.snr_db = snr_db
        self.sample_rate = float(sample_rate); self.chunk_time = float(chunk_time)
        self.if_offset = 50_000.0; self._buf = None; self._idx = 0
        self.overload = False; self.peak_dbfs = -10.0

    def open(self): pass
    def close(self): pass

    def configure_rx(self, freq_hz, gain, if_offset=50_000.0, bandwidth=200_000):
        self.if_offset = float(if_offset)
        dur = ident_buffer_dur(self.ident)
        self._buf = gen_vor(self.bearing, self.sample_rate, dur, mode=self.mode,
                            ident=self.ident, f_offset=self.if_offset)
        self._idx = 0

    def read(self):
        n = int(self.sample_rate * self.chunk_time)
        if self._buf is None:
            self.configure_rx(0, 0, self.if_offset)
        idx = np.arange(self._idx, self._idx + n) % len(self._buf)
        self._idx = (self._idx + n) % len(self._buf)
        p = np.mean(np.abs(self._buf) ** 2)
        nstd = np.sqrt(p / (2 * 10 ** (self.snr_db / 10)))
        noise = nstd * (np.random.randn(n) + 1j * np.random.randn(n))
        return self._buf[idx] + (0.6 + 0.4j) + noise

    def configure_tx(self, *a, **k): pass
    def transmit_cyclic(self, iq): print(f"[VOR-SIM] Tx {len(iq)} campioni (no-op)")
    def stop_tx(self): pass
