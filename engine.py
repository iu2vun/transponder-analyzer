#!/usr/bin/env python3
"""
engine.py - motore di acquisizione + analizzatore di repliche.

Modello a "pesca" (anti-overflow): il worker deposita gli ultimi risultati in
buffer limitati protetti da mutex; la GUI li preleva con un timer.

Display della demodulata pilotato da TRIGGER sull'inviluppo: cattura una finestra
quando l'inviluppo supera il livello, la classifica (Mode S / Mode A/C) usando il
rilevamento sul buffer intero, misura gli impulsi (larghezza, spaziatura) e ne
assegna i nomi standard (F1, F2, ...). Senza trigger NON aggiorna -> niente rumore.

build_engine() ritorna la classe Engine (QThread).
"""

import time
from collections import deque
import numpy as np
import dsp_modes as dm
import dsp_spectrum as ds
import aircraft


def build_engine():
    from PySide6.QtCore import QThread, Signal, QMutex

    class Engine(QThread):
        error = Signal(str)
        status = Signal(str)

        def __init__(self, source, fs, center):
            super().__init__()
            self.source = source; self.fs = fs; self.center = center
            self.nfft = 4096; self.window = "hann"; self.navg = 4
            self.psd_smooth = 0.5; self.psd_interval = 0.03
            self.decode_enabled = True
            self.k_modes = 6.0; self.k_modeac = 8.0
            self.interp = 4
            # trigger sulla demodulata
            self.trig_auto = True
            self.trig_level = 100.0
            self.trig_k = 10.0
            self.trig_slope = "rising"
            self.trig_mode = "normal"          # normal | single
            self.trig_window_us = 130.0
            self.trig_pretrig_us = 2.0
            self.trig_armed = True
            self.kind_filter = "all"           # all | S | AC

            self._run = True; self._fs_built = None
            self._lock = QMutex()
            self._psd = None
            self._frames = deque(maxlen=32)
            self._logs = deque(maxlen=300)
            self._last_psd_t = 0.0; self._ema = None
            self.acdb = aircraft.AircraftDB()
            self._build_detectors()

        def _build_detectors(self):
            self.ms = dm.ModeSDetector(self.fs); self.ac = dm.ModeACDetector(self.fs)
            self._fs_built = self.fs

        def stop(self): self._run = False
        def arm(self): self.trig_armed = True

        def take_psd(self):
            self._lock.lock()
            try:
                r = self._psd; self._psd = None; return r
            finally:
                self._lock.unlock()

        def take_frames(self):
            self._lock.lock()
            try:
                r = list(self._frames); self._frames.clear(); return r
            finally:
                self._lock.unlock()

        def drain_logs(self):
            self._lock.lock()
            try:
                r = "\n".join(self._logs); self._logs.clear(); return r
            finally:
                self._lock.unlock()

        def aircraft_snapshot(self):
            self._lock.lock()
            try:
                return self.acdb.snapshot()
            finally:
                self._lock.unlock()

        def run(self):
            try:
                while self._run:
                    iq = self.source.rx()
                    if iq is None or len(iq) == 0:
                        continue
                    iq = np.asarray(iq, dtype=np.complex64)
                    if self.fs != self._fs_built:
                        self._build_detectors()
                    sps = self.fs / 1e6
                    now = time.time()

                    # ---- spettro (con smoothing, throttle) ----
                    psd_pack = None
                    if now - self._last_psd_t >= self.psd_interval:
                        freqs, psd = ds.compute_psd(iq, self.fs, self.nfft,
                                                    self.window, self.navg, dm.FULL_SCALE)
                        a = float(self.psd_smooth)
                        if a > 0 and self._ema is not None and len(self._ema) == len(psd):
                            self._ema = a * self._ema + (1 - a) * psd
                        else:
                            self._ema = psd.copy()
                        psd_pack = (freqs, self._ema.astype(np.float32), float(self.center))
                        self._last_psd_t = now

                    capture = None; new_logs = []; ms_infos = []
                    if self.decode_enabled:
                        # |iq| grezzo per i rivelatori (mediana = soglia di rumore reale)
                        mag_raw = np.abs(iq).astype(np.float64)
                        med = np.median(mag_raw)
                        sigma = 1.4826 * np.median(np.abs(mag_raw - med)) + 1e-9
                        # inviluppo a baseline ~0 per trigger e analisi
                        mag_env = mag_raw - med
                        np.clip(mag_env, 0, None, out=mag_env)
                        level = (self.trig_k * sigma) if self.trig_auto else float(self.trig_level)

                        # rilevamento sul buffer intero (log + classificazione)
                        dets = []; ms_infos = []
                        for p, info in self.ms.detect(mag_raw, self.k_modes):
                            dets.append((p, "S", info)); ms_infos.append(info)
                            new_logs.append(time.strftime("%H:%M:%S ")
                                            + dm.frame_label(info, "S") + "  " + info["hex"])
                        for p, info in self.ac.detect(mag_raw, self.k_modeac):
                            dets.append((p, "AC", {"squawk": info["squawk"], "alt": info["alt"]}))
                            new_logs.append(time.strftime("%H:%M:%S ") + dm.frame_label(info, "AC"))

                        # trigger sull'inviluppo (per-buffer; una replica e' << di un buffer)
                        if not (self.trig_mode == "single" and not self.trig_armed):
                            N = max(16, int(round(self.trig_window_us * sps)))
                            pre = int(round(self.trig_pretrig_us * sps))
                            if self.trig_slope == "rising":
                                cr = np.flatnonzero((mag_env[:-1] <= level) & (mag_env[1:] > level)) + 1
                            else:
                                cr = np.flatnonzero((mag_env[:-1] >= level) & (mag_env[1:] < level)) + 1
                            for idx in cr:
                                s0 = idx - pre
                                if s0 < 0 or s0 + N > len(mag_env):
                                    continue
                                # classificazione dalla detection nel range della finestra
                                cand = [d for d in dets if s0 <= d[0] < s0 + N]
                                if self.kind_filter != "all":
                                    cand = [d for d in cand if d[1] == self.kind_filter]
                                    if not cand:
                                        continue
                                kind = None; ref_t = 0.0; decode = None
                                if cand:
                                    p, kind, decode = min(cand, key=lambda d: abs(d[0] - idx))
                                    ref_t = (p - s0 - pre) / sps
                                elif self.kind_filter != "all":
                                    continue
                                base = iq[s0:s0 + N] - np.mean(iq[s0:s0 + N])
                                magw = np.abs(base)
                                tt = (np.arange(N) - pre) / sps
                                info = dm.analyze_capture(tt, magw, level, kind, ref_t, decode)
                                fct = max(1, int(self.interp))
                                disp = base if fct == 1 else dm.fft_resample_complex(base, fct)
                                env = np.abs(disp).astype(float)
                                td = (np.arange(len(env)) - pre * fct) / (sps * fct)
                                capture = (td, env, info)
                                if self.trig_mode == "single":
                                    self.trig_armed = False
                                break

                    if psd_pack is not None or capture is not None or new_logs or ms_infos:
                        self._lock.lock()
                        try:
                            if psd_pack is not None:
                                self._psd = psd_pack
                            if capture is not None:
                                self._frames.append(capture)
                            for l in new_logs:
                                self._logs.append(l)
                            for inf in ms_infos:
                                self.acdb.update(inf, now)
                        finally:
                            self._lock.unlock()
            except Exception as exc:
                self.error.emit(f"{type(exc).__name__}: {exc}")
            finally:
                self.source.close()

    return Engine