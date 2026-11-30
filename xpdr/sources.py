#!/usr/bin/env python3
"""
sources.py - sorgenti IQ condivise (demo e LibreSDR). Nessuna dipendenza Qt.

Ogni sorgente espone:  set_params(center_hz, fs, gain)  ,  rx() -> np.complex64 ,  close()
"""

import numpy as np
import dsp_modes as dm


def scan_sdr():
    """Elenca i dispositivi SDR raggiungibili via libiio (USB/locale/rete).
    Ritorna lista di (uri, descrizione). 'demo' e' sempre in testa."""
    found = [("demo", "Sorgente dimostrativa (nessun hardware)")]
    try:
        import iio
        ctxs = iio.scan_contexts()           # {uri: descrizione}
        for uri, desc in ctxs.items():
            found.append((uri, desc))
    except Exception as exc:
        found.append(("", f"(scan non disponibile: {exc})"))
    return found


class DemoSource:
    """Stream sintetico: rumore + un tono CW (per spettro/waterfall) + frame 1090."""
    DF17 = "8D4840D6202CC371C32CE0576098"

    def __init__(self, fs=8e6, center=1090e6, n=1 << 16):
        self.fs = fs; self.center = center; self.n = int(n); self.k0 = 0
        self.rng = np.random.default_rng()
        self.signal = "all"        # all | S | A | C
        self.demo_squawk = 7421
        self.demo_alt = 37000
        self.addr = "4840D6"
        self._sidx = 0

    def _modes_frames(self):
        """Lista (nome, hex) dei vari DF Mode S per lo stesso aereo (4840D6)."""
        a = self.addr
        # posizione (CPR pari/dispari) e velocita': riuso payload ADS-B reali validati
        pos_e = dm.readdr_adsb("8D40621D58C382D690C8AC2863A7", a).hex()
        pos_o = dm.readdr_adsb("8D40621D58C386435CC412692AD6", a).hex()
        vel = dm.readdr_adsb("8D485020994409940838175B284F", a).hex()
        return [
            ("DF17", self.DF17),
            ("POS-E", pos_e),
            ("POS-O", pos_o),
            ("VEL", vel),
            ("DF11", dm.build_modes_frame(11, a).hex()),
            ("DF4",  dm.build_modes_frame(4, a, ac_bits=dm.ac_encode_altitude(self.demo_alt)).hex()),
            ("DF5",  dm.build_modes_frame(5, a, id_bits=dm.id_encode_squawk(self.demo_squawk)).hex()),
            ("DF20", dm.build_modes_frame(20, a, ac_bits=dm.ac_encode_altitude(self.demo_alt)).hex()),
            ("DF21", dm.build_modes_frame(21, a, id_bits=dm.id_encode_squawk(self.demo_squawk)).hex()),
        ]

    def set_params(self, center=None, fs=None, gain=None):
        if center is not None: self.center = center
        if fs is not None: self.fs = fs

    def set_signal(self, sig):
        self.signal = sig

    def set_buffer(self, n):
        self.n = int(n)

    def _place(self, env, f):
        n = len(env)
        p = int(self.rng.integers(0, max(1, n - len(f))))
        env[p:p + len(f)] = np.maximum(env[p:p + len(f)], f)

    def rx(self):
        n = self.n; sps = self.fs / 1e6
        env = np.zeros(n, dtype=np.float32)
        sig = self.signal
        if sig == "all":
            if self.rng.random() < 0.6:
                self._place(env, 0.5 * dm.gen_modes_ook(self.DF17, sps))
            elif self.rng.random() < 0.6:
                fr = self._modes_frames()[1:]                 # DF11/4/5/20/21 a rotazione
                _, hx = fr[self._sidx % len(fr)]; self._sidx += 1
                self._place(env, 0.5 * dm.gen_modes_ook(hx, sps))
            if self.rng.random() < 0.5:
                self._place(env, 0.45 * dm.gen_modeac_ook(7000 + int(self.rng.integers(0, 7)), sps))
        elif sig == "S":
            fr = self._modes_frames()
            _, hx = fr[self._sidx % len(fr)]; self._sidx += 1   # gira su tutti i DF
            self._place(env, 0.5 * dm.gen_modes_ook(hx, sps))
        elif sig == "A":
            self._place(env, 0.45 * dm.gen_modeac_ook(self.demo_squawk, sps))
        elif sig == "C":
            self._place(env, 0.45 * dm.gen_modec_ook(self.demo_alt, sps))
        k = np.arange(n) + self.k0; self.k0 += n
        # leggero filtraggio: gli impulsi reali sono limitati in banda dalla SDR
        kl = max(1, int(round(0.2 * sps)))
        if kl > 1:
            ker = np.hanning(2 * kl + 1); ker = ker / ker.sum()
            env = np.convolve(env, ker, mode="same").astype(np.float32)
        bursts = env * np.exp(1j * 0.3) * dm.FULL_SCALE
        tone = 0.05 * dm.FULL_SCALE * np.exp(2j * np.pi * (1.5e6 / self.fs) * k)  # marcatore spettro
        noise = (self.rng.standard_normal(n) + 1j * self.rng.standard_normal(n)) * (0.02 * dm.FULL_SCALE)
        return (bursts + tone + noise).astype(np.complex64)

    def close(self):
        pass


class SdrSource:
    """LibreSDR / Pluto via pyadi-iio."""
    def __init__(self, uri, fs=8e6, center=1090e6, gain=64, n=1 << 16):
        import adi
        self.sdr = adi.Pluto(uri)
        self.fs = fs; self.center = center
        self.sdr.rx_lo = int(center)
        self.sdr.sample_rate = int(fs)
        self.sdr.rx_rf_bandwidth = int(min(fs, 8e6))
        self.sdr.gain_control_mode_chan0 = "manual"
        self.sdr.rx_hardwaregain_chan0 = float(gain)
        self.sdr.rx_buffer_size = int(n)

    def set_params(self, center=None, fs=None, gain=None):
        if center is not None:
            self.center = center; self.sdr.rx_lo = int(center)
        if fs is not None:
            self.fs = fs; self.sdr.sample_rate = int(fs)
            self.sdr.rx_rf_bandwidth = int(min(fs, 8e6))
        if gain is not None:
            self.sdr.rx_hardwaregain_chan0 = float(gain)

    def set_buffer(self, n):
        self.sdr.rx_buffer_size = int(n)

    def rx(self):
        return self.sdr.rx()

    def close(self):
        try:
            del self.sdr
        except Exception:
            pass