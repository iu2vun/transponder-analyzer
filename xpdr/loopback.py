#!/usr/bin/env python3
"""
loopback.py - ricevitore a 2 canali (Sigma/Omega) e self-test in loopback.

Usa UN SOLO oggetto adi.ad9361 per TX(2ch)+RX(2ch) simultanei: TX1->RX1 (somma),
TX2->RX2 (controllo). Trasmette un pattern noto, cattura, e verifica in automatico
spaziature, larghezze e rapporto SLS confrontando "inviato" vs "ricevuto".

Collegamento fisico: TX1->RX1 e TX2->RX2 con cavi + ATTENUATORE in serie (>=20 dB).
"""

import numpy as np

try:
    import adi
    _HAVE_ADI = True
except Exception:
    _HAVE_ADI = False

TX_SCALE = 2 ** 14

# tolleranze di verifica (us, tranne dB)
TOL = {"P1-P3": 0.10, "P1-P2": 0.10, "w(P1)": 0.12, "w(P2)": 0.12, "w(P3)": 0.12,
       "w(P5)": 0.15, "P6": 0.30, "Omega/Sigma": 1.5}


def available():
    return _HAVE_ADI


# ------------------------------------------------------------------ #
#  Analisi (riusa le misure dell'analizzatore) - testabile a parte   #
# ------------------------------------------------------------------ #
def _bursts(pulses, gap_us=40.0):
    """Raggruppa gli impulsi in raffiche separate da gap > gap_us."""
    if not pulses:
        return []
    groups = [[pulses[0]]]
    for p in pulses[1:]:
        if p["center"] - groups[-1][-1]["center"] > gap_us:
            groups.append([p])
        else:
            groups[-1].append(p)
    return groups


def _first_full_burst(pulses, gap_us=40.0):
    """Ritorna la raffica con piu' impulsi (la piu' completa)."""
    g = _bursts(pulses, gap_us)
    return max(g, key=len) if g else []


def _bridge(env, fs, win_us=0.4):
    """Filtro di max (dilatazione) per colmare le tacche del DPSK nel P6."""
    w = int(win_us * fs / 1e6)
    if w < 2:
        return env
    pad = w // 2
    e = np.pad(env, (pad, pad), mode="edge")
    from numpy.lib.stride_tricks import sliding_window_view
    return sliding_window_view(e, w).max(axis=1)[:len(env)]


def extract_metrics(s, c, fs, mode):
    """Estrae le grandezze chiave dai due canali (banda base o ricevuto)."""
    import dsp_modes as dm
    sps = fs / 1e6
    t = np.arange(len(s)) / sps
    se = np.abs(s).astype(float); ce = np.abs(c).astype(float)
    d = {}
    if se.max() <= 0:
        return d
    ps = _first_full_burst(dm.measure_pulses_precise(t, se, 0.5 * se.max()))
    pc = _first_full_burst(dm.measure_pulses_precise(t, ce, 0.5 * ce.max())) if ce.max() > 0 else []
    if mode in ("Mode A", "Mode C"):
        if len(ps) >= 2:
            d["P1-P3"] = ps[1]["center"] - ps[0]["center"]
            d["w(P1)"] = ps[0]["width_us"]; d["w(P3)"] = ps[1]["width_us"]
        if pc:
            d["w(P2)"] = pc[0]["width_us"]
    else:
        if len(ps) >= 2:
            d["P1-P2"] = ps[1]["center"] - ps[0]["center"]; d["w(P1)"] = ps[0]["width_us"]
        # P6: misura su inviluppo "colmato" (le tacche DPSK non spezzano il P6)
        seb = _bridge(se, fs, 0.4)
        pb = _first_full_burst(dm.measure_pulses_precise(t, seb, 0.5 * seb.max()))
        longp = [p["width_us"] for p in pb if p["width_us"] > 3.0]
        if longp:
            d["P6"] = max(longp)
        if pc:
            d["w(P5)"] = pc[0]["width_us"]
    if se.max() > 0 and ce.max() > 0:
        d["Omega/Sigma"] = 20 * np.log10(ce.max() / se.max())
    return d


def selftest_report(sent, recv, fs, mode):
    """Confronta inviato vs ricevuto. Ritorna righe (nome, dettaglio, esito, ok)."""
    a = extract_metrics(sent[0], sent[1], fs, mode)
    b = extract_metrics(recv[0], recv[1], fs, mode)
    rows = []
    for k in a:
        unit = "dB" if k == "Omega/Sigma" else "us"
        tol = TOL.get(k, 0.2)
        if k in b:
            ok = abs(a[k] - b[k]) <= tol
            rows.append((k, f"inviato {a[k]:.3f} / ricevuto {b[k]:.3f} {unit}",
                         "OK" if ok else f"FUORI TOLL. (+/-{tol}{unit})", ok))
        else:
            rows.append((k, f"inviato {a[k]:.3f} {unit} / ricevuto: assente", "ASSENTE", False))
    return rows


def simulate_rx(s, c, fs, delay_us=5.0, noise=0.004, gain=0.7, bw_taps=9, seed=0):
    """Emula la catena RX (ritardo + banda limitata + rumore) per collaudo offline."""
    rng = np.random.default_rng(seed)
    d = int(delay_us * fs / 1e6)
    k = np.hanning(bw_taps); k = k / k.sum()
    out = []
    for x in (s, c):
        y = np.roll(np.asarray(x, np.complex64), d) * gain
        y = np.convolve(y, k, "same").astype(np.complex64)
        y = y + (rng.standard_normal(len(y)) + 1j * rng.standard_normal(len(y))).astype(np.complex64) * noise
        out.append(y)
    return out[0], out[1]


# ------------------------------------------------------------------ #
#  Hardware: TX(2ch)+RX(2ch) su un solo AD9361                        #
# ------------------------------------------------------------------ #
class Loopback:
    def __init__(self, uri="ip:192.168.2.1", fs=20e6, freq=1030e6,
                 tx_gain=-30.0, rx_gain=30.0):
        if not _HAVE_ADI:
            raise RuntimeError("pyadi-iio (adi) non disponibile")
        self.fs = fs
        self.sdr = adi.ad9361(uri=uri)
        self.sdr.sample_rate = int(fs)
        self.sdr.tx_lo = int(freq); self.sdr.rx_lo = int(freq)
        self.sdr.tx_rf_bandwidth = int(min(fs, 18e6))
        self.sdr.rx_rf_bandwidth = int(min(fs, 18e6))
        self.sdr.tx_enabled_channels = [0, 1]
        self.sdr.rx_enabled_channels = [0, 1]
        for ch in ("chan0", "chan1"):
            setattr(self.sdr, f"gain_control_mode_{ch}", "manual")
            setattr(self.sdr, f"rx_hardwaregain_{ch}", float(rx_gain))
            setattr(self.sdr, f"tx_hardwaregain_{ch}", float(tx_gain))

    def capture(self, sum_bb, ctrl_bb, flush=6):
        """Trasmette ciclicamente (sum,ctrl) e cattura (rx_sum, rx_ctrl)."""
        self.sdr.rx_buffer_size = int(max(2 * len(sum_bb), 1 << 15))
        try:
            self.sdr.tx_destroy_buffer()
        except Exception:
            pass
        self.sdr.tx_cyclic_buffer = True
        s = (np.asarray(sum_bb, np.complex64) * TX_SCALE).astype(np.complex64)
        c = (np.asarray(ctrl_bb, np.complex64) * TX_SCALE).astype(np.complex64)
        self.sdr.tx([s, c])
        for _ in range(flush):                 # scarta i primi buffer (transitorio AGC/TX)
            self.sdr.rx()
        data = self.sdr.rx()
        rx_sum, rx_ctrl = data[0], data[1]
        return np.asarray(rx_sum, np.complex64), np.asarray(rx_ctrl, np.complex64)

    def close(self):
        try:
            self.sdr.tx_destroy_buffer()
        except Exception:
            pass
        try:
            del self.sdr
        except Exception:
            pass