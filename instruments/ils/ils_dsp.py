"""
ils_dsp.py — DSP dedicato all'ILS (Localizer e Glideslope).

La guida e' codificata nella DDM (Difference in Depth of Modulation) tra i toni
a 90 e 150 Hz, in AM:
    m90, m150 = profondita' di modulazione dei due toni
    SDM = m90 + m150          (~0.40 nominale: 20% + 20% sull'asse)
    DDM = m150 - m90          (0 sull'asse/sul sentiero)
Fondo scala: Localizer 0.155 DDM, Glideslope 0.175 DDM (150 uA di deflessione).

Stessa catena di ricezione pulita del VOR: offset tuning -> rimozione spur ->
downconversion -> decimazione -> filtro di canale -> demod AM d'inviluppo ->
misure coerenti via DFT a singolo bin su finestra di 1 s (RBW ~1 Hz).
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.signal import butter, sosfiltfilt
from scipy.signal.windows import blackmanharris

F90, F150 = 90.0, 150.0
FULL_SCALE = {"loc": 0.155, "gs": 0.175}   # DDM al fondo scala
UA_FULL = 150.0                            # microampere al fondo scala


# ----------------------------------------------------------------- primitive
def _sos_lp(fc, fs, order=8):
    return butter(order, fc / (fs / 2), btype="low", output="sos")


def lowpass_complex(iq, fc, fs, order=8):
    sos = _sos_lp(fc, fs, order)
    return sosfiltfilt(sos, iq.real) + 1j * sosfiltfilt(sos, iq.imag)


def tone_phasor(x, f, fs):
    n = len(x)
    t = np.arange(n) / fs
    return np.dot(x, np.exp(-1j * 2 * np.pi * f * t)) * 2.0 / n


def _parab(mag, k):
    if k <= 0 or k >= len(mag) - 1:
        return 0.0
    a, b, c = mag[k - 1], mag[k], mag[k + 1]
    d = a - 2 * b + c
    return 0.5 * (a - c) / d if d != 0 else 0.0


def _peak_freq(mag, fs, n, f_lo, f_hi):
    k0, k1 = int(np.floor(f_lo * n / fs)), int(np.ceil(f_hi * n / fs))
    seg = mag[k0:k1 + 1]
    if len(seg) == 0:
        return 0.0
    kp = k0 + int(np.argmax(seg))
    return (kp + _parab(mag, kp)) * fs / n


# ----------------------------------------------------------------- front-end
def front_end(iq, fs_in, f_if, fs_out, ch_bw=5000.0):
    """Pulisce e porta a banda base un record IQ contiguo (~1 s).
    Per l'ILS la banda utile e' stretta (<=~3 kHz), quindi dopo la decimazione
    si applica un filtro di canale a ch_bw per abbassare ulteriormente il fondo."""
    if f_if != 0.0:
        iq = iq - np.mean(iq)
        n = np.arange(len(iq))
        iq = iq * np.exp(-1j * 2 * np.pi * f_if * n / fs_in)
    dec = int(round(fs_in / fs_out))
    if dec >= 2:
        iq = lowpass_complex(iq, fs_out * 0.46, fs_in, order=10)[::dec]
    return lowpass_complex(iq, ch_bw, fs_out, order=8)


# ----------------------------------------------------------------- misura
@dataclass
class ILSMeasurement:
    m90: float; f90: float
    m150: float; f150: float
    thd90: float; thd150: float
    sdm: float
    ddm: float                 # m150 - m90 (frazione)
    ddm_uA: float              # deflessione in microampere
    deflection: float          # -1..+1 (frazione del fondo scala)
    predominant: str           # '90' | '150' | '='
    ident_depth: float; ident_freq: float
    carrier_offset: float
    rf_level_dbfs: float
    spec_freqs: np.ndarray
    spec_db: np.ndarray
    channel: str
    valid: bool


def measure_ils(iq, fs, channel="loc"):
    n = len(iq)
    env = np.abs(iq)
    dc = np.mean(env) + 1e-12
    comp = env - dc

    C = np.fft.rfft(comp)
    mag = np.abs(C)
    freqs = np.fft.rfftfreq(n, 1.0 / fs)
    w = blackmanharris(n)
    spec = np.abs(np.fft.rfft(comp * w)) / np.sum(w) * 2.0
    spec_db = 20 * np.log10(spec / dc + 1e-12)

    m90 = np.abs(tone_phasor(comp, F90, fs)) / dc
    m150 = np.abs(tone_phasor(comp, F150, fs)) / dc
    f90 = _peak_freq(mag, fs, n, 80, 100)
    f150 = _peak_freq(mag, fs, n, 140, 160)
    # THD dei due toni (armoniche proprie, escluse le coincidenze tra 90 e 150)
    h90 = np.sqrt(sum(np.abs(tone_phasor(comp, F90 * k, fs))**2 for k in (2, 3, 4)))
    h150 = np.sqrt(sum(np.abs(tone_phasor(comp, F150 * k, fs))**2 for k in (2, 3, 4)))
    thd90 = h90 / (np.abs(tone_phasor(comp, F90, fs)) + 1e-12)
    thd150 = h150 / (np.abs(tone_phasor(comp, F150, fs)) + 1e-12)

    sdm = m90 + m150
    ddm = m150 - m90
    fs_full = FULL_SCALE.get(channel, 0.155)
    deflection = float(np.clip(ddm / fs_full, -1.5, 1.5))
    ddm_uA = deflection * UA_FULL
    pred = "=" if abs(ddm) < 0.002 else ("150" if ddm > 0 else "90")

    # ident / voce: tono dominante in 300-3500 Hz
    ident_freq = _peak_freq(mag, fs, n, 300, 3500)
    ident_depth = np.abs(tone_phasor(comp, ident_freq, fs)) / dc if ident_freq else 0.0

    # carrier offset
    cspec = np.fft.fftshift(np.abs(np.fft.fft(iq * blackmanharris(n))))
    cfreq = np.fft.fftshift(np.fft.fftfreq(n, 1.0 / fs))
    msk = np.abs(cfreq) < 400
    idx = np.where(msk)[0]
    carrier_offset = float(cfreq[idx[np.argmax(cspec[msk])]])

    rf_level = 20 * np.log10(np.sqrt(np.mean(env**2)) + 1e-12)
    valid = sdm > 0.02
    return ILSMeasurement(m90, f90, m150, f150, thd90, thd150, sdm, ddm, ddm_uA, deflection,
                          pred, ident_depth, ident_freq, carrier_offset,
                          float(rf_level), freqs, spec_db, channel, bool(valid))
