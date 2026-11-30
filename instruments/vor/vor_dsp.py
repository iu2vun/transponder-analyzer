"""
vor_dsp.py — DSP dedicato al VOR (VHF Omnidirectional Range), 108–118 MHz, AM.

Il rilevamento (radial/bearing) e' codificato nello SFASAMENTO tra due segnali a
30 Hz:
  * VARIABILE  : AM diretta a 30 Hz (profondita' ~30%), la cui fase ruota con il
                 rilevamento dalla stazione;
  * RIFERIMENTO: 30 Hz che modula in FM (dev ±480 Hz, indice 16) una sottoportante
                 a 9960 Hz, la quale a sua volta modula in AM la portante (~30%).
Sull'asse Nord magnetico i due 30 Hz sono in fase; bearing = fase(variabile) −
fase(riferimento). Convenzione CVOR; per il DVOR il senso e' invertito.

Catena di ricezione pulita identica a ILS/MLS: offset tuning → rimozione spur DC →
downconversion → decimazione → filtro di canale (largo ~13 kHz per contenere la
sottoportante 9960 e le sue bande FM) → demod AM d'inviluppo → misure coerenti via
DFT a singolo bin su finestra di 1 s (30 Hz = 30 cicli interi → bin esatto).
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.signal import butter, sosfiltfilt

F_VAR = 30.0
F_SUB = 9960.0
F_DEV_NOM = 480.0          # deviazione FM nominale della sottoportante
F_IDENT = 1020.0


# ----------------------------------------------------------------- primitive
def _sos_lp(fc, fs, order=8):
    return butter(order, fc / (fs / 2), btype="low", output="sos")


def lowpass_complex(iq, fc, fs, order=8):
    sos = _sos_lp(fc, fs, order)
    return sosfiltfilt(sos, iq.real) + 1j * sosfiltfilt(sos, iq.imag)


def lowpass_real(x, fc, fs, order=8):
    return sosfiltfilt(_sos_lp(fc, fs, order), x)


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
def front_end(iq, fs_in, f_if, fs_out, ch_bw=13000.0):
    """Pulisce e porta a banda base un record IQ contiguo (~1 s).
    Banda di canale larga (~13 kHz) per contenere la sottoportante 9960 Hz e le
    sue bande laterali FM (fino a ~9960+qualche×480)."""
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
class VORMeasurement:
    bearing: float             # rilevamento (radial) in gradi 0..360
    m_var: float               # profondita' AM 30 Hz variabile
    m_sub: float               # profondita' AM sottoportante 9960
    fm_dev: float              # deviazione FM della sottoportante (Hz)
    fm_index: float            # indice di modulazione FM (dev/30)
    f_var: float; f_sub: float
    ident_depth: float; ident_freq: float
    carrier_offset: float
    rf_level_dbfs: float
    spec_freqs: np.ndarray
    spec_db: np.ndarray
    mode: str                  # 'CVOR' | 'DVOR'
    valid: bool


def _fm_demod_subcarrier(comp, fs, f_sub=F_SUB, bw=1500.0):
    """Downconverte la sottoportante a banda base e ritorna (inst, amp):
    inst = deviazione di frequenza istantanea (un 30 Hz);
    amp  = ampiezza della sottoportante (|z|·2 = profondita' AM della sottoportante,
    misurata sull'INTERA banda FM, non sul solo bin a 9960 Hz dove J0(beta) la
    sottostima)."""
    n = len(comp)
    t = np.arange(n) / fs
    z = comp * np.exp(-1j * 2 * np.pi * f_sub * t)     # +9960 -> 0
    z = lowpass_complex(z, bw, fs, order=8)
    phase = np.unwrap(np.angle(z))
    inst = np.diff(phase) * fs / (2 * np.pi)           # deviazione istantanea (Hz)
    inst = np.concatenate([inst[:1], inst])            # riallinea lunghezza
    amp = 2.0 * np.mean(np.abs(z))                      # ampiezza picco sottoportante
    return inst, amp


def measure_vor(iq, fs, mode="CVOR", cal_offset_deg=0.0):
    n = len(iq)
    env = np.abs(iq)
    dc = np.mean(env) + 1e-12
    comp = env - dc

    mag = np.abs(np.fft.rfft(comp))
    from scipy.signal.windows import blackmanharris
    w = blackmanharris(n)
    spec = np.abs(np.fft.rfft(comp * w)) / np.sum(w) * 2.0
    spec_db = 20 * np.log10(spec / dc + 1e-12)

    # --- 30 Hz variabile (AM diretta) ---
    var_ph = tone_phasor(comp, F_VAR, fs)
    m_var = np.abs(var_ph) / dc
    phi_var = np.angle(var_ph)
    f_var = _peak_freq(mag, fs, n, 25, 35)

    # --- sottoportante 9960 (AM) e riferimento FM ---
    f_sub = _peak_freq(mag, fs, n, F_SUB - 200, F_SUB + 200)
    inst, sub_amp = _fm_demod_subcarrier(comp, fs)
    m_sub = sub_amp / dc
    inst = inst - np.mean(inst)
    ref_ph = tone_phasor(inst, F_VAR, fs)
    fm_dev = np.abs(ref_ph)                 # ampiezza del 30 Hz = deviazione di picco
    phi_ref = np.angle(ref_ph)
    fm_index = fm_dev / F_VAR

    # --- bearing ---
    sign = 1.0 if mode.upper() == "CVOR" else -1.0
    bearing = np.degrees(sign * (phi_var - phi_ref)) + cal_offset_deg
    bearing = bearing % 360.0

    # --- ident / voce ---
    ident_freq = _peak_freq(mag, fs, n, 800, 1300)
    ident_depth = np.abs(tone_phasor(comp, ident_freq, fs)) / dc if ident_freq else 0.0

    # --- carrier offset ---
    cspec = np.fft.fftshift(np.abs(np.fft.fft(iq * blackmanharris(n))))
    cfreq = np.fft.fftshift(np.fft.fftfreq(n, 1.0 / fs))
    msk = np.abs(cfreq) < 400
    idx = np.where(msk)[0]
    carrier_offset = float(cfreq[idx[np.argmax(cspec[msk])]])

    rf_level = 20 * np.log10(np.sqrt(np.mean(env**2)) + 1e-12)
    valid = (m_var > 0.02) and (m_sub > 0.02)
    return VORMeasurement(float(bearing), float(m_var), float(m_sub),
                          float(fm_dev), float(fm_index), float(f_var), float(f_sub),
                          float(ident_depth), float(ident_freq),
                          float(carrier_offset), float(rf_level),
                          np.fft.rfftfreq(n, 1.0 / fs), spec_db, mode, bool(valid))
