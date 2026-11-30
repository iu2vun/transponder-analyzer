"""vor_gen.py — generatore VOR (CVOR/DVOR) per loopback/simulatore.

Composito (profondita' di modulazione AM dei vari elementi):
  m(t) = m_var·cos(2π·30·t + θ)                                  [30 Hz variabile]
       + m_sub·cos(2π·9960·t + (Δf/30)·sin(2π·30·t))             [sottoportante FM dal rif.]
       + m_id·keying(t)·cos(2π·1020·t)                           [ident Morse]
DVOR: il ruolo di 30 Hz AM e FM e' scambiato e il senso del bearing e' invertito;
ai fini della misura di fase il risultato e' equivalente con sign invertito.
"""
from __future__ import annotations
import numpy as np

F_VAR = 30.0
F_SUB = 9960.0
F_DEV = 480.0
F_IDENT = 1020.0

_MORSE = {"A": ".-", "B": "-...", "C": "-.-.", "D": "-..", "E": ".", "F": "..-.",
          "G": "--.", "H": "....", "I": "..", "J": ".---", "K": "-.-", "L": ".-..",
          "M": "--", "N": "-.", "O": "---", "P": ".--.", "Q": "--.-", "R": ".-.",
          "S": "...", "T": "-", "U": "..-", "V": "...-", "W": ".--", "X": "-..-",
          "Y": "-.--", "Z": "--..", "0": "-----", "1": ".----", "2": "..---",
          "3": "...--", "4": "....-", "5": ".....", "6": "-....", "7": "--...",
          "8": "---..", "9": "----."}


def _ident_keying(text, fs, n, dit=0.1):
    if not text:
        return np.zeros(n)
    seq = []
    for ch in text.upper():
        for sym in _MORSE.get(ch, ""):
            seq.append((1, 1 if sym == "." else 3)); seq.append((0, 1))
        seq.append((0, 2))
    pat = []
    for st, u in seq:
        pat += [st] * int(round(u * dit * fs))
    pat = np.array(pat or [0], float)
    out = np.zeros(n)
    out[:min(n, len(pat))] = pat[:n]
    return out


def _ident_units(text):
    u = 0
    for ch in text.upper():
        for sym in _MORSE.get(ch, ""):
            u += (1 if sym == "." else 3) + 1
        u += 2
    return u + 4


def ident_buffer_dur(text, dit=0.1, min_dur=1.0, max_dur=8.0):
    if not text:
        return min_dur
    need = _ident_units(text) * dit + 0.6
    return float(min(max_dur, max(min_dur, np.ceil(need))))


def gen_vor(bearing_deg, fs, dur, mode="CVOR", m_var=0.30, m_sub=0.30,
            f_dev=F_DEV, ident="", ident_depth=0.07, ident_freq=F_IDENT,
            f_offset=0.0, var_on=True, ref_on=True, ident_on=True):
    """IQ complesso di un VOR con il rilevamento dato (gradi)."""
    n = int(fs * dur)
    t = np.arange(n) / fs
    theta = np.radians(bearing_deg)
    beta = f_dev / F_VAR
    sign = 1.0 if mode.upper() == "CVOR" else -1.0
    m = np.zeros(n)
    if var_on:
        m = m + m_var * np.cos(2 * np.pi * F_VAR * t + sign * theta)
    if ref_on:
        m = m + m_sub * np.cos(2 * np.pi * F_SUB * t + beta * np.sin(2 * np.pi * F_VAR * t))
    if ident and ident_on:
        dit = min(0.1, max(0.04, dur * 0.9 / max(1, _ident_units(ident))))
        m = m + ident_depth * _ident_keying(ident, fs, n, dit=dit) * np.cos(2 * np.pi * ident_freq * t)
    iq = (1.0 + m).astype(np.complex128)
    if f_offset:
        iq = iq * np.exp(1j * 2 * np.pi * f_offset * t)
    return iq / np.max(np.abs(iq))
