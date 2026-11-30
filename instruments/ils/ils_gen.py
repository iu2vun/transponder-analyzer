"""ils_gen.py — generatore ILS (toni 90/150 Hz) per loopback, con tone delete."""
from __future__ import annotations
import numpy as np

F90, F150 = 90.0, 150.0

_MORSE = {"A": ".-", "B": "-...", "C": "-.-.", "D": "-..", "E": ".", "F": "..-.",
          "G": "--.", "H": "....", "I": "..", "J": ".---", "K": "-.-", "L": ".-..",
          "M": "--", "N": "-.", "O": "---", "P": ".--.", "Q": "--.-", "R": ".-.",
          "S": "...", "T": "-", "U": "..-", "V": "...-", "W": ".--", "X": "-..-",
          "Y": "-.--", "Z": "--..", "0": "-----", "1": ".----", "2": "..---",
          "3": "...--", "4": "....-", "5": ".....", "6": "-....", "7": "--...",
          "8": "---..", "9": "----."}


def _ident_keying(text, fs, n, dit=0.1):
    """Un ident seguito da silenzio fino a n (niente tiling): su buffer ciclico
    da' un ident per loop separato da un lungo gap, senza tagli per il decoder."""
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


def _fit_dit(text, dur, dit_max=0.1):
    u = _ident_units(text)
    return min(dit_max, max(0.02, dur * 0.92 / u)) if u else dit_max


def ident_buffer_dur(text, dit=0.1, min_dur=1.0, max_dur=8.0):
    if not text:
        return min_dur
    need = _ident_units(text) * dit + 0.6
    return float(min(max_dur, max(min_dur, np.ceil(need))))


def gen_ils(ddm, sdm, fs, dur, ident="", ident_depth=0.10, ident_freq=1020.0,
            f_offset=0.0, t90_on=True, t150_on=True, ident_on=True):
    """IQ complesso di un ILS con DDM e SDM dati (m150-m90=DDM, m90+m150=SDM).

    tone delete:
      t90_on   : tono 90 Hz
      t150_on  : tono 150 Hz
      ident_on : ident 1020 Hz
    """
    n = int(fs * dur)
    t = np.arange(n) / fs
    m150 = (sdm + ddm) / 2.0
    m90 = (sdm - ddm) / 2.0
    m = 0.0
    if t90_on:
        m = m + m90 * np.cos(2 * np.pi * F90 * t)
    if t150_on:
        m = m + m150 * np.cos(2 * np.pi * F150 * t)
    if ident and ident_on:
        dit = _fit_dit(ident, dur)
        m = m + ident_depth * _ident_keying(ident, fs, n, dit=dit) * np.cos(2 * np.pi * ident_freq * t)
    iq = (1.0 + m).astype(np.complex128)
    if f_offset:
        iq = iq * np.exp(1j * 2 * np.pi * f_offset * t)
    return iq / np.max(np.abs(iq))
