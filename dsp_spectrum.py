#!/usr/bin/env python3
"""
dsp_spectrum.py - calcolo PSD (spettro) per spettro RF e waterfall. Nessuna dipendenza Qt.

compute_psd(iq, fs, nfft, window, navg, full_scale) ->
    (freq_offset_hz, psd_dBFS)
dove freq_offset_hz e' relativo alla frequenza centrale (0 = centro), ordinato
crescente; psd_dBFS = 0 dB per una sinusoide complessa a fondo scala.
"""

import numpy as np

_WINDOWS = ("hann", "hamming", "blackman", "rect")

def make_window(name, n):
    if name == "hann":
        return np.hanning(n)
    if name == "hamming":
        return np.hamming(n)
    if name == "blackman":
        return np.blackman(n)
    return np.ones(n)

def compute_psd(iq, fs, nfft=4096, window="hann", navg=4, full_scale=2048.0):
    iq = np.asarray(iq, dtype=np.complex64)
    nfft = int(nfft)
    if len(iq) < nfft:
        pad = np.zeros(nfft - len(iq), dtype=np.complex64)
        iq = np.concatenate([iq, pad])
    win = make_window(window, nfft).astype(np.float32)
    wnorm = np.sum(win) + 1e-12
    # quanti segmenti possiamo mediare
    maxseg = max(1, len(iq) // nfft)
    navg = max(1, min(int(navg), maxseg))
    acc = np.zeros(nfft, dtype=np.float64)
    for k in range(navg):
        seg = iq[k * nfft:(k + 1) * nfft]
        sp = np.fft.fftshift(np.fft.fft(seg * win))
        acc += (np.abs(sp) / wnorm) ** 2
    psd = acc / navg
    psd_db = 10.0 * np.log10(psd / (full_scale ** 2) + 1e-20)
    freqs = np.fft.fftshift(np.fft.fftfreq(nfft, d=1.0 / fs))
    return freqs, psd_db.astype(np.float32)