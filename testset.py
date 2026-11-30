#!/usr/bin/env python3
"""
testset.py - primitive di misura "stile IFR-6000" (transponder ramp test).

Funzioni di analisi su IQ catturati (testabili a parte). Le misure assolute
(potenza in dBm, frequenza assoluta, MTL) richiedono un offset di calibrazione
ricavato con strumenti di riferimento; quelle relative/temporali sono dirette.

Convenzioni: iq complesso in banda base (LO = frequenza ricevitore). 'fs' in Hz.
"""

import numpy as np


# ------------------------------------------------------------------ #
#  Allineamento e impulsi                                            #
# ------------------------------------------------------------------ #
def align_lag(sent_env, recv_env):
    """Ritardo (campioni) di recv rispetto a sent via correlazione incrociata."""
    a = sent_env - sent_env.mean(); b = recv_env - recv_env.mean()
    n = 1 << int(np.ceil(np.log2(len(a) + len(b))))
    A = np.fft.rfft(a, n); B = np.fft.rfft(b, n)
    x = np.fft.irfft(B * np.conj(A), n)
    return int(np.argmax(x))


def rise_fall_time(env, fs, lo=0.1, hi=0.9):
    """Tempi di salita/discesa 10-90% (us) del primo impulso in 'env'."""
    sps = fs / 1e6
    pk = env.max()
    if pk <= 0:
        return None, None
    thr = 0.5 * pk
    on = np.flatnonzero(env > thr)
    if len(on) == 0:
        return None, None
    i0, i1 = on[0], on[-1]
    base = float(np.percentile(env, 5))
    amp = pk - base

    def cross(seg_idx, level, rising):
        lv = base + level * amp
        for k in range(len(seg_idx) - 1):
            a, b = env[seg_idx[k]], env[seg_idx[k + 1]]
            if (rising and a <= lv <= b) or (not rising and a >= lv >= b):
                f = 0.0 if b == a else (lv - a) / (b - a)
                return seg_idx[k] + f
        return None
    w = int(2 * sps)
    up = list(range(max(i0 - w, 0), min(i0 + w, len(env))))
    dn = list(range(max(i1 - w, 0), min(i1 + w, len(env))))
    t10 = cross(up, lo, True); t90 = cross(up, hi, True)
    f90 = cross(dn, hi, False); f10 = cross(dn, lo, False)
    rt = (t90 - t10) / sps if (t10 is not None and t90 is not None) else None
    ft = (f10 - f90) / sps if (f10 is not None and f90 is not None) else None
    return rt, ft


# ------------------------------------------------------------------ #
#  Frequenza e potenza                                               #
# ------------------------------------------------------------------ #
def freq_error_hz(iq, fs, env=None):
    """Errore di frequenza della portante (Hz) dalla pendenza di fase su un
    tratto a inviluppo costante (sommo dei campioni piu' forti)."""
    mag = np.abs(iq) if env is None else env
    pk = mag.max()
    if pk <= 0:
        return 0.0
    sel = np.flatnonzero(mag > 0.7 * pk)
    if len(sel) < 8:
        return 0.0
    # usa il tratto contiguo piu' lungo (un singolo impulso)
    splits = np.split(sel, np.flatnonzero(np.diff(sel) > 1) + 1)
    seg = max(splits, key=len)
    if len(seg) < 8:
        return 0.0
    z = iq[seg]
    dphi = np.angle(z[1:] * np.conj(z[:-1]))     # differenza di fase campione-campione
    return float(np.median(dphi) * fs / (2 * np.pi))


def power_dbfs(iq, full_scale=2 ** 15):
    """Potenza di picco in dBFS rispetto al fondo scala dell'ADC."""
    pk = np.abs(iq).max()
    if pk <= 0:
        return -200.0
    return 20.0 * np.log10(pk / full_scale)


def to_dbm(dbfs, cal_offset_db=0.0):
    """dBFS -> dBm applicando l'offset di calibrazione (ricavato con power meter)."""
    return dbfs + cal_offset_db


# ------------------------------------------------------------------ #
#  Ritardo di replica                                                #
# ------------------------------------------------------------------ #
def reply_delay_us(env, fs, t_ref_us, thr_frac=0.5):
    """Ritardo (us) dal riferimento t_ref_us al fronte della prima replica."""
    sps = fs / 1e6
    i_ref = int(t_ref_us * sps)
    pk = env[i_ref:].max() if i_ref < len(env) else 0
    if pk <= 0:
        return None
    thr = thr_frac * pk
    after = np.flatnonzero(env[i_ref:] > thr)
    if len(after) == 0:
        return None
    le = i_ref + after[0]
    # interpolazione sul fronte
    if le > 0 and env[le] != env[le - 1]:
        f = (thr - env[le - 1]) / (env[le] - env[le - 1])
        le = le - 1 + f
    return (le / sps) - t_ref_us


# ------------------------------------------------------------------ #
#  Demodulazione DPSK del P6 (verifica del segnale Mode S generato)  #
# ------------------------------------------------------------------ #
def dpsk_demod(iq, fs, p6_le_us, n_bits, sync_us=1.25, chip_us=0.25):
    """Demodula il P6 (un reversal di fase = '1'). p6_le_us = fronte del P6."""
    sps = fs / 1e6
    sync = p6_le_us + sync_us

    def ph(tus):
        k = int(round(tus * sps))
        k = min(max(k, 0), len(iq) - 1)
        return np.angle(iq[k])
    bits = []
    for kbit in range(n_bits):
        p0 = ph(sync + chip_us * kbit + chip_us * 0.5)
        p1 = ph(sync + chip_us * (kbit + 1) + chip_us * 0.5)
        d = abs(((p1 - p0 + np.pi) % (2 * np.pi)) - np.pi)
        bits.append(1 if d > np.pi / 2 else 0)
    return bits


def bits_to_bytes(bits):
    out = bytearray()
    for i in range(0, len(bits) - 7, 8):
        b = 0
        for j in range(8):
            b = (b << 1) | bits[i + j]
        out.append(b)
    return bytes(out)


# ------------------------------------------------------------------ #
#  SLS e MTL                                                          #
# ------------------------------------------------------------------ #
def sls_threshold(ratios_db, replied):
    """Da (P2/P1 in dB, ha_risposto) trova la transizione di soppressione.
    Atteso: risposta a basso P2/P1, soppressione a >= 0 dB."""
    pts = sorted(zip(ratios_db, replied))
    last_reply = None; first_supp = None
    for r, rep in pts:
        if rep:
            last_reply = r
        elif first_supp is None:
            first_supp = r
    return {"max_risposta_dB": last_reply, "min_soppressione_dB": first_supp}


def mtl_from_curve(powers_dbm, reply_pct, target=90.0):
    """Interpola il livello (dBm) al quale la percentuale di replica = target (MTL)."""
    pts = sorted(zip(powers_dbm, reply_pct))
    for (p0, y0), (p1, y1) in zip(pts, pts[1:]):
        if (y0 - target) * (y1 - target) <= 0 and y1 != y0:
            f = (target - y0) / (y1 - y0)
            return p0 + f * (p1 - p0)
    return None


def verify_generation(rs, rc, fs, mode, frame_bytes=None, p6_le_us=3.5,
                      cal_offset_db=0.0, sent_sum=None):
    """Verifica "da manuale" del segnale GENERATO e ricevuto in loopback:
    errore di frequenza, potenza di picco, tempi di fronte, DPSK bit-esatto."""
    rows = []
    se = np.abs(rs).astype(float)
    fe = freq_error_hz(rs, fs)
    rows.append(("Errore frequenza", f"{fe / 1e3:+.1f} kHz", "RX vs LO (spec tip. +/-1 MHz)", abs(fe) < 1e6))
    db = power_dbfs(rs)
    pv = f"{db:.1f} dBFS" if cal_offset_db == 0 else f"{to_dbm(db, cal_offset_db):.1f} dBm"
    rows.append(("Potenza picco Sigma", pv, "assoluta solo se calibrato", True))
    rt, ft = rise_fall_time(se, fs)
    rows.append(("Salita / discesa", f"{(rt or 0) * 1000:.0f} / {(ft or 0) * 1000:.0f} ns",
                 "risoluzione ~ 1/Fs", True))
    if mode == "Mode S" and frame_bytes is not None:
        le = p6_le_us
        if sent_sum is not None:
            lag = align_lag(np.abs(np.asarray(sent_sum, float)) if np.iscomplexobj(sent_sum) is False
                            else np.abs(sent_sum), se)
            le = p6_le_us + lag / (fs / 1e6)
        bs = [(b >> (7 - i)) & 1 for b in frame_bytes for i in range(8)]
        bits = dpsk_demod(rs, fs, le, len(bs))
        ber = sum(a != b for a, b in zip(bits, bs))
        rows.append(("DPSK P6 bit errati", f"{ber} / {len(bs)}", "0 = modulazione corretta", ber == 0))
    return rows
