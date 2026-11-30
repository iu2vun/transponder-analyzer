#!/usr/bin/env python3
"""
interrogator.py - generazione delle INTERROGAZIONI (uplink, 1030 MHz).

Genera la banda base complessa di un interrogatore SSR / Mode S, su due canali:
  - canale SOMMA (Sigma): fascio principale, contiene P1/P3 (A/C) o P1/P2/P6 (S)
  - canale CONTROLLO (Omega): pattern di controllo per l'SLS, contiene P2 (A/C)
    o P5 (S), ed eventualmente la replica ISLS di P1/P3.

Tutto e' parametrico: larghezze, spaziature, ampiezze, abilitazione del singolo
impulso, SLS e "eco" SLS. Mode S usa la modulazione DPSK del P6 (reversal di fase
ogni 0.25 us; un reversal = "1"). La parita' AP riusa il CRC standard di dsp_modes,
quindi si possono indirizzare interrogazioni a un transponder specifico.

NB: solo banda base. La portante a 1030 MHz la mette il TX dell'SDR (tx_lo).
"""

import numpy as np
import dsp_modes as dm

FULL_SCALE = 1.0          # ampiezza nominale (verra' scalata dal TX)


# ------------------------------------------------------------------ #
#  Impulso a fronti raised-cosine (banda base realistica)            #
# ------------------------------------------------------------------ #
def _add_pulse(buf, fs, t0_us, width_us, amp=1.0, rise_us=0.05):
    """Somma in 'buf' un impulso (ampiezza reale) con fronti raised-cosine."""
    sps = fs / 1e6
    n0 = t0_us * sps
    w = width_us * sps
    r = max(rise_us * sps, 1.0)
    a = int(np.floor(n0)); b = int(np.ceil(n0 + w))
    a = max(a, 0); b = min(b, len(buf))
    for i in range(a, b):
        x = i - n0                      # posizione dentro l'impulso (campioni)
        if x < 0 or x > w:
            env = 0.0
        elif x < r:                     # fronte di salita
            env = 0.5 * (1 - np.cos(np.pi * x / r))
        elif x > w - r:                 # fronte di discesa
            env = 0.5 * (1 - np.cos(np.pi * (w - x) / r))
        else:
            env = 1.0
        buf[i] += amp * env
    return buf


def _dpsk_p6(buf, fs, le_us, data_bits, amp=1.0,
             sync_us=1.25, chip_us=0.25, tail_us=1.0, rise_us=0.05):
    """Scrive il P6 DPSK in 'buf' (complesso). le_us = fronte di salita del P6.
    Sync reversal a le+sync_us; poi N chip a chip_us; un reversal = bit '1'."""
    sps = fs / 1e6
    n_bits = len(data_bits)
    length_us = sync_us + n_bits * chip_us + tail_us
    a = int(np.floor(le_us * sps)); b = int(np.ceil((le_us + length_us) * sps))
    a = max(a, 0); b = min(b, len(buf))
    sync_n = (le_us + sync_us) * sps
    # tempi (in campioni) dei reversal: sync + ogni bit '1'
    rev = [sync_n]
    phase_at = []                       # (campione_reversal)
    for k, bit in enumerate(data_bits):
        if bit:
            rev.append((le_us + sync_us + chip_us * (k + 1)) * sps)
    rev = sorted(rev)
    # inviluppo (con fronti) e fase a gradini
    w = length_us * sps; r = max(rise_us * sps, 1.0)
    for i in range(a, b):
        x = i - le_us * sps
        if x < 0 or x > w:
            continue
        if x < r:
            env = 0.5 * (1 - np.cos(np.pi * x / r))
        elif x > w - r:
            env = 0.5 * (1 - np.cos(np.pi * (w - x) / r))
        else:
            env = 1.0
        ph = np.pi * sum(1 for rv in rev if i >= rv)   # fase accumulata (0, pi, ...)
        buf[i] += amp * env * np.exp(1j * ph)
    return buf


# ------------------------------------------------------------------ #
#  Mode A/C                                                          #
# ------------------------------------------------------------------ #
def modeac_interrogation(fs, mode="A", p13_us=None, p12_us=2.0,
                         p1_w=0.8, p2_w=0.8, p3_w=0.8,
                         en_p1=True, en_p2=True, en_p3=True,
                         a_p1=1.0, a_p2=1.0, a_p3=1.0,
                         p2_channel="control", isls=False,
                         echo=False, echo_us=0.0, echo_amp=0.0,
                         prf=0.0, rise_us=0.05, pad_us=8.0):
    """Interrogazione SSR Mode A (P1-P3=8us) / Mode C (=21us) o spaziatura custom.
    Ritorna (somma, controllo) complessi. P2 sul canale di controllo (SLS)."""
    sps = fs / 1e6
    if p13_us is None:
        p13_us = 8.0 if mode == "A" else (21.0 if mode == "C" else 8.0)
    span_us = max(p13_us + p3_w, p12_us + p2_w) + pad_us
    if echo:
        span_us = max(span_us, echo_us + p13_us + p3_w + pad_us)
    if prf > 0:
        span_us = max(span_us, 1e6 / prf)
    n = int(np.ceil(span_us * sps))
    s = np.zeros(n, dtype=np.complex128); c = np.zeros(n, dtype=np.complex128)

    def emit(off_us, amp_scale=1.0):
        if en_p1:
            _add_pulse(s, fs, off_us + 0.0, p1_w, a_p1 * amp_scale, rise_us)
        if en_p3:
            _add_pulse(s, fs, off_us + p13_us, p3_w, a_p3 * amp_scale, rise_us)
        if en_p2:
            tgt = c if str(p2_channel).startswith("control") else s
            _add_pulse(tgt, fs, off_us + p12_us, p2_w, a_p2 * amp_scale, rise_us)
        if isls:                         # ISLS: P1/P3 anche sul controllo
            _add_pulse(c, fs, off_us + 0.0, p1_w, a_p1 * amp_scale, rise_us)
            _add_pulse(c, fs, off_us + p13_us, p3_w, a_p3 * amp_scale, rise_us)

    emit(0.0)
    if echo:                             # "eco" SLS: replica ritardata/attenuata
        emit(echo_us, echo_amp)
    return s.astype(np.complex64), c.astype(np.complex64)


# ------------------------------------------------------------------ #
#  Mode S (uplink)                                                   #
# ------------------------------------------------------------------ #
def build_uplink_frame(uf, addr_hex, content_bytes=None, ii=0):
    """Costruisce i byte di una interrogazione Mode S valida (parita' AP).
    uf in {0,4,5,11,20,21,24,...}. content_bytes = corpo opzionale (senza parita')."""
    short = uf in (0, 4, 5, 11)
    nb = 7 if short else 14
    a = bytearray(nb)
    if content_bytes:
        a[:min(len(content_bytes), nb - 3)] = bytes(content_bytes)[:nb - 3]
    a[0] = (uf << 3) | (a[0] & 7)
    overlay = (ii & 0xFFFFFF) if uf == 11 else int(addr_hex, 16)
    parity = dm._solve_parity(dm.modes_crc(bytes(a)) ^ overlay)
    a[nb - 3], a[nb - 2], a[nb - 1] = (parity >> 16) & 0xFF, (parity >> 8) & 0xFF, parity & 0xFF
    return bytes(a)


def modes_interrogation(fs, frame_bytes=None, uf=4, addr_hex="000000",
                        p1_w=0.8, p2_w=0.8, p12_us=2.0, p6_le_us=3.5,
                        sync_us=1.25, chip_us=0.25, tail_us=1.0,
                        en_p1=True, en_p2=True, en_p6=True, en_p5=False,
                        a_p1=1.0, a_p2=1.0, a_p6=1.0, a_p5=1.0,
                        p5_w=0.95, prf=0.0, rise_us=0.05, pad_us=8.0):
    """Interrogazione Mode S: P1,P2 (somma) + P6 DPSK. P5 (controllo) per SLS.
    Ritorna (somma, controllo). frame_bytes: 7 o 14 byte gia' pronti; altrimenti
    costruiti da uf+addr_hex."""
    sps = fs / 1e6
    if frame_bytes is None:
        frame_bytes = build_uplink_frame(uf, addr_hex)
    bits = [(by >> (7 - i)) & 1 for by in frame_bytes for i in range(8)]
    n_bits = len(bits)
    p6_len_us = sync_us + n_bits * chip_us + tail_us         # 16.25 (56) / 30.25 (112)
    span_us = p6_le_us + p6_len_us + pad_us
    if prf > 0:
        span_us = max(span_us, 1e6 / prf)
    n = int(np.ceil(span_us * sps))
    s = np.zeros(n, dtype=np.complex128); c = np.zeros(n, dtype=np.complex128)
    if en_p1:
        _add_pulse(s, fs, 0.0, p1_w, a_p1, rise_us)
    if en_p2:
        _add_pulse(s, fs, p12_us, p2_w, a_p2, rise_us)        # P1-P2 su somma (sopp. A/C)
    if en_p6:
        _dpsk_p6(s, fs, p6_le_us, bits, a_p6, sync_us, chip_us, tail_us, rise_us)
    if en_p5:                                                 # P5 centrato sul sync reversal
        sync_center = p6_le_us + sync_us
        _add_pulse(c, fs, sync_center - p5_w / 2, p5_w, a_p5, rise_us)
    return s.astype(np.complex64), c.astype(np.complex64), frame_bytes


# ------------------------------------------------------------------ #
#  Confezionamento per il TX (un PRI, eventualmente ciclico)         #
# ------------------------------------------------------------------ #
def to_pri(sum_bb, ctrl_bb, fs, prf):
    """Pad dei due canali a un periodo di ripetizione (1/prf) per TX ciclico."""
    if prf <= 0:
        return sum_bb, ctrl_bb
    n = int(round(fs / prf))
    if n <= len(sum_bb):
        return sum_bb[:n].copy(), ctrl_bb[:n].copy()
    pad = n - len(sum_bb)
    s = np.concatenate([sum_bb, np.zeros(pad, np.complex64)])
    c = np.concatenate([ctrl_bb, np.zeros(pad, np.complex64)])
    return s, c


def interlace(items, fs, prf):
    """Interlaccia piu' interrogazioni: ognuna nel suo slot PRI (1/prf), in sequenza.
    items = lista di (somma, controllo). Ritorna (somma, controllo) concatenati."""
    if prf <= 0:
        prf = 500.0
    S, C = [], []
    for s, c in items:
        ss, cc = to_pri(s, c, fs, prf)
        S.append(ss); C.append(cc)
    if not S:
        z = np.zeros(0, np.complex64); return z, z
    return np.concatenate(S).astype(np.complex64), np.concatenate(C).astype(np.complex64)


def cyclic_buffer(s, c, fs, prf, min_us=1000.0):
    """Prepara il buffer per TX CICLICO continuo: impagina su un PRI e garantisce
    una lunghezza minima (un buffer troppo corto fa fermare il DMA dopo un giro)."""
    unit_us = (1e6 / prf) if prf > 0 else min_us
    target = max(int(round(unit_us * fs / 1e6)), int(min_us * fs / 1e6), len(s))
    s = np.asarray(s, np.complex64); c = np.asarray(c, np.complex64)
    if target <= len(s):
        return s.copy(), c.copy()
    pad = target - len(s)
    return (np.concatenate([s, np.zeros(pad, np.complex64)]),
            np.concatenate([c, np.zeros(pad, np.complex64)]))


def db_ratio(amp_ref, db):
    """Ampiezza per un rapporto in dB rispetto ad amp_ref (es. P2/P1)."""
    return amp_ref * (10.0 ** (db / 20.0))


def interrogation_metrics(s, c, fs, mode):
    """Misura sul segnale GENERATO: centri, larghezze, spaziature, rapporto P2/P1.
    Riusa measure_pulses_precise dell'analizzatore (stesse misure delle repliche)."""
    import dsp_modes as dm
    sps = fs / 1e6
    t = np.arange(len(s)) / sps
    env = np.abs(s).astype(float)
    if env.max() <= 0:
        return []
    pp = dm.measure_pulses_precise(t, env, 0.5 * env.max())
    rows = []
    for i, p in enumerate(pp):
        dt = "" if i == 0 else f"dt {p['center'] - pp[i - 1]['center']:+.3f} us"
        rows.append((f"Sigma imp.{i + 1}", f"c {p['center']:.3f} us", f"w {p['width_us']:.3f} us  {dt}"))
    # impulsi sul canale di controllo (P2 in A/C, P5 in S)
    ce = np.abs(c).astype(float)
    if ce.max() > 0:
        pc = dm.measure_pulses_precise(t, ce, 0.5 * ce.max())
        for i, p in enumerate(pc):
            rows.append((f"Omega imp.{i + 1}", f"c {p['center']:.3f} us", f"w {p['width_us']:.3f} us"))
        # rapporto picco controllo / picco somma (P2/P1 o P5/P1)
        import numpy as _np
        rows.append(("Rapporto Omega/Sigma", f"{20 * _np.log10(ce.max() / env.max()):+.1f} dB",
                     "soglia SLS: sopp. se >= 0 dB, risposta se <= -9 dB"))
    if mode == "Mode S" and len(pp) >= 3:
        rows.append(("Durata P6", f"{pp[-1]['width_us']:.2f} us", "16.25 (corto) / 30.25 (lungo)"))
    return rows