"""
mls_dsp.py — DSP MLS (TRSB). Struttura completa stile demodulatore professionale.

Funzione di guida:
  preambolo DPSK | OCI x3 (RR/LT/RT) | TO test | TO scan(treno impulsi -14dB + lobo TO)
  | pause/midscan | FRO scan(treno -14dB + lobo FRO) | FRO test | end

Angolo:  theta = (V/2)*(T0 - t),  T0 = d_scan + pause (= FRO scan start - TO scan start).
Misure di livello fatte a FINESTRE temporali (note dopo la decodifica del preambolo),
cosi' anche elementi a basso livello (OCI ~ -24 dB) sono misurati nello slot.
"""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np

BITRATE = 15625.0
TB_S = 1.0 / BITRATE
SCAN_V = 0.020               # gradi/us
COVERAGE = {"AZ": 40.0, "HAZ": 40.0, "EL": 29.5, "BAZ": 40.0}

# layout per funzione (us). T0 = d_scan + pause. (valori da strumento di rif.)
LAYOUT = {
    "AZ":  {"d_scan": 6200.0, "pause": 600.0, "theta_max": 62.0},
    "HAZ": {"d_scan": 6200.0, "pause": 600.0, "theta_max": 62.0},
    "BAZ": {"d_scan": 4400.0, "pause": 400.0, "theta_max": 44.0},
    "EL":  {"d_scan": 2850.0, "pause": 200.0, "theta_max": 28.5},
}
T0_US = {f: LAYOUT[f]["d_scan"] + LAYOUT[f]["pause"] for f in LAYOUT}

# offset (us) relativi alla FINE del preambolo
OCI_OFFS = (150.0, 330.0, 510.0)     # OCI subito dopo il preambolo (RR/LT/RT)
TO_TEST_OFF = 720.0                  # TO test dopo gli OCI
SCAN_GAP = 1000.0                    # inizio TO scan
FRO_TEST_GAP = 220.0
PULSE_W = 80.0                       # larghezza OCI/test (us)
BEAM_PERIOD = 100.0                  # periodo treno impulsi di scansione (us)
BEAM_W = 50.0
# livelli nominali (dB rel. picco TO/FRO). Rif: antenna scan ~10 dB > antenna
# settoriale (preambolo) -> preambolo ~ -10 dB. OCI: -4..+7 dB rel. preambolo
# (IFR/Aeroflex MLS-800) -> default = preambolo. Impulsi bassi scansione ~ -14 dB.
DPSK_DB = -10.0
BEAM_DB = -14.0
OCI_REL_DB = 0.0          # OCI rispetto al preambolo (default: pari)
TEST_DB = -1.0


def db(x, ref):
    return 20.0 * np.log10(max(x, 1e-9) / max(ref, 1e-9))


def crc4(bits):
    out = [0, 0, 0, 0]
    for i, b in enumerate(bits):
        out[i % 4] ^= int(b) & 1
    return out


CARRIER_ACQ = [0, 0, 0, 0, 0, 0]
SYNC = [1, 1, 1, 0, 1]
FUNC_ID = {
    "AZ":   [1, 1, 0, 0, 1],
    "EL":   [1, 0, 1, 0, 1],
    "BAZ":  [1, 1, 1, 0, 0],
    "HAZ":  [1, 0, 0, 1, 1],
    "DATA": [0, 1, 1, 0, 1],
}
PREAMBLE_BITS = {f: CARRIER_ACQ + SYNC + FUNC_ID[f] for f in FUNC_ID}
N_PRE = len(CARRIER_ACQ) + len(SYNC) + 5
N_ADDR = 4; N_PAYLOAD = 20; N_CRC = 4
N_DATA = N_ADDR + N_PAYLOAD + N_CRC


def scan_times(func):
    L = LAYOUT[func]; d = L["d_scan"]; p = L["pause"]
    return (SCAN_GAP, SCAN_GAP + d, SCAN_GAP + d + p,
            SCAN_GAP + 2 * d + p, SCAN_GAP + d + p / 2.0)


def to_pulse_us(func, theta):
    L = LAYOUT[func]; d = L["d_scan"]; tm = L["theta_max"]
    return SCAN_GAP + d * (theta + tm) / (2 * tm)


def fro_pulse_us(func, theta):
    L = LAYOUT[func]; d = L["d_scan"]; p = L["pause"]; tm = L["theta_max"]
    return SCAN_GAP + d + p + d * (tm - theta) / (2 * tm)


@dataclass
class MLSMeasurement:
    function: str
    angle_deg: float
    to_fro_us: float
    beam_dwell_us: float
    preamble_ok: bool
    n_scans: int
    rf_level: float
    carrier_offset: float
    env: np.ndarray
    t_us: np.ndarray
    scan_t_us: np.ndarray
    valid: bool
    overload: bool = False
    peak_dbfs: float = -99.0
    pre_start_us: float = 0.0
    sync_ok: bool = False
    to_ok: bool = False
    fro_ok: bool = False
    # elementi struttura
    n_oci: int = 0
    oci_ok: bool = False
    to_test_ok: bool = False
    fro_test_ok: bool = False
    midscan_ok: bool = False
    oci_us: np.ndarray = field(default_factory=lambda: np.array([]))
    to_test_us: float = 0.0
    fro_test_us: float = 0.0
    midscan_us: float = 0.0
    # parametri misurati (stile strumento)
    width_deg: float = 0.0
    dpsk_db: float = -99.0
    beam_db: float = -99.0
    oci_db: np.ndarray = field(default_factory=lambda: np.array([-99.0, -99.0, -99.0]))
    f_width_ms: float = 0.0
    symm_us: float = 0.0
    # data word
    data_present: bool = False
    data_addr: int = 0
    data_payload: int = 0
    data_parity_ok: bool = False


def _downconvert(iq, fs, f_if):
    if f_if:
        n = np.arange(len(iq))
        iq = iq * np.exp(-1j * 2 * np.pi * f_if / fs * n)
    return iq


def _runs_above(mask):
    idx = np.where(mask)[0]
    if len(idx) == 0:
        return []
    splits = np.where(np.diff(idx) > 1)[0]
    groups = np.split(idx, splits + 1)
    return [(int(g[0]), int(g[-1]) + 1) for g in groups]


def _dpsk_bits(iq, fs, start, nbits):
    tb = int(round(fs * TB_S))
    d = iq[tb:] * np.conj(iq[:-tb])
    bits = []
    for k in range(1, nbits):
        a = start + k * tb - tb
        seg = d[max(0, a):a + tb]
        bits.append(1 if (len(seg) and np.real(np.sum(seg)) < 0) else 0)
    return bits


def _match_function(bits1):
    sync_rx = bits1[5:10]
    if sum(a != b for a, b in zip(sync_rx, SYNC)) > 1:
        return "?", False
    fid_rx = bits1[10:15]
    best, bd = "?", 99
    for f, code in FUNC_ID.items():
        d = sum(a != b for a, b in zip(fid_rx, code))
        if d < bd:
            best, bd = f, d
    return (best if bd <= 1 else "?"), True


def _main_hump(env, thr, lo, hi, fs):
    lo = max(0, lo); hi = min(len(env), hi)
    if hi <= lo:
        return None, 0.0
    runs = _runs_above(env[lo:hi] > thr)
    runs = [(a + lo, b + lo) for a, b in runs]
    merge = int(60e-6 * fs); merged = []
    for a, b in runs:
        if merged and a - merged[-1][1] <= merge:
            merged[-1] = (merged[-1][0], b)
        else:
            merged.append((a, b))
    if not merged:
        return None, 0.0
    a, b = max(merged, key=lambda r: float(np.sum(env[r[0]:r[1]])))
    seg = env[a:b]
    c = a + np.sum(np.arange(len(seg)) * seg) / (np.sum(seg) + 1e-12)
    dwell = np.sum(seg > 0.5 * seg.max()) / fs * 1e6
    return c / fs * 1e6, dwell


def _win_peak(env, lo, hi):
    lo = max(0, lo); hi = min(len(env), hi)
    return float(env[lo:hi].max()) if hi > lo else 0.0


def _win_level(env, lo, hi, pct=90):
    lo = max(0, lo); hi = min(len(env), hi)
    return float(np.percentile(env[lo:hi], pct)) if hi > lo else 0.0


def measure_mls(iq, fs, f_if=0.0):
    iq = _downconvert(iq, fs, f_if)
    env = np.abs(iq).astype(float)
    t_us = np.arange(len(env)) / fs * 1e6
    peak = float(env.max()) if len(env) else 0.0
    empty = MLSMeasurement("?", 0, 0, 0, False, 0, -99.0, 0.0, env, t_us,
                           np.array([]), False)
    if peak < 1e-6:
        return empty
    tb = int(round(fs * TB_S))
    pre_len_min = int(0.6 * N_PRE * tb)
    # inviluppo lisciato (~mezzo bit) per non frammentare il run del preambolo debole
    wsm = max(1, tb // 2)
    env_det = np.convolve(env, np.ones(wsm) / wsm, mode="same")

    # rilevazione preambolo adattiva: abbassa la soglia finche' trova sync valido
    chosen = None
    for frac in (0.4, 0.2, 0.12, 0.07, 0.04, 0.025):
        thr_p = frac * peak
        runs = [r for r in _runs_above(env_det > thr_p) if (r[1] - r[0]) >= pre_len_min]
        if len(runs) > 1:
            span_us = max(scan_times(f)[3] for f in LAYOUT) + FRO_TEST_GAP + PULSE_W
            span = int(span_us * 1e-6 * fs)
            room = [r for r in runs if r[1] + span <= len(env)]
            runs = room + [r for r in runs if r not in room]
        for s0, s1 in runs:
            b = _dpsk_bits(iq, fs, s0, N_PRE + N_DATA)
            f, sk = _match_function(b)
            if sk:
                chosen = (s0, s1, b, f); break
        if chosen:
            break
    rf = 20 * np.log10(peak + 1e-12)
    if chosen is None:
        return MLSMeasurement("?", 0, 0, 0, False, 0, rf, 0.0, env, t_us,
                              np.array([]), False)

    s0, s1, bits1, function = chosen
    pre_end = s1; pre_start = s0 / fs * 1e6
    acq = iq[s0:s0 + len(CARRIER_ACQ) * tb]
    carrier_off = 0.0
    if len(acq) > tb:
        ph = np.unwrap(np.angle(acq))
        carrier_off = float(np.polyfit(np.arange(len(ph)), ph, 1)[0] * fs / (2 * np.pi))
    pre_level = float(np.median(env[s0:s1])) if s1 > s0 else 0.0

    # --- DATI ---
    if function == "DATA" and len(bits1) >= 15 + N_DATA:
        data = bits1[15:15 + N_DATA]
        addr_b = data[:N_ADDR]; pay_b = data[N_ADDR:N_ADDR + N_PAYLOAD]
        crc_rx = data[N_ADDR + N_PAYLOAD:]
        parity_ok = (crc_rx == crc4(addr_b + pay_b))
        addr = int("".join(map(str, addr_b)), 2); payload = int("".join(map(str, pay_b)), 2)
        return MLSMeasurement("DATA", 0.0, 0.0, 0.0, True, 0, rf, carrier_off,
                              env, t_us, np.array([]), parity_ok, pre_start_us=pre_start,
                              sync_ok=True, dpsk_db=db(pre_level, peak),
                              data_present=True, data_addr=addr, data_payload=payload,
                              data_parity_ok=parity_ok)

    if function not in LAYOUT:
        return MLSMeasurement(function, 0, 0, 0, True, 0, rf, carrier_off, env, t_us,
                              np.array([]), False, pre_start_us=pre_start, sync_ok=True)

    # --- GUIDA ---
    pe_us = pre_end / fs * 1e6
    to_s, pause_s, fro_s, fro_e, mid = scan_times(function)
    smp = lambda us: int((pe_us + us) * 1e-6 * fs)
    thr = 0.4 * peak

    to_c, to_dw = _main_hump(env, thr, smp(to_s), smp(pause_s), fs)
    fro_c, fro_dw = _main_hump(env, thr, smp(fro_s), smp(fro_e), fs)
    have_to = to_c is not None; have_fro = fro_c is not None
    scan_arr = np.array([x for x in (to_c, fro_c) if x is not None])

    t_meas = angle = 0.0
    if have_to and have_fro:
        t_meas = fro_c - to_c
        angle = (SCAN_V / 2.0) * (T0_US[function] - t_meas)
    dwell = max(to_dw, fro_dw)
    width_deg = dwell * SCAN_V

    # livelli a finestre
    beam_lvl = _win_level(env, smp(to_s + 200), smp(pause_s - 200), 88)
    oci_lvls = []
    for off in OCI_OFFS:
        oci_lvls.append(_win_level(env, smp(off - 30), smp(off + 30), 55))
    to_test_lvl = _win_peak(env, smp(TO_TEST_OFF - PULSE_W), smp(TO_TEST_OFF + PULSE_W))
    fro_test_lvl = _win_peak(env, smp(fro_e), smp(fro_e + 400))
    oci_db_arr = np.array([db(x, peak) for x in oci_lvls])

    n_oci = int(np.sum(oci_db_arr > -45))
    oci_ok = n_oci >= 3
    to_test_ok = db(to_test_lvl, peak) > -30
    fro_test_ok = db(fro_test_lvl, peak) > -30
    a_mid, b_mid = smp(pause_s), smp(fro_s)
    midscan_ok = (b_mid > a_mid) and (_win_peak(env, a_mid, b_mid) < 0.5 * peak) \
        and have_to and have_fro

    symm = 0.0
    if have_to and have_fro:
        symm = (to_c + fro_c) / 2.0 - (pe_us + mid)
    f_width = (fro_e + FRO_TEST_GAP + PULSE_W + (pe_us - pre_start)) / 1000.0

    valid = have_to and have_fro
    return MLSMeasurement(
        function, angle, t_meas, dwell, True, int(have_to) + int(have_fro), rf,
        carrier_off, env, t_us, scan_arr, valid, pre_start_us=pre_start, sync_ok=True,
        to_ok=have_to, fro_ok=have_fro, n_oci=n_oci, oci_ok=oci_ok,
        to_test_ok=to_test_ok, fro_test_ok=fro_test_ok, midscan_ok=midscan_ok,
        oci_us=np.array([pe_us + o for o in OCI_OFFS]),
        to_test_us=pe_us + TO_TEST_OFF, fro_test_us=pe_us + fro_e + FRO_TEST_GAP,
        midscan_us=pe_us + mid,
        width_deg=width_deg, dpsk_db=db(pre_level, peak), beam_db=db(beam_lvl, peak),
        oci_db=oci_db_arr, f_width_ms=f_width, symm_us=symm)
