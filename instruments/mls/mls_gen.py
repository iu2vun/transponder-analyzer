"""mls_gen.py — generatore funzione MLS completa (stile strumento di riferimento)."""
from __future__ import annotations
import numpy as np

from .mls_dsp import (TB_S, SCAN_V, T0_US, COVERAGE, LAYOUT,
                     PREAMBLE_BITS, CARRIER_ACQ, N_PRE,
                     N_ADDR, N_PAYLOAD, N_CRC, N_DATA, crc4,
                     SCAN_GAP, TO_TEST_OFF, OCI_OFFS, FRO_TEST_GAP, PULSE_W,
                     BEAM_PERIOD, BEAM_W, DPSK_DB, BEAM_DB, OCI_REL_DB, TEST_DB,
                     scan_times, to_pulse_us, fro_pulse_us)

END_GUARD_US = 1500.0


def _lin(dbv):
    return 10.0 ** (dbv / 20.0)


def _dbpsk(bits, fs, amp=1.0):
    tb = int(round(fs * TB_S)); phase = 0.0
    out = np.empty(len(bits) * tb, dtype=np.complex128)
    for k, b in enumerate(bits):
        phase += np.pi * b
        out[k * tb:(k + 1) * tb] = amp * np.exp(1j * phase)
    return out


def _gauss(t, t0, fwhm):
    s = fwhm / 2.3548
    return np.exp(-0.5 * ((t - t0) / s) ** 2)


def _pulse(env, t, t0_us, w_us, amp, rise_us=8.0):
    t0 = t0_us * 1e-6; w = w_us * 1e-6; r = rise_us * 1e-6
    left, right = t0 - w / 2, t0 + w / 2
    up = np.clip((t - (left - r)) / r, 0, 1)
    dn = np.clip(((right + r) - t) / r, 0, 1)
    env += amp * np.minimum(up, dn)


def function_duration(function="AZ", beamwidth=2.0):
    pre = N_PRE * TB_S
    if function == "DATA":
        return (N_PRE + N_DATA) * TB_S + END_GUARD_US * 1e-6
    to_s, pause_s, fro_s, fro_e, mid = scan_times(function)
    return pre + (fro_e + FRO_TEST_GAP + PULSE_W + END_GUARD_US) * 1e-6


def _int_to_bits(v, n):
    return [(int(v) >> (n - 1 - i)) & 1 for i in range(n)]


def gen_data_word(fs, addr=1, payload=0xABCDE, f_offset=0.0, dur=None):
    addr_b = _int_to_bits(addr, N_ADDR); pay_b = _int_to_bits(payload, N_PAYLOAD)
    bits = PREAMBLE_BITS["DATA"] + addr_b + pay_b + crc4(addr_b + pay_b)
    iq_bits = _dbpsk(bits, fs)
    if dur is None:
        dur = function_duration("DATA")
    n = int(fs * dur); iq = np.zeros(n, dtype=np.complex128)
    iq[:len(iq_bits)] = iq_bits[:n]
    if f_offset:
        iq = iq * np.exp(1j * 2 * np.pi * f_offset * np.arange(n) / fs)
    mx = np.max(np.abs(iq))
    return iq / mx if mx > 0 else iq


def gen_mls(angle_deg, fs, function="AZ", beamwidth=2.0, f_offset=0.0,
            preamble_on=True, to_on=True, fro_on=True,
            oci_on=True, test_on=True, floor_on=True, dur=None,
            data_addr=1, data_payload=0xABCDE,
            dpsk_db=DPSK_DB, beam_db=BEAM_DB, oci_rel_db=OCI_REL_DB, test_db=TEST_DB):
    """Funzione MLS completa. Livelli (dB rel. picco TO/FRO) configurabili.
    OCI e' relativo al preambolo (-4..+7 dB), come nei test set MLS reali."""
    if function == "DATA":
        return gen_data_word(fs, addr=data_addr, payload=data_payload,
                             f_offset=f_offset, dur=dur)
    if dur is None:
        dur = function_duration(function, beamwidth)
    n = int(fs * dur); t = np.arange(n) / fs
    iq = np.zeros(n, dtype=np.complex128)

    tb = int(round(fs * TB_S)); pre_samp = N_PRE * tb
    pre_end_us = pre_samp / fs * 1e6
    a_pre = _lin(dpsk_db); a_beam = _lin(beam_db)
    a_oci = _lin(dpsk_db + oci_rel_db); a_test = _lin(test_db)

    if preamble_on:
        pre = _dbpsk(PREAMBLE_BITS[function], fs, amp=a_pre)
        iq[:len(pre)] = pre

    env = np.zeros(n)
    to_s, pause_s, fro_s, fro_e, mid = scan_times(function)
    dwell = beamwidth / SCAN_V * 1e-6                      # FWHM lobo (s)

    if oci_on:                                            # OCI subito dopo preambolo
        for off in OCI_OFFS:
            _pulse(env, t, pre_end_us + off, PULSE_W, a_oci)
    if test_on:
        _pulse(env, t, pre_end_us + TO_TEST_OFF, PULSE_W, a_test)        # TO test
        _pulse(env, t, pre_end_us + fro_e + FRO_TEST_GAP, PULSE_W, a_test)  # FRO test
    if floor_on:                                          # treno impulsi bassi (-14dB) durante scan
        for (w_lo, w_hi) in ((to_s, pause_s), (fro_s, fro_e)):
            k0 = int(np.ceil(w_lo / BEAM_PERIOD)); k1 = int(w_hi / BEAM_PERIOD)
            for k in range(k0, k1 + 1):
                _pulse(env, t, pre_end_us + k * BEAM_PERIOD, BEAM_W, a_beam, rise_us=6.0)
    if to_on:
        _t = (pre_end_us + to_pulse_us(function, angle_deg)) * 1e-6
        env += _gauss(t, _t, dwell)
    if fro_on:
        _t = (pre_end_us + fro_pulse_us(function, angle_deg)) * 1e-6
        env += _gauss(t, _t, dwell)
    env = np.clip(env, 0, 1.0)

    cw = env.astype(np.complex128)
    if preamble_on:
        cw[:pre_samp] = 0.0
    iq += cw
    if f_offset:
        iq = iq * np.exp(1j * 2 * np.pi * f_offset * t)
    mx = np.max(np.abs(iq))
    return iq / mx if mx > 0 else iq
