#!/usr/bin/env python3
"""
dsp_modes.py - Nucleo DSP per 1090 MHz (nessuna dipendenza da Qt).

Contiene:
  * CRC-24 Mode S, decode Mode S/ADS-B (pyModeS se presente, altrimenti minimale)
  * decode Gillham (Mode C)
  * ModeSDetector, ModeACDetector  (rilevazione da inviluppo |IQ|)
  * generatori OOK per la sorgente demo
  * extract_segment()  -> estrae la traccia attorno a un frame
  * render_frame_figure() / save_frame_image()  -> immagine didattica della demodulata

Tutte le funzioni sono testabili senza interfaccia grafica.
"""

import time
import numpy as np

FULL_SCALE = 2048.0          # usato solo da generatori/demo; i detector sono scale-invarianti

# ------------------------------------------------------------------ #
#  CRC-24 Mode S  (0 = frame valido)                                 #
# ------------------------------------------------------------------ #
_CRC_T = []
for _k in range(256):
    _r = _k << 16
    for _ in range(8):
        _top = (_r >> 23) & 1; _r = (_r << 1) & 0xFFFFFF
        if _top:
            _r ^= 0xFFF409
    _CRC_T.append(_r)

def modes_crc(msg_bytes):
    """CRC-24 Mode S standard (poly 0xFFF409), a tabella. 0 per frame validi; per
    i frame con parita' sovrapposta all'indirizzo il resto e' proprio l'indirizzo."""
    rem = 0
    for byte in msg_bytes:
        rem = ((((rem << 8) & 0xFFFFFF) | byte) ^ _CRC_T[(rem >> 16) & 0xFF]) & 0xFFFFFF
    return rem


# tabelle sindrome -> posizione bit (correzione a 1 bit) per frame da 56 e 112 bit
def _syndromes(nbytes):
    t = {}
    for j in range(nbytes * 8):
        bb = bytearray(nbytes); bb[j // 8] = 1 << (7 - j % 8)
        t[modes_crc(bytes(bb))] = j
    return t

_SYND112 = _syndromes(14)
_SYND56 = _syndromes(7)
_SYND_MODES = _SYND112                          # compat. (DF17/18 sono 112 bit)

def modes_crc_fix(pkt):
    """Ritorna (pkt, ok). Se il CRC non e' nullo prova a correggere 1 bit."""
    s = modes_crc(pkt)
    if s == 0:
        return pkt, True
    tbl = _SYND112 if len(pkt) >= 14 else _SYND56
    j = tbl.get(s)
    if j is not None:
        ba = bytearray(pkt); ba[j // 8] ^= 1 << (7 - j % 8); p2 = bytes(ba)
        if modes_crc(p2) == 0:
            return p2, True
    return pkt, False


# Inverso della mappa lineare P(3 byte) -> modes_crc(P), per generare la parita'.
def _build_parity_inverse():
    cols = [modes_crc((1 << (23 - j)).to_bytes(3, "big")) for j in range(24)]
    # riga i (uscita) come funzione degli ingressi j ; aug = [A | I]
    aug = []
    for i in range(24):
        row = 0
        for j in range(24):
            row = (row << 1) | ((cols[j] >> (23 - i)) & 1)
        aug.append((row << 24) | (1 << (23 - i)))
    for col in range(24):
        piv = next(r for r in range(col, 24) if (aug[r] >> (47 - col)) & 1)
        aug[col], aug[piv] = aug[piv], aug[col]
        for r in range(24):
            if r != col and (aug[r] >> (47 - col)) & 1:
                aug[r] ^= aug[col]
    return [aug[i] & 0xFFFFFF for i in range(24)]

_PARITY_INV = _build_parity_inverse()

def _solve_parity(target):
    """P (24 bit) tale che modes_crc(P_3byte) == target."""
    p = 0
    for i in range(24):
        if bin(_PARITY_INV[i] & target).count("1") & 1:
            p |= 1 << (23 - i)
    return p


# ------------------------------------------------------------------ #
#  Decode Mode S                                                     #
# ------------------------------------------------------------------ #
_CS_CHARS = "#ABCDEFGHIJKLMNOPQRSTUVWXYZ#####_###############0123456789######"

def _bits(msg_bytes):
    return np.unpackbits(np.frombuffer(msg_bytes, dtype=np.uint8))

def _meint(b, a1, n):
    """Intero da n bit del campo ME (a1 = indice ME 1-based; ME inizia al bit 33)."""
    s = 32 + (a1 - 1); v = 0
    for i in range(n):
        v = (v << 1) | int(b[s + i])
    return v

def _cpr_nl(lat):
    import math
    la = abs(lat)
    if la == 0:
        return 59
    if la >= 87:
        return 2 if la == 87 else 1
    nz = 15; a = 1 - math.cos(math.pi / (2 * nz)); bb = math.cos(math.pi / 180 * la) ** 2
    return int(math.floor(2 * math.pi / math.acos(1 - a / bb)))

def cpr_global_airborne(even, odd, newest):
    """even/odd = (lat_cpr, lon_cpr) interi 17 bit; newest 0=pari 1=dispari.
    Ritorna (lat, lon) in gradi o None se le zone non combaciano."""
    import math
    le, lo = even[0] / 131072.0, odd[0] / 131072.0
    j = math.floor(59 * le - 60 * lo + 0.5)
    rlat0 = 6.0 * ((j % 60) + le); rlat1 = (360 / 59.0) * ((j % 59) + lo)
    if rlat0 >= 270: rlat0 -= 360
    if rlat1 >= 270: rlat1 -= 360
    if _cpr_nl(rlat0) != _cpr_nl(rlat1):
        return None
    if newest == 0:
        lat = rlat0; nlf = _cpr_nl(rlat0); n = max(nlf, 1); dl = 360.0 / n
        m = math.floor(even[1] / 131072.0 * (nlf - 1) - odd[1] / 131072.0 * nlf + 0.5)
        lon = dl * ((m % n) + even[1] / 131072.0)
    else:
        lat = rlat1; nlf = _cpr_nl(rlat1); n = max(nlf - 1, 1); dl = 360.0 / n
        m = math.floor(even[1] / 131072.0 * (nlf - 1) - odd[1] / 131072.0 * nlf + 0.5)
        lon = dl * ((m % n) + odd[1] / 131072.0)
    if lon > 180:
        lon -= 360
    return round(lat, 5), round(lon, 5)

def cpr_local_airborne(cpr, ref, fmt):
    """Decodifica CPR locale da un singolo frame usando una posizione di riferimento."""
    import math
    dlat = 360.0 / 60 if fmt == 0 else 360.0 / 59
    clat = cpr[0] / 131072.0; clon = cpr[1] / 131072.0
    j = math.floor(ref[0] / dlat) + math.floor(0.5 + (ref[0] % dlat) / dlat - clat)
    lat = dlat * (j + clat)
    nlf = _cpr_nl(lat) - (0 if fmt == 0 else 1); nlf = max(nlf, 1)
    dlon = 360.0 / nlf
    m = math.floor(ref[1] / dlon) + math.floor(0.5 + (ref[1] % dlon) / dlon - clon)
    lon = dlon * (m + clon)
    if lon > 180:
        lon -= 360
    return round(lat, 5), round(lon, 5)


def _adsb_alt_air(b):
    ac = _meint(b, 9, 12)
    if ac == 0:
        return None
    q = (ac >> 4) & 1
    if q:
        n = ((ac >> 5) << 4) | (ac & 0xF)
        return n * 25 - 1000
    return None                                  # Q=0 (Gillham, >50000 ft): non gestito

def _adsb_velocity(b):
    import math
    st = _meint(b, 6, 3)
    svr = _meint(b, 37, 1); vrr = _meint(b, 38, 9)
    vr = ((vrr - 1) * 64) * (-1 if svr else 1) if vrr else None
    if st in (1, 2):
        mult = 1 if st == 1 else 4
        sew = _meint(b, 14, 1); vew = _meint(b, 15, 10)
        sns = _meint(b, 25, 1); vns = _meint(b, 26, 10)
        if vew == 0 or vns == 0:
            return {"vr": vr}
        vx = (vew - 1) * mult * (-1 if sew else 1)
        vy = (vns - 1) * mult * (-1 if sns else 1)
        return {"gs": round(math.hypot(vx, vy), 1),
                "trk": round(math.degrees(math.atan2(vx, vy)) % 360, 1), "vr": vr}
    # subtype 3/4: airspeed + heading
    shdg = _meint(b, 14, 1); hdg = _meint(b, 15, 10)
    out = {"vr": vr}
    if shdg:
        out["trk"] = round(hdg * 360 / 1024.0, 1)
    spd = _meint(b, 26, 10)
    if spd:
        out["gs"] = float(spd - 1)
    return out

def modes_decode(msg_bytes):
    """Decodifica ADS-B (DF17/18) nativa e verificata. Ritorna dict con eventuali
    cs, alt, cpr=(F,lat,lon), gs, trk, vr, tc."""
    df = msg_bytes[0] >> 3
    info = {"hex": msg_bytes.hex().upper(), "df": df, "icao": msg_bytes[1:4].hex().upper()}
    b = _bits(msg_bytes)
    tc = _meint(b, 1, 5); info["tc"] = tc
    if 1 <= tc <= 4:
        cs = "".join(_CS_CHARS[_meint(b, 9 + 6 * i, 6)] for i in range(8))
        info["cs"] = cs.replace("#", "").replace("_", "").strip()
    elif (9 <= tc <= 18) or (20 <= tc <= 22):
        info["alt"] = _adsb_alt_air(b)
        info["cpr"] = (_meint(b, 22, 1), _meint(b, 23, 17), _meint(b, 40, 17)); info["pos"] = "air"
    elif 5 <= tc <= 8:
        info["cpr"] = (_meint(b, 22, 1), _meint(b, 23, 17), _meint(b, 40, 17)); info["pos"] = "surf"
    elif tc == 19:
        info.update(_adsb_velocity(b))
    return info

def decode_commb(hexstr, icao):
    """Comm-B (DF20/21): usa pyModeS (autorevole) se presente; altrimenti {}."""
    out = {}
    try:
        import pyModeS as pms
        d = pms.decode(hexstr, known={icao})
        if isinstance(d, dict):
            if d.get("bds"):
                out["bds"] = d["bds"]
            for src in ("selected_altitude_mcp", "selected_altitude_fms", "magnetic_heading",
                        "indicated_airspeed", "mach", "true_airspeed", "roll_angle",
                        "track_angle", "groundspeed", "vertical_rate_baro",
                        "vertical_rate_inertial", "barometric_pressure_setting"):
                if d.get(src) is not None:
                    out[src] = d[src]
    except Exception:
        pass
    return out


# ------------------------------------------------------------------ #
#  Gillham -> altitudine (Mode C)                                    #
# ------------------------------------------------------------------ #
def gillham_to_altitude(bits):
    names8 = ["D2", "D4", "A1", "A2", "A4", "B1", "B2", "B4"]
    gray = 0
    for nm in names8:
        gray = (gray << 1) | bits.get(nm, 0)
    n500 = 0
    g = gray
    while g:
        n500 ^= g
        g >>= 1
    parity = bin(gray & 0xFF).count("1") & 1
    c = (bits.get("C1", 0), bits.get("C2", 0), bits.get("C4", 0))
    even = {(0, 0, 1): -200, (0, 1, 1): -100, (0, 1, 0): 0, (1, 1, 0): 100, (1, 0, 0): 200}
    odd = {(0, 0, 1): 200, (0, 1, 1): 100, (0, 1, 0): 0, (1, 1, 0): -100, (1, 0, 0): -200}
    table = even if parity == 0 else odd
    if c not in table:
        return None
    return -1000 + n500 * 500 + table[c]


def altitude_to_gillham(alt_ft):
    """Inverso di gillham_to_altitude: altitudine (ft) -> bit dei 13 impulsi."""
    names8 = ["D2", "D4", "A1", "A2", "A4", "B1", "B2", "B4"]
    even = {(0, 0, 1): -200, (0, 1, 1): -100, (0, 1, 0): 0, (1, 1, 0): 100, (1, 0, 0): 200}
    odd = {(0, 0, 1): 200, (0, 1, 1): 100, (0, 1, 0): 0, (1, 1, 0): -100, (1, 0, 0): -200}
    n500 = int(round((alt_ft + 1000) / 500.0))
    fine = (alt_ft + 1000) - n500 * 500
    gray = n500 ^ (n500 >> 1)
    bits = {nm: (gray >> (7 - i)) & 1 for i, nm in enumerate(names8)}
    parity = bin(gray & 0xFF).count("1") & 1
    table = even if parity == 0 else odd
    rev = {v: k for k, v in table.items()}
    if fine not in rev:
        raise ValueError("altitudine non codificabile (multiplo di 100 ft, -1000..50000)")
    bits["C1"], bits["C2"], bits["C4"] = rev[fine]
    bits["D1"] = 0
    return bits


def gen_modec_ook(alt_ft, sps):
    """Forma d'onda Mode C che codifica l'altitudine data (stessa struttura A/C)."""
    b = altitude_to_gillham(alt_ft)
    A = b.get("A1", 0) + 2 * b.get("A2", 0) + 4 * b.get("A4", 0)
    B = b.get("B1", 0) + 2 * b.get("B2", 0) + 4 * b.get("B4", 0)
    C = b.get("C1", 0) + 2 * b.get("C2", 0) + 4 * b.get("C4", 0)
    D = b.get("D1", 0) + 2 * b.get("D2", 0) + 4 * b.get("D4", 0)
    return gen_modeac_ook(f"{A}{B}{C}{D}", sps)


# ------------------------------------------------------------------ #
#  Campi Mode S: quota (AC) e identita' (ID)                         #
# ------------------------------------------------------------------ #
def ac_decode_altitude(ac13):
    """Decodifica il campo AC a 13 bit (DF0/4/16/20) in piedi. None se non valido."""
    b = ac13 if isinstance(ac13, list) else [(ac13 >> (12 - i)) & 1 for i in range(13)]
    if ac13 == 0:
        return None
    M, Q = b[6], b[8]
    if M == 1:
        return None                              # quota metrica: non gestita
    if Q == 1:                                   # incrementi 25 ft
        pos = [0, 1, 2, 3, 4, 5, 7, 9, 10, 11, 12]
        n = 0
        for pi in pos:
            n = (n << 1) | b[pi]
        return n * 25 - 1000
    names = {"C1": 0, "A1": 1, "C2": 2, "A2": 3, "C4": 4, "A4": 5,
             "B1": 7, "B2": 9, "D2": 10, "B4": 11, "D4": 12}      # Q=0 -> Gillham
    d = {nm: b[i] for nm, i in names.items()}; d["D1"] = 0
    return gillham_to_altitude(d)

def ac_encode_altitude(alt_ft):
    """Codifica un'altitudine (ft) nel campo AC a 13 bit (Q=1, passo 25 ft)."""
    n = int(round((alt_ft + 1000) / 25.0))
    nb = [(n >> (10 - i)) & 1 for i in range(11)]
    b = [0] * 13
    for bit, pi in zip(nb, [0, 1, 2, 3, 4, 5, 7, 9, 10, 11, 12]):
        b[pi] = bit
    b[8] = 1                                     # Q
    return b

def id_decode_squawk(id13):
    b = id13 if isinstance(id13, list) else [(id13 >> (12 - i)) & 1 for i in range(13)]
    A = b[1] + 2 * b[3] + 4 * b[5]; B = b[7] + 2 * b[9] + 4 * b[11]
    C = b[0] + 2 * b[2] + 4 * b[4]; D = b[8] + 2 * b[10] + 4 * b[12]
    return f"{A}{B}{C}{D}"

def id_encode_squawk(squawk):
    A, B, C, D = (int(c) for c in f"{int(squawk):04d}")
    b = [0] * 13
    b[1], b[3], b[5] = A & 1, (A >> 1) & 1, (A >> 2) & 1
    b[7], b[9], b[11] = B & 1, (B >> 1) & 1, (B >> 2) & 1
    b[0], b[2], b[4] = C & 1, (C >> 1) & 1, (C >> 2) & 1
    b[8], b[10], b[12] = D & 1, (D >> 1) & 1, (D >> 2) & 1
    return b


def build_adsb_frame(addr_hex, me7, ca=5):
    """Costruisce un DF17 (ADS-B) valido (CRC=0) con indirizzo e campo ME dati."""
    a = bytearray(14); a[0] = (17 << 3) | (ca & 7)
    ai = int(addr_hex, 16)
    a[1], a[2], a[3] = (ai >> 16) & 0xFF, (ai >> 8) & 0xFF, ai & 0xFF
    a[4:11] = bytes(me7)[:7]
    parity = _solve_parity(modes_crc(bytes(a)))            # overlay 0
    a[11], a[12], a[13] = (parity >> 16) & 0xFF, (parity >> 8) & 0xFF, parity & 0xFF
    return bytes(a)


def readdr_adsb(real_hex, new_addr):
    """Riusa il campo ME (validato) di un messaggio ADS-B reale su un nuovo indirizzo."""
    return build_adsb_frame(new_addr, bytes.fromhex(real_hex)[4:11])


def build_modes_frame(df, addr_hex, ca=5, fs=0, ac_bits=None, id_bits=None):
    """Costruisce un frame Mode S valido (parita' corretta, indirizzo sovrapposto).
    DF11 usa II=0 (CRC nullo); gli altri DF sovrappongono l'indirizzo (AP)."""
    addr = int(addr_hex, 16)
    short = df in (0, 4, 5, 11)
    nb = 7 if short else 14
    a = bytearray(nb)
    a[0] = (df << 3) | ((ca & 7) if df == 11 else (fs & 7))
    if df == 11:
        for i in range(24):                      # AA in chiaro, bit 8..31
            if (addr >> (23 - i)) & 1:
                idx = 8 + i; a[idx // 8] |= 1 << (7 - idx % 8)
        overlay = 0
    else:
        bits = ac_bits if ac_bits is not None else id_bits
        if bits is not None:
            for i, bit in enumerate(bits):       # campo a 13 bit dal bit 19
                if bit:
                    idx = 19 + i; a[idx // 8] |= 1 << (7 - idx % 8)
        overlay = addr
    parity = _solve_parity(modes_crc(bytes(a)) ^ overlay)
    a[nb - 3], a[nb - 2], a[nb - 1] = (parity >> 16) & 0xFF, (parity >> 8) & 0xFF, parity & 0xFF
    return bytes(a)


# ------------------------------------------------------------------ #
#  Misure del treno di impulsi                                       #
# ------------------------------------------------------------------ #
def pulse_train_metrics(pp, kind):
    """Misure derivate dal treno (pp = uscita di measure_pulses_precise)."""
    if not pp:
        return []
    t0 = pp[0]["center"]; w = [p["width_us"] for p in pp]; rows = []
    if kind == "AC":
        f1f2 = pp[-1]["center"] - pp[0]["center"]
        rows.append(("Separazione F1-F2", f"{f1f2:.3f} us",
                     f"{(f1f2 - 20.30) * 1000:+.0f} ns (nom 20.30)"))
        spi_t = pp[-1]["center"] + 4.35
        spi = any(abs(p["center"] - spi_t) < 0.3 for p in pp)
        rows.append(("Impulso SPI (ident)", "presente" if spi else "assente", "a F2+4.35 us"))
        rows.append(("Larghezza media", f"{np.mean(w):.3f} us", f"+/-{np.std(w) * 1000:.0f} ns (nom 0.45)"))
        rows.append(("N. impulsi", f"{len(pp)}", ""))
    elif kind == "S":
        for nm, nomus in (("P1-P2", 1.0), ("P1-P3", 3.5), ("P1-P4", 4.5)):
            c = [p for p in pp if abs((p["center"] - t0) - nomus) < 0.3]
            if c:
                d = c[0]["center"] - t0
                rows.append((f"Spaziatura {nm}", f"{d:.3f} us", f"{(d - nomus) * 1000:+.0f} ns (nom {nomus})"))
        pre = [p["width_us"] for p in pp if (p["center"] - t0) <= 4.8]
        if pre:
            rows.append(("Largh. media preamb.", f"{np.mean(pre):.3f} us", "nom 0.50"))
        rows.append(("N. impulsi", f"{len(pp)}", ""))
    return rows


# ------------------------------------------------------------------ #
#  Rilevatore Mode S                                                 #
# ------------------------------------------------------------------ #
class ModeSDetector:
    PRE_US = (0.0, 1.0, 3.5, 4.5)

    def __init__(self, fs, correct=True):
        self.fs = fs
        self.sps = fs / 1e6
        self.correct = correct
        self.pre_len = int(round(8 * self.sps))
        templ = np.zeros(self.pre_len, dtype=np.float32)
        for s in self.PRE_US:
            a = int(round(s * self.sps)); b = int(round((s + 0.5) * self.sps))
            templ[a:b] = 1.0
        self.templ = templ / templ.sum()
        i = np.arange(112)
        # confini (in campioni) delle due meta'-chip di ogni bit
        self.b0 = np.round(i * self.sps).astype(np.int64)
        self.bh = np.round((i + 0.5) * self.sps).astype(np.int64)
        self.b1 = np.round((i + 1) * self.sps).astype(np.int64)
        self.frame_len = self.pre_len + int(round(114 * self.sps))
        self.known = set()          # indirizzi ICAO confermati (da DF17/18/DF11 II=0)

    @staticmethod
    def _field(pkt, start, n):
        v = 0
        for i in range(n):
            idx = start + i
            v = (v << 1) | ((pkt[idx // 8] >> (7 - idx % 8)) & 1)
        return v

    def _validate(self, df, full):
        """Validazione veritiera per tutti i DF. Ritorna info o None."""
        short = df in (0, 4, 5, 11)
        pkt = full[:7] if short else full[:14]
        # DF17/18/19: parita' pura -> CRC deve essere 0 (con eventuale correzione 1 bit)
        if df in (17, 18, 19) and not short:
            pkt2, ok = (modes_crc_fix(pkt) if self.correct else (pkt, modes_crc(pkt) == 0))
            if not ok:
                return None
            info = modes_decode(pkt2)
            if info.get("icao"):
                self.known.add(info["icao"].upper())
            return info
        rem = modes_crc(pkt)
        if df == 11:                                   # all-call reply (indirizzo in chiaro)
            aa = pkt[1:4].hex().upper()
            if rem == 0:                               # II=0 -> integrita' piena
                self.known.add(aa)
                return {"hex": pkt.hex().upper(), "df": 11, "icao": aa,
                        "ca": pkt[0] & 7, "iid": 0}
            if aa in self.known:                       # II!=0 ma indirizzo gia' noto
                return {"hex": pkt.hex().upper(), "df": 11, "icao": aa, "iid": rem}
            return None
        # DF0/4/5/16/20/21: parita' sovrapposta all'indirizzo -> resto == indirizzo
        addr = f"{rem:06X}"
        if df in (0, 4, 5, 16, 20, 21):
            if addr not in self.known and self.correct and self.known:
                tbl = _SYND56 if short else _SYND112       # correzione 1 bit O(1)
                for A in self.known:
                    j = tbl.get(rem ^ int(A, 16))
                    if j is not None:
                        ba = bytearray(pkt); ba[j // 8] ^= 1 << (7 - j % 8)
                        pkt = bytes(ba); addr = A; break
            if addr not in self.known:                     # veritiero: solo aerei confermati
                return None
            info = {"hex": pkt.hex().upper(), "df": df, "icao": addr}
            if df in (0, 4, 16, 20):
                info["alt"] = ac_decode_altitude(self._field(pkt, 19, 13))
            elif df in (5, 21):
                info["squawk"] = id_decode_squawk(self._field(pkt, 19, 13))
            if df in (20, 21):
                info.update(decode_commb(pkt.hex().upper(), addr))
            return info
        # Comm-D (DF24-31) e altri: accettati solo se l'indirizzo combacia esattamente
        if df >= 24 and addr in self.known:
            return {"hex": pkt.hex().upper(), "df": df, "icao": addr}
        return None

    def detect(self, mag, k_thresh=6.0):
        out = []
        if len(mag) < self.frame_len:
            return out
        corr = np.correlate(mag, self.templ, mode="valid")
        thr = k_thresh * (np.median(mag) + 1e-9)
        cand = np.flatnonzero(corr > thr)
        if len(cand) == 0:
            return out
        cs = np.concatenate(([0.0], np.cumsum(mag, dtype=np.float64)))  # per integrazione
        last = -10 ** 9
        for p in cand:
            if p - last < self.pre_len // 2:
                continue
            ds = p + self.pre_len
            if ds + self.b1[-1] >= len(mag):
                continue
            # decisione bit: ENERGIA prima meta' vs seconda meta' del chip (robusta)
            f = cs[ds + self.bh] - cs[ds + self.b0]
            s = cs[ds + self.b1] - cs[ds + self.bh]
            bits = (f > s).astype(np.uint8)
            full = np.packbits(bits).tobytes()         # 14 byte
            df = full[0] >> 3
            info = self._validate(df, full)
            if info is None:
                continue
            last = p
            out.append((p, info))
        return out


# ------------------------------------------------------------------ #
#  Rilevatore Mode A/C  (framing F1..F2 a 20.3 us, energia on-grid)  #
# ------------------------------------------------------------------ #
class ModeACDetector:
    POS = {"F1": 0.0, "C1": 1.45, "A1": 2.90, "C2": 4.35, "A2": 5.80,
           "C4": 7.25, "A4": 8.70, "X": 10.15, "B1": 11.60, "D1": 13.05,
           "B2": 14.50, "D2": 15.95, "B4": 17.40, "D4": 18.85, "F2": 20.30}

    def __init__(self, fs):
        self.fs = fs
        self.sps = fs / 1e6
        self.f2 = int(round(20.30 * self.sps))
        self.span = int(round(21.0 * self.sps))
        self.pw = max(1, int(round(0.45 * self.sps)))
        self.mg = max(1, int(round(0.15 * self.sps)))
        L = self.f2 + self.pw + self.mg + 1
        mask = np.zeros(L, dtype=bool)
        for us in self.POS.values():
            c = int(round(us * self.sps))
            mask[max(c - self.mg, 0):min(c + self.pw + self.mg + 1, L)] = True
        self.on_mask = mask
        self.L = L

    def _amp(self, mag, c):
        a = max(c - self.mg, 0); b = min(c + self.pw + self.mg + 1, len(mag))
        return mag[a:b].max() if b > a else 0.0

    def detect(self, mag, k_thresh=8.0):
        out = []
        L = self.L
        if len(mag) < self.span:
            return out
        thr = k_thresh * (np.median(mag) + 1e-9)
        above = mag > thr
        edges = np.flatnonzero((~above[:-1]) & (above[1:])) + 1
        last = -10 ** 9
        for f1 in edges:
            if f1 - last < self.f2 or f1 + L > len(mag):
                continue
            a1 = self._amp(mag, f1)
            a2 = self._amp(mag, f1 + self.f2)
            if a2 < thr or min(a1, a2) < 0.5 * max(a1, a2):
                continue
            pre0 = max(f1 - int(self.sps), 0)
            if f1 - self.mg > pre0 and mag[pre0:f1 - self.mg].max(initial=0) > 0.4 * a1:
                continue
            ref = 0.5 * (a1 + a2)
            seg = mag[f1:f1 + L]
            offgrid = seg[~self.on_mask[:len(seg)]]
            if offgrid.size and offgrid.max() > 0.4 * ref:
                continue
            bits = {}
            for name, us in self.POS.items():
                if name in ("F1", "F2"):
                    continue
                c = f1 + int(round(us * self.sps))
                bits[name] = 1 if self._amp(mag, c) > 0.5 * ref else 0

            def dig(g):
                return bits.get(g + "4", 0) * 4 + bits.get(g + "2", 0) * 2 + bits.get(g + "1", 0)
            squawk = f"{dig('A')}{dig('B')}{dig('C')}{dig('D')}"
            last = f1
            out.append((f1, {"squawk": squawk, "alt": gillham_to_altitude(bits), "bits": bits}))
        return out


# ------------------------------------------------------------------ #
#  Generatori OOK (per la sorgente demo)                             #
# ------------------------------------------------------------------ #
def _ook_pulse(env, sps, t0_us, w_us=0.5):
    a = int(round(t0_us * sps)); b = int(round((t0_us + w_us) * sps))
    env[a:b] = 1.0

def gen_modes_ook(hexstr, sps):
    msg = bytes.fromhex(hexstr)
    nbits = len(msg) * 8
    env = np.zeros(int(round((8 + nbits + 2) * sps)), dtype=np.float32)
    for t in ModeSDetector.PRE_US:
        _ook_pulse(env, sps, t)
    for i in range(nbits):
        bit = (msg[i // 8] >> (7 - i % 8)) & 1
        _ook_pulse(env, sps, 8.0 + i + (0 if bit else 0.5))
    return env

def gen_modeac_ook(squawk, sps):
    A, B, C, D = (int(c) for c in f"{int(squawk):04d}")
    on = {"F1", "F2"}
    for g, v in (("A", A), ("B", B), ("C", C), ("D", D)):
        if v & 1: on.add(g + "1")
        if v & 2: on.add(g + "2")
        if v & 4: on.add(g + "4")
    env = np.zeros(int(round(22 * sps)), dtype=np.float32)
    for name, us in ModeACDetector.POS.items():
        if name in on:
            _ook_pulse(env, sps, us, 0.45)
    return env


# ------------------------------------------------------------------ #
#  Estrazione traccia + immagine didattica                          #
# ------------------------------------------------------------------ #
# ------------------------------------------------------------------ #
#  Analisi impulsi (larghezza, spaziatura, nome)                     #
# ------------------------------------------------------------------ #
def _fwhm(t, env, ci, peak):
    """Larghezza a meta' altezza dell'impulso con vertice nell'indice ci."""
    half = 0.5 * peak
    n = len(env)
    li = ci
    while li > 0 and env[li] > half:
        li -= 1
    if env[li + 1] != env[li]:
        tl = t[li] + (half - env[li]) * (t[li + 1] - t[li]) / (env[li + 1] - env[li])
    else:
        tl = t[li]
    ri = ci
    while ri < n - 1 and env[ri] > half:
        ri += 1
    if env[ri] != env[ri - 1]:
        tr = t[ri - 1] + (half - env[ri - 1]) * (t[ri] - t[ri - 1]) / (env[ri] - env[ri - 1])
    else:
        tr = t[ri]
    return max(tr - tl, 0.0)

def analyze_pulses(t, env, level):
    """Trova gli impulsi sopra 'level'. Ritorna lista ordinata con
    t_center, width_us (a meta' altezza), spacing_us (centro-centro), peak, name."""
    env = np.asarray(env, dtype=float); t = np.asarray(t, dtype=float)
    above = env > level
    if len(env) < 2 or not above.any():
        return []
    up = np.flatnonzero((~above[:-1]) & (above[1:])) + 1
    dn = list(np.flatnonzero((above[:-1]) & (~above[1:])) + 1)
    pulses = []
    for u in up:
        nd = [x for x in dn if x > u]
        e = nd[0] if nd else len(env) - 1
        ci = u + int(np.argmax(env[u:e + 1]))
        pk = float(env[ci])
        pulses.append({"t_center": round(float(t[ci]), 3),
                       "width_us": round(_fwhm(t, env, ci, pk), 3),
                       "peak": round(pk, 1), "name": ""})
    pulses.sort(key=lambda p: p["t_center"])
    for i, p in enumerate(pulses):
        p["spacing_us"] = round(p["t_center"] - pulses[i - 1]["t_center"], 3) if i > 0 else 0.0
    return pulses

def measure_pulses_precise(t, env, level, frac=0.5):
    """Misura ad alta accuratezza: per ogni impulso sopra 'level' calcola i fronti
    al 'frac' del proprio picco con interpolazione lineare sub-campione.
    Ritorna lista con le (fronte salita), te (fronte discesa), center, width_us, peak."""
    env = np.asarray(env, float); t = np.asarray(t, float)
    above = env > level
    if len(env) < 2 or not above.any():
        return []
    up = np.flatnonzero((~above[:-1]) & (above[1:])) + 1
    dn = list(np.flatnonzero((above[:-1]) & (~above[1:])) + 1)
    out = []
    for u in up:
        nd = [x for x in dn if x > u]
        e = nd[0] if nd else len(env) - 1
        ci = u + int(np.argmax(env[u:e + 1])); pk = float(env[ci])
        thr = frac * pk
        li = ci
        while li > 0 and env[li] > thr:
            li -= 1
        le = (t[li] + (thr - env[li]) * (t[li + 1] - t[li]) / (env[li + 1] - env[li])
              if env[li + 1] != env[li] else t[li])
        ri = ci
        while ri < len(env) - 1 and env[ri] > thr:
            ri += 1
        te = (t[ri - 1] + (thr - env[ri - 1]) * (t[ri] - t[ri - 1]) / (env[ri] - env[ri - 1])
              if env[ri] != env[ri - 1] else t[ri])
        out.append({"le": float(le), "te": float(te), "center": float((le + te) / 2),
                    "width_us": float(te - le), "peak": pk})
    out.sort(key=lambda p: p["center"])
    return out


def _label_modeac(pulses, f1_t):
    for p in pulses:
        rel = p["t_center"] - f1_t; best = ""; bd = 0.4
        for nm, us in ModeACDetector.POS.items():
            if abs(rel - us) < bd:
                bd = abs(rel - us); best = nm
        p["name"] = best

def _label_modes(pulses, pre_t):
    ref = [(0.0, "P1"), (1.0, "P2"), (3.5, "P3"), (4.5, "P4")]
    for p in pulses:
        rel = p["t_center"] - pre_t
        p["name"] = next((n for tp, n in ref if abs(rel - tp) < 0.3), "")

def analyze_capture(t, mag_win, level, kind=None, ref_t=0.0, decode=None):
    """Misura gli impulsi della finestra e applica i nomi standard.
    La classificazione (kind/ref_t/decode) arriva dal rilevamento sul buffer
    intero, dove la stima del rumore e' corretta."""
    pulses = analyze_pulses(t, mag_win, level)
    info = {"pulses": pulses, "level": float(level), "kind": kind or "?"}
    if decode:
        info.update(decode)
    if kind == "AC":
        _label_modeac(pulses, ref_t)
    elif kind == "S":
        _label_modes(pulses, ref_t)
    return info


def extract_segment(mag, pos, sps, pre_us=2.0, post_us=122.0):
    """Ritorna (t_us, env) centrati: t=0 al campione 'pos' (inizio frame)."""
    s = max(pos - int(round(pre_us * sps)), 0)
    e = min(pos + int(round(post_us * sps)), len(mag))
    env = mag[s:e].astype(float).copy()
    t = (np.arange(len(env)) - (pos - s)) / sps
    return t, env

def fft_resample_complex(x, factor):
    """Interpolazione band-limited (sinc) per upsampling di un segnale complesso."""
    x = np.asarray(x, dtype=np.complex128)
    n = len(x)
    if factor <= 1 or n < 2:
        return x
    m = n * factor
    X = np.fft.fftshift(np.fft.fft(x))
    pad = m - n
    Xp = np.pad(X, (pad // 2, pad - pad // 2))
    return np.fft.ifft(np.fft.ifftshift(Xp)) * factor

def extract_segment_hi(iq, pos, sps, pre_us=2.0, post_us=122.0, factor=1):
    """Inviluppo ad alta risoluzione: estrae il segmento IQ complesso, toglie la
    perdita di LO, lo sovracampiona (sinc) di 'factor' e ne fa il modulo.
    t=0 al campione 'pos'. factor=1 -> risoluzione nativa."""
    s = max(pos - int(round(pre_us * sps)), 0)
    e = min(pos + int(round(post_us * sps)), len(iq))
    seg = np.asarray(iq[s:e], dtype=np.complex128)
    if len(seg) < 2:
        return np.array([0.0]), np.array([0.0])
    seg = seg - np.mean(seg)
    factor = max(1, int(factor))
    if factor > 1:
        seg = fft_resample_complex(seg, factor)
    env = np.abs(seg).astype(float)
    sps2 = sps * factor
    t = (np.arange(len(env)) - (pos - s) * factor) / sps2
    return t, env


def frame_label(info, kind):
    if kind == "S":
        lbl = f"Mode S DF{info.get('df','?')}  ICAO {info.get('icao','?')}"
        if info.get("cs"):
            lbl += f"  CS {info['cs']}"
        if info.get("alt") is not None:
            lbl += f"  {info['alt']} ft"
        if info.get("squawk") is not None:
            lbl += f"  squawk {info['squawk']}"
        if info.get("df") == 11:
            lbl += "  (all-call)" if info.get("iid") == 0 else "  (all-call, II!=0)"
        return lbl
    alt = info.get("alt")
    altxt = f"{alt} ft" if alt is not None else "n/d"
    return f"Mode A/C  code {info.get('squawk','?')}  (se C: {altxt})"

def render_frame_figure(t_us, env, info, kind, sps):
    """Crea una Figure matplotlib (Agg) della demodulata con annotazioni didattiche."""
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    fig = Figure(figsize=(11, 5.2), dpi=110)
    FigureCanvasAgg(fig)
    ax = fig.add_axes([0.08, 0.12, 0.62, 0.78])
    ax.plot(t_us, env, color="#0a7", lw=0.9)
    ax.set_xlabel("Tempo  [us]"); ax.set_ylabel("Ampiezza inviluppo")
    ax.grid(True, alpha=0.3)
    ax.set_title(frame_label(info, kind), fontsize=11)

    if kind == "S":
        for tp in ModeSDetector.PRE_US:
            ax.axvline(tp, color="#c33", ls="--", lw=0.7, alpha=0.7)
        ax.axvline(8.0, color="#36c", ls=":", lw=0.8)
        ax.text(8.2, ax.get_ylim()[1] * 0.95, "inizio dati", color="#36c", fontsize=8, va="top")
        ax.text(0.1, ax.get_ylim()[1] * 0.95, "preambolo", color="#c33", fontsize=8, va="top")
    else:
        for name, tp in ModeACDetector.POS.items():
            col = "#c33" if name in ("F1", "F2") else "#888"
            ax.axvline(tp, color=col, ls="--", lw=0.7, alpha=0.6)
            ax.text(tp, ax.get_ylim()[1] * 1.01, name, color=col, fontsize=6,
                    ha="center", rotation=90, va="bottom")

    # riquadro informativo
    lines = [time.strftime("%Y-%m-%d %H:%M:%S")]
    if kind == "S":
        lines += [f"Tipo: Mode S / ADS-B (DF{info.get('df','?')})",
                  f"ICAO: {info.get('icao','?')}",
                  f"Typecode: {info.get('tc','?')}"]
        if info.get("cs"):
            lines.append(f"Callsign: {info['cs']}")
        if info.get("alt") is not None:
            lines.append(f"Altitudine: {info['alt']} ft")
        lines.append("")
        hexs = info.get("hex", "")
        lines.append("HEX:")
        lines += [hexs[i:i + 14] for i in range(0, len(hexs), 14)]
    else:
        lines += ["Tipo: risposta transponder Mode A/C",
                  f"Codice (squawk Mode A): {info.get('squawk','?')}",
                  f"Altitudine (se Mode C): "
                  f"{info['alt'] if info.get('alt') is not None else 'n/d'} ft",
                  "",
                  "Nota: Mode A e Mode C sono",
                  "indistinguibili passivamente",
                  "(stessa forma d'onda)."]
    fig.text(0.73, 0.88, "\n".join(lines), fontsize=9, va="top", family="monospace",
             bbox=dict(boxstyle="round", fc="#f5f5f5", ec="#999"))
    fig.text(0.73, 0.06, "XPDR Analyzer - TORNADO LABORATORI", fontsize=7, color="#888")
    return fig

def save_frame_image(path, t_us, env, info, kind, sps):
    fig = render_frame_figure(t_us, env, info, kind, sps)
    fig.savefig(path)
    return path