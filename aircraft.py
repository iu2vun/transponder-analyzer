#!/usr/bin/env python3
"""
aircraft.py - aggregatore dei velivoli decodificati (stile ADS-B Exchange).

AircraftDB raccoglie le decodifiche Mode S (ADS-B + sorveglianza/Comm-B) per
indirizzo ICAO e ne mantiene lo stato corrente: volo, squawk, quota, velocita',
rotta, rateo, posizione (CPR pari/dispari globale, o locale dall'ultima nota).
Nessuna dipendenza da Qt: pura logica, testabile a parte.
"""

import time
import dsp_modes as dm


class AircraftDB:
    def __init__(self, timeout=60.0):
        self.ac = {}
        self.timeout = timeout

    def update(self, info, now=None):
        now = now if now is not None else time.time()
        icao = info.get("icao")
        if not icao:
            return
        a = self.ac.get(icao)
        if a is None:
            a = {"icao": icao, "first": now, "n": 0, "cs": None, "squawk": None,
                 "alt": None, "gs": None, "trk": None, "vr": None, "lat": None,
                 "lon": None, "sel_alt": None, "hdg": None, "ias": None, "bds": None,
                 "_even": None, "_odd": None, "dfs": set()}
            self.ac[icao] = a
        a["n"] += 1; a["last"] = now
        if info.get("df") is not None:
            a["dfs"].add(int(info["df"]))
        for k in ("cs", "squawk", "gs", "trk", "vr", "alt"):
            if info.get(k) is not None:
                a[k] = info[k]
        if info.get("selected_altitude_mcp") is not None:
            a["sel_alt"] = info["selected_altitude_mcp"]
        if info.get("magnetic_heading") is not None:
            a["hdg"] = info["magnetic_heading"]
        if info.get("indicated_airspeed") is not None:
            a["ias"] = info["indicated_airspeed"]
        if info.get("bds") is not None:
            a["bds"] = info["bds"]
        cpr = info.get("cpr")
        if cpr and info.get("pos") == "air":
            F, latc, lonc = cpr
            if F == 0:
                a["_even"] = (latc, lonc, now)
            else:
                a["_odd"] = (latc, lonc, now)
            e, o = a["_even"], a["_odd"]
            done = False
            if e and o and abs(e[2] - o[2]) < 10:
                pos = dm.cpr_global_airborne((e[0], e[1]), (o[0], o[1]), 0 if e[2] >= o[2] else 1)
                if pos:
                    a["lat"], a["lon"] = pos; done = True
            if not done and a["lat"] is not None:
                pos = dm.cpr_local_airborne((latc, lonc), (a["lat"], a["lon"]), F)
                if pos:
                    a["lat"], a["lon"] = pos

    def snapshot(self, now=None):
        now = now if now is not None else time.time()
        for ic in [k for k, v in self.ac.items() if now - v["last"] > self.timeout]:
            del self.ac[ic]
        rows = []
        for a in self.ac.values():
            rows.append({k: a.get(k) for k in ("icao", "cs", "squawk", "alt", "gs",
                         "trk", "vr", "lat", "lon", "sel_alt", "hdg", "ias", "bds", "n")}
                        | {"age": now - a["last"],
                           "dfs": ",".join(str(d) for d in sorted(a["dfs"]))})
        rows.sort(key=lambda r: r["age"])
        return rows

    def count(self):
        return len(self.ac)