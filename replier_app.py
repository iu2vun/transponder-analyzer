#!/usr/bin/env python3
"""
replier_app.py - REPLICATORE Mode A/C AUTONOMO (processo a se', un solo contesto).

Perche' autonomo: il tuo test 'tx_diag.py' in USB resta CONTINUO (ciclico e buffer
singolo). L'unica differenza con l'app integrata e' che qui c'e' UN SOLO contesto
verso la radio, nessun RX e nessun thread che tocchi il device: esattamente le
condizioni in cui il ciclico HW funziona sul tuo banco. La sequenza di trasmissione
e' identica, byte per byte, a quella del test che hai verificato.

Uso:
    python replier_app.py [URI]        # es. python replier_app.py usb:1.6.5

Imposti quali impulsi attivare (F1 C1 A1 ... F2 SPI) o parti da uno squawk/altitudine;
leggi in tempo reale il codice risultante; trasmetti in continuo a 1090 MHz.

TX solo in conduzione (cavo + attenuatori) o in gabbia schermata.
"""
import sys
import time
import numpy as np

from PySide6 import QtWidgets, QtCore
import dsp_modes as dm

POS = dm.ModeACDetector.POS
SPI_US = 20.30 + 4.35
INFO = ["C1", "A1", "C2", "A2", "C4", "A4", "X", "B1", "D1", "B2", "D2", "B4", "D4"]
TX_SCALE = 2 ** 14

try:
    import adi
    _HAVE_ADI = True
except Exception:
    _HAVE_ADI = False


def env_from_active(active, sps, spi=False, pw=0.45):
    span = (SPI_US + 1.2) if spi else 22.0
    env = np.zeros(int(round(span * sps)), np.float32)
    for name, us in POS.items():
        if name in active:
            dm._ook_pulse(env, sps, us, pw)
    if spi:
        dm._ook_pulse(env, sps, SPI_US, pw)
    return env


class Radio:
    """Un solo contesto ad9361, TX a 1 canale. Sequenza ciclica identica al test."""
    def __init__(self):
        self.sdr = None
        self.fs = 5e6

    def connect(self, uri, fs, lo_hz, gain_db):
        if not _HAVE_ADI:
            raise RuntimeError("pyadi-iio (adi) non disponibile")
        self.close()
        self.sdr = adi.ad9361(uri=uri)
        self.fs = float(fs)
        self.sdr.sample_rate = int(fs)
        self.sdr.tx_lo = int(lo_hz)
        self.sdr.tx_rf_bandwidth = int(min(fs, 4e6))
        self.sdr.tx_enabled_channels = [0]
        self.sdr.tx_hardwaregain_chan0 = float(gain_db)

    def set_lo(self, lo_hz):
        if self.sdr is not None:
            self.sdr.tx_lo = int(lo_hz)

    def set_gain(self, gain_db):
        if self.sdr is not None:
            self.sdr.tx_hardwaregain_chan0 = float(gain_db)

    def _destroy(self):
        try:
            self.sdr.dds_single_tone(0, 0.0, 0)
        except Exception:
            pass
        try:
            self.sdr.tx_destroy_buffer()
        except Exception:
            pass

    def tx_cyclic(self, env):
        """Ciclico HW: identico a tx_diag Prova 2 (che sul tuo banco e' continuo)."""
        m = max(int(1e-3 * self.fs), len(env))          # >= 1 ms, treni interi
        reps = max(1, -(-m // len(env)))
        buf = np.tile(env, reps).astype(np.complex64)
        buf = np.ascontiguousarray(buf * TX_SCALE, np.complex64)
        self._destroy()
        self.sdr.tx_enabled_channels = [0]
        self.sdr.tx_cyclic_buffer = True
        self.sdr.tx(buf)
        return len(buf), reps

    def tx_once(self, env, secs):
        """Un solo buffer lungo (tx_diag Prova 3): continuo per la durata."""
        n = int(secs * self.fs)
        reps = max(1, -(-n // len(env)))
        buf = np.tile(env, reps).astype(np.complex64)
        buf = np.ascontiguousarray(buf * TX_SCALE, np.complex64)
        self._destroy()
        self.sdr.tx_cyclic_buffer = False
        self.sdr.tx(buf)
        return len(buf), reps

    def dds_cw(self, offset_hz=1e6, scale=0.9):
        self._destroy()
        self.sdr.dds_single_tone(int(offset_hz), float(scale), 0)

    def stop(self):
        if self.sdr is not None:
            self._destroy()

    def close(self):
        if self.sdr is not None:
            self._destroy()
            try:
                del self.sdr
            except Exception:
                pass
            self.sdr = None


def spin(lo, hi, val, step=1, dec=0, suf=""):
    s = QtWidgets.QDoubleSpinBox(); s.setRange(lo, hi); s.setSingleStep(step)
    s.setDecimals(dec); s.setValue(val); s.setKeyboardTracking(False)
    if suf:
        s.setSuffix(suf)
    return s


class ReplierApp(QtWidgets.QWidget):
    def __init__(self, uri="usb:"):
        super().__init__()
        self.setWindowTitle("Replicatore Mode A/C (standalone)")
        self.resize(1000, 640)
        self.radio = Radio()

        self.uri = QtWidgets.QLineEdit(uri)
        self.b_scan = QtWidgets.QPushButton("Scan USB"); self.b_scan.clicked.connect(self._scan)
        self.f_mhz = spin(1000, 1200, 1090.0, 0.5, 1, " MHz")
        self.fs = spin(2, 40, 5.0, 1, 1, " Msps")
        self.gain = spin(-40, 0, -10.0, 1, 0, " dB")
        self.dur = spin(0.5, 10, 3.0, 0.5, 1, " s")
        self.b_conn = QtWidgets.QPushButton("Connetti"); self.b_conn.clicked.connect(self._connect)
        top = QtWidgets.QHBoxLayout()
        top.addWidget(QtWidgets.QLabel("URI")); top.addWidget(self.uri); top.addWidget(self.b_scan)
        for w, lab in [(self.f_mhz, "TX"), (self.fs, "Fs"), (self.gain, "Att."), (self.dur, "Durata once")]:
            top.addWidget(QtWidgets.QLabel(lab)); top.addWidget(w)
        top.addWidget(self.b_conn); top.addStretch(1)

        # editor impulsi
        ed = QtWidgets.QGroupBox("Impulsi del treno di risposta")
        eg = QtWidgets.QGridLayout(ed)
        self.cb = {}
        order = ["F1"] + INFO + ["F2"]
        for col, name in enumerate(order):
            c = QtWidgets.QCheckBox(name); c.setChecked(name in ("F1", "F2"))
            c.toggled.connect(self._update); self.cb[name] = c
            eg.addWidget(c, 0, col)
            lab = QtWidgets.QLabel(f"{POS[name]:.2f}"); lab.setStyleSheet("color:#888;font-size:9px;")
            lab.setAlignment(QtCore.Qt.AlignCenter); eg.addWidget(lab, 1, col)
        self.cb_spi = QtWidgets.QCheckBox("SPI"); self.cb_spi.toggled.connect(self._update)
        eg.addWidget(self.cb_spi, 0, len(order)); eg.addWidget(QtWidgets.QLabel(f"{SPI_US:.2f}"), 1, len(order))

        # encode da codice
        enc = QtWidgets.QGroupBox("Imposta gli impulsi da un codice")
        el = QtWidgets.QHBoxLayout(enc)
        self.sq = QtWidgets.QSpinBox(); self.sq.setRange(0, 0o7777); self.sq.setValue(0o7000)
        self.sq.setPrefix("A "); self.sq.setDisplayIntegerBase(8)
        b_sq = QtWidgets.QPushButton("Applica squawk"); b_sq.clicked.connect(self._apply_sq)
        self.al = spin(-1000, 50000, 37000, 100, 0, " ft")
        b_al = QtWidgets.QPushButton("Applica altitudine"); b_al.clicked.connect(self._apply_al)
        b_cl = QtWidgets.QPushButton("Azzera info"); b_cl.clicked.connect(self._clear)
        for w in (QtWidgets.QLabel("Squawk"), self.sq, b_sq, QtWidgets.QLabel("  Alt"), self.al, b_al, b_cl):
            el.addWidget(w)
        el.addStretch(1)

        # lettura
        out = QtWidgets.QGroupBox("Codice risultante")
        og = QtWidgets.QGridLayout(out)
        self.lb_sq = QtWidgets.QLabel("----"); self.lb_al = QtWidgets.QLabel("----")
        self.lb_sq.setStyleSheet("font-family:monospace;font-size:20px;color:#2a2;font-weight:bold;")
        self.lb_al.setStyleSheet("font-family:monospace;font-size:20px;color:#26a;font-weight:bold;")
        og.addWidget(QtWidgets.QLabel("Squawk (Mode A):"), 0, 0); og.addWidget(self.lb_sq, 0, 1)
        og.addWidget(QtWidgets.QLabel("Altitudine (Mode C):"), 0, 2); og.addWidget(self.lb_al, 0, 3)

        # pulsanti TX
        self.b_cyc = QtWidgets.QPushButton("Trasmetti CICLICO (continua)")
        self.b_once = QtWidgets.QPushButton("Buffer singolo (Ns)")
        self.b_dds = QtWidgets.QPushButton("DDS CW")
        self.b_stop = QtWidgets.QPushButton("Stop")
        self.b_cyc.clicked.connect(self._tx_cyclic)
        self.b_once.clicked.connect(self._tx_once)
        self.b_dds.clicked.connect(self._dds)
        self.b_stop.clicked.connect(self._stop)
        for b in (self.b_cyc, self.b_once, self.b_dds, self.b_stop):
            b.setEnabled(False)
        row = QtWidgets.QHBoxLayout()
        for b in (self.b_cyc, self.b_once, self.b_dds, self.b_stop):
            row.addWidget(b)

        self.lbl = QtWidgets.QLabel("Connetti la radio (URI USB consigliato).")
        warn = QtWidgets.QLabel("\u26a0 TX 1090 MHz: solo in conduzione (cavo+attenuatori) o gabbia schermata.")
        warn.setStyleSheet("color:#c80;")

        lay = QtWidgets.QVBoxLayout(self)
        lay.addLayout(top); lay.addWidget(ed); lay.addWidget(enc); lay.addWidget(out)
        lay.addStretch(1); lay.addWidget(warn); lay.addLayout(row); lay.addWidget(self.lbl)
        self._update()

    # ---- stato impulsi ----
    def _active(self):
        return {n for n, c in self.cb.items() if c.isChecked()}

    def _bits_full(self):
        act = self._active()
        return {n: (1 if n in act else 0) for n in POS if n not in ("F1", "F2")}

    def _update(self, *_):
        act = self._active()
        b = lambda n: 1 if n in act else 0
        dig = lambda g: b(g + "4") * 4 + b(g + "2") * 2 + b(g + "1")
        self.lb_sq.setText(f"{dig('A')}{dig('B')}{dig('C')}{dig('D')}")
        alt = dm.gillham_to_altitude(self._bits_full())
        self.lb_al.setText(f"{alt} ft" if alt is not None else "non valida")

    def _clear(self):
        for n in INFO:
            self.cb[n].setChecked(False)
        self.cb_spi.setChecked(False); self._update()

    def _apply_sq(self):
        s = f"{int(self.sq.value()):04o}"
        A, B, C, D = (int(ch) for ch in s)
        for n in INFO:
            self.cb[n].setChecked(False)
        for g, v in (("A", A), ("B", B), ("C", C), ("D", D)):
            if v & 1: self.cb[g + "1"].setChecked(True)
            if v & 2: self.cb[g + "2"].setChecked(True)
            if v & 4: self.cb[g + "4"].setChecked(True)
        self._update()

    def _apply_al(self):
        try:
            bits = dm.altitude_to_gillham(int(round(self.al.value())))
        except Exception as e:
            self.lbl.setText(f"Altitudine non codificabile: {e}"); return
        for n in INFO:
            self.cb[n].setChecked(bool(bits.get(n, 0)))
        self._update()

    # ---- radio ----
    def _scan(self):
        try:
            import sources
            found = sources.scan_sdr()
        except Exception as e:
            self.lbl.setText(f"Scan fallito: {e}"); return
        usb = [u for u, _ in found if u and u.lower().startswith("usb:")]
        if usb:
            self.uri.setText(usb[0]); self.lbl.setText(f"USB: {usb[0]}")
        else:
            self.lbl.setText("Nessun dispositivo USB trovato.")

    def _connect(self):
        try:
            self.radio.connect(self.uri.text().strip(), self.fs.value() * 1e6,
                               self.f_mhz.value() * 1e6, self.gain.value())
        except Exception as e:
            self.lbl.setText(f"Errore connessione: {e}"); return
        for b in (self.b_cyc, self.b_once, self.b_dds, self.b_stop):
            b.setEnabled(True)
        self.lbl.setText(f"Connesso: {self.uri.text().strip()}  Fs {self.fs.value():.0f} Msps.")

    def _env(self):
        act = self._active()
        if not ({"F1", "F2"} <= act):
            raise RuntimeError("Attiva F1 e F2 (framing): senza, la risposta non e' valida.")
        return env_from_active(act, self.fs.value(), spi=self.cb_spi.isChecked())

    def _tx_cyclic(self):
        try:
            self.radio.set_lo(self.f_mhz.value() * 1e6); self.radio.set_gain(self.gain.value())
            n, reps = self.radio.tx_cyclic(self._env())
            self.lbl.setText(f"TX CICLICO continuo a {self.f_mhz.value():.1f} MHz "
                             f"- squawk {self.lb_sq.text()} ({reps} treni, {n} camp.).")
        except Exception as e:
            self.lbl.setText(f"Errore TX: {e}")

    def _tx_once(self):
        try:
            self.radio.set_lo(self.f_mhz.value() * 1e6); self.radio.set_gain(self.gain.value())
            n, reps = self.radio.tx_once(self._env(), self.dur.value())
            self.lbl.setText(f"TX buffer singolo {self.dur.value():.1f}s a {self.f_mhz.value():.1f} MHz "
                             f"- squawk {self.lb_sq.text()} ({n} camp.).")
        except Exception as e:
            self.lbl.setText(f"Errore TX: {e}")

    def _dds(self):
        try:
            self.radio.dds_cw(1e6, 0.9)
            self.lbl.setText(f"DDS CW a {self.f_mhz.value() + 1:.1f} MHz (portante FPGA, no DMA).")
        except Exception as e:
            self.lbl.setText(f"Errore DDS: {e}")

    def _stop(self):
        self.radio.stop(); self.lbl.setText("TX fermato (buffer distrutto, contesto aperto).")

    def closeEvent(self, ev):
        self.radio.close(); ev.accept()


def main():
    uri = sys.argv[1] if len(sys.argv) > 1 else "usb:"
    app = QtWidgets.QApplication(sys.argv)
    w = ReplierApp(uri); w.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()