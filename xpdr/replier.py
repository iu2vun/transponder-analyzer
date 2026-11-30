#!/usr/bin/env python3
"""
replier.py - finestra "Replicatore" (Mode A/C reply generator), costruita lazy.

Modalita' in cui il transponder-analyzer si comporta SOLO da replicatore: emette
risposte (downlink, 1090 MHz) e l'utente sceglie quali impulsi attivare del treno
di risposta Mode A/C:

    F1 · C1 A1 C2 A2 C4 A4 [X] B1 D1 B2 D2 B4 D4 · F2 · [SPI]

con lettura in tempo reale del CODICE risultante:
  - Squawk (interpretazione Mode A, dai gruppi A/B/C/D)
  - Altitudine (interpretazione Mode C, decodifica Gillham dei bit)

Si puo' anche impostare uno squawk o un'altitudine e far posizionare gli impulsi
(encode), poi ritoccare i singoli impulsi a mano. Anteprima della banda base e
trasmissione ciclica via tx.SdrTx. Riusa gli encoder/decoder di dsp_modes, quindi
cio' che il replicatore dichiara e' esattamente cio' che l'analizzatore decodifica.
"""


def build_replier():
    from PySide6 import QtWidgets, QtCore
    import pyqtgraph as pg
    import numpy as np
    import dsp_modes as dm
    import tx as txmod
    import sources as srcmod

    POS = dm.ModeACDetector.POS
    SPI_US = 20.30 + 4.35                      # impulso SPI (ident) dopo F2
    INFO = ["C1", "A1", "C2", "A2", "C4", "A4", "X",
            "B1", "D1", "B2", "D2", "B4", "D4"]

    def spin(lo, hi, val, step=1, dec=0, suf=""):
        s = QtWidgets.QDoubleSpinBox(); s.setRange(lo, hi); s.setSingleStep(step)
        s.setDecimals(dec); s.setValue(val); s.setKeyboardTracking(False)
        if suf:
            s.setSuffix(suf)
        return s

    def env_from_active(active, sps, spi=False, pw=0.45):
        span = (SPI_US + 1.2) if spi else 22.0
        env = np.zeros(int(round(span * sps)), np.float32)
        for name, us in POS.items():
            if name in active:
                dm._ook_pulse(env, sps, us, pw)
        if spi:
            dm._ook_pulse(env, sps, SPI_US, pw)
        return env

    class ReplierWindow(QtWidgets.QWidget):
        def __init__(self, stop_rx=None):
            super().__init__()
            self.setWindowTitle("XPDR Analyzer - Replicatore (Mode A/C)")
            self.resize(1000, 680)
            self.tx = None
            self._tx_fs = 0.0
            self.stop_rx = stop_rx           # callback per chiudere l'RX principale
            self._live = True

            # --- riga comune TX ---
            self.uri = QtWidgets.QLineEdit("usb:")
            self.uri.setToolTip("Per il TX continuo usa l'URI USB (es. usb:1.6.5), non 'ip:': "
                                "in rete il DMA si ferma dopo poco.")
            self.b_scan = QtWidgets.QPushButton("Scan USB")
            self.b_scan.clicked.connect(self._scan_usb)
            self.f_mhz = spin(1000, 1200, 1090.0, 0.5, 1, " MHz")
            self.fs = spin(2, 40, 5.0, 1, 1, " Msps")
            self.gain = spin(-89, 0, -20.0, 1, 0, " dB")
            self.method = QtWidgets.QComboBox()
            self.method.addItems(["re-iniezione (continua)", "buffer singolo (once)", "ciclico HW"])
            self.method.setCurrentIndex(2)                    # ciclico HW: continuo in USB
            self.dur = spin(0.2, 10.0, 2.0, 0.2, 1, " s")     # durata del buffer singolo
            top = QtWidgets.QHBoxLayout()
            top.addWidget(QtWidgets.QLabel("URI")); top.addWidget(self.uri); top.addWidget(self.b_scan)
            for w, lab in [(self.f_mhz, "TX"), (self.fs, "Fs"),
                           (self.gain, "Att."), (self.method, "Metodo"), (self.dur, "Durata")]:
                top.addWidget(QtWidgets.QLabel(lab)); top.addWidget(w)
            top.addStretch(1)

            # --- editor impulsi ---
            ed = QtWidgets.QGroupBox("Impulsi del treno di risposta (attiva/disattiva)")
            eg = QtWidgets.QGridLayout(ed)
            self.cb = {}
            order = ["F1"] + INFO + ["F2"]
            for col, name in enumerate(order):
                c = QtWidgets.QCheckBox(name)
                c.setChecked(name in ("F1", "F2"))
                c.toggled.connect(self._update)
                self.cb[name] = c
                eg.addWidget(c, 0, col)
                lab = QtWidgets.QLabel(f"{POS[name]:.2f}")
                lab.setStyleSheet("color:#8a94a6;font-size:9px;")
                lab.setAlignment(QtCore.Qt.AlignCenter)
                eg.addWidget(lab, 1, col)
            self.cb_spi = QtWidgets.QCheckBox("SPI")
            self.cb_spi.toggled.connect(self._update)
            eg.addWidget(self.cb_spi, 0, len(order))
            eg.addWidget(QtWidgets.QLabel(f"{SPI_US:.2f}"), 1, len(order))
            note = QtWidgets.QLabel("F1/F2 = framing (20.30 us) · X normalmente 0 · SPI = ident (F2+4.35 us) · passo 1.45 us")
            note.setStyleSheet("color:#8a94a6;")
            eg.addWidget(note, 2, 0, 1, len(order) + 1)

            # --- imposta da codice ---
            enc = QtWidgets.QGroupBox("Imposta dagli impulsi da un codice")
            el = QtWidgets.QHBoxLayout(enc)
            self.sq = QtWidgets.QSpinBox(); self.sq.setRange(0, 0o7777); self.sq.setValue(0o7000)
            self.sq.setPrefix("A "); self.sq.setDisplayIntegerBase(8)
            self.b_apply_sq = QtWidgets.QPushButton("Applica squawk")
            self.b_apply_sq.clicked.connect(self._apply_squawk)
            self.al = spin(-1000, 50000, 37000, 100, 0, " ft")
            self.b_apply_al = QtWidgets.QPushButton("Applica altitudine")
            self.b_apply_al.clicked.connect(self._apply_alt)
            self.b_clear = QtWidgets.QPushButton("Azzera info")
            self.b_clear.clicked.connect(self._clear_info)
            for w in (QtWidgets.QLabel("Squawk (ott.)"), self.sq, self.b_apply_sq,
                      QtWidgets.QLabel("   Altitudine"), self.al, self.b_apply_al,
                      self.b_clear):
                el.addWidget(w)
            el.addStretch(1)

            # --- lettura risultante ---
            out = QtWidgets.QGroupBox("Codice risultante dagli impulsi attivi")
            og = QtWidgets.QGridLayout(out)
            self.lb_sq = QtWidgets.QLabel("----"); self.lb_al = QtWidgets.QLabel("----")
            self.lb_sq.setStyleSheet("font-family:monospace;font-size:22px;color:#39d353;font-weight:bold;")
            self.lb_al.setStyleSheet("font-family:monospace;font-size:22px;color:#5a9bd4;font-weight:bold;")
            self.lb_pat = QtWidgets.QLabel("\u2014"); self.lb_pat.setStyleSheet("font-family:monospace;")
            self.lb_fr = QtWidgets.QLabel("\u2014"); self.lb_fr.setStyleSheet("font-family:monospace;")
            og.addWidget(QtWidgets.QLabel("Squawk (Mode A):"), 0, 0); og.addWidget(self.lb_sq, 0, 1)
            og.addWidget(QtWidgets.QLabel("Altitudine (Mode C):"), 0, 2); og.addWidget(self.lb_al, 0, 3)
            og.addWidget(QtWidgets.QLabel("Pattern ABCD / bit:"), 1, 0); og.addWidget(self.lb_pat, 1, 1, 1, 3)
            og.addWidget(QtWidgets.QLabel("Framing / SPI:"), 2, 0); og.addWidget(self.lb_fr, 2, 1, 1, 3)

            # --- anteprima ---
            self.plot = pg.PlotWidget(); self.plot.showGrid(x=True, y=True, alpha=0.3)
            self.plot.setLabel("bottom", "Tempo", "us"); self.plot.setLabel("left", "ampiezza")
            self.curve = self.plot.plot(pen=pg.mkPen("#39d353", width=2))
            self._labels = []

            # --- pulsanti ---
            self.b_prev = QtWidgets.QPushButton("Aggiorna anteprima")
            self.b_verify = QtWidgets.QPushButton("Verifica decodifica")
            self.b_tx = QtWidgets.QPushButton("Trasmetti (continua)")
            self.b_cw = QtWidgets.QPushButton("Test CW")
            self.b_dds = QtWidgets.QPushButton("DDS CW")
            self.b_stop = QtWidgets.QPushButton("Stop")
            self.lbl = QtWidgets.QLabel("Pronto.")
            self.b_prev.clicked.connect(self._update)
            self.b_verify.clicked.connect(self._verify)
            self.b_tx.clicked.connect(self._transmit)
            self.b_cw.clicked.connect(self._test_cw)
            self.b_dds.clicked.connect(self._dds_cw)
            self.b_stop.clicked.connect(self._stop)
            warn = QtWidgets.QLabel("\u26a0 Emissione continua su 1090 MHz: usare solo in conduzione (cavo + attenuatori) o in gabbia schermata. "
                                    "Ferma la ricezione principale del transponder prima di trasmettere: una sola sessione per radio.")
            warn.setStyleSheet("color:#e0a000;")
            btn = QtWidgets.QHBoxLayout()
            for b in (self.b_prev, self.b_verify, self.b_tx, self.b_cw, self.b_dds, self.b_stop):
                btn.addWidget(b)
            btn.addWidget(self.lbl, 1)

            lay = QtWidgets.QVBoxLayout(self)
            lay.addLayout(top); lay.addWidget(ed); lay.addWidget(enc)
            lay.addWidget(out); lay.addWidget(self.plot, 1); lay.addWidget(warn); lay.addLayout(btn)
            self._update()

        # ---------- helper stato impulsi ----------
        def _active(self):
            a = {n for n, c in self.cb.items() if c.isChecked()}
            return a

        def _bits_full(self):
            act = self._active()
            return {n: (1 if n in act else 0) for n in POS if n not in ("F1", "F2")}

        def _set_live(self, on):
            self._live = on

        # ---------- azioni ----------
        def _clear_info(self):
            self._live = False
            for n in INFO:
                self.cb[n].setChecked(False)
            self.cb_spi.setChecked(False)
            self._live = True; self._update()

        def _apply_squawk(self):
            s = f"{int(self.sq.value()):04o}"          # valore decimale -> 4 cifre ottali
            try:
                A, B, C, D = (int(ch) for ch in s)
            except ValueError:
                self.lbl.setText("Squawk non valido (cifre 0-7)."); return
            self._live = False
            for n in INFO:
                self.cb[n].setChecked(False)
            for g, v in (("A", A), ("B", B), ("C", C), ("D", D)):
                if v & 1: self.cb[g + "1"].setChecked(True)
                if v & 2: self.cb[g + "2"].setChecked(True)
                if v & 4: self.cb[g + "4"].setChecked(True)
            self._live = True; self._update()

        def _apply_alt(self):
            try:
                bits = dm.altitude_to_gillham(int(round(self.al.value())))
            except Exception as e:
                self.lbl.setText(f"Altitudine non codificabile: {e}"); return
            self._live = False
            for n in INFO:
                self.cb[n].setChecked(bool(bits.get(n, 0)))
            self._live = True; self._update()

        # ---------- lettura + anteprima ----------
        def _update(self, *_):
            if not self._live:
                return
            act = self._active()

            def b(n):
                return 1 if n in act else 0

            def dig(g):
                return b(g + "4") * 4 + b(g + "2") * 2 + b(g + "1")
            squawk = f"{dig('A')}{dig('B')}{dig('C')}{dig('D')}"
            self.lb_sq.setText(squawk)
            alt = dm.gillham_to_altitude(self._bits_full())
            self.lb_al.setText(f"{alt} ft" if alt is not None else "non valida")
            patt = "".join(str(b(n)) for n in INFO)
            self.lb_pat.setText(f"A{dig('A')} B{dig('B')} C{dig('C')} D{dig('D')}   bits[{'-'.join(INFO)}]={patt}")
            fr = []
            fr.append("F1 " + ("ON" if b("F1") else "off"))
            fr.append("F2 " + ("ON" if b("F2") else "off"))
            fr.append("SPI " + ("ON" if self.cb_spi.isChecked() else "off"))
            if not (b("F1") and b("F2")):
                fr.append("\u26a0 senza F1+F2 la risposta non e' valida")
            self.lb_fr.setText("   ".join(fr))

            sps = self.fs.value()
            env = env_from_active(act, sps, spi=self.cb_spi.isChecked())
            t = np.arange(len(env)) / sps
            self.curve.setData(t, env)
            for L in self._labels:
                self.plot.removeItem(L)
            self._labels = []
            for n in list(POS) + (["SPI"] if self.cb_spi.isChecked() else []):
                on = self.cb_spi.isChecked() if n == "SPI" else (n in act)
                if not on:
                    continue
                us = SPI_US if n == "SPI" else POS[n]
                ti = pg.TextItem(n, color="#e3b341", anchor=(0.5, 1))
                ti.setPos(us + 0.22, 1.05); self.plot.addItem(ti); self._labels.append(ti)
            self.plot.setYRange(0, 1.25, padding=0)
            self.lbl.setText(f"{len(env)} campioni, {t[-1]:.1f} us a {sps:.0f} Msps")

        def _verify(self):
            """Ricodifica-decodifica: genera il treno e lo passa al rilevatore
            Mode A/C dell'analizzatore per confermare cosa verrebbe letto."""
            sps = self.fs.value(); fs = sps * 1e6
            env = env_from_active(self._active(), sps, spi=self.cb_spi.isChecked())
            pad = int(round(6 * sps))
            mag = np.concatenate([np.zeros(pad), env, np.zeros(pad)]).astype(float)
            mag = mag + 0.01 * np.abs(np.random.randn(len(mag)))     # fondo per la soglia
            det = dm.ModeACDetector(fs)
            hits = det.detect(mag, k_thresh=6.0)
            if not hits:
                self.lbl.setText("Verifica: nessun bracket F1/F2 rilevato (attiva F1 e F2)."); return
            _, info = hits[0]
            alt = info.get("alt")
            self.lbl.setText(f"Verifica decodifica -> squawk {info['squawk']}, "
                             f"altitudine {alt if alt is not None else 'n/d'} ft")

        # ---------- scan USB ----------
        def _scan_usb(self):
            try:
                found = srcmod.scan_sdr()
            except Exception as e:
                self.lbl.setText(f"Scan fallito: {e}"); return
            usb = [u for u, _ in found if u and u.lower().startswith("usb:")]
            other = [u for u, _ in found if u and not u.lower().startswith("usb:")]
            if usb:
                self.uri.setText(usb[0])
                self.lbl.setText(f"USB trovato: {usb[0]}  (consigliato per il TX continuo).")
            elif other:
                self.uri.setText(other[0])
                self.lbl.setText(f"Nessun USB; uso {other[0]} (in rete il DMA puo' fermarsi).")
            else:
                self.lbl.setText("Nessun dispositivo trovato.")

        # ---------- TX continua ----------
        def _mode(self):
            return ["stream", "once", "cyclic"][self.method.currentIndex()]

        def _continuous_buffer(self, env, fs, min_ms):
            """Replica ripetuta a treni INTERI (nessuna spaziatura PRI)."""
            import numpy as np
            n = len(env)
            min_samps = max(4096, int(round(min_ms * 1e-3 * fs)))
            reps = max(1, -(-min_samps // n))
            buf = np.tile(env, reps).astype(np.complex64)
            return buf, reps

        def _ensure_tx(self, fs):
            """Apre il contesto TX UNA sola volta e lo riusa (come lo script che
            funziona): niente close/reopen ravvicinati sullo stesso device USB e
            niente cambio di sample_rate a caldo, che lasciano il DMA in stato
            sporco (ciclico che parte e poi ripete memoria stantia = rumore)."""
            import time
            need_new = (self.tx is None) or (abs(self._tx_fs - fs) > 1.0)
            if need_new:
                if self.stop_rx is not None:
                    try:
                        self.stop_rx()
                    except Exception:
                        pass
                if self.tx is not None:
                    self.tx.close(); self.tx = None
                time.sleep(0.25)                     # assestamento USB dopo la chiusura RX
                self.tx = txmod.SdrTx(self.uri.text().strip(), fs,
                                      self.f_mhz.value() * 1e6, self.gain.value(),
                                      two_channel=False)
                self._tx_fs = fs
            else:
                try:                                 # solo LO/gain: modifiche sicure
                    self.tx.set_lo(self.f_mhz.value() * 1e6)
                    self.tx.set_gain(self.gain.value())
                except Exception:
                    pass

        def _transmit(self):
            if not txmod.tx_available():
                self.lbl.setText("pyadi-iio non disponibile: impossibile trasmettere."); return
            act = self._active()
            if not ({"F1", "F2"} <= act):
                self.lbl.setText("Attiva F1 e F2: senza framing la risposta non e' valida."); return
            sps = self.fs.value(); fs = sps * 1e6
            mode = self._mode()
            env = env_from_active(act, sps, spi=self.cb_spi.isChecked())
            min_ms = {"stream": 20.0, "cyclic": 1.0, "once": self.dur.value() * 1000.0}[mode]
            iq, reps = self._continuous_buffer(env, fs, min_ms=min_ms)
            try:
                self._ensure_tx(fs)
                self.tx.transmit(iq, None, mode=mode)
                dur = len(iq) / fs
                how = {"stream": "re-iniezione continua", "once": f"buffer singolo {dur:.1f}s",
                       "cyclic": "ciclico HW"}[mode]
                self.lbl.setText(f"TX [{how}] a {self.f_mhz.value():.1f} MHz - squawk "
                                 f"{self.lb_sq.text()} ({reps} treni, {len(iq)} campioni).")
            except Exception as e:
                self.lbl.setText(f"Errore TX: {e}  (RX principale fermo? URI USB?)")

        def _test_cw(self):
            if not txmod.tx_available():
                self.lbl.setText("pyadi-iio non disponibile."); return
            import numpy as np
            sps = self.fs.value(); fs = sps * 1e6
            mode = self._mode()
            secs = {"stream": 0.02, "cyclic": 4096 / fs, "once": self.dur.value()}[mode]
            n = max(4096, int(round(secs * fs)))
            t = np.arange(n) / fs
            tone = np.exp(1j * 2 * np.pi * 1e6 * t).astype(np.complex64)
            try:
                self._ensure_tx(fs)
                self.tx.transmit(tone, None, mode=mode)
                self.lbl.setText(f"TEST CW [{mode}] a {self.f_mhz.value() + 1:.1f} MHz. "
                                 f"Deve restare CONTINUA sull'oscilloscopio.")
            except Exception as e:
                self.lbl.setText(f"Errore CW: {e}")

        def _dds_cw(self):
            if not txmod.tx_available():
                self.lbl.setText("pyadi-iio non disponibile."); return
            sps = self.fs.value(); fs = sps * 1e6
            try:
                self._ensure_tx(fs)
                self.tx.cw(1e6, 0.9)
                self.lbl.setText(f"DDS CW a {self.f_mhz.value() + 1:.1f} MHz (portante FPGA, no DMA).")
            except Exception as e:
                self.lbl.setText(f"Errore DDS: {e}")

        def _stop(self):
            if self.tx is not None:
                self.tx.stop()
            self.lbl.setText("TX fermato.")

        def closeEvent(self, ev):
            try:
                if self.tx is not None:
                    self.tx.close()
            except Exception:
                pass
            ev.accept()

    return ReplierWindow
