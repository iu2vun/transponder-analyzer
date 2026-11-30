#!/usr/bin/env python3
"""
windows_tx.py - finestra "Generazione / Interrogatore" (costruita lazy, serve Qt).

Controlli per Mode A/C e Mode S: larghezze, spaziature, ampiezze, abilitazione del
singolo impulso, SLS (P2/P5), ISLS, "eco" SLS. Anteprima della banda base dei due
canali (Somma e Controllo) e trasmissione via tx.SdrTx.
"""


def build_generator():
    from PySide6 import QtWidgets, QtCore
    import pyqtgraph as pg
    import numpy as np
    import interrogator as it
    import tx as txmod
    import loopback as lbmod
    import testset as tsmod

    def spin(lo, hi, val, step=0.05, dec=2, suf=""):
        s = QtWidgets.QDoubleSpinBox(); s.setRange(lo, hi); s.setSingleStep(step)
        s.setDecimals(dec); s.setValue(val); s.setKeyboardTracking(False)
        if suf:
            s.setSuffix(suf)
        return s

    class GeneratorWindow(QtWidgets.QWidget):
        def __init__(self):
            super().__init__()
            self.setWindowTitle("XPDR Analyzer - Generazione / Interrogatore")
            self.resize(1080, 720)
            self.tx = None

            # --- riga comune ---
            self.uri = QtWidgets.QLineEdit("ip:192.168.2.1")
            self.mode = QtWidgets.QComboBox(); self.mode.addItems(["Mode A", "Mode C", "Mode S"])
            self.f_mhz = spin(1000, 1100, 1030.0, 0.5, 1, " MHz")
            self.fs = spin(2, 40, 20.0, 1, 1, " Msps")
            self.gain = spin(-89, 0, -20.0, 1, 0, " dB")
            self.prf = spin(0, 10000, 0.0, 50, 0, " Hz")
            self.cal = spin(-200, 100, 0.0, 1, 1, " dB")     # offset di calibrazione potenza
            self.outmode = QtWidgets.QComboBox()
            self.outmode.addItems(["ciclico", "stream", "singolo"])
            self.il = QtWidgets.QCheckBox("interlaccia")
            self.il_pat = QtWidgets.QLineEdit("A,C"); self.il_pat.setMaximumWidth(120)
            top = QtWidgets.QHBoxLayout()
            for w, lab in [(self.uri, "URI"), (self.mode, "Modo"), (self.f_mhz, "TX"),
                           (self.fs, "Fs"), (self.gain, "Att."), (self.prf, "PRF")]:
                top.addWidget(QtWidgets.QLabel(lab)); top.addWidget(w)
            top.addWidget(QtWidgets.QLabel("Uscita")); top.addWidget(self.outmode); top.addWidget(self.il)
            top.addWidget(QtWidgets.QLabel("seq.")); top.addWidget(self.il_pat)
            top.addWidget(QtWidgets.QLabel("cal")); top.addWidget(self.cal); top.addStretch(1)

            # --- gruppo Mode A/C ---
            self.ac = QtWidgets.QGroupBox("Mode A/C")
            f = QtWidgets.QGridLayout(self.ac)
            self.ac_p1 = spin(0.1, 5, 0.8); self.ac_p2 = spin(0.1, 5, 0.8); self.ac_p3 = spin(0.1, 5, 0.8)
            self.ac_p13 = spin(1, 40, 8.0, 0.1); self.ac_p12 = spin(0.5, 10, 2.0, 0.1)
            self.ac_e1 = QtWidgets.QCheckBox("P1"); self.ac_e2 = QtWidgets.QCheckBox("P2"); self.ac_e3 = QtWidgets.QCheckBox("P3")
            for cb in (self.ac_e1, self.ac_e2, self.ac_e3):
                cb.setChecked(True)
            self.ac_a1 = spin(0, 2, 1.0); self.ac_a2 = spin(0, 2, 1.0); self.ac_a3 = spin(0, 2, 1.0)
            self.ac_p2db = spin(-40, 6, 0.0, 0.5, 1, " dB")     # rapporto P2/P1 (SLS)
            self.ac_p2ch = QtWidgets.QComboBox(); self.ac_p2ch.addItems(["controllo", "somma"])
            self.ac_isls = QtWidgets.QCheckBox("ISLS (P1/P3 su controllo)")
            self.ac_echo = QtWidgets.QCheckBox("eco SLS")
            self.ac_echo_us = spin(0, 200, 20.0, 0.5, 1, " us"); self.ac_echo_a = spin(0, 2, 0.7)
            r = 0
            f.addWidget(QtWidgets.QLabel("Largh. P1/P2/P3 us"), r, 0); f.addWidget(self.ac_p1, r, 1); f.addWidget(self.ac_p2, r, 2); f.addWidget(self.ac_p3, r, 3)
            r += 1; f.addWidget(QtWidgets.QLabel("P1-P3 / P1-P2 us"), r, 0); f.addWidget(self.ac_p13, r, 1); f.addWidget(self.ac_p12, r, 2)
            r += 1; f.addWidget(QtWidgets.QLabel("Ampiezze P1/P3"), r, 0); f.addWidget(self.ac_a1, r, 1); f.addWidget(self.ac_a3, r, 2)
            r += 1; f.addWidget(QtWidgets.QLabel("P2/P1 (SLS)"), r, 0); f.addWidget(self.ac_p2db, r, 1)
            r += 1; f.addWidget(QtWidgets.QLabel("Abilita"), r, 0); f.addWidget(self.ac_e1, r, 1); f.addWidget(self.ac_e2, r, 2); f.addWidget(self.ac_e3, r, 3)
            r += 1; f.addWidget(QtWidgets.QLabel("P2 canale"), r, 0); f.addWidget(self.ac_p2ch, r, 1); f.addWidget(self.ac_isls, r, 2, 1, 2)
            r += 1; f.addWidget(self.ac_echo, r, 0); f.addWidget(self.ac_echo_us, r, 1); f.addWidget(self.ac_echo_a, r, 2)

            # --- gruppo Mode S ---
            self.sg = QtWidgets.QGroupBox("Mode S")
            g = QtWidgets.QGridLayout(self.sg)
            self.s_uf = QtWidgets.QComboBox(); self.s_uf.addItems(["UF0", "UF4", "UF5", "UF11", "UF20", "UF21"])
            self.s_uf.setCurrentText("UF4")
            self.s_addr = QtWidgets.QLineEdit("4840D6")
            self.s_p1 = spin(0.1, 5, 0.8); self.s_p2 = spin(0.1, 5, 0.8); self.s_p12 = spin(0.5, 10, 2.0, 0.1)
            self.s_le = spin(1, 10, 3.5, 0.05); self.s_sync = spin(0.5, 4, 1.25, 0.05)
            self.s_chip = spin(0.1, 1, 0.25, 0.01, 3); self.s_p5 = spin(0.1, 3, 0.95)
            self.s_e1 = QtWidgets.QCheckBox("P1"); self.s_e2 = QtWidgets.QCheckBox("P2")
            self.s_e6 = QtWidgets.QCheckBox("P6"); self.s_e5 = QtWidgets.QCheckBox("P5 (SLS)")
            for cb in (self.s_e1, self.s_e2, self.s_e6):
                cb.setChecked(True)
            self.s_a1 = spin(0, 2, 1.0); self.s_a2 = spin(0, 2, 1.0); self.s_a6 = spin(0, 2, 1.0); self.s_a5 = spin(0, 2, 1.0)
            self.s_p5db = spin(-40, 6, 0.0, 0.5, 1, " dB")      # rapporto P5/P1 (SLS Mode S)
            r = 0
            g.addWidget(QtWidgets.QLabel("UF / ICAO"), r, 0); g.addWidget(self.s_uf, r, 1); g.addWidget(self.s_addr, r, 2, 1, 2)
            r += 1; g.addWidget(QtWidgets.QLabel("P1/P2 us, P1-P2"), r, 0); g.addWidget(self.s_p1, r, 1); g.addWidget(self.s_p2, r, 2); g.addWidget(self.s_p12, r, 3)
            r += 1; g.addWidget(QtWidgets.QLabel("P6 LE / sync / chip"), r, 0); g.addWidget(self.s_le, r, 1); g.addWidget(self.s_sync, r, 2); g.addWidget(self.s_chip, r, 3)
            r += 1; g.addWidget(QtWidgets.QLabel("P5 largh."), r, 0); g.addWidget(self.s_p5, r, 1)
            r += 1; g.addWidget(QtWidgets.QLabel("Ampiezze P1/P2/P6"), r, 0); g.addWidget(self.s_a1, r, 1); g.addWidget(self.s_a2, r, 2); g.addWidget(self.s_a6, r, 3)
            r += 1; g.addWidget(QtWidgets.QLabel("P5/P1 (SLS)"), r, 0); g.addWidget(self.s_p5db, r, 1)
            r += 1; g.addWidget(QtWidgets.QLabel("Abilita"), r, 0); g.addWidget(self.s_e1, r, 1); g.addWidget(self.s_e2, r, 2); g.addWidget(self.s_e6, r, 3); g.addWidget(self.s_e5, r, 4)

            # --- anteprima ---
            self.plot = pg.PlotWidget(); self.plot.showGrid(x=True, y=True, alpha=0.3)
            self.plot.setLabel("bottom", "Tempo", "us"); self.plot.addLegend()
            self.c_sum = self.plot.plot(pen=pg.mkPen("#39d353", width=2), name="Somma |.|")
            self.c_ctl = self.plot.plot(pen=pg.mkPen("#e3b341", width=2), name="Controllo |.|")
            self.c_re = self.plot.plot(pen=pg.mkPen("#5a9bd4", width=1), name="Re(somma) (DPSK)")
            self.mtbl = QtWidgets.QTableWidget(0, 3)
            self.mtbl.setHorizontalHeaderLabels(["Misura", "Valore", "Note"])
            self.mtbl.verticalHeader().setVisible(False); self.mtbl.setMaximumHeight(200)

            # --- pulsanti ---
            self.b_prev = QtWidgets.QPushButton("Aggiorna anteprima")
            self.b_tx = QtWidgets.QPushButton("Trasmetti")
            self.b_stop = QtWidgets.QPushButton("Stop")
            self.b_self = QtWidgets.QPushButton("Self-test (loopback)")
            self.lbl = QtWidgets.QLabel("Pronto.")
            self.b_prev.clicked.connect(self.preview)
            self.b_tx.clicked.connect(self.transmit)
            self.b_stop.clicked.connect(self.stop_tx)
            self.b_self.clicked.connect(self.self_test)
            self.mode.currentIndexChanged.connect(self._mode_changed)
            btn = QtWidgets.QHBoxLayout()
            btn.addWidget(self.b_prev); btn.addWidget(self.b_tx); btn.addWidget(self.b_stop)
            btn.addWidget(self.b_self); btn.addWidget(self.lbl, 1)

            lay = QtWidgets.QVBoxLayout(self)
            lay.addLayout(top)
            groups = QtWidgets.QHBoxLayout(); groups.addWidget(self.ac); groups.addWidget(self.sg)
            lay.addLayout(groups)
            lay.addWidget(self.plot, 1)
            lay.addWidget(QtWidgets.QLabel("Misura sul segnale generato:")); lay.addWidget(self.mtbl)
            lay.addLayout(btn)
            self._mode_changed()
            self.preview()

        # ---- logica ----
        def _mode_changed(self):
            m = self.mode.currentText()
            self.ac.setVisible(m in ("Mode A", "Mode C"))
            self.sg.setVisible(m == "Mode S")
            if m == "Mode A":
                self.ac_p13.setValue(8.0)
            elif m == "Mode C":
                self.ac_p13.setValue(21.0)

        def _build_one(self, fs, m, p13=None):
            if m in ("Mode A", "Mode C"):
                a_p2 = it.db_ratio(self.ac_a1.value(), self.ac_p2db.value())
                if p13 is None:
                    p13 = 8.0 if m == "Mode A" else 21.0
                s, c = it.modeac_interrogation(
                    fs, mode=("A" if m == "Mode A" else "C"),
                    p13_us=p13, p12_us=self.ac_p12.value(),
                    p1_w=self.ac_p1.value(), p2_w=self.ac_p2.value(), p3_w=self.ac_p3.value(),
                    en_p1=self.ac_e1.isChecked(), en_p2=self.ac_e2.isChecked(), en_p3=self.ac_e3.isChecked(),
                    a_p1=self.ac_a1.value(), a_p2=a_p2, a_p3=self.ac_a3.value(),
                    p2_channel=self.ac_p2ch.currentText(), isls=self.ac_isls.isChecked(),
                    echo=self.ac_echo.isChecked(), echo_us=self.ac_echo_us.value(),
                    echo_amp=self.ac_echo_a.value())
                return s, c, None
            uf = int(self.s_uf.currentText()[2:])
            a_p5 = it.db_ratio(self.s_a1.value(), self.s_p5db.value())
            s, c, fr = it.modes_interrogation(
                fs, uf=uf, addr_hex=self.s_addr.text().strip() or "000000",
                p1_w=self.s_p1.value(), p2_w=self.s_p2.value(), p12_us=self.s_p12.value(),
                p6_le_us=self.s_le.value(), sync_us=self.s_sync.value(), chip_us=self.s_chip.value(),
                en_p1=self.s_e1.isChecked(), en_p2=self.s_e2.isChecked(),
                en_p6=self.s_e6.isChecked(), en_p5=self.s_e5.isChecked(),
                a_p1=self.s_a1.value(), a_p2=self.s_a2.value(), a_p6=self.s_a6.value(), a_p5=a_p5,
                p5_w=self.s_p5.value())
            return s, c, fr

        def _build(self):
            fs = self.fs.value() * 1e6
            tok = {"A": "Mode A", "C": "Mode C", "S": "Mode S"}
            if self.il.isChecked():
                seq = [tok.get(x.strip().upper()) for x in self.il_pat.text().split(",") if x.strip()]
                seq = [m for m in seq if m]
                items = []; fr = None
                for m in seq:
                    s, c, f = self._build_one(fs, m)
                    items.append((s, c))
                    if f is not None:
                        fr = f
                prf = self.prf.value() or 500.0
                S, C = it.interlace(items, fs, prf)
                return fs, S, C, fr
            s, c, fr = self._build_one(fs, self.mode.currentText(), self.ac_p13.value())
            if self.prf.value() > 0:
                s, c = it.to_pri(s, c, fs, self.prf.value())
            return fs, s, c, fr

        def preview(self):
            try:
                fs, s, c, fr = self._build()
            except Exception as e:
                self.lbl.setText(f"Errore: {e}"); return
            t = np.arange(len(s)) / (fs / 1e6)
            self.c_sum.setData(t, np.abs(s))
            self.c_ctl.setData(t, np.abs(c))
            self.c_re.setData(t, np.real(s))
            mode = "Mode S" if (self.mode.currentText() == "Mode S" or "S" in
                                [x.strip().upper() for x in self.il_pat.text().split(",")] and self.il.isChecked()) else "Mode A/C"
            rows = it.interrogation_metrics(s, c, fs, mode)
            self.mtbl.setRowCount(len(rows))
            for i, (a, b, d) in enumerate(rows):
                self.mtbl.setItem(i, 0, QtWidgets.QTableWidgetItem(a))
                self.mtbl.setItem(i, 1, QtWidgets.QTableWidgetItem(b))
                self.mtbl.setItem(i, 2, QtWidgets.QTableWidgetItem(d))
            msg = f"{len(s)} campioni, {t[-1]:.1f} us"
            if fr is not None:
                msg += f"  |  frame uplink {fr.hex().upper()}"
            self.lbl.setText(msg)

        def transmit(self):
            if not txmod.tx_available():
                self.lbl.setText("pyadi-iio non disponibile: impossibile trasmettere."); return
            try:
                fs, s, c, fr = self._build()
                mode = {"ciclico": "cyclic", "stream": "stream", "singolo": "once"}[self.outmode.currentText()]
                if mode != "once":                     # buffer continuo: impagina su PRI
                    min_us = 50000.0 if mode == "stream" else 1000.0  # stream: buffer ampio = fluido su rete
                    s, c = it.cyclic_buffer(s, c, fs, self.prf.value(), min_us=min_us)
                if self.tx is None:
                    self.tx = txmod.SdrTx(self.uri.text().strip(), fs,
                                          self.f_mhz.value() * 1e6, self.gain.value(), two_channel=True)
                else:
                    self.tx.set_fs(fs); self.tx.set_lo(self.f_mhz.value() * 1e6); self.tx.set_gain(self.gain.value())
                self.tx.transmit(s, c, mode=mode)
                self.lbl.setText(f"TX [{mode}] a {self.f_mhz.value():.1f} MHz. Usare in conduzione/schermato.")
            except Exception as e:
                self.lbl.setText(f"Errore TX: {e}")

        def stop_tx(self):
            if self.tx is not None:
                self.tx.stop()
            self.lbl.setText("TX fermato.")

        def self_test(self):
            fs = self.fs.value() * 1e6
            m = self.mode.currentText()
            if m not in ("Mode A", "Mode C", "Mode S"):
                m = "Mode A"
            s, c, fr = self._build_one(fs, m, self.ac_p13.value() if m != "Mode S" else None)
            prf = self.prf.value() or 5000.0
            s_pri, c_pri = it.cyclic_buffer(s, c, fs, prf)
            try:
                if lbmod.available():
                    lp = lbmod.Loopback(self.uri.text().strip(), fs,
                                        self.f_mhz.value() * 1e6, self.gain.value(), 30.0)
                    rs, rc = lp.capture(s_pri, c_pri); lp.close(); src = "hardware"
                else:
                    rs, rc = lbmod.simulate_rx(s_pri, c_pri, fs); src = "simulato (no hardware)"
            except Exception as e:
                self.lbl.setText(f"Self-test errore: {e}  (ferma l'acquisizione principale)"); return
            t = np.arange(len(rs)) / (fs / 1e6)
            self.c_sum.setData(t, np.abs(rs)); self.c_ctl.setData(t, np.abs(rc)); self.c_re.setData(t, np.real(rs))
            rows = lbmod.selftest_report((s, c), (rs, rc), fs, m)
            rows += tsmod.verify_generation(rs, rc, fs, m, frame_bytes=fr,
                                            p6_le_us=self.s_le.value(),
                                            cal_offset_db=self.cal.value(), sent_sum=s_pri)
            self.mtbl.setRowCount(len(rows)); allok = True
            for i, (nm, det, esito, ok) in enumerate(rows):
                allok &= ok
                for col, val in enumerate((nm, det, esito)):
                    cell = QtWidgets.QTableWidgetItem(val)
                    cell.setForeground(pg.mkColor("#39d353" if ok else "#ff5555"))
                    self.mtbl.setItem(i, col, cell)
            self.lbl.setText(f"Self-test [{src}]: {'SUPERATO' if allok else 'FALLITO'}  (Σ/Ω ricevuti nel grafico)")

        def closeEvent(self, ev):
            try:
                if self.tx is not None:
                    self.tx.close()
            except Exception:
                pass
            ev.accept()

    return GeneratorWindow