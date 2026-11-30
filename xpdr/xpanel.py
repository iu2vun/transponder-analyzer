#!/usr/bin/env python3
"""
xpanel.py — pannello transponder incorporabile nella suite.

Riproduce la finestra principale dell'app XPDR (toolbar + Decoder centrale +
dock Spettro RF + finestre Treno impulsi/maschere, Velivoli, Generatore) come
QMainWindow annidabile in una scheda, senza splash. I moduli del transponder
(sources, engine, windows, windows_tx, dsp_modes, ...) sono usati invariati:
questa cartella viene messa su sys.path dal launcher, cosi' i loro import
"a nome semplice" continuano a funzionare.
"""
import sources
from engine import build_engine
from windows import build_windows
from windows_tx import build_generator
from replier import build_replier


def build_xpdr_widget():
    from PySide6 import QtWidgets
    from PySide6.QtCore import Qt, QTimer

    Engine = build_engine()
    SpectrumWidget, DecoderWidget, MaskAnalyzerWidget, AircraftWindow = build_windows()
    GeneratorWindow = build_generator()
    ReplierWindow = build_replier()

    class XpdrPanel(QtWidgets.QMainWindow):
        SIGMAP = {"Tutti": "all", "Mode S": "S", "Mode A": "A", "Mode C": "C"}

        def __init__(self):
            super().__init__()
            self.setWindowTitle("XPDR Analyzer")
            self.engine = None; self.source = None; self.gen = None; self.rep = None

            self.src = QtWidgets.QComboBox(); self.src.setEditable(True)
            self.src.addItem("demo"); self.src.addItem("ip:192.168.2.1"); self.src.setMinimumWidth(190)
            self.src.currentTextChanged.connect(self._src_changed)
            self.scan = QtWidgets.QPushButton("Scan USB"); self.scan.clicked.connect(self._scan)
            self.sig = QtWidgets.QComboBox(); self.sig.addItems(list(self.SIGMAP.keys()))
            self.sig.currentTextChanged.connect(self._sig_changed)
            self.sq = QtWidgets.QSpinBox(); self.sq.setRange(0, 7777); self.sq.setValue(7421)
            self.sq.setPrefix("A "); self.sq.setKeyboardTracking(False); self.sq.valueChanged.connect(self._demo_codes)
            self.al = QtWidgets.QSpinBox(); self.al.setRange(-1000, 50000); self.al.setSingleStep(100)
            self.al.setValue(37000); self.al.setSuffix(" ft"); self.al.setKeyboardTracking(False)
            self.al.valueChanged.connect(self._demo_codes)

            self.center = QtWidgets.QDoubleSpinBox(); self.center.setRange(70, 6000)
            self.center.setDecimals(3); self.center.setValue(1090.0); self.center.setSuffix(" MHz")
            self.center.setKeyboardTracking(False)
            self.fs = QtWidgets.QDoubleSpinBox(); self.fs.setRange(2.4, 20); self.fs.setValue(8)
            self.fs.setSuffix(" Msps"); self.fs.setDecimals(2); self.fs.setKeyboardTracking(False)
            self.gain = QtWidgets.QDoubleSpinBox(); self.gain.setRange(0, 73); self.gain.setValue(64)
            self.gain.setSuffix(" dB"); self.gain.setKeyboardTracking(False)
            self.decode = QtWidgets.QCheckBox("Decodifica"); self.decode.setChecked(True)
            self.decode.toggled.connect(self._toggle_decode)
            self.btn = QtWidgets.QPushButton("Start"); self.btn.clicked.connect(self._toggle)
            self.center.valueChanged.connect(self._live); self.gain.valueChanged.connect(self._live)
            self.fs.valueChanged.connect(self._live)

            tb = self.addToolBar("Controlli"); tb.setMovable(False)
            tb.addWidget(QtWidgets.QLabel("  Sorgente ")); tb.addWidget(self.src); tb.addWidget(self.scan)
            tb.addWidget(QtWidgets.QLabel("  Demo ")); tb.addWidget(self.sig)
            tb.addWidget(self.sq); tb.addWidget(self.al)
            for lbl, w in (("Centro", self.center), ("Fs", self.fs), ("Gain", self.gain)):
                tb.addWidget(QtWidgets.QLabel("  " + lbl + " ")); tb.addWidget(w)
            tb.addWidget(self.decode); tb.addWidget(self.btn)
            # azioni finestre ausiliarie come pulsanti (la suite non usa la menubar annidata)
            self.b_mask = QtWidgets.QPushButton("Treno/Maschere"); self.b_mask.clicked.connect(self._open_mask)
            self.b_acft = QtWidgets.QPushButton("Velivoli"); self.b_acft.clicked.connect(self._open_acft)
            self.b_gen = QtWidgets.QPushButton("Generatore/Interrogatore"); self.b_gen.clicked.connect(self._open_gen)
            self.b_rep = QtWidgets.QPushButton("Replicatore"); self.b_rep.clicked.connect(self._open_rep)
            for b in (self.b_mask, self.b_acft, self.b_gen, self.b_rep):
                tb.addWidget(b)

            self.spec = SpectrumWidget(); self.dec = DecoderWidget(); self.mask = MaskAnalyzerWidget()
            self.acft = AircraftWindow()
            self.setCentralWidget(self.dec)
            dspec = QtWidgets.QDockWidget("Spettro RF", self); dspec.setWidget(self.spec)
            dspec.setAllowedAreas(Qt.AllDockWidgetAreas)
            self.addDockWidget(Qt.RightDockWidgetArea, dspec)

            self.timer = QTimer(self); self.timer.setInterval(25); self.timer.timeout.connect(self._tick)
            self.status = self.statusBar(); self.status.showMessage("Fermo")
            self._src_changed(self.src.currentText())

        def _is_demo(self): return self.src.currentText().strip().lower() == "demo"

        def _src_changed(self, *_):
            d = self._is_demo()
            for w in (self.sig, self.sq, self.al):
                w.setEnabled(d)

        def _sig_changed(self, txt):
            if self.source is not None and hasattr(self.source, "set_signal"):
                self.source.set_signal(self.SIGMAP.get(txt, "all"))

        def _demo_codes(self, *_):
            if self.source is not None and hasattr(self.source, "set_signal"):
                self.source.demo_squawk = int(self.sq.value()); self.source.demo_alt = int(self.al.value())

        def _open_mask(self):
            if self.engine is not None:
                self.mask.set_engine(self.engine)
            self.mask.show(); self.mask.raise_(); self.mask.activateWindow()

        def _open_acft(self):
            self.acft.show(); self.acft.raise_(); self.acft.activateWindow()

        def _open_gen(self):
            if self.gen is None:
                self.gen = GeneratorWindow()
            self.gen.show(); self.gen.raise_(); self.gen.activateWindow()

        def _open_rep(self):
            if self.rep is None:
                self.rep = ReplierWindow(stop_rx=self._ensure_rx_stopped)
            cur = self.src.currentText().strip()
            if cur and cur.lower() != "demo":
                self.rep.uri.setText(cur)          # eredita l'URI (USB) dal pannello
            self.rep.show(); self.rep.raise_(); self.rep.activateWindow()

        def _ensure_rx_stopped(self):
            """Ferma e CHIUDE il contesto RX principale: il TX ciclico aggancia solo
            se la radio non e' gia' occupata da un secondo contesto (RX)."""
            if self.engine is not None:
                self.timer.stop(); self.engine.stop(); self.engine.wait(2000)
                self.engine = None; self.source = None
                self.btn.setText("Start"); self.status.showMessage("RX fermato (TX replicatore attivo)")

        def _scan(self):
            self.status.showMessage("Scansione..."); QtWidgets.QApplication.processEvents()
            found = sources.scan_sdr(); cur = self.src.currentText(); self.src.clear()
            for uri, desc in found:
                if uri:
                    self.src.addItem(uri); self.src.setItemData(self.src.count() - 1, desc, Qt.ToolTipRole)
            idx = self.src.findText(cur); self.src.setCurrentIndex(idx if idx >= 0 else 0)
            QtWidgets.QMessageBox.information(self, "Dispositivi",
                                             "\n".join(f"{u or '-'}   {d}" for u, d in found))
            self.status.showMessage(f"{len(found)} voci")

        def _toggle(self):
            if self.engine is None:
                fs = self.fs.value() * 1e6; center = self.center.value() * 1e6
                uri = self.src.currentText().strip()
                try:
                    if uri.lower() == "demo":
                        self.source = sources.DemoSource(fs, center)
                        self.source.set_signal(self.SIGMAP.get(self.sig.currentText(), "all"))
                        self.source.demo_squawk = int(self.sq.value()); self.source.demo_alt = int(self.al.value())
                    else:
                        self.source = sources.SdrSource(uri, fs, center, self.gain.value())
                    self.source.set_buffer(1 << 16)
                except Exception as exc:
                    QtWidgets.QMessageBox.critical(self, "Errore sorgente", str(exc)); return
                self.engine = Engine(self.source, fs, center)
                self.engine.decode_enabled = self.decode.isChecked()
                self.spec.set_engine(self.engine); self.dec.set_engine(self.engine); self.mask.set_engine(self.engine)
                self.engine.error.connect(self._err)
                self.engine.start(); self.timer.start()
                self.btn.setText("Stop"); self.status.showMessage(f"In ascolto ({uri})")
            else:
                self.timer.stop(); self.engine.stop(); self.engine.wait(2000)
                self.engine = None; self.source = None
                self.btn.setText("Start"); self.status.showMessage("Fermo")

        def _tick(self):
            e = self.engine
            if e is None:
                return
            psd = e.take_psd()
            if psd is not None:
                self.spec.on_psd(*psd)
            frames = e.take_frames()
            if frames:
                self.dec.on_frames(frames)
                if self.mask.isVisible():
                    self.mask.on_frames(frames)
            logs = e.drain_logs()
            if logs:
                self.dec.append_log(logs)
            if self.acft.isVisible():
                self.acft.update_rows(e.aircraft_snapshot())

        def _live(self):
            if self.source is not None:
                try:
                    self.source.set_params(center=self.center.value() * 1e6,
                                           fs=self.fs.value() * 1e6, gain=self.gain.value())
                    self.engine.center = self.center.value() * 1e6
                    self.engine.fs = self.fs.value() * 1e6
                except Exception as exc:
                    self.status.showMessage(f"Parametri: {exc}")

        def _toggle_decode(self, on):
            if self.engine is not None:
                self.engine.decode_enabled = on

        def _err(self, msg):
            self.timer.stop()
            QtWidgets.QMessageBox.warning(self, "Errore RX", msg)
            if self.engine:
                self.engine.stop(); self.engine = None; self.source = None
            self.btn.setText("Start"); self.status.showMessage("Fermo")

        def shutdown(self):
            self.timer.stop()
            if self.engine:
                self.engine.stop(); self.engine.wait(2000)
            self.mask.close(); self.acft.close()
            if self.gen is not None:
                self.gen.close()
            if self.rep is not None:
                self.rep.close()

        def closeEvent(self, ev):
            self.shutdown(); ev.accept()

    return XpdrPanel()
