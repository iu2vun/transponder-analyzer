"""
gui.py — analizzatore MLS dedicato (TRSB).
Vista nel tempo (preambolo DPSK + lobi TO/FRO), Result Summary (funzione, angolo,
tempo TO-FRO, dwell), indicatore di deviazione angolare, generatore di funzione
MLS con tone-delete (preambolo / TO / FRO) e protezione TX.
"""
from __future__ import annotations
import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QGridLayout, QGroupBox,
    QComboBox, QPushButton, QLabel, QDoubleSpinBox, QSpinBox, QCheckBox, QPlainTextEdit,
    QTableWidget, QTableWidgetItem, QHeaderView, QAbstractItemView,
)

from .worker import MLSWorker
from .backend import scan_devices, uhd_find
from .mls_dsp import COVERAGE, T0_US

SDR_FS = 1_000_000.0
IF_OFFSET = 70_000.0
TX_MAX_DEFAULT = -20.0
MONO = "font-family:monospace;"
REF_MS = 0.5            # posizione del preambolo quando il trigger e' attivo
LED_COL = {"on": "#2ecc71", "off": "#3a3f47", "warn": "#e74c3c", "idle": "#5a6068"}


def _mk_led():
    lab = QLabel(); lab.setFixedSize(15, 15)
    lab.setStyleSheet("border-radius:7px; background:#3a3f47; border:1px solid #11151a;")
    return lab


def _set_led(lab, state):
    lab.setStyleSheet(f"border-radius:7px; background:{LED_COL[state]}; border:1px solid #11151a;")


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Tornado Laboratori \u2014 MLS Analyzer")
        self.resize(1180, 760)
        self.backend = None; self.worker = None
        pg.setConfigOptions(antialias=True, background="#0d1117", foreground="#9ab")
        c = QWidget(); self.setCentralWidget(c)
        root = QVBoxLayout(c)
        root.addWidget(self._conn_bar())
        body = QHBoxLayout(); body.addWidget(self._left(), 0); body.addWidget(self._right(), 1)
        root.addLayout(body)
        root.addWidget(self._gen())
        self.status = QLabel("Pronto."); root.addWidget(self.status)

    def _conn_bar(self):
        box = QGroupBox("Sorgente / Sintonia (banda C 5031\u20135091 MHz)"); l = QHBoxLayout(box)
        self.backend_sel = QComboBox()
        self.backend_sel.addItems(["pyadi-iio (Pluto/Libre)", "UHD (Ettus USRP)", "Simulato"])
        self.uri = QComboBox(); self.uri.setEditable(True); self.uri.addItem("usb:"); self.uri.setMinimumWidth(150)
        self.btn_scan = QPushButton("Scansiona"); self.btn_scan.clicked.connect(self.scan)
        self.chan = QComboBox(); self.chan.addItems(["Ch1", "Ch2"])
        self.btn_conn = QPushButton("Connetti"); self.btn_conn.clicked.connect(self.connect_sdr)
        self.btn_disc = QPushButton("Disconnetti"); self.btn_disc.setEnabled(False); self.btn_disc.clicked.connect(self.disconnect_sdr)
        self.rx_lo = QDoubleSpinBox(); self.rx_lo.setRange(5031.0, 5090.7); self.rx_lo.setDecimals(3)
        self.rx_lo.setValue(5031.0); self.rx_lo.setSuffix(" MHz")
        self.agc = QCheckBox("AGC")
        self.gain = QDoubleSpinBox(); self.gain.setRange(0, 70); self.gain.setValue(30); self.gain.setSuffix(" dB")
        self.btn_start = QPushButton("Avvia"); self.btn_start.setEnabled(False); self.btn_start.clicked.connect(self.start)
        self.btn_stop = QPushButton("Stop"); self.btn_stop.setEnabled(False); self.btn_stop.clicked.connect(self.stop)
        for w in (QLabel("Backend:"), self.backend_sel, QLabel("URI:"), self.uri, self.btn_scan, self.chan,
                  self.btn_conn, self.btn_disc, QLabel("RX:"), self.rx_lo, self.agc, self.gain,
                  self.btn_start, self.btn_stop):
            l.addWidget(w)
        l.addStretch(1)
        return box

    def _left(self):
        w = QWidget(); w.setMaximumWidth(430); col = QVBoxLayout(w)

        # --- tabella misure per funzione (stile strumento) ---
        meas = QGroupBox("Misure MLS per funzione"); ml = QVBoxLayout(meas)
        self._fn_rows = ["AZ", "HAZ", "EL", "BAZ"]
        cols = ["Ang\u00b0", "t \u00b5s", "W\u00b0", "DPSK", "Beam", "OCI", "F.ms", "Sym"]
        self.tbl = QTableWidget(len(self._fn_rows), len(cols))
        self.tbl.setHorizontalHeaderLabels(cols)
        self.tbl.setVerticalHeaderLabels(self._fn_rows)
        self.tbl.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.tbl.setSelectionMode(QAbstractItemView.NoSelection)
        self.tbl.setFocusPolicy(Qt.NoFocus)
        self.tbl.verticalHeader().setDefaultSectionSize(22)
        self.tbl.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.tbl.setStyleSheet("QTableWidget{font-family:monospace;font-size:11px;gridline-color:#333;}")
        self.tbl.setMaximumHeight(132)
        for r in range(len(self._fn_rows)):
            for c in range(len(cols)):
                it = QTableWidgetItem("\u2014"); it.setTextAlignment(Qt.AlignCenter)
                self.tbl.setItem(r, c, it)
        ml.addWidget(self.tbl)
        hdr = QHBoxLayout()
        self.v_lvl = QLabel("RF \u2014"); self.v_off = QLabel("off \u2014"); self.v_pre = QLabel("pre \u2014")
        for x in (self.v_lvl, self.v_off, self.v_pre):
            x.setStyleSheet(MONO); hdr.addWidget(x)
        hdr.addStretch(1); ml.addLayout(hdr)
        col.addWidget(meas)

        # --- striscia LED di stato + dataword ---
        leds = QGroupBox("Stato & dataword"); lg = QGridLayout(leds)
        self.led = {}
        items = [("pre", "Pre"), ("sync", "Sync"), ("oci", "OCI"), ("test", "Test"),
                 ("mid", "Mid"), ("ovl", "OVLD"), ("drx", "DW"), ("dcrc", "CRC")]
        for i, (key, txt) in enumerate(items):
            led = _mk_led(); self.led[key] = led
            r, base = divmod(i, 4); base *= 2
            lg.addWidget(led, r, base); lg.addWidget(QLabel(txt), r, base + 1)
        self.v_data = QLabel("\u2014"); self.v_data.setStyleSheet(MONO)
        lg.addWidget(self.v_data, 2, 0, 1, 8)
        col.addWidget(leds)

        # --- deviazione angolare ---
        dev = QGroupBox("Deviazione angolare"); dl = QVBoxLayout(dev)
        self.cdi = pg.PlotWidget(); self.cdi.setMaximumHeight(110)
        self.cdi.setMenuEnabled(False); self.cdi.hideAxis("left")
        self.cdi.setYRange(-1, 1); self.cdi.setXRange(-40, 40)
        self.cdi.addLine(x=0, pen=pg.mkPen("#888", style=Qt.DashLine))
        self.cdi_needle = pg.InfiniteLine(pos=0, angle=90, pen=pg.mkPen("#2ecc71", width=3))
        self.cdi.addItem(self.cdi_needle)
        self.cdi.setLabel("bottom", "gradi"); dl.addWidget(self.cdi)
        col.addWidget(dev); col.addStretch(1)
        return w

    def _set_cell(self, fn, c, text):
        if fn in self._fn_rows:
            self.tbl.item(self._fn_rows.index(fn), c).setText(text)

    def _fill_row(self, m):
        if m.function not in self._fn_rows:
            return
        r = self._fn_rows.index(m.function)
        vals = [f"{m.angle_deg:+.2f}", f"{m.to_fro_us:.0f}", f"{m.width_deg:.2f}",
                f"{m.dpsk_db:.1f}", f"{m.beam_db:.1f}",
                f"{float(np.mean(m.oci_db)):.1f}" if m.oci_db.size else "\u2014",
                f"{m.f_width_ms:.2f}", f"{m.symm_us:+.0f}"]
        for c, v in enumerate(vals):
            self.tbl.item(r, c).setText(v)
        # evidenzia la riga della funzione attiva
        from PySide6.QtGui import QColor
        for rr in range(len(self._fn_rows)):
            on = (rr == r)
            for c in range(self.tbl.columnCount()):
                self.tbl.item(rr, c).setBackground(QColor("#10331e" if on else "#00000000"))

    def _right(self):
        w = QWidget(); col = QVBoxLayout(w)
        ctl = QHBoxLayout()
        self.trig = QCheckBox("Trigger preambolo"); self.trig.setChecked(True)
        self.trig.toggled.connect(self._redraw)
        self.x_start = QDoubleSpinBox(); self.x_start.setRange(0, 50); self.x_start.setValue(0); self.x_start.setSuffix(" ms")
        self.x_span = QDoubleSpinBox(); self.x_span.setRange(1, 50); self.x_span.setValue(20); self.x_span.setSuffix(" ms")
        self.smooth = QDoubleSpinBox(); self.smooth.setRange(0, 300); self.smooth.setValue(30); self.smooth.setSuffix(" us")
        self.x_start.valueChanged.connect(self._apply_xrange)
        self.x_span.valueChanged.connect(self._apply_xrange)
        self.smooth.valueChanged.connect(self._redraw)
        ctl.addWidget(self.trig)
        ctl.addWidget(QLabel("Inizio:")); ctl.addWidget(self.x_start)
        ctl.addWidget(QLabel("Span:")); ctl.addWidget(self.x_span)
        ctl.addWidget(QLabel("Smoothing:")); ctl.addWidget(self.smooth)
        ctl.addStretch(1)
        col.addLayout(ctl)
        self.tplot = pg.PlotWidget(title="Inviluppo MLS (dB rel. picco TO/FRO)")
        self.tplot.setLabel("bottom", "ms"); self.tplot.setLabel("left", "ampiezza (dB)")
        self.tplot.showGrid(x=True, y=True, alpha=0.3)
        self.tplot.setYRange(-48, 5, padding=0.0)
        self.tcurve = self.tplot.plot(pen="#3aa0ff")
        self.tcurve.setDownsampling(auto=True, method="peak"); self.tcurve.setClipToView(True)
        self.smark = pg.ScatterPlotItem(size=12, pen=pg.mkPen("#ff2d2d"), brush=None, symbol="t1")
        self.tplot.addItem(self.smark)
        self.lbl_to = pg.TextItem("TO", color="#2ecc71"); self.lbl_fro = pg.TextItem("FRO", color="#2ecc71")
        self.tplot.addItem(self.lbl_to); self.tplot.addItem(self.lbl_fro)
        self.lbl_oci = pg.TextItem("OCI", color="#e0a000", anchor=(0.5, 1))
        self.lbl_totest = pg.TextItem("TO test", color="#56b6ff", anchor=(0.5, 1))
        self.lbl_frotest = pg.TextItem("FRO test", color="#56b6ff", anchor=(0.5, 1))
        self.lbl_mid = pg.TextItem("MID", color="#9aa", anchor=(0.5, 0))
        for it in (self.lbl_oci, self.lbl_totest, self.lbl_frotest, self.lbl_mid):
            self.tplot.addItem(it); it.setPos(0, -5)
        col.addWidget(self.tplot, 1)
        self._last_m = None
        self._apply_xrange()
        return w

    def _apply_xrange(self):
        s = self.x_start.value()
        self.tplot.setXRange(s, s + self.x_span.value(), padding=0.0)

    def _redraw(self):
        if self._last_m is not None:
            self.on_meas(self._last_m)

    def _gen(self):
        box = QGroupBox("Generatore MLS (Tx ciclico \u2014 solo loopback/carico fittizio)")
        v = QVBoxLayout(box); g = QGridLayout()
        self.gen_lo = QDoubleSpinBox(); self.gen_lo.setRange(5031.0, 5090.7); self.gen_lo.setDecimals(3); self.gen_lo.setValue(5031.0); self.gen_lo.setSuffix(" MHz")
        self.tx_max = QDoubleSpinBox(); self.tx_max.setRange(-89, 0); self.tx_max.setValue(TX_MAX_DEFAULT); self.tx_max.setSuffix(" dB"); self.tx_max.valueChanged.connect(self._apply_tx_limit)
        self.gen_gain = QDoubleSpinBox(); self.gen_gain.setRange(-89, TX_MAX_DEFAULT); self.gen_gain.setValue(-30); self.gen_gain.setSuffix(" dB")
        self.gen_func = QComboBox(); self.gen_func.addItems(["AZ", "HAZ", "EL", "BAZ", "DATA"]); self.gen_func.currentTextChanged.connect(self._on_func)
        self.gen_ang = QDoubleSpinBox(); self.gen_ang.setRange(-60, 60); self.gen_ang.setValue(0.0); self.gen_ang.setSuffix(" \u00b0"); self.gen_ang.setSingleStep(0.5); self.gen_ang.valueChanged.connect(self._retx)
        self.gen_bw = QDoubleSpinBox(); self.gen_bw.setRange(0.5, 5.0); self.gen_bw.setValue(2.0); self.gen_bw.setSuffix(" \u00b0"); self.gen_bw.setSingleStep(0.5); self.gen_bw.valueChanged.connect(self._retx)
        self.gen_addr = QSpinBox(); self.gen_addr.setRange(0, 15); self.gen_addr.setValue(1); self.gen_addr.valueChanged.connect(self._retx)
        self.gen_pay = QSpinBox(); self.gen_pay.setRange(0, 0xFFFFF); self.gen_pay.setDisplayIntegerBase(16); self.gen_pay.setPrefix("0x"); self.gen_pay.setValue(0xABCDE); self.gen_pay.valueChanged.connect(self._retx)
        self.lv_dpsk = QDoubleSpinBox(); self.lv_dpsk.setRange(-25, 0); self.lv_dpsk.setValue(-10); self.lv_dpsk.setSuffix(" dB"); self.lv_dpsk.valueChanged.connect(self._retx)
        self.lv_beam = QDoubleSpinBox(); self.lv_beam.setRange(-40, 0); self.lv_beam.setValue(-14); self.lv_beam.setSuffix(" dB"); self.lv_beam.valueChanged.connect(self._retx)
        self.lv_oci = QDoubleSpinBox(); self.lv_oci.setRange(-4, 7); self.lv_oci.setValue(0); self.lv_oci.setSuffix(" dB"); self.lv_oci.valueChanged.connect(self._retx)
        g.addWidget(QLabel("TX LO:"), 0, 0); g.addWidget(self.gen_lo, 0, 1)
        g.addWidget(QLabel("TX max (prot. RX):"), 0, 2); g.addWidget(self.tx_max, 0, 3)
        g.addWidget(QLabel("TX gain:"), 0, 4); g.addWidget(self.gen_gain, 0, 5)
        g.addWidget(QLabel("Funzione:"), 1, 0); g.addWidget(self.gen_func, 1, 1)
        g.addWidget(QLabel("Angolo:"), 1, 2); g.addWidget(self.gen_ang, 1, 3)
        g.addWidget(QLabel("Beamwidth:"), 1, 4); g.addWidget(self.gen_bw, 1, 5)
        g.addWidget(QLabel("Data addr:"), 2, 0); g.addWidget(self.gen_addr, 2, 1)
        g.addWidget(QLabel("Payload:"), 2, 2); g.addWidget(self.gen_pay, 2, 3)
        g.addWidget(QLabel("Liv. DPSK / Beam / OCI(rel):"), 3, 0)
        lvb = QHBoxLayout(); lvb.addWidget(self.lv_dpsk); lvb.addWidget(self.lv_beam); lvb.addWidget(self.lv_oci)
        lvw = QWidget(); lvw.setLayout(lvb); g.addWidget(lvw, 3, 1, 1, 5)
        self.gen_addr.setEnabled(False); self.gen_pay.setEnabled(False)
        v.addLayout(g)
        tg = QHBoxLayout(); tg.addWidget(QLabel("Tone delete:"))
        self.t_pre = QCheckBox("Preambolo"); self.t_to = QCheckBox("Lobo TO"); self.t_fro = QCheckBox("Lobo FRO")
        self.t_oci = QCheckBox("OCI"); self.t_test = QCheckBox("Test"); self.t_floor = QCheckBox("Fondo scan")
        for cb in (self.t_pre, self.t_to, self.t_fro, self.t_oci, self.t_test, self.t_floor):
            cb.setChecked(True); cb.toggled.connect(self._retx); tg.addWidget(cb)
        tg.addStretch(1); v.addLayout(tg)
        warn = QLabel("\u26a0 Trasmissione solo in cavo / carico fittizio / camera schermata (5031\u20135091 MHz protetta).")
        warn.setStyleSheet("color:#e0a000;"); warn.setWordWrap(True); v.addWidget(warn)
        row = QHBoxLayout()
        self.btn_tx = QPushButton("Trasmetti"); self.btn_tx.setEnabled(False); self.btn_tx.clicked.connect(self.start_tx)
        self.btn_tx_stop = QPushButton("Stop Tx"); self.btn_tx_stop.setEnabled(False); self.btn_tx_stop.clicked.connect(self.stop_tx)
        row.addWidget(self.btn_tx); row.addWidget(self.btn_tx_stop); v.addLayout(row)
        self.log = QPlainTextEdit(); self.log.setReadOnly(True); self.log.setMaximumHeight(46); v.addWidget(self.log)
        return box

    def _on_func(self, f):
        is_data = (f == "DATA")
        for wdg in (self.gen_ang, self.gen_bw, self.t_to, self.t_fro,
                    self.t_oci, self.t_test, self.t_floor):
            wdg.setEnabled(not is_data)
        for wdg in (self.gen_addr, self.gen_pay):
            wdg.setEnabled(is_data)
        if not is_data:
            self.cdi.setXRange(-COVERAGE.get(f, 40), COVERAGE.get(f, 40))
        self._retx()

    def _apply_tx_limit(self):
        cap = self.tx_max.value(); self.gen_gain.setMaximum(cap)
        if self.gen_gain.value() > cap:
            self.gen_gain.setValue(cap)

    def _scan_uhd(self):
        self.uri.clear()
        found = uhd_find("")
        if found and isinstance(found[0], str) and found[0].startswith("__error__"):
            self.uri.addItem("")
            self.status.setText("UHD non disponibile (" + found[0][11:] + "). Installa uhd-host/python3-uhd.")
            return
        for d in found:
            self.uri.addItem(d); self.log.appendPlainText(f"[uhd] {d}")
        if not found:
            self.uri.addItem("")
        self.status.setText(f"{len(found)} USRP rilevate.")

    def scan(self):
        if self.backend_sel.currentText().startswith("UHD"):
            self._scan_uhd(); return
        found = scan_devices()
        if found and found[0][0] == "__error__":
            self.status.setText(found[0][1]); return
        self.uri.clear()
        for uri, desc in sorted(found, key=lambda kv: 0 if "usb" in kv[0] else 1):
            self.uri.addItem(uri); self.log.appendPlainText(f"[scan] {uri} ({desc})")
        if not found:
            self.uri.addItem("usb:")
        self.status.setText(f"{len(found)} contesti IIO." if found else "Nessun contesto IIO.")

    def connect_sdr(self):
        try:
            t = self.backend_sel.currentText()
            if t.startswith("Sim"):
                from .backend import SimBackend
                self.backend = SimBackend(sample_rate=SDR_FS, chunk_time=0.05)
            elif t.startswith("UHD"):
                from .backend import UhdBackend
                self.backend = UhdBackend(args=self.uri.currentText(), channel=self.chan.currentIndex(),
                                          sample_rate=SDR_FS, chunk_time=0.05)
            else:
                from .backend import PyadiBackend
                self.backend = PyadiBackend(uri=self.uri.currentText(), channel=self.chan.currentIndex(),
                                            sample_rate=SDR_FS, chunk_time=0.05)
            self.backend.open()
        except Exception as e:
            self.status.setText(f"Errore connessione: {e}"); return
        self.btn_conn.setEnabled(False); self.btn_disc.setEnabled(True)
        self.btn_start.setEnabled(True); self.btn_tx.setEnabled(True)
        self.status.setText(f"Connesso: {self.uri.currentText()}")

    def disconnect_sdr(self):
        self.stop(); self.stop_tx()
        if self.backend:
            self.backend.close(); self.backend = None
        self.btn_conn.setEnabled(True); self.btn_disc.setEnabled(False)
        self.btn_start.setEnabled(False); self.btn_tx.setEnabled(False)
        self.status.setText("Disconnesso.")

    def start(self):
        if self.backend is None:
            return
        self.stop()
        try:
            gain = "auto" if self.agc.isChecked() else self.gain.value()
            is_sim = self.backend_sel.currentText().startswith("Sim")
            self.backend.configure_rx(self.rx_lo.value() * 1e6, gain, 0.0 if is_sim else IF_OFFSET)
        except Exception as e:
            self.status.setText(f"Errore RX: {e}"); return
        self.worker = MLSWorker(self.backend)
        self.worker.measurement.connect(self.on_meas)
        self.worker.error.connect(lambda s: self.status.setText("RX: " + s))
        self.worker.start(); self.btn_stop.setEnabled(True)
        self.status.setText("Analisi MLS in corso\u2026")

    def stop(self):
        if self.worker:
            self.worker.stop(); self.worker.wait(2000); self.worker = None
        self.btn_stop.setEnabled(False)

    def on_meas(self, m):
        self._last_m = m
        is_guid = m.function in ("AZ", "HAZ", "EL", "BAZ")
        if is_guid and m.valid:
            self._fill_row(m)
        ov = getattr(m, "overload", False)
        self.v_lvl.setText(f"RF {m.peak_dbfs:.1f} dBFS" + ("  \u26a0OVLD" if ov else ""))
        self.v_lvl.setStyleSheet(MONO + ("color:#e74c3c;font-weight:bold;" if ov else "color:#9ab;"))
        self.v_off.setText(f"off {m.carrier_offset:+.0f} Hz")
        self.v_pre.setText("pre " + (m.function if m.preamble_ok else "\u2014"))
        self.v_pre.setStyleSheet(MONO + ("color:#2ecc71;" if m.preamble_ok else "color:#e74c3c;"))

        # --- striscia LED ---
        _set_led(self.led["pre"], "on" if m.preamble_ok else "off")
        _set_led(self.led["sync"], "on" if m.sync_ok else "off")
        _set_led(self.led["oci"], "on" if m.oci_ok else "off")
        _set_led(self.led["test"], "on" if (m.to_test_ok and m.fro_test_ok) else "off")
        _set_led(self.led["mid"], "on" if m.midscan_ok else "off")
        _set_led(self.led["ovl"], "warn" if ov else "idle")
        _set_led(self.led["drx"], "on" if m.data_present else "off")
        if m.data_present:
            _set_led(self.led["dcrc"], "on" if m.data_parity_ok else "warn")
            self.v_data.setText(f"addr={m.data_addr}  payload=0x{m.data_payload:05X}  "
                                f"CRC {'OK' if m.data_parity_ok else 'FAIL'}")
        else:
            _set_led(self.led["dcrc"], "off"); self.v_data.setText("\u2014")

        # deviazione angolare
        if m.valid and is_guid:
            cov = COVERAGE.get(m.function, 40)
            self.cdi.setXRange(-cov, cov)
            self.cdi_needle.setValue(m.angle_deg)

        # --- vista nel tempo ---
        env = np.asarray(m.env, dtype=float)
        t_us = m.t_us
        dt_us = float(t_us[1] - t_us[0]) if t_us.size > 1 else 1.0
        # smoothing (media mobile) per ripulire il rumore d'inviluppo
        sm = self.smooth.value()
        if sm > 0 and env.size:
            wlen = max(1, int(sm / dt_us))
            env = np.convolve(env, np.ones(wlen) / wlen, mode="same")
        # trigger: àncora il preambolo a REF_MS così con scala fissa non si muove
        off_us = 0.0
        if self.trig.isChecked() and m.preamble_ok and m.pre_start_us > 0 and env.size:
            off_us = REF_MS * 1000.0 - m.pre_start_us
            env = np.roll(env, int(round(off_us / dt_us)))
        peak = float(env.max()) if env.size else 1.0
        peak = peak if peak > 1e-12 else 1.0
        env_db = 20.0 * np.log10(np.maximum(env, peak * 1e-3) / peak)
        self.tcurve.setData(t_us / 1000.0, env_db)
        if len(m.scan_t_us) == 2:
            xs_us = m.scan_t_us + off_us
            ys = 20.0 * np.log10(np.maximum(np.interp(xs_us, t_us, env), peak * 1e-3) / peak)
            self.smark.setData(xs_us / 1000.0, ys)
            self.lbl_to.setPos(xs_us[0] / 1000.0, 2.5); self.lbl_fro.setPos(xs_us[1] / 1000.0, 2.5)
        else:
            self.smark.setData([], []); self.lbl_to.setPos(0, -99); self.lbl_fro.setPos(0, -99)

        # etichette elementi struttura (OCI / test / midscan) in dB
        def _mark(lbl, t_abs_us, y, on):
            if on and t_abs_us > 0:
                lbl.setPos((t_abs_us + off_us) / 1000.0, y)
            else:
                lbl.setPos(0, -99)
        oci_x = (float(np.mean(m.oci_us)) if (is_guid and m.oci_us.size) else 0.0)
        _mark(self.lbl_oci, oci_x, m.dpsk_db + 2, m.oci_ok)
        _mark(self.lbl_totest, m.to_test_us, 3, m.to_test_ok and is_guid)
        _mark(self.lbl_frotest, m.fro_test_us, 3, m.fro_test_ok and is_guid)
        _mark(self.lbl_mid, m.midscan_us, -44, m.midscan_ok and is_guid)
        self._apply_xrange()

    def _retx(self):
        if self.backend is not None and self.btn_tx_stop.isEnabled():
            self.start_tx(log=False)

    def start_tx(self, log=True):
        from .mls_gen import gen_mls
        if self.backend is None:
            return
        g = min(self.gen_gain.value(), self.tx_max.value())
        func = self.gen_func.currentText()
        iq = gen_mls(self.gen_ang.value(), SDR_FS, function=func,
                     beamwidth=self.gen_bw.value(),
                     preamble_on=self.t_pre.isChecked(), to_on=self.t_to.isChecked(),
                     fro_on=self.t_fro.isChecked(), oci_on=self.t_oci.isChecked(),
                     test_on=self.t_test.isChecked(), floor_on=self.t_floor.isChecked(),
                     data_addr=self.gen_addr.value(), data_payload=self.gen_pay.value(),
                     dpsk_db=self.lv_dpsk.value(), beam_db=self.lv_beam.value(),
                     oci_rel_db=self.lv_oci.value())
        try:
            self.backend.configure_tx(self.gen_lo.value() * 1e6, g)
            self.backend.transmit_cyclic(iq)
            self.btn_tx.setEnabled(False); self.btn_tx_stop.setEnabled(True)
            if log:
                if func == "DATA":
                    self.log.appendPlainText(f"Tx DATA addr={self.gen_addr.value()} "
                                             f"payload=0x{self.gen_pay.value():05X} @ {self.gen_lo.value():.3f} MHz, gain {g:.0f} dB")
                else:
                    self.log.appendPlainText(f"Tx {func} {self.gen_ang.value():+.1f} deg "
                                             f"@ {self.gen_lo.value():.3f} MHz, gain {g:.0f} dB")
        except Exception as e:
            self.log.appendPlainText(f"Errore Tx: {e}")

    def stop_tx(self):
        if self.backend:
            self.backend.stop_tx()
        self.btn_tx.setEnabled(self.backend is not None); self.btn_tx_stop.setEnabled(False)

    def closeEvent(self, ev):
        self.disconnect_sdr(); ev.accept()
