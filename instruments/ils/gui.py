"""
gui.py — analizzatore ILS dedicato, stile R&S Avionics.
Signal Summary + Result Summary (ILS: 90/150 Hz, SDM, DDM) + Modulation
Spectrum, croce CDI/Glideslope, finestra scorrevole, maschere realtime,
generatore con DDM/SDM e tone-delete, protezione livello TX, overload.
"""
from __future__ import annotations
import numpy as np
import pyqtgraph as pg
from collections import deque
from PySide6.QtCore import Qt, QPointF
from PySide6.QtGui import QPainter, QPen, QColor, QFont
from PySide6.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QGridLayout, QGroupBox,
    QComboBox, QPushButton, QLabel, QDoubleSpinBox, QCheckBox, QSlider,
    QLineEdit, QTableWidget, QTableWidgetItem, QHeaderView, QPlainTextEdit,
)

from .worker import ILSWorker, FS_OUT
from .backend import scan_devices, uhd_find
from .masks import MaskManager, default_ils_masks, MaskDialog

SDR_FS = 1_000_000.0
IF_OFFSET = 50_000.0
SPEC_MAX = 2_000.0
TX_MAX_DEFAULT = -20.0
MONO = "font-family:monospace;"


class CDIIndicator(QWidget):
    """Croce CDI: ago verticale = Localizer, ago orizzontale = Glideslope."""
    def __init__(self):
        super().__init__()
        self.loc = 0.0; self.gs = 0.0
        self.setFixedSize(170, 170)

    def set(self, loc, gs):
        self.loc = max(-1.2, min(1.2, loc)); self.gs = max(-1.2, min(1.2, gs)); self.update()

    def paintEvent(self, _):
        p = QPainter(self); p.setRenderHint(QPainter.Antialiasing)
        cx = cy = 85; r = 70
        p.setPen(QPen(QColor("#445"), 2)); p.setBrush(QColor("#0d1117"))
        p.drawEllipse(QPointF(cx, cy), r, r)
        p.setPen(QPen(QColor("#566"), 1))
        for k in (-1, -0.5, 0.5, 1):
            p.drawEllipse(QPointF(cx + k * r * 0.8, cy), 3, 3)
            p.drawEllipse(QPointF(cx, cy + k * r * 0.8), 3, 3)
        x = cx + self.loc * r * 0.8
        p.setPen(QPen(QColor("#3498db"), 4)); p.drawLine(int(x), int(cy - r*0.72), int(x), int(cy + r*0.72))
        y = cy - self.gs * r * 0.8
        p.setPen(QPen(QColor("#e67e22"), 4)); p.drawLine(int(cx - r*0.72), int(y), int(cx + r*0.72), int(y))


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Tornado Laboratori \u2014 ILS Analyzer")
        self.resize(1180, 720)
        self.backend = None; self.worker = None; self._avg = None
        self._hist = deque(maxlen=120)   # storico DDM per statistiche/trend
        self.masks = MaskManager(default_ils_masks()); self._mask_lines = []
        pg.setConfigOptions(antialias=True, background="#0d1117", foreground="#9ab")
        c = QWidget(); self.setCentralWidget(c)
        root = QVBoxLayout(c)
        root.addWidget(self._conn_bar())
        body = QHBoxLayout(); body.addWidget(self._left(), 0); body.addWidget(self._right(), 1)
        root.addLayout(body)
        self.status = QLabel("Pronto."); root.addWidget(self.status)

    def _conn_bar(self):
        box = QGroupBox("Sorgente / Sintonia"); l = QHBoxLayout(box)
        self.backend_sel = QComboBox(); self.backend_sel.addItems(["pyadi-iio (Pluto/Libre)", "UHD (Ettus USRP)", "Simulato"])
        self.uri = QComboBox(); self.uri.setEditable(True); self.uri.addItem("usb:"); self.uri.setMinimumWidth(170)
        self.btn_scan = QPushButton("Scansiona USB"); self.btn_scan.clicked.connect(self.scan)
        self.chan = QComboBox(); self.chan.addItems(["Ch1", "Ch2"])
        self.btn_conn = QPushButton("Connetti"); self.btn_conn.clicked.connect(self.connect_sdr)
        self.btn_disc = QPushButton("Disconnetti"); self.btn_disc.setEnabled(False); self.btn_disc.clicked.connect(self.disconnect_sdr)
        self.rx_lo = QDoubleSpinBox(); self.rx_lo.setRange(108, 336); self.rx_lo.setDecimals(3)
        self.rx_lo.setValue(110.300); self.rx_lo.setSuffix(" MHz")
        self.agc = QCheckBox("AGC")
        self.gain = QDoubleSpinBox(); self.gain.setRange(0, 70); self.gain.setValue(25); self.gain.setSuffix(" dB")
        self.ils_chan = QComboBox(); self.ils_chan.addItems(["loc", "gs"])
        self.ils_chan.currentTextChanged.connect(self._on_channel)
        self.btn_start = QPushButton("Avvia"); self.btn_start.setEnabled(False); self.btn_start.clicked.connect(self.start)
        self.btn_stop = QPushButton("Stop"); self.btn_stop.setEnabled(False); self.btn_stop.clicked.connect(self.stop)
        for wdg in (QLabel("Backend:"), self.backend_sel, QLabel("URI:"), self.uri, self.btn_scan, self.chan,
                    self.btn_conn, self.btn_disc, QLabel("RX:"), self.rx_lo, self.agc, self.gain,
                    QLabel("Canale:"), self.ils_chan, self.btn_start, self.btn_stop):
            l.addWidget(wdg)
        l.addStretch(1)
        return box

    def _on_channel(self, ch):
        # suggerisce la banda RF tipica del canale
        if ch == "gs" and self.rx_lo.value() < 300:
            self.rx_lo.setValue(332.000)
        elif ch == "loc" and self.rx_lo.value() > 300:
            self.rx_lo.setValue(110.300)
        if self.worker:
            self.worker.channel = ch

    def _left(self):
        w = QWidget(); w.setMaximumWidth(440); col = QVBoxLayout(w)
        sig = QGroupBox("Signal Summary"); g = QGridLayout(sig)
        self.rf_freq = QLabel("\u2014"); self.car_off = QLabel("\u2014"); self.rf_lvl = QLabel("\u2014")
        for lbl in (self.rf_freq, self.car_off, self.rf_lvl):
            lbl.setStyleSheet(MONO)
        g.addWidget(QLabel("RF Frequency:"), 0, 0); g.addWidget(self.rf_freq, 0, 1)
        g.addWidget(QLabel("Carrier Offset:"), 1, 0); g.addWidget(self.car_off, 1, 1)
        g.addWidget(QLabel("RF Level:"), 2, 0); g.addWidget(self.rf_lvl, 2, 1)
        col.addWidget(sig)

        res = QGroupBox("Result Summary (ILS)"); rl = QVBoxLayout(res)
        self.table = QTableWidget(5, 2)
        self.table.setHorizontalHeaderLabels(["Mod Depth / Value", "Freq / uA"])
        self.table.setVerticalHeaderLabels(["90 Hz AM", "150 Hz AM", "SDM", "DDM", "Ident"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.verticalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers); self.table.setMinimumHeight(190)
        for r in range(5):
            for cc in range(2):
                it = QTableWidgetItem("\u2014"); it.setFont(QFont("monospace", 10)); self.table.setItem(r, cc, it)
        rl.addWidget(self.table); col.addWidget(res)

        ind = QGroupBox("CDI / Glideslope"); il = QHBoxLayout(ind)
        self.cdi = CDIIndicator(); il.addWidget(self.cdi)
        rv = QVBoxLayout()
        self.ddm_big = QLabel("\u2014")
        self.ddm_big.setStyleSheet(MONO + "font-size:20px;color:#2ecc71;font-weight:bold;")
        rv.addWidget(self.ddm_big)
        self.pred_lbl = QLabel("\u2014"); self.pred_lbl.setStyleSheet(MONO); rv.addWidget(self.pred_lbl)
        rv.addStretch(1); il.addLayout(rv)
        col.addWidget(ind)

        st = QGroupBox("Stabilit\u00e0 & distorsione"); sl = QVBoxLayout(st)
        self.stab_lbl = QLabel("\u2014"); self.stab_lbl.setStyleSheet(MONO)
        self.thd_lbl = QLabel("\u2014"); self.thd_lbl.setStyleSheet(MONO)
        sl.addWidget(self.stab_lbl); sl.addWidget(self.thd_lbl)
        self.trend = pg.PlotWidget(); self.trend.setMaximumHeight(110)
        self.trend.setLabel("left", "DDM"); self.trend.showGrid(x=True, y=True, alpha=0.3)
        self.trend_curve = self.trend.plot(pen="#2ecc71")
        sl.addWidget(self.trend)
        col.addWidget(st)
        col.addStretch(1)
        return w

    def _right(self):
        w = QWidget(); col = QVBoxLayout(w)
        disp = QGroupBox("Display"); dl = QHBoxLayout(disp)
        self.y_top = QDoubleSpinBox(); self.y_top.setRange(-40, 20); self.y_top.setValue(5); self.y_top.setSuffix(" dBc"); self.y_top.valueChanged.connect(self._apply_scale)
        self.y_bot = QDoubleSpinBox(); self.y_bot.setRange(-160, -40); self.y_bot.setValue(-120); self.y_bot.setSuffix(" dBc"); self.y_bot.valueChanged.connect(self._apply_scale)
        self.x_max = QDoubleSpinBox(); self.x_max.setRange(300, 2000); self.x_max.setValue(2000); self.x_max.setSuffix(" Hz"); self.x_max.valueChanged.connect(self._apply_scale)
        self.avg = QSlider(Qt.Horizontal); self.avg.setRange(0, 95); self.avg.setValue(50); self.avg.setMaximumWidth(120)
        self.avg_lbl = QLabel("avg 0.50"); self.avg.valueChanged.connect(lambda v: self.avg_lbl.setText(f"avg {v/100:.2f}"))
        self.mask_on = QCheckBox("Maschere"); self.mask_on.setChecked(True); self.mask_on.toggled.connect(self._refresh_mask_lines)
        self.btn_masks = QPushButton("Maschere\u2026"); self.btn_masks.clicked.connect(self.open_masks)
        for wdg in (QLabel("Y top:"), self.y_top, QLabel("Y bot:"), self.y_bot, QLabel("X max:"), self.x_max,
                    QLabel("Smooth:"), self.avg, self.avg_lbl, self.mask_on, self.btn_masks):
            dl.addWidget(wdg)
        dl.addStretch(1); col.addWidget(disp)

        self.spec = pg.PlotWidget(title="Modulation Spectrum")
        self.spec.setLabel("bottom", "Hz"); self.spec.setLabel("left", "dBc"); self.spec.showGrid(x=True, y=True, alpha=0.3)
        self.curve = self.spec.plot(pen="#e8d000")
        self.carrier_line = pg.InfiniteLine(pos=0, angle=0, pen=pg.mkPen("#3aa0ff", style=Qt.DashLine))
        self.spec.addItem(self.carrier_line)
        self.carrier_txt = pg.TextItem("Carrier 0 dBc", color="#3aa0ff", anchor=(0, 1)); self.carrier_txt.setPos(40, 0); self.spec.addItem(self.carrier_txt)
        self.mk90 = pg.TextItem("", color="#3498db", anchor=(0.5, 1)); self.mk150 = pg.TextItem("", color="#e67e22", anchor=(0.5, 1))
        self.spec.addItem(self.mk90); self.spec.addItem(self.mk150)
        self.viol = pg.ScatterPlotItem(size=5, pen=None, brush=pg.mkBrush("#ff2d2d")); self.spec.addItem(self.viol)
        self.pf_txt = pg.TextItem("", anchor=(1, 0)); self.pf_txt.setPos(SPEC_MAX, 0); self.spec.addItem(self.pf_txt)
        col.addWidget(self.spec, 1)
        self._apply_scale(); self._refresh_mask_lines()
        col.addWidget(self._gen())
        return w

    def _gen(self):
        box = QGroupBox("Generatore ILS (Tx ciclico \u2014 solo loopback/carico fittizio)")
        v = QVBoxLayout(box); g = QGridLayout()
        self.gen_lo = QDoubleSpinBox(); self.gen_lo.setRange(108, 336); self.gen_lo.setDecimals(3); self.gen_lo.setValue(110.300); self.gen_lo.setSuffix(" MHz")
        self.tx_max = QDoubleSpinBox(); self.tx_max.setRange(-89, 0); self.tx_max.setValue(TX_MAX_DEFAULT); self.tx_max.setSuffix(" dB"); self.tx_max.valueChanged.connect(self._apply_tx_limit)
        self.gen_gain = QDoubleSpinBox(); self.gen_gain.setRange(-89, TX_MAX_DEFAULT); self.gen_gain.setValue(-30); self.gen_gain.setSuffix(" dB")
        self.gen_ddm = QDoubleSpinBox(); self.gen_ddm.setRange(-0.4, 0.4); self.gen_ddm.setSingleStep(0.005); self.gen_ddm.setDecimals(3); self.gen_ddm.valueChanged.connect(self._retx)
        self.gen_sdm = QDoubleSpinBox(); self.gen_sdm.setRange(0.0, 0.9); self.gen_sdm.setValue(0.40); self.gen_sdm.setSingleStep(0.01); self.gen_sdm.valueChanged.connect(self._retx)
        self.gen_ident = QLineEdit(); self.gen_ident.setPlaceholderText("ident (es. IL)"); self.gen_ident.editingFinished.connect(self._retx)
        g.addWidget(QLabel("TX LO:"), 0, 0); g.addWidget(self.gen_lo, 0, 1)
        g.addWidget(QLabel("TX max (prot. RX):"), 0, 2); g.addWidget(self.tx_max, 0, 3)
        g.addWidget(QLabel("TX gain:"), 0, 4); g.addWidget(self.gen_gain, 0, 5)
        g.addWidget(QLabel("DDM:"), 1, 0); g.addWidget(self.gen_ddm, 1, 1)
        g.addWidget(QLabel("SDM:"), 1, 2); g.addWidget(self.gen_sdm, 1, 3)
        g.addWidget(QLabel("Ident:"), 1, 4); g.addWidget(self.gen_ident, 1, 5)
        v.addLayout(g)
        tones = QHBoxLayout(); tones.addWidget(QLabel("Tone delete:"))
        self.t90 = QCheckBox("90 Hz"); self.t150 = QCheckBox("150 Hz"); self.t_id = QCheckBox("Ident")
        for cb in (self.t90, self.t150, self.t_id):
            cb.setChecked(True); cb.toggled.connect(self._retx); tones.addWidget(cb)
        tones.addStretch(1); v.addLayout(tones)
        warn = QLabel("\u26a0 In loopback su cavo il TX entra nell'RX: 'TX max' limita la potenza per non danneggiare il front-end RX.")
        warn.setStyleSheet("color:#e0a000;"); warn.setWordWrap(True); v.addWidget(warn)
        row = QHBoxLayout()
        self.btn_tx = QPushButton("Trasmetti"); self.btn_tx.setEnabled(False); self.btn_tx.clicked.connect(self.start_tx)
        self.btn_tx_stop = QPushButton("Stop Tx"); self.btn_tx_stop.setEnabled(False); self.btn_tx_stop.clicked.connect(self.stop_tx)
        row.addWidget(self.btn_tx); row.addWidget(self.btn_tx_stop); v.addLayout(row)
        self.log = QPlainTextEdit(); self.log.setReadOnly(True); self.log.setMaximumHeight(56); v.addWidget(self.log)
        return box

    # --- scala / limiti / maschere ---
    def _apply_scale(self):
        self.spec.setYRange(self.y_bot.value(), self.y_top.value(), padding=0.0)
        self.spec.setXRange(0, self.x_max.value(), padding=0.0)
        self.carrier_txt.setPos(self.x_max.value() * 0.02, 0)

    def _apply_tx_limit(self):
        cap = self.tx_max.value(); self.gen_gain.setMaximum(cap)
        if self.gen_gain.value() > cap:
            self.gen_gain.setValue(cap)

    def _refresh_mask_lines(self):
        for ln in self._mask_lines:
            self.spec.removeItem(ln)
        self._mask_lines = []
        if not self.mask_on.isChecked():
            self.viol.setData([], []); self.pf_txt.setText(""); return
        fx = np.linspace(0, SPEC_MAX, 600)
        for mk in self.masks.masks:
            if mk.enabled:
                self._mask_lines.append(self.spec.plot(fx, mk.limit_at(fx),
                    pen=pg.mkPen(mk.color, width=1, style=Qt.DashLine)))

    def open_masks(self):
        MaskDialog(self.masks, self._refresh_mask_lines, self).exec()
        self._refresh_mask_lines()

    # --- scan/connect ---
    def scan(self):
        if self.backend_sel.currentText().startswith("UHD"):
            self._scan_uhd(); return
        found = scan_devices()
        if found and found[0][0] == "__error__":
            self.status.setText(found[0][1]); return
        self.uri.clear()
        for uri, desc in sorted(found, key=lambda kv: 0 if "usb" in kv[0] else 1):
            self.uri.addItem(uri); self.log.appendPlainText(f"[scan] {uri} ({desc})")
        self.status.setText(f"{len(found)} contesti IIO." if found else "Nessun contesto IIO.")
        if not found:
            self.uri.addItem("usb:")

    def _scan_uhd(self):
        self.uri.clear()
        found = uhd_find("")
        if found and isinstance(found[0], str) and found[0].startswith("__error__"):
            self.uri.addItem("")
            self.status.setText("UHD non disponibile (" + found[0][11:] + "). Installa uhd-host/python3-uhd.")
            return
        for d in found:
            self.uri.addItem(d)
            if hasattr(self, "log"):
                self.log.appendPlainText(f"[uhd] {d}")
        if not found:
            self.uri.addItem("")
        self.status.setText(f"{len(found)} USRP rilevate.")

    def connect_sdr(self):
        try:
            if self.backend_sel.currentText().startswith("Sim"):
                from .backend import SimBackend
                self.backend = SimBackend(sample_rate=SDR_FS, chunk_time=0.10)
            elif self.backend_sel.currentText().startswith("UHD"):
                from .backend import UhdBackend
                self.backend = UhdBackend(args=self.uri.currentText(), channel=self.chan.currentIndex(),
                                          sample_rate=SDR_FS, chunk_time=0.10)
            else:
                from .backend import PyadiBackend
                self.backend = PyadiBackend(uri=self.uri.currentText(), channel=self.chan.currentIndex(),
                                            sample_rate=SDR_FS, chunk_time=0.10)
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
        self.stop(); self._avg = None; self._hist.clear()
        try:
            gain = "auto" if self.agc.isChecked() else self.gain.value()
            is_sim = self.backend_sel.currentText().startswith("Sim")
            self.backend.configure_rx(self.rx_lo.value() * 1e6, gain, 0.0 if is_sim else IF_OFFSET)
        except Exception as e:
            self.status.setText(f"Errore RX: {e}"); return
        self.worker = ILSWorker(self.backend, self.ils_chan.currentText())
        self.worker.measurement.connect(self.on_meas)
        self.worker.error.connect(lambda s: self.status.setText("RX: " + s))
        self.worker.start(); self.btn_stop.setEnabled(True)
        self.status.setText("Misura ILS in corso (finestra 1 s)\u2026")

    def stop(self):
        if self.worker:
            self.worker.stop(); self.worker.wait(2500); self.worker = None
        self.btn_stop.setEnabled(False)

    def on_meas(self, m):
        self.rf_freq.setText(f"{self.rx_lo.value():.6f} MHz")
        self.car_off.setText(f"{m.carrier_offset:+.2f} Hz")
        ov = getattr(m, "overload", False)
        self.rf_lvl.setText(f"{m.rf_level_dbfs:.1f} dBFS" + ("  \u26a0 OVLD!" if ov else ""))
        self.rf_lvl.setStyleSheet(MONO + ("color:#e74c3c;font-weight:bold;" if ov else "color:#9ab;"))
        self.table.item(0, 0).setText(f"{m.m90*100:.2f} %"); self.table.item(0, 1).setText(f"{m.f90:.3f} Hz")
        self.table.item(1, 0).setText(f"{m.m150*100:.2f} %"); self.table.item(1, 1).setText(f"{m.f150:.3f} Hz")
        self.table.item(2, 0).setText(f"{m.sdm*100:.2f} %"); self.table.item(2, 1).setText("\u2014")
        self.table.item(3, 0).setText(f"{m.ddm:+.4f}  ({m.predominant})"); self.table.item(3, 1).setText(f"{m.ddm_uA:+.1f} uA")
        self.table.item(4, 0).setText(f"{m.ident_depth*100:.2f} %")
        ident_txt = getattr(m, "ident_text", "")
        self.table.item(4, 1).setText(f"{m.ident_freq:.0f} Hz" + (f"  \u201c{ident_txt}\u201d" if ident_txt else ""))

        # --- stabilita' (DDM nel tempo) e distorsione ---
        self.thd_lbl.setText(f"THD 90: {m.thd90*100:.3f} %   THD 150: {m.thd150*100:.3f} %")
        if m.valid:
            self._hist.append(m.ddm)
        if len(self._hist) >= 2:
            a = np.array(self._hist)
            self.stab_lbl.setText(
                f"DDM: media {np.mean(a):+.4f}  \u03c3 {np.std(a):.4f}  "
                f"pk-pk {np.ptp(a):.4f}  (n={len(a)})")
            self.trend_curve.setData(np.arange(len(a)), a)
        self.ddm_big.setText(f"DDM {m.ddm:+.4f}")
        self.pred_lbl.setText(f"predom: {m.predominant}   defl {m.deflection:+.2f}")
        if m.channel == "loc":
            self.cdi.set(m.deflection, 0.0)
        else:
            self.cdi.set(0.0, m.deflection)

        s = self.avg.value() / 100.0
        if self._avg is None or len(self._avg) != len(m.spec_db):
            self._avg = m.spec_db
        else:
            self._avg = s * self._avg + (1 - s) * m.spec_db
        sel = m.spec_freqs <= SPEC_MAX
        self.curve.setData(m.spec_freqs[sel], self._avg[sel])
        f = m.spec_freqs
        i90 = np.argmin(np.abs(f - 90)); i150 = np.argmin(np.abs(f - 150))
        self.mk90.setText(f"90\n{self._avg[i90]:.0f}"); self.mk90.setPos(90, self._avg[i90])
        self.mk150.setText(f"150\n{self._avg[i150]:.0f}"); self.mk150.setPos(150, self._avg[i150])

        if self.mask_on.isChecked() and self.masks.masks:
            ok, viol, nv = self.masks.evaluate(m.spec_freqs, self._avg, SPEC_MAX)
            self.viol.setData(m.spec_freqs[viol], self._avg[viol])
            self.pf_txt.setText("PASS" if ok else f"FAIL ({nv})", color="#2ecc71" if ok else "#ff2d2d")
            self.pf_txt.setPos(SPEC_MAX, self.y_top.value())
        else:
            self.viol.setData([], []); self.pf_txt.setText("")

    # --- generatore ---
    def _retx(self):
        if self.backend is not None and self.btn_tx_stop.isEnabled():
            self.start_tx(log=False)

    def start_tx(self, log=True):
        from .ils_gen import gen_ils, ident_buffer_dur
        if self.backend is None:
            return
        g = min(self.gen_gain.value(), self.tx_max.value())
        ident = self.gen_ident.text().strip()
        dur = ident_buffer_dur(ident) if (ident and self.t_id.isChecked()) else 1.0
        iq = gen_ils(self.gen_ddm.value(), self.gen_sdm.value(), SDR_FS, dur,
                     ident=ident,
                     t90_on=self.t90.isChecked(), t150_on=self.t150.isChecked(),
                     ident_on=self.t_id.isChecked())
        try:
            self.backend.configure_tx(self.gen_lo.value() * 1e6, g)
            self.backend.transmit_cyclic(iq)
            self.btn_tx.setEnabled(False); self.btn_tx_stop.setEnabled(True)
            if log:
                self.log.appendPlainText(f"Tx DDM {self.gen_ddm.value():+.3f} SDM {self.gen_sdm.value():.2f} "
                                         f"@ {self.gen_lo.value():.3f} MHz, gain {g:.0f} dB")
        except Exception as e:
            self.log.appendPlainText(f"Errore Tx: {e}")

    def stop_tx(self):
        if self.backend:
            self.backend.stop_tx()
        self.btn_tx.setEnabled(self.backend is not None); self.btn_tx_stop.setEnabled(False)

    def closeEvent(self, ev):
        self.disconnect_sdr(); ev.accept()
