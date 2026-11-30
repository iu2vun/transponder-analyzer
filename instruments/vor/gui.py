"""
gui.py — analizzatore VOR dedicato, stile R&S Avionics, fratello dell'ILS.
Signal Summary + Result Summary (Bearing, 30 Hz variabile, sottoportante 9960,
deviazione FM) + Modulation Spectrum, rosa dei venti (bearing), finestra
scorrevole, maschere realtime, generatore CVOR/DVOR con tone-delete.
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

from .worker import VORWorker, FS_OUT
from ..ils.backend import scan_devices, uhd_find
from ..ils.masks import Mask, MaskManager, MaskDialog, _upper_from_windows

SDR_FS = 1_000_000.0
IF_OFFSET = 50_000.0
SPEC_MAX = 11_000.0          # mostra fino alla sottoportante 9960 Hz
TX_MAX_DEFAULT = -20.0
MONO = "font-family:monospace;"


def default_vor_masks():
    spur = Mask(
        name="Limite spurie (-40 dBc)", kind="upper", color="#e74c3c",
        points=_upper_from_windows(
            -40.0, [(20, 40), (950, 1100), (9300, 10600)], f_max=SPEC_MAX, allow=5.0))
    tones = Mask(
        name="Presenza 30/9960 (lower)", kind="lower", enabled=False, color="#3aa0ff",
        points=[[25, -16], [35, -16], [9700, -16], [10200, -16]])
    return [spur, tones]


class CompassIndicator(QWidget):
    """Rosa dei venti con ago al bearing (radial dalla stazione)."""
    def __init__(self):
        super().__init__()
        self.bearing = 0.0
        self.setFixedSize(180, 180)

    def set(self, bearing):
        self.bearing = bearing % 360.0
        self.update()

    def paintEvent(self, _):
        p = QPainter(self); p.setRenderHint(QPainter.Antialiasing)
        cx = cy = 90; r = 78
        p.setPen(QPen(QColor("#445"), 2)); p.setBrush(QColor("#0d1117"))
        p.drawEllipse(QPointF(cx, cy), r, r)
        p.setPen(QPen(QColor("#7a8"), 1))
        f = QFont("monospace", 8); p.setFont(f)
        for ang, lab in ((0, "N"), (90, "E"), (180, "S"), (270, "W")):
            a = np.radians(ang - 90)
            x = cx + (r - 12) * np.cos(a); y = cy + (r - 12) * np.sin(a)
            p.setPen(QPen(QColor("#9ab")))
            p.drawText(int(x - 4), int(y + 4), lab)
        # tacche ogni 30
        p.setPen(QPen(QColor("#566"), 1))
        for ang in range(0, 360, 30):
            a = np.radians(ang - 90)
            x0 = cx + (r - 4) * np.cos(a); y0 = cy + (r - 4) * np.sin(a)
            x1 = cx + r * np.cos(a); y1 = cy + r * np.sin(a)
            p.drawLine(int(x0), int(y0), int(x1), int(y1))
        # ago
        a = np.radians(self.bearing - 90)
        xt = cx + (r - 16) * np.cos(a); yt = cy + (r - 16) * np.sin(a)
        p.setPen(QPen(QColor("#2ecc71"), 4))
        p.drawLine(cx, cy, int(xt), int(yt))
        p.setPen(QPen(QColor("#566"), 3))
        p.drawLine(cx, cy, int(cx - (r - 28) * np.cos(a)), int(cy - (r - 28) * np.sin(a)))
        p.setBrush(QColor("#2ecc71")); p.setPen(Qt.NoPen)
        p.drawEllipse(QPointF(cx, cy), 4, 4)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Tornado Laboratori \u2014 VOR Analyzer")
        self.resize(1180, 720)
        self.backend = None; self.worker = None; self._avg = None
        self._hist = deque(maxlen=120)
        self.masks = MaskManager(default_vor_masks()); self._mask_lines = []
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
        self.uri = QComboBox(); self.uri.setEditable(True); self.uri.addItem("usb:"); self.uri.setMinimumWidth(160)
        self.btn_scan = QPushButton("Scansiona USB"); self.btn_scan.clicked.connect(self.scan)
        self.chan = QComboBox(); self.chan.addItems(["Ch1", "Ch2"])
        self.btn_conn = QPushButton("Connetti"); self.btn_conn.clicked.connect(self.connect_sdr)
        self.btn_disc = QPushButton("Disconnetti"); self.btn_disc.setEnabled(False); self.btn_disc.clicked.connect(self.disconnect_sdr)
        self.rx_lo = QDoubleSpinBox(); self.rx_lo.setRange(108, 118); self.rx_lo.setDecimals(3)
        self.rx_lo.setValue(113.500); self.rx_lo.setSuffix(" MHz")
        self.agc = QCheckBox("AGC")
        self.gain = QDoubleSpinBox(); self.gain.setRange(0, 70); self.gain.setValue(25); self.gain.setSuffix(" dB")
        self.mode = QComboBox(); self.mode.addItems(["CVOR", "DVOR"]); self.mode.currentTextChanged.connect(self._on_mode)
        self.cal = QDoubleSpinBox(); self.cal.setRange(-180, 180); self.cal.setDecimals(1); self.cal.setValue(0.0); self.cal.setSuffix(" \u00b0 cal")
        self.cal.valueChanged.connect(self._on_cal)
        self.btn_start = QPushButton("Avvia"); self.btn_start.setEnabled(False); self.btn_start.clicked.connect(self.start)
        self.btn_stop = QPushButton("Stop"); self.btn_stop.setEnabled(False); self.btn_stop.clicked.connect(self.stop)
        for wdg in (QLabel("Backend:"), self.backend_sel, QLabel("URI:"), self.uri, self.btn_scan, self.chan,
                    self.btn_conn, self.btn_disc, QLabel("RX:"), self.rx_lo, self.agc, self.gain,
                    QLabel("Tipo:"), self.mode, self.cal, self.btn_start, self.btn_stop):
            l.addWidget(wdg)
        l.addStretch(1)
        return box

    def _on_mode(self, m):
        if self.worker:
            self.worker.mode = m

    def _on_cal(self, v):
        if self.worker:
            self.worker.cal_offset_deg = float(v)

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

        res = QGroupBox("Result Summary (VOR)"); rl = QVBoxLayout(res)
        self.table = QTableWidget(5, 2)
        self.table.setHorizontalHeaderLabels(["Valore", "Freq / nota"])
        self.table.setVerticalHeaderLabels(["Bearing", "30 Hz var", "9960 sub", "FM dev", "Ident"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.verticalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers); self.table.setMinimumHeight(190)
        for r in range(5):
            for cc in range(2):
                it = QTableWidgetItem("\u2014"); it.setFont(QFont("monospace", 10)); self.table.setItem(r, cc, it)
        rl.addWidget(self.table); col.addWidget(res)

        ind = QGroupBox("Radial / Bearing"); il = QHBoxLayout(ind)
        self.rose = CompassIndicator(); il.addWidget(self.rose)
        rv = QVBoxLayout()
        self.brg_big = QLabel("\u2014")
        self.brg_big.setStyleSheet(MONO + "font-size:22px;color:#2ecc71;font-weight:bold;")
        rv.addWidget(self.brg_big)
        self.mode_lbl = QLabel("\u2014"); self.mode_lbl.setStyleSheet(MONO); rv.addWidget(self.mode_lbl)
        rv.addStretch(1); il.addLayout(rv)
        col.addWidget(ind)

        st = QGroupBox("Stabilit\u00e0 bearing"); sl = QVBoxLayout(st)
        self.stab_lbl = QLabel("\u2014"); self.stab_lbl.setStyleSheet(MONO)
        sl.addWidget(self.stab_lbl)
        self.trend = pg.PlotWidget(); self.trend.setMaximumHeight(110)
        self.trend.setLabel("left", "\u00b0"); self.trend.showGrid(x=True, y=True, alpha=0.3)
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
        self.x_max = QDoubleSpinBox(); self.x_max.setRange(300, 12000); self.x_max.setValue(SPEC_MAX); self.x_max.setSuffix(" Hz"); self.x_max.valueChanged.connect(self._apply_scale)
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
        self.mk30 = pg.TextItem("", color="#3498db", anchor=(0.5, 1))
        self.mksub = pg.TextItem("", color="#e67e22", anchor=(0.5, 1))
        self.spec.addItem(self.mk30); self.spec.addItem(self.mksub)
        self.viol = pg.ScatterPlotItem(size=5, pen=None, brush=pg.mkBrush("#ff2d2d")); self.spec.addItem(self.viol)
        self.pf_txt = pg.TextItem("", anchor=(1, 0)); self.pf_txt.setPos(SPEC_MAX, 0); self.spec.addItem(self.pf_txt)
        col.addWidget(self.spec, 1)
        self._apply_scale(); self._refresh_mask_lines()
        col.addWidget(self._gen())
        return w

    def _gen(self):
        box = QGroupBox("Generatore VOR (Tx ciclico \u2014 solo loopback/carico fittizio)")
        v = QVBoxLayout(box); g = QGridLayout()
        self.gen_lo = QDoubleSpinBox(); self.gen_lo.setRange(108, 118); self.gen_lo.setDecimals(3); self.gen_lo.setValue(113.500); self.gen_lo.setSuffix(" MHz")
        self.tx_max = QDoubleSpinBox(); self.tx_max.setRange(-89, 0); self.tx_max.setValue(TX_MAX_DEFAULT); self.tx_max.setSuffix(" dB"); self.tx_max.valueChanged.connect(self._apply_tx_limit)
        self.gen_gain = QDoubleSpinBox(); self.gen_gain.setRange(-89, TX_MAX_DEFAULT); self.gen_gain.setValue(-30); self.gen_gain.setSuffix(" dB")
        self.gen_brg = QDoubleSpinBox(); self.gen_brg.setRange(0, 359.9); self.gen_brg.setDecimals(1); self.gen_brg.setValue(123.0); self.gen_brg.setSuffix(" \u00b0"); self.gen_brg.valueChanged.connect(self._retx)
        self.gen_mvar = QDoubleSpinBox(); self.gen_mvar.setRange(0, 60); self.gen_mvar.setValue(30); self.gen_mvar.setSuffix(" %"); self.gen_mvar.valueChanged.connect(self._retx)
        self.gen_msub = QDoubleSpinBox(); self.gen_msub.setRange(0, 60); self.gen_msub.setValue(30); self.gen_msub.setSuffix(" %"); self.gen_msub.valueChanged.connect(self._retx)
        self.gen_dev = QDoubleSpinBox(); self.gen_dev.setRange(100, 700); self.gen_dev.setValue(480); self.gen_dev.setSuffix(" Hz dev"); self.gen_dev.valueChanged.connect(self._retx)
        self.gen_mode = QComboBox(); self.gen_mode.addItems(["CVOR", "DVOR"]); self.gen_mode.currentTextChanged.connect(self._retx)
        self.gen_ident = QLineEdit(); self.gen_ident.setPlaceholderText("ident (es. VOR)"); self.gen_ident.editingFinished.connect(self._retx)
        g.addWidget(QLabel("TX LO:"), 0, 0); g.addWidget(self.gen_lo, 0, 1)
        g.addWidget(QLabel("TX max (prot. RX):"), 0, 2); g.addWidget(self.tx_max, 0, 3)
        g.addWidget(QLabel("TX gain:"), 0, 4); g.addWidget(self.gen_gain, 0, 5)
        g.addWidget(QLabel("Bearing:"), 1, 0); g.addWidget(self.gen_brg, 1, 1)
        g.addWidget(QLabel("30 Hz:"), 1, 2); g.addWidget(self.gen_mvar, 1, 3)
        g.addWidget(QLabel("9960:"), 1, 4); g.addWidget(self.gen_msub, 1, 5)
        g.addWidget(QLabel("FM dev:"), 2, 0); g.addWidget(self.gen_dev, 2, 1)
        g.addWidget(QLabel("Tipo:"), 2, 2); g.addWidget(self.gen_mode, 2, 3)
        g.addWidget(QLabel("Ident:"), 2, 4); g.addWidget(self.gen_ident, 2, 5)
        v.addLayout(g)
        tones = QHBoxLayout(); tones.addWidget(QLabel("Tone delete:"))
        self.t_var = QCheckBox("30 Hz var"); self.t_ref = QCheckBox("9960 ref"); self.t_id = QCheckBox("Ident")
        for cb in (self.t_var, self.t_ref, self.t_id):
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
        fx = np.linspace(0, SPEC_MAX, 800)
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
            self.uri.addItem(d); self.log.appendPlainText(f"[uhd] {d}")
        if not found:
            self.uri.addItem("")
        self.status.setText(f"{len(found)} USRP rilevate.")

    def connect_sdr(self):
        try:
            if self.backend_sel.currentText().startswith("Sim"):
                from .sim import VorSimBackend
                self.backend = VorSimBackend(bearing=self.gen_brg.value(),
                                             mode=self.mode.currentText(),
                                             sample_rate=SDR_FS, chunk_time=0.10)
            elif self.backend_sel.currentText().startswith("UHD"):
                from ..ils.backend import UhdBackend
                self.backend = UhdBackend(args=self.uri.currentText(), channel=self.chan.currentIndex(),
                                          sample_rate=SDR_FS, chunk_time=0.10)
            else:
                from ..ils.backend import PyadiBackend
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
        self.worker = VORWorker(self.backend, self.mode.currentText(), self.cal.value())
        self.worker.measurement.connect(self.on_meas)
        self.worker.error.connect(lambda s: self.status.setText("RX: " + s))
        self.worker.start(); self.btn_stop.setEnabled(True)
        self.status.setText("Misura VOR in corso (finestra 1 s)\u2026")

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
        self.table.item(0, 0).setText(f"{m.bearing:6.2f} \u00b0"); self.table.item(0, 1).setText(m.mode)
        self.table.item(1, 0).setText(f"{m.m_var*100:.2f} %"); self.table.item(1, 1).setText(f"{m.f_var:.3f} Hz")
        self.table.item(2, 0).setText(f"{m.m_sub*100:.2f} %"); self.table.item(2, 1).setText(f"{m.f_sub:.0f} Hz")
        self.table.item(3, 0).setText(f"{m.fm_dev:.1f} Hz"); self.table.item(3, 1).setText(f"idx {m.fm_index:.1f}")
        ident_txt = getattr(m, "ident_text", "")
        self.table.item(4, 0).setText(f"{m.ident_depth*100:.2f} %")
        self.table.item(4, 1).setText(f"{m.ident_freq:.0f} Hz" + (f"  \u201c{ident_txt}\u201d" if ident_txt else ""))

        self.brg_big.setText(f"{m.bearing:6.2f}\u00b0")
        self.mode_lbl.setText(f"{m.mode}   dev {m.fm_dev:.0f} Hz")
        self.rose.set(m.bearing)
        if m.valid:
            self._hist.append(m.bearing)
        if len(self._hist) >= 2:
            a = np.unwrap(np.radians(np.array(self._hist)))
            a = np.degrees(a)
            self.stab_lbl.setText(
                f"media {np.mean(a) % 360:+.2f}\u00b0  \u03c3 {np.std(a):.3f}\u00b0  "
                f"pk-pk {np.ptp(a):.3f}\u00b0  (n={len(a)})")
            self.trend_curve.setData(np.arange(len(a)), a)

        s = self.avg.value() / 100.0
        if self._avg is None or len(self._avg) != len(m.spec_db):
            self._avg = m.spec_db
        else:
            self._avg = s * self._avg + (1 - s) * m.spec_db
        sel = m.spec_freqs <= SPEC_MAX
        self.curve.setData(m.spec_freqs[sel], self._avg[sel])
        f = m.spec_freqs
        i30 = np.argmin(np.abs(f - 30)); isub = np.argmin(np.abs(f - 9960))
        self.mk30.setText(f"30\n{self._avg[i30]:.0f}"); self.mk30.setPos(30, self._avg[i30])
        self.mksub.setText(f"9960\n{self._avg[isub]:.0f}"); self.mksub.setPos(9960, self._avg[isub])

        if self.mask_on.isChecked() and self.masks.masks:
            ok, viol, nv = self.masks.evaluate(m.spec_freqs, self._avg, SPEC_MAX)
            self.viol.setData(m.spec_freqs[viol], self._avg[viol])
            self.pf_txt.setText("PASS" if ok else f"FAIL ({nv})", color="#2ecc71" if ok else "#ff2d2d")
            self.pf_txt.setPos(SPEC_MAX, self.y_top.value())
        else:
            self.viol.setData([], []); self.pf_txt.setText("")

    # --- generatore ---
    def _retx(self):
        if isinstance(self.backend, object) and self.backend is not None and self.btn_tx_stop.isEnabled():
            self.start_tx(log=False)

    def start_tx(self, log=True):
        from .vor_gen import gen_vor, ident_buffer_dur
        if self.backend is None:
            return
        g = min(self.gen_gain.value(), self.tx_max.value())
        ident = self.gen_ident.text().strip()
        dur = ident_buffer_dur(ident) if (ident and self.t_id.isChecked()) else 1.0
        iq = gen_vor(self.gen_brg.value(), SDR_FS, dur, mode=self.gen_mode.currentText(),
                     m_var=self.gen_mvar.value() / 100.0, m_sub=self.gen_msub.value() / 100.0,
                     f_dev=self.gen_dev.value(), ident=ident,
                     var_on=self.t_var.isChecked(), ref_on=self.t_ref.isChecked(),
                     ident_on=self.t_id.isChecked())
        try:
            self.backend.configure_tx(self.gen_lo.value() * 1e6, g)
            self.backend.transmit_cyclic(iq)
            self.btn_tx.setEnabled(False); self.btn_tx_stop.setEnabled(True)
            if log:
                self.log.appendPlainText(f"Tx bearing {self.gen_brg.value():.1f}\u00b0 "
                                         f"{self.gen_mode.currentText()} @ {self.gen_lo.value():.3f} MHz, gain {g:.0f} dB")
        except Exception as e:
            self.log.appendPlainText(f"Errore Tx: {e}")

    def stop_tx(self):
        if self.backend:
            self.backend.stop_tx()
        self.btn_tx.setEnabled(self.backend is not None); self.btn_tx_stop.setEnabled(False)

    def closeEvent(self, ev):
        self.disconnect_sdr(); ev.accept()
