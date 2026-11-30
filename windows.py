#!/usr/bin/env python3
"""
windows.py - pannelli GUI. build_windows() ritorna:
    SpectrumWidget, DecoderWidget
Qt e pyqtgraph importati qui dentro (modulo compilabile senza di essi).
"""

import time
import numpy as np
import dsp_modes as dm

FFT_SIZES = [1024, 2048, 4096, 8192, 16384, 32768, 65536]


def build_windows():
    from PySide6 import QtWidgets
    from PySide6.QtCore import Qt
    import pyqtgraph as pg

    pg.setConfigOptions(antialias=True, background="k", foreground="w")

    def spin(lo, hi, val, step=1, dec=0, suf=""):
        s = QtWidgets.QDoubleSpinBox()
        s.setRange(lo, hi); s.setSingleStep(step); s.setDecimals(dec)
        s.setKeyboardTracking(False); s.setValue(val); s.setSuffix(suf)
        return s

    # ----------------------------------------------------------------#
    class SpectrumWidget(QtWidgets.QWidget):
        def __init__(self):
            super().__init__()
            self.engine = None; self.maxhold = None
            self.fft = QtWidgets.QComboBox(); self.fft.addItems([str(x) for x in FFT_SIZES])
            self.fft.setCurrentText("4096"); self.fft.currentTextChanged.connect(self._fft)
            self.win = QtWidgets.QComboBox(); self.win.addItems(["hann", "hamming", "blackman", "rect"])
            self.win.currentTextChanged.connect(self._win)
            self.avg = spin(1, 32, 4); self.avg.valueChanged.connect(self._avg)
            self.smooth = spin(0, 0.95, 0.5, 0.05, 2); self.smooth.valueChanged.connect(self._sm)
            self.ref = spin(-120, 20, 0, 1, 0, " dBFS"); self.ref.valueChanged.connect(self._scale)
            self.rng = spin(10, 160, 120, 1, 0, " dB"); self.rng.valueChanged.connect(self._scale)
            self.hold = QtWidgets.QCheckBox("Max-hold")
            self.holdrst = QtWidgets.QPushButton("Reset"); self.holdrst.clicked.connect(self._reset_hold)
            self.pk = QtWidgets.QCheckBox("Picco"); self.pk.setChecked(True)
            ctl = QtWidgets.QHBoxLayout()
            for w in (QtWidgets.QLabel("FFT"), self.fft, QtWidgets.QLabel("Win"), self.win,
                      QtWidgets.QLabel("Avg"), self.avg, QtWidgets.QLabel("Smooth"), self.smooth,
                      QtWidgets.QLabel("Ref"), self.ref, QtWidgets.QLabel("Range"), self.rng,
                      self.hold, self.holdrst, self.pk):
                ctl.addWidget(w)
            ctl.addStretch()
            self.plot = pg.PlotWidget()
            self.plot.setLabel("bottom", "Frequenza", units="Hz")
            self.plot.setLabel("left", "Livello", units="dBFS")
            self.plot.showGrid(x=True, y=True, alpha=0.3); self.plot.setMouseEnabled(y=False)
            self.curve = self.plot.plot(pen=pg.mkPen("#19d419", width=1))
            self.holdcurve = self.plot.plot(pen=pg.mkPen("#cc5500", width=1))
            self.pkmark = pg.TextItem(color="#ff0"); self.plot.addItem(self.pkmark)
            lay = QtWidgets.QVBoxLayout(self); lay.addLayout(ctl); lay.addWidget(self.plot)
            self._scale()

        def set_engine(self, e):
            self.engine = e
            e.nfft = int(self.fft.currentText()); e.window = self.win.currentText()
            e.navg = int(self.avg.value()); e.psd_smooth = float(self.smooth.value())
        def _fft(self, t):
            if self.engine: self.engine.nfft = int(t)
            self.maxhold = None
        def _win(self, t):
            if self.engine: self.engine.window = t
        def _avg(self, v):
            if self.engine: self.engine.navg = int(v)
        def _sm(self, v):
            if self.engine: self.engine.psd_smooth = float(v)
        def _reset_hold(self): self.maxhold = None
        def _scale(self):
            ref = self.ref.value(); self.plot.setYRange(ref - self.rng.value(), ref)

        def on_psd(self, freqs_off, psd, center):
            x = freqs_off + center
            self.curve.setData(x, psd)
            if self.hold.isChecked():
                self.maxhold = psd.copy() if self.maxhold is None or len(self.maxhold) != len(psd) \
                    else np.maximum(self.maxhold, psd)
                self.holdcurve.setData(x, self.maxhold)
            else:
                self.holdcurve.clear()
            if self.pk.isChecked():
                i = int(np.argmax(psd))
                self.pkmark.setText(f"{x[i] / 1e6:.3f} MHz\n{psd[i]:.1f} dBFS")
                self.pkmark.setPos(x[i], psd[i])
            else:
                self.pkmark.setText("")

    # ----------------------------------------------------------------#
    class DecoderWidget(QtWidgets.QWidget):
        NLAB = 40
        def __init__(self):
            super().__init__()
            self.engine = None; self.last = None

            self.mode = QtWidgets.QComboBox(); self.mode.addItems(["Normal", "Single"])
            self.mode.currentTextChanged.connect(self._trig)
            self.arm = QtWidgets.QPushButton("Arma"); self.arm.clicked.connect(self._do_arm)
            self.arm.setEnabled(False)
            self.kind = QtWidgets.QComboBox(); self.kind.addItems(["Mode S + A/C", "Solo Mode S", "Solo Mode A/C"])
            self.kind.currentTextChanged.connect(self._trig)
            self.auto = QtWidgets.QCheckBox("Auto liv."); self.auto.setChecked(True)
            self.auto.toggled.connect(self._trig)
            self.level = spin(0, 5000, 100, 5); self.level.valueChanged.connect(self._trig)
            self.slope = QtWidgets.QComboBox(); self.slope.addItems(["Salita", "Discesa"])
            self.slope.currentTextChanged.connect(self._trig)
            self.interp = QtWidgets.QComboBox(); self.interp.addItems(["1x", "2x", "4x", "8x"])
            self.interp.setCurrentText("4x"); self.interp.currentTextChanged.connect(self._trig)

            self.ymin = spin(-100, 5000, 0, 10); self.ymin.valueChanged.connect(self._scale)
            self.ymax = spin(-100, 5000, 1200, 10); self.ymax.valueChanged.connect(self._scale)
            self.x0 = spin(-50, 200, -2, 1, 0, " us"); self.x0.valueChanged.connect(self._xchg)
            self.xsp = spin(1, 400, 130, 1, 0, " us"); self.xsp.valueChanged.connect(self._xchg)
            self.fit = QtWidgets.QPushButton("Adatta"); self.fit.clicked.connect(self._fit_once)
            self.save = QtWidgets.QPushButton("Salva immagine"); self.save.clicked.connect(self._save)
            self.kmodes = spin(2, 30, 6); self.kmodes.valueChanged.connect(self._thr)
            self.kac = spin(2, 30, 8); self.kac.valueChanged.connect(self._thr)

            r1 = QtWidgets.QHBoxLayout()
            for w in (QtWidgets.QLabel("Trigger"), self.mode, self.arm, QtWidgets.QLabel("Tipo"), self.kind,
                      self.auto, QtWidgets.QLabel("Livello"), self.level, QtWidgets.QLabel("Fronte"), self.slope,
                      QtWidgets.QLabel("Interp"), self.interp):
                r1.addWidget(w)
            r1.addStretch()
            r2 = QtWidgets.QHBoxLayout()
            for w in (QtWidgets.QLabel("Y"), self.ymin, self.ymax, QtWidgets.QLabel("X da"), self.x0,
                      QtWidgets.QLabel("ampiezza"), self.xsp, self.fit,
                      QtWidgets.QLabel("soglia S"), self.kmodes, QtWidgets.QLabel("A/C"), self.kac, self.save):
                r2.addWidget(w)
            r2.addStretch()

            self.plot = pg.PlotWidget()
            self.plot.setLabel("bottom", "Tempo", units="us"); self.plot.setLabel("left", "Ampiezza inviluppo")
            self.plot.showGrid(x=True, y=True, alpha=0.3); self.plot.setMouseEnabled(x=False, y=False)
            self.curve = self.plot.plot(pen=pg.mkPen("#19d419", width=1))
            self.levline = pg.InfiniteLine(angle=0, movable=False, pen=pg.mkPen("#ff5050", style=Qt.DashLine))
            self.plot.addItem(self.levline)
            self.title = pg.TextItem(color="#19d419", anchor=(0, 0)); self.plot.addItem(self.title)
            self.labels = []
            for _ in range(self.NLAB):
                ti = pg.TextItem(color="#ffd000", anchor=(0.5, 1.0)); ti.setVisible(False)
                self.plot.addItem(ti); self.labels.append(ti)

            self.tbl = QtWidgets.QTableWidget(0, 5)
            self.tbl.setHorizontalHeaderLabels(["Nome", "t [us]", "Largh. [us]", "Spaz. [us]", "Picco"])
            self.tbl.verticalHeader().setVisible(False)
            self.log = QtWidgets.QPlainTextEdit(); self.log.setReadOnly(True); self.log.setMaximumBlockCount(500)
            bottom = QtWidgets.QHBoxLayout()
            lb = QtWidgets.QVBoxLayout(); lb.addWidget(QtWidgets.QLabel("Misure impulsi:")); lb.addWidget(self.tbl)
            lg = QtWidgets.QVBoxLayout(); lg.addWidget(QtWidgets.QLabel("Log decodifiche:")); lg.addWidget(self.log)
            bottom.addLayout(lb, 1); bottom.addLayout(lg, 1)

            lay = QtWidgets.QVBoxLayout(self)
            lay.addLayout(r1); lay.addLayout(r2); lay.addWidget(self.plot, 3); lay.addLayout(bottom, 2)
            self._scale()

        def set_engine(self, e):
            self.engine = e; self._thr(); self._trig(); self._xchg()
        def _thr(self):
            if self.engine:
                self.engine.k_modes = float(self.kmodes.value()); self.engine.k_modeac = float(self.kac.value())
        def _trig(self, *_):
            self.arm.setEnabled(self.mode.currentText() == "Single")
            self.level.setEnabled(not self.auto.isChecked())
            if not self.engine: return
            e = self.engine
            e.trig_mode = "single" if self.mode.currentText() == "Single" else "normal"
            e.trig_auto = self.auto.isChecked(); e.trig_level = float(self.level.value())
            e.trig_slope = "rising" if self.slope.currentText() == "Salita" else "falling"
            e.interp = int(self.interp.currentText().replace("x", ""))
            kf = self.kind.currentText()
            e.kind_filter = "S" if "Solo Mode S" in kf else ("AC" if "A/C" in kf else "all")
        def _do_arm(self):
            if self.engine: self.engine.arm()
        def _xchg(self, *_):
            if self.engine:
                self.engine.trig_pretrig_us = max(0.0, -float(self.x0.value()))
                self.engine.trig_window_us = float(self.xsp.value())
            self._scale()
        def _scale(self):
            self.plot.setYRange(self.ymin.value(), self.ymax.value())
            self.plot.setXRange(self.x0.value(), self.x0.value() + self.xsp.value())
            self.title.setPos(self.x0.value(), self.ymax.value())
        def _fit_once(self):
            if self.last is None: return
            t, env, _ = self.last
            self.ymin.setValue(0); self.ymax.setValue(float(env.max()) * 1.15 + 1)

        def on_frames(self, frames):
            if not frames: return
            t, env, info = frames[-1]
            self.last = (t, env, info)
            self.curve.setData(t, env)
            self.levline.setValue(info.get("level", 0))
            self.title.setText(dm.frame_label(info, info.get("kind", "?")) if info.get("kind") in ("S", "AC")
                               else f"Cattura ({len(info.get('pulses', []))} impulsi)")
            # nomi impulsi a video
            pulses = info.get("pulses", [])
            yk = self.ymax.value() * 0.95
            li = 0
            for p in pulses:
                if p.get("name") and li < self.NLAB:
                    ti = self.labels[li]; ti.setText(p["name"])
                    ti.setPos(p["t_center"], min(p["peak"] * 1.05, yk)); ti.setVisible(True); li += 1
            for j in range(li, self.NLAB):
                self.labels[j].setVisible(False)
            # tabella misure
            self.tbl.setRowCount(min(len(pulses), 200))
            for i, p in enumerate(pulses[:200]):
                vals = [p.get("name", ""), f"{p['t_center']:.2f}", f"{p['width_us']:.2f}",
                        f"{p['spacing_us']:.2f}", f"{p['peak']:.0f}"]
                for c, v in enumerate(vals):
                    self.tbl.setItem(i, c, QtWidgets.QTableWidgetItem(v))

        def append_log(self, text):
            if text: self.log.appendPlainText(text)

        def _save(self):
            if self.last is None:
                QtWidgets.QMessageBox.information(self, "Salva", "Nessuna cattura da salvare."); return
            t, env, info = self.last
            default = time.strftime("replica_%Y%m%d_%H%M%S.png")
            path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Salva immagine", default, "PNG (*.png)")
            if not path: return
            try:
                sps = self.engine.fs / 1e6 if self.engine else 8.0
                kind = info.get("kind", "?"); kk = kind if kind in ("S", "AC") else "AC"
                dm.save_frame_image(path, t, env, info, kk, sps)
                QtWidgets.QMessageBox.information(self, "Salva", f"Salvato:\n{path}")
            except Exception as exc:
                QtWidgets.QMessageBox.warning(self, "Errore", str(exc))

    # ----------------------------------------------------------------#
    #  Analizzatore treno impulsi: maschere + marker in tempo reale    #
    # ----------------------------------------------------------------#
    class MaskAnalyzerWidget(QtWidgets.QWidget):
        NPOOL = 24
        def __init__(self):
            super().__init__()
            self.setWindowTitle("XPDR Analyzer - Treno impulsi / maschere")
            self.resize(1100, 720)
            self.engine = None; self.last = None

            self.freeze = QtWidgets.QCheckBox("Congela")
            self.toct = spin(0.01, 1.0, 0.10, 0.01, 2, " us")   # tolleranza tempo
            self.wnom = spin(0.10, 1.0, 0.45, 0.01, 2, " us")   # larghezza nominale
            self.wtol = spin(0.01, 0.5, 0.10, 0.01, 2, " us")   # tolleranza larghezza
            for s in (self.toct, self.wnom, self.wtol):
                s.valueChanged.connect(self._redraw)
            r = QtWidgets.QHBoxLayout()
            for w in (self.freeze, QtWidgets.QLabel("Toll. tempo +/-"), self.toct,
                      QtWidgets.QLabel("Largh. nom."), self.wnom,
                      QtWidgets.QLabel("Toll. largh. +/-"), self.wtol):
                r.addWidget(w)
            r.addStretch()

            self.plot = pg.PlotWidget()
            self.plot.setLabel("bottom", "Tempo", units="us"); self.plot.setLabel("left", "Ampiezza")
            self.plot.showGrid(x=True, y=True, alpha=0.3)
            self.curve = self.plot.plot(pen=pg.mkPen("#19d419", width=1))
            self.scatter = pg.ScatterPlotItem(size=9, pen=pg.mkPen("k")); self.plot.addItem(self.scatter)
            self.title = pg.TextItem(color="#fff", anchor=(0, 0)); self.plot.addItem(self.title)
            self.regions = []; self.glines = []; self.gnames = []
            for _ in range(self.NPOOL):
                reg = pg.LinearRegionItem(movable=False, brush=pg.mkBrush(60, 140, 255, 45))
                reg.setVisible(False); self.plot.addItem(reg); self.regions.append(reg)
                gl = pg.InfiniteLine(angle=90, movable=False, pen=pg.mkPen("#3aa0ff", style=Qt.DotLine))
                gl.setVisible(False); self.plot.addItem(gl); self.glines.append(gl)
                tn = pg.TextItem(color="#3aa0ff", anchor=(0.5, 0.0)); tn.setVisible(False)
                self.plot.addItem(tn); self.gnames.append(tn)

            self.tbl = QtWidgets.QTableWidget(0, 6)
            self.tbl.setHorizontalHeaderLabels(
                ["Nome", "t nom [us]", "t mis [us]", "dt [ns]", "largh [us]", "esito"])
            self.tbl.verticalHeader().setVisible(False)
            self.tbl.setMaximumHeight(240)
            self.metrics = QtWidgets.QTableWidget(0, 3)
            self.metrics.setHorizontalHeaderLabels(["Misura", "Valore", "Note"])
            self.metrics.verticalHeader().setVisible(False)
            self.metrics.setMaximumHeight(240)

            lay = QtWidgets.QVBoxLayout(self)
            lay.addLayout(r); lay.addWidget(self.plot, 1)
            bottom = QtWidgets.QHBoxLayout()
            lt = QtWidgets.QVBoxLayout(); lt.addWidget(QtWidgets.QLabel("Impulsi vs maschera:")); lt.addWidget(self.tbl)
            lm = QtWidgets.QVBoxLayout(); lm.addWidget(QtWidgets.QLabel("Misure treno:")); lm.addWidget(self.metrics)
            bottom.addLayout(lt, 3); bottom.addLayout(lm, 2)
            lay.addLayout(bottom)

        def set_engine(self, e): self.engine = e

        def on_frames(self, frames):
            if self.freeze.isChecked() or not frames:
                return
            self.last = frames[-1]; self._redraw()

        def _grid_for(self, kind):
            if kind == "AC":
                return sorted(dm.ModeACDetector.POS.items(), key=lambda kv: kv[1]), float(self.wnom.value())
            if kind == "S":
                return [("P1", 0.0), ("P2", 1.0), ("P3", 3.5), ("P4", 4.5)], 0.5
            return [], float(self.wnom.value())

        def _redraw(self):
            if self.last is None:
                return
            t, env, info = self.last
            self.curve.setData(t, env)
            kind = info.get("kind", "?"); level = info.get("level", 0.0)
            pulses = dm.measure_pulses_precise(t, env, level)   # massima accuratezza
            grid, wnom = self._grid_for(kind)
            t0 = pulses[0]["center"] if pulses else 0.0
            tol = float(self.toct.value()); wtol = float(self.wtol.value())
            ymax = float(env.max()) if len(env) else 1.0

            # maschere (bande di tolleranza) sulla griglia nominale, ancorate a F1/P1
            for i, reg in enumerate(self.regions):
                if i < len(grid):
                    nm, us = grid[i]; c = t0 + us
                    reg.setRegion((c - tol, c + tol)); reg.setVisible(True)
                    self.glines[i].setPos(c); self.glines[i].setVisible(True)
                    self.gnames[i].setText(nm); self.gnames[i].setPos(c, ymax * 1.02); self.gnames[i].setVisible(True)
                else:
                    reg.setVisible(False); self.glines[i].setVisible(False); self.gnames[i].setVisible(False)

            # marker misurati + esito vs maschera (solo entro lo span della griglia)
            span = grid[-1][1] if grid else (t[-1] - t0 if len(t) else 0.0)
            lo, hi = -2 * tol, span + 2 * tol
            spots = []; rows = []
            for p in pulses:
                rel = p["center"] - t0
                if grid and not (lo <= rel <= hi):
                    continue
                nm, us, dt = "", None, None
                if grid:
                    nm, us = min(grid, key=lambda g: abs(rel - g[1]))
                    dt = (rel - us)
                okt = (dt is not None and abs(dt) <= tol)
                okw = abs(p["width_us"] - wnom) <= wtol
                good = okt and okw
                spots.append({"pos": (p["center"], p["peak"]),
                              "brush": pg.mkBrush(40, 220, 40) if good else pg.mkBrush(230, 60, 60)})
                rows.append((nm, "" if us is None else f"{us:.2f}", f"{rel:.3f}",
                             "" if dt is None else f"{dt * 1000:+.0f}", f"{p['width_us']:.3f}",
                             "OK" if good else "FUORI"))
            self.scatter.setData(spots)

            extra = ""
            if kind == "AC" and len(pulses) >= 2:
                f1f2 = pulses[-1]["center"] - pulses[0]["center"]
                extra = f"   F1->F2 = {f1f2:.3f} us (nom 20.30, dt {(f1f2 - 20.30) * 1000:+.0f} ns)"
            self.title.setText(f"{dm.frame_label(info, kind) if kind in ('S', 'AC') else 'cattura'}"
                               f"   impulsi={len(pulses)}{extra}")
            self.title.setPos(t[0] if len(t) else 0, ymax * 1.06)

            self.tbl.setRowCount(len(rows))
            for ri, vals in enumerate(rows):
                for ci, v in enumerate(vals):
                    it = QtWidgets.QTableWidgetItem(v); self.tbl.setItem(ri, ci, it)

            mrows = dm.pulse_train_metrics(pulses, kind)
            self.metrics.setRowCount(len(mrows))
            for ri, (a, b, c) in enumerate(mrows):
                self.metrics.setItem(ri, 0, QtWidgets.QTableWidgetItem(a))
                self.metrics.setItem(ri, 1, QtWidgets.QTableWidgetItem(b))
                self.metrics.setItem(ri, 2, QtWidgets.QTableWidgetItem(c))

    # ----------------------------------------------------------------#
    #  Finestra Velivoli (riassunto stile ADS-B Exchange)             #
    # ----------------------------------------------------------------#
    class AircraftWindow(QtWidgets.QWidget):
        COLS = ["ICAO", "Volo", "Squawk", "Quota ft", "Vel kt", "Rotta", "V/S",
                "Lat", "Lon", "Sel.alt", "Hdg", "IAS", "BDS", "DF", "Msg", "Eta s"]
        def __init__(self):
            super().__init__()
            self.setWindowTitle("XPDR Analyzer - Velivoli")
            self.resize(1180, 560)
            self.lbl = QtWidgets.QLabel("0 velivoli")
            self.tbl = QtWidgets.QTableWidget(0, len(self.COLS))
            self.tbl.setHorizontalHeaderLabels(self.COLS)
            self.tbl.verticalHeader().setVisible(False)
            self.tbl.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
            self.tbl.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
            self.tbl.setSortingEnabled(False)
            lay = QtWidgets.QVBoxLayout(self); lay.addWidget(self.lbl); lay.addWidget(self.tbl)

        @staticmethod
        def _f(v, fmt="{}"):
            return "" if v is None else fmt.format(v)

        def update_rows(self, rows):
            self.lbl.setText(f"{len(rows)} velivoli decodificati")
            self.tbl.setRowCount(len(rows))
            for i, r in enumerate(rows):
                emerg = r.get("squawk") in ("7500", "7600", "7700")
                stale = r.get("age", 0) > 15
                vals = [r.get("icao", ""), self._f(r.get("cs")), self._f(r.get("squawk")),
                        self._f(r.get("alt")), self._f(r.get("gs"), "{:.0f}"),
                        self._f(r.get("trk"), "{:.0f}"), self._f(r.get("vr")),
                        self._f(r.get("lat"), "{:.4f}"), self._f(r.get("lon"), "{:.4f}"),
                        self._f(r.get("sel_alt")), self._f(r.get("hdg"), "{:.0f}"),
                        self._f(r.get("ias")), self._f(r.get("bds")), self._f(r.get("dfs")),
                        self._f(r.get("n")), f"{r.get('age', 0):.0f}"]
                for c, v in enumerate(vals):
                    it = QtWidgets.QTableWidgetItem(str(v))
                    if emerg and c == 2:
                        it.setForeground(pg.mkColor("#ff4040"))
                    if stale:
                        it.setForeground(pg.mkColor("#888888"))
                    self.tbl.setItem(i, c, it)

    return SpectrumWidget, DecoderWidget, MaskAnalyzerWidget, AircraftWindow