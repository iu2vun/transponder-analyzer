#!/usr/bin/env python3
"""
app.py — Tornado Laboratori · Avionics Suite.

Fonde in un'unica applicazione a schede gli analizzatori/generatori dedicati:

    ILS   · Localizer/Glideslope (90/150 Hz, DDM/SDM)        108–335 MHz
    VOR   · radial/bearing (30 Hz var + 9960 ref FM)         108–118 MHz   [NUOVO]
    MLS   · Microwave Landing System (TRSB, AZ/EL/...)       5031–5091 MHz
    XPDR  · transponder Mode A/C e Mode S / ADS-B (tutti i DF)  1030/1090 MHz

Ogni strumento e' autonomo (sorgente SDR, Start/Stop e generatore propri). C'e'
una sola radio fisica: avvia un solo strumento alla volta. ILS/VOR/MLS usano
pyadi-iio/UHD/Simulato a 1 MSPS; il transponder gira a 2.4–20 Msps.

Avvio:  python app.py
"""
import os
import sys

if getattr(sys, "frozen", False):
    BASE = getattr(sys, "_MEIPASS", os.path.dirname(sys.executable))
else:
    BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)                          # per il package 'instruments'
sys.path.insert(0, os.path.join(BASE, "xpdr"))    # per gli import "a nome" del transponder

from PySide6.QtWidgets import QApplication, QMainWindow, QTabWidget, QLabel
from PySide6.QtCore import Qt
from PySide6.QtGui import QIcon

ICON_PATH = os.path.join(BASE, "assets", "icon.png")
ICON_ICO = os.path.join(BASE, "assets", "icon.ico")


def app_icon():
    """Icona del software: il fulmine del logo Tornado Laboratori."""
    for path in (ICON_PATH, ICON_ICO):
        if os.path.exists(path):
            ic = QIcon(path)
            if not ic.isNull():
                return ic
    return QIcon()

from instruments.ils.gui import MainWindow as ILSWindow
from instruments.vor.gui import MainWindow as VORWindow
from instruments.mls.gui import MainWindow as MLSWindow

APP_TITLE = "Avionics Analyzer \u2014 Tornado Laboratori"


def _make_splash():
    """Splash con il logo Tornado Laboratori (SVG) e il nome del software."""
    from PySide6.QtWidgets import QSplashScreen
    from PySide6.QtGui import QPixmap, QPainter, QColor, QFont
    from PySide6.QtCore import Qt, QRectF

    svgp = os.path.join(BASE, "tornado_laboratori_logo.svg")
    W, H = 760, 520
    pix = QPixmap(W, H); pix.fill(QColor("#ffffff"))
    p = QPainter(pix)
    try:
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    except Exception:
        pass
    rect = QRectF(60, 40, W - 120, H - 160)
    drew = False
    if os.path.exists(svgp):
        try:
            from PySide6.QtSvg import QSvgRenderer
            r = QSvgRenderer(svgp); ds = r.defaultSize()
            if ds.width() > 0 and ds.height() > 0:
                ar = ds.width() / ds.height()
                w = rect.width(); h = w / ar
                if h > rect.height():
                    h = rect.height(); w = h * ar
                tr = QRectF(rect.center().x() - w / 2, rect.center().y() - h / 2, w, h)
                r.render(p, tr); drew = True
        except Exception:
            drew = False
    if not drew:
        p.setPen(QColor("#888888")); p.setFont(QFont("", 12))
        p.drawText(rect, Qt.AlignCenter, "TORNADO LABORATORI")
    p.setPen(QColor("#111111")); f = QFont(); f.setPointSize(24); f.setBold(True); p.setFont(f)
    p.drawText(QRectF(0, H - 104, W, 46), Qt.AlignHCenter | Qt.AlignVCenter, "Avionics Analyzer")
    p.setPen(QColor("#888888")); f2 = QFont(); f2.setPointSize(10); p.setFont(f2)
    p.drawText(QRectF(0, H - 60, W, 24), Qt.AlignHCenter | Qt.AlignVCenter,
               "ILS · VOR · MLS · Transponder A/C · S / ADS-B")
    p.end()
    sp = QSplashScreen(pix)
    sp.showMessage("Avvio\u2026", Qt.AlignBottom | Qt.AlignHCenter, QColor("#444"))
    return sp


class Suite(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(APP_TITLE)
        self.setWindowIcon(app_icon())
        self.resize(1380, 920)
        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(True)
        self.setCentralWidget(self.tabs)

        self.ils = ILSWindow()
        self.vor = VORWindow()
        self.mls = MLSWindow()
        self.tabs.addTab(self.ils, "ILS")
        self.tabs.addTab(self.vor, "VOR")
        self.tabs.addTab(self.mls, "MLS")

        # il transponder e' un'app separata: caricamento pigro alla prima apertura
        self.xpdr = None
        self._xpdr_index = self.tabs.addTab(QLabel(
            "Caricamento transponder alla selezione della scheda\u2026"),
            "Transponder A/C \u00b7 S / ADS-B")
        self.tabs.currentChanged.connect(self._on_tab)

        self.statusBar().showMessage(
            "Pronto · una sola radio fisica: avvia un solo strumento alla volta.")

    def _on_tab(self, idx):
        if idx == self._xpdr_index and self.xpdr is None:
            try:
                from xpanel import build_xpdr_widget
                self.xpdr = build_xpdr_widget()
                self.tabs.removeTab(self._xpdr_index)
                self._xpdr_index = self.tabs.insertTab(
                    idx, self.xpdr, "Transponder A/C \u00b7 S / ADS-B")
                self.tabs.setCurrentIndex(self._xpdr_index)
            except Exception as exc:
                self.statusBar().showMessage(f"Transponder non disponibile: {exc}")

    def closeEvent(self, ev):
        for w in (self.ils, self.vor, self.mls):
            try:
                w.disconnect_sdr()
            except Exception:
                pass
        if self.xpdr is not None:
            try:
                self.xpdr.shutdown()
            except Exception:
                pass
        ev.accept()


def main():
    from PySide6.QtCore import QTimer
    app = QApplication(sys.argv)
    app.setApplicationName("Avionics Analyzer")
    app.setWindowIcon(app_icon())

    splash = _make_splash()
    splash.show()
    app.processEvents()

    win = Suite()                       # costruzione (istanzia ILS/VOR/MLS)
    QTimer.singleShot(1500, lambda: (win.show(), splash.finish(win)))
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
