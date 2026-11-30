@echo off
REM ============================================================================
REM  Avionics Analyzer - build dell'eseguibile Windows (PyInstaller, one-file)
REM  Eseguire da DENTRO la cartella Avio_Suite, in un venv con le dipendenze:
REM     pip install -r requirements.txt pyinstaller
REM  (opzionali, per le funzioni extra del transponder:  pip install pyModeS matplotlib)
REM ============================================================================
pyinstaller --noconfirm --clean --onefile --windowed ^
  --name "Avionics Analyzer" ^
  --icon "assets\icon.ico" ^
  --paths "xpdr" ^
  --add-data "assets;assets" ^
  --add-data "tornado_laboratori_logo.svg;." ^
  --add-data "xpdr\tornado_laboratori_logo.svg;xpdr" ^
  --hidden-import PySide6.QtSvg ^
  --hidden-import sources --hidden-import engine --hidden-import dsp_modes ^
  --hidden-import dsp_spectrum --hidden-import aircraft --hidden-import windows ^
  --hidden-import windows_tx --hidden-import interrogator --hidden-import testset ^
  --hidden-import tx --hidden-import loopback --hidden-import xpanel ^
  --collect-submodules pyqtgraph ^
  app.py
echo.
echo Eseguibile in:  dist\Avionics Analyzer.exe
