@echo off
setlocal

cd /d "%~dp0"

echo Installing UI build dependencies...
python -m pip install -r requirements.txt
if errorlevel 1 goto :error

echo Building RemoveAIWatermarksUI.exe...
python -m PyInstaller ^
  --noconfirm ^
  --clean ^
  --windowed ^
  --onefile ^
  --name RemoveAIWatermarksUI ^
  --add-data "web;web" ^
  --collect-all webview ^
  app.py
if errorlevel 1 goto :error

echo.
echo Build complete:
echo   dist\RemoveAIWatermarksUI.exe
exit /b 0

:error
echo.
echo Build failed.
exit /b 1
