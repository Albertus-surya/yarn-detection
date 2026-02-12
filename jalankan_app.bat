@echo off
setlocal

REM === PINDAH KE FOLDER PROJECT ===
cd /d "C:\Users\ASUS\OneDrive\Desktop\deteksi_benang\yarn-detection"

echo ===========================================
echo    SETUP ^& RUN PROJECT (AUTO-EXIT MODE)
echo ===========================================
echo Folder Aktif: %cd%
echo.

REM ================================
REM 1. Membuat virtual environment
REM ================================
if not exist .venv (
    echo [INFO] Membuat virtual environment baru...
    python -m venv .venv
)

REM ================================
REM 2. Masuk ke virtual environment
REM ================================
echo [INFO] Mengaktifkan virtual environment...
call .venv\Scripts\activate
if errorlevel 1 (
    echo [ERROR] Gagal aktivasi venv!
    pause
    exit /b
)

REM ================================
REM 3. SMART INSTALL DEPENDENCIES
REM ================================
set "REQ_FILE=requirements.txt"
set "BAK_FILE=.venv\requirements.bak"
set "NEED_INSTALL=0"

if not exist %REQ_FILE% goto SKIP_INSTALL

if not exist "%BAK_FILE%" (
    set "NEED_INSTALL=1"
) else (
    fc /b "%REQ_FILE%" "%BAK_FILE%" >nul
    if errorlevel 1 set "NEED_INSTALL=1"
)

if "%NEED_INSTALL%"=="1" (
    echo [INFO] Menginstall library...
    python -m pip install --upgrade pip
    pip install -r %REQ_FILE%
    if errorlevel 1 (
        echo [ERROR] Gagal instalasi!
        pause
        exit /b
    )
    copy /y "%REQ_FILE%" "%BAK_FILE%" >nul
)

:SKIP_INSTALL

REM ================================
REM 4. Cek ^& Train Model
REM ================================
if not exist models mkdir models
if not exist models\rf_yarn_model_v2.pkl (
    echo [INFO] Training model...
    python train_model_rf.py
)

REM ================================
REM 5. Jalankan Aplikasi (MODIFIKASI AUTO-EXIT)
REM ================================
echo.
echo [INFO] Memulai Aplikasi Streamlit...
echo [TIPS] TUTUP JENDELA CMD INI UNTUK MATI TOTAL.
echo.

REM Menggunakan perintah START /WAIT agar script menunggu Streamlit selesai
REM Tanpa interaksi Y/N saat diclose/Ctrl+C
start /b /wait "" python -m streamlit run app_rf.py

REM --- CLEANUP OTOMATIS ---
REM Bagian ini akan membunuh sisa proses python yang nyangkut di background
echo [INFO] Mematikan sisa proses...
taskkill /f /im python.exe /t >nul 2>&1

echo [OK] Selesai.
exit