@echo off
setlocal
title Yarn Detection App Launcher

:: --- KONFIGURASI FILE ---
set "VENV_DIR=venv"
set "REQUIREMENTS=requirements.txt"
set "MODELS_DIR=models"
set "TRAIN_SCRIPT=train_model_rf.py"
set "APP_SCRIPT=app_rf.py"
:: Marker file untuk menandai dependencies sudah terinstall agar tidak install ulang
set "INSTALL_MARKER=%VENV_DIR%\.installed"

echo ===================================================
echo      YARN DETECTION AUTOMATIC LAUNCHER
echo ===================================================

:: 1. CEK PYTHON INSTALLATION
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo [ERROR] Python tidak ditemukan! 
    echo Harap install Python terlebih dahulu dan pastikan "Add to PATH" dicentang.
    pause
    exit /b
)

:: 2. CEK & BUAT VIRTUAL ENVIRONMENT
if exist "%VENV_DIR%\" (
    echo [INFO] Virtual environment '%VENV_DIR%' ditemukan.
) else (
    echo [INFO] Membuat virtual environment baru...
    python -m venv %VENV_DIR%
    if %errorlevel% neq 0 (
        echo [ERROR] Gagal membuat venv.
        pause
        exit /b
    )
)

:: 3. AKTIVASI VENV
echo [INFO] Mengaktifkan virtual environment...
call "%VENV_DIR%\Scripts\activate.bat"

:: 4. INSTALASI REQUIREMENTS (Cek Marker)
if exist "%INSTALL_MARKER%" (
    echo [INFO] Dependencies sudah terinstall (marker found). Skipping installation.
) else (
    echo [INFO] Menginstall dependencies dari %REQUIREMENTS%...
    pip install --upgrade pip
    pip install -r %REQUIREMENTS%
    
    if %errorlevel% equ 0 (
        echo [SUCCESS] Instalasi selesai.
        :: Buat file kosong sebagai penanda
        type nul > "%INSTALL_MARKER%"
    ) else (
        echo [ERROR] Gagal menginstall dependencies. Cek koneksi internet.
        pause
        exit /b
    )
)

:: 5. CEK FOLDER MODELS
if not exist "%MODELS_DIR%" (
    echo [INFO] Folder '%MODELS_DIR%' tidak ada. Membuat folder...
    mkdir "%MODELS_DIR%"
)

:: 6. TRAINING MODEL (Jika folder models kosong)
:: Perintah dir /b /a-d mengecek apakah ada file di folder models
dir /b /a-d "%MODELS_DIR%" >nul 2>&1
if %errorlevel% equ 0 (
    echo [INFO] Model sudah ada di folder '%MODELS_DIR%'. Melewati training.
) else (
    echo [INFO] Folder models kosong atau model belum ada.
    echo [INFO] Menjalankan script training (%TRAIN_SCRIPT%)...
    
    if exist "%TRAIN_SCRIPT%" (
        python %TRAIN_SCRIPT%
        if %errorlevel% neq 0 (
            echo [ERROR] Training gagal. Periksa script training.
            pause
            exit /b
        )
    ) else (
        echo [WARNING] Script training '%TRAIN_SCRIPT%' tidak ditemukan! 
        echo Pastikan file tersebut ada jika Anda ingin melatih model.
    )
)

:: 7. JALANKAN APLIKASI
echo.
echo [START] Menjalankan aplikasi Streamlit...
echo ===================================================
if exist "%APP_SCRIPT%" (
    streamlit run %APP_SCRIPT%
) else (
    echo [ERROR] Script aplikasi '%APP_SCRIPT%' tidak ditemukan!
    echo Pastikan nama file aplikasi Anda benar adalah %APP_SCRIPT%.
)

pause
