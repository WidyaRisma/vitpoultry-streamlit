@echo off
title ViTPoultry Studio - AI Deteksi Kesehatan Unggas
cd /d "%~dp0"
echo ==============================================================
echo    ViTPoultry Studio (Vision Transformer + Flower FL)
echo ==============================================================
echo Memulai server aplikasi di http://127.0.0.1:5000 ...
start http://127.0.0.1:5000
python run_app.py
pause
