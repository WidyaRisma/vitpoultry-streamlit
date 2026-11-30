@echo off
title ViTPoultry - Cluster Manager (1 Server & 3 Clients)
cd /d "%~dp0"

echo =====================================================================
echo   🐔 ViTPoultry: Peluncuran 1 Server & 3 Klien dalam 4 Terminal 🐔
echo   Flower Hub: https://flower.ai/apps/dianyo/vitpoultry
echo =====================================================================

echo Memeriksa dataset 3 klien dan server evaluasi...
python dataset_manager.py

echo.
echo [1/4] Menjalankan Server Flower (Port 8080)...
start "Flower SERVER (FedAvg)" cmd /k "title Flower SERVER (FedAvg) && cd /d ""%~dp0"" && python server.py --num-rounds 3 --min-clients 3"

timeout /t 3 /nobreak >nul

echo [2/4] Menjalankan Client 1 (Peternakan Blitar)...
start "Flower CLIENT 1 (Blitar)" cmd /k "title Flower CLIENT 1 (Blitar) && cd /d ""%~dp0"" && python client.py --client-id 1"

timeout /t 1 /nobreak >nul

echo [3/4] Menjalankan Client 2 (Peternakan Bogor)...
start "Flower CLIENT 2 (Bogor)" cmd /k "title Flower CLIENT 2 (Bogor) && cd /d ""%~dp0"" && python client.py --client-id 2"

timeout /t 1 /nobreak >nul

echo [4/4] Menjalankan Client 3 (Peternakan Solo)...
start "Flower CLIENT 3 (Solo)" cmd /k "title Flower CLIENT 3 (Solo) && cd /d ""%~dp0"" && python client.py --client-id 3"

echo.
echo =====================================================================
echo 4 Terminal aktif berhasil diluncurkan:
echo   - 1 Terminal Server Flower (Port 8080)
echo   - 3 Terminal Klien Peternakan (Kandang A, B, dan C)
echo =====================================================================
pause
