"""Master Orchestrator for ViTPoultry (1 Server & 3 Clients).

Launches the Flower Server and 3 Federated Clients concurrently,
streams real-time color-coded/tagged logs, and gracefully terminates on completion.
"""

import argparse
import os
import subprocess
import sys
import threading
import time

# Ensure UTF-8 output handling
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

os.environ["MPLCONFIGDIR"] = os.path.join(os.environ.get("TEMP", "C:/Temp"), "matplotlib")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PYTHON_EXE = sys.executable

CLIENT_INFO = [
    (1, "Peternakan 1 (Kandang A - Broiler Blitar)"),
    (2, "Peternakan 2 (Kandang B - Layer Bogor)"),
    (3, "Peternakan 3 (Kandang C - Free-Range Solo)"),
]


def stream_output(process, prefix):
    """Stream stdout/stderr from a child process with a prefix."""
    try:
        for line in iter(process.stdout.readline, ""):
            if not line:
                break
            clean_line = line.rstrip()
            print(f"{prefix} {clean_line}", flush=True)
    except Exception:
        pass


def main():
    print("=" * 75)
    print(" 🐔 [ViTPoultry] ORKESTRASI FEDERATED LEARNING: 1 SERVER & 3 KLIEN 🐔")
    print("   Berdasarkan Flower Hub: https://flower.ai/apps/dianyo/vitpoultry")
    print("=" * 75)
    print(" Mempersiapkan lingkungan pelatihan:")
    print("   1. Flower FedAvg Central Server (Listening on 127.0.0.1:8080)")
    print("   2. Client 1: Peternakan 1 (Kandang A - Broiler Blitar)")
    print("   3. Client 2: Peternakan 2 (Kandang B - Layer Bogor)")
    print("   4. Client 3: Peternakan 3 (Kandang C - Free-Range Solo)")
    print("=" * 75)

    # 1. Start Server Process
    print("\n[LAUNCHER] Memulai Server Flower...")
    server_cmd = [
        PYTHON_EXE,
        os.path.join(BASE_DIR, "server.py"),
        "--server-address", "127.0.0.1:8080",
        "--num-rounds", "3",
        "--min-clients", "3",
    ]
    server_proc = subprocess.Popen(
        server_cmd,
        cwd=BASE_DIR,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        encoding="utf-8",
        errors="replace",
    )

    threads = []
    t_server = threading.Thread(target=stream_output, args=(server_proc, "[SERVER]"), daemon=True)
    t_server.start()
    threads.append(t_server)

    # Wait for server to bind port
    time.sleep(3)

    # 2. Start 3 Client Processes
    client_procs = []
    for cid, cname in CLIENT_INFO:
        print(f"[LAUNCHER] Memulai Client {cid} ({cname})...")
        client_cmd = [
            PYTHON_EXE,
            os.path.join(BASE_DIR, "client.py"),
            "--client-id", str(cid),
            "--server-address", "127.0.0.1:8080",
            "--epochs", "1",
            "--batch-size", "16",
        ]
        proc = subprocess.Popen(
            client_cmd,
            cwd=BASE_DIR,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            encoding="utf-8",
            errors="replace",
        )
        client_procs.append(proc)
        t_client = threading.Thread(target=stream_output, args=(proc, f"[CLIENT-{cid}]"), daemon=True)
        t_client.start()
        threads.append(t_client)
        time.sleep(1)

    print("\n[LAUNCHER] Semua node (1 Server + 3 Klien) aktif dan saling berkomunikasi via gRPC.")
    print("[LAUNCHER] Tekan CTRL+C kapan saja untuk membatalkan seluruh proses.\n" + "-" * 75)

    try:
        # Wait for the server process to finish
        server_proc.wait()
        print("\n" + "=" * 75)
        print("[LAUNCHER] Server telah menyelesaikan seluruh putaran federasi!")

        # Allow clients up to 5 seconds to gracefully exit
        time.sleep(3)
        for proc in client_procs:
            if proc.poll() is None:
                proc.terminate()

        print("[LAUNCHER] Seluruh proses klien telah selesai.")
        print("Model akhir Vision Transformer tersimpan di 'final_model.pt'.")
        print("=" * 75)
    except KeyboardInterrupt:
        print("\n[LAUNCHER] Menerima sinyal CTRL+C. Menghentikan seluruh proses...")
        server_proc.kill()
        for proc in client_procs:
            proc.kill()
        print("[LAUNCHER] Semua proses telah dihentikan.")


if __name__ == "__main__":
    main()
