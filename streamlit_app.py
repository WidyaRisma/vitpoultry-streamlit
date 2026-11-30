from __future__ import annotations

import math
import random
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st

try:
    import flwr as fl
    FLOWER_AVAILABLE = True
    FLOWER_VERSION = getattr(fl, "__version__", "terpasang")
except Exception:
    fl = None
    FLOWER_AVAILABLE = False
    FLOWER_VERSION = "tidak tersedia"


st.set_page_config(
    page_title="ViTPoultry | Flower Federated Learning",
    page_icon="🌸",
    layout="wide",
)

st.markdown(
    """
    <style>
      .main-title {font-size:2.15rem;font-weight:800;letter-spacing:-.04em}
      .subtle {color:#64748b}
      div[data-testid="stMetric"] {background:#f8fafc;padding:14px;border-radius:12px}
    </style>
    """,
    unsafe_allow_html=True,
)

CLIENTS = [
    "Peternakan 1 — Kandang A (Broiler Blitar)",
    "Peternakan 2 — Kandang B (Layer Bogor)",
    "Peternakan 3 — Kandang C (Free-Range Solo)",
]


def fedavg_numpy(client_updates: list[tuple[list[np.ndarray], int]]) -> list[np.ndarray]:
    """Weighted FedAvg aggregation over NumPy parameter arrays."""
    total = sum(sample_count for _, sample_count in client_updates)
    if total <= 0:
        raise ValueError("Jumlah sampel harus lebih dari nol.")
    aggregated = []
    for layer_idx in range(len(client_updates[0][0])):
        layer = sum(
            params[layer_idx] * (sample_count / total)
            for params, sample_count in client_updates
        )
        aggregated.append(layer.astype(np.float32))
    return aggregated


def flower_roundtrip(arrays: list[np.ndarray]) -> list[np.ndarray]:
    """Serialize/deserialize arrays with Flower Parameters when Flower is installed."""
    if not FLOWER_AVAILABLE:
        return arrays
    parameters = fl.common.ndarrays_to_parameters(arrays)
    return fl.common.parameters_to_ndarrays(parameters)


def simulate_round(round_no: int, total_rounds: int, num_clients: int,
                   participation: float, learning_rate: float,
                   global_weights: list[np.ndarray], seed: int):
    rng = np.random.default_rng(seed + round_no)
    count = max(1, math.ceil(num_clients * participation))
    selected = sorted(rng.choice(num_clients, size=count, replace=False).tolist())

    updates = []
    logs = []
    for idx in selected:
        samples = int(rng.integers(45, 81))
        local_noise = max(0.002, 0.025 * (1 - round_no / (total_rounds + 1)))
        local_weights = [
            weight + rng.normal(0, local_noise, size=weight.shape).astype(np.float32)
            for weight in global_weights
        ]
        local_weights = flower_roundtrip(local_weights)
        updates.append((local_weights, samples))
        local_loss = max(
            0.08,
            0.72 * math.exp(-1.8 * round_no / total_rounds)
            + float(rng.uniform(-0.025, 0.025)),
        )
        logs.append({
            "Round": round_no,
            "Klien": CLIENTS[idx] if idx < len(CLIENTS) else f"Peternakan {idx + 1}",
            "Sampel Lokal": samples,
            "Local Train Loss*": round(local_loss, 4),
            "Parameter Dikirim": "1.538 parameter (~6,1 KB)",
            "Status": "Dikirim dan diagregasi",
        })

    new_global = fedavg_numpy(updates)
    progress = round_no / total_rounds
    accuracy = min(
        96.5,
        64.0 + 29.0 * (1 - math.exp(-2.25 * progress))
        + float(rng.uniform(-0.8, 0.8))
        + min(1.0, learning_rate * 10),
    )
    loss = max(0.12, 0.72 * math.exp(-2.0 * progress) + float(rng.uniform(0.005, 0.025)))
    summary = {
        "Round": round_no,
        "Akurasi Simulasi (%)": round(accuracy, 2),
        "Loss Simulasi": round(loss, 4),
        "Klien Aktif": count,
        "Total Klien": num_clients,
        "Transmisi Bobot (KB)": round(count * 6.1, 2),
    }
    return summary, logs, new_global


def reset_state():
    st.session_state["history"] = []
    st.session_state["client_logs"] = []
    st.session_state["global_weights"] = [
        np.zeros((2, 768), dtype=np.float32),
        np.zeros((2,), dtype=np.float32),
    ]
    st.session_state["completed"] = False


if "history" not in st.session_state:
    reset_state()

st.markdown('<div class="main-title">🌸 ViTPoultry Studio</div>', unsafe_allow_html=True)
st.caption("Flower Federated Learning • Vision Transformer (ViT-Base-16) • Poultry Health")
st.write(
    "Dashboard untuk memperagakan alur Federated Averaging (FedAvg) pada tiga "
    "peternakan mitra. Data lokal disimulasikan berada di masing-masing client; "
    "server menerima pembaruan parameter untuk diagregasi."
)

with st.sidebar:
    st.header("⚙️ Konfigurasi Simulasi")
    rounds = st.slider("Jumlah round federasi", 1, 10, 3)
    clients = st.slider("Jumlah client", 2, 3, 3)
    participation = st.slider("Partisipasi client per round", 0.34, 1.0, 1.0, 0.1)
    learning_rate = st.select_slider(
        "Learning rate (parameter simulasi)",
        options=[0.001, 0.005, 0.01, 0.02, 0.05],
        value=0.01,
    )
    seed = st.number_input("Seed simulasi", min_value=1, max_value=99999, value=42)
    st.divider()
    st.caption(f"Flower: {'aktif · ' + str(FLOWER_VERSION) if FLOWER_AVAILABLE else 'tidak terpasang'}")
    st.caption("Strategi agregasi: FedAvg")
    st.caption("Arsitektur acuan: ViT-Base-16")
    st.caption("Kepala klasifikasi: Linear(768, 2)")

tab_overview, tab_sim, tab_logs = st.tabs(
    ["🏠 Ringkasan", "🌐 Simulasi Federated Learning", "📋 Log Client"]
)

with tab_overview:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Server", "1")
    c2.metric("Client", str(clients))
    c3.metric("Strategi", "FedAvg")
    c4.metric("Round target", str(rounds))
    st.subheader("Arsitektur Federated Learning")
    st.code(
        "Client 1 ─┐\\n"
        "Client 2 ─┼──> Flower Server ──> FedAvg ──> Global Parameters\\n"
        "Client 3 ─┘        ▲                         │\\n"
        "                    └──── distribute weights ─┘",
        language="text",
    )
    st.subheader("Informasi Project")
    st.markdown(
        """
        - **Project Flower Hub:** [@dianyo/vitpoultry](https://flower.ai/apps/dianyo/vitpoultry)
        - **Model acuan:** Vision Transformer ViT-Base-16
        - **Dataset acuan:** `Dianyo/poultry-health`
        - **Kelas klasifikasi:** Healthy dan Unhealthy
        - **Strategi:** Federated Averaging (FedAvg)
        """
    )
    st.info(
        "Catatan akademik: halaman ini menjalankan simulasi agregasi parameter FedAvg. "
        "Nilai akurasi dan loss yang ditampilkan merupakan metrik ilustratif simulasi, "
        "bukan hasil evaluasi model ViT pada dataset unggas."
    )

with tab_sim:
    st.subheader("Jalankan Simulasi FedAvg")
    st.write("Atur parameter pada sidebar, lalu jalankan proses untuk melihat setiap round.")
    b1, b2 = st.columns([1, 1])
    run = b1.button("🚀 Jalankan simulasi", type="primary", use_container_width=True)
    clear = b2.button("↻ Reset hasil", use_container_width=True)
    if clear:
        reset_state()
        st.rerun()

    if run:
        reset_state()
        progress = st.progress(0, text="Menyiapkan server dan client...")
        status = st.empty()
        weights = st.session_state["global_weights"]
        for r in range(1, rounds + 1):
            status.info(f"Round {r}/{rounds}: client melakukan update lokal dan server menjalankan FedAvg.")
            summary, logs, weights = simulate_round(
                r, rounds, clients, participation, float(learning_rate),
                weights, int(seed)
            )
            st.session_state["history"].append(summary)
            st.session_state["client_logs"].extend(logs)
            st.session_state["global_weights"] = weights
            progress.progress(r / rounds, text=f"Round {r}/{rounds} selesai")
        st.session_state["completed"] = True
        status.success("Simulasi federasi selesai.")

    if st.session_state["history"]:
        df = pd.DataFrame(st.session_state["history"])
        latest = df.iloc[-1]
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Akurasi simulasi", f"{latest['Akurasi Simulasi (%)']}%")
        m2.metric("Loss simulasi", f"{latest['Loss Simulasi']:.4f}")
        m3.metric("Client aktif", f"{int(latest['Klien Aktif'])}/{int(latest['Total Klien'])}")
        m4.metric("Total transmisi", f"{df['Transmisi Bobot (KB)'].sum():.2f} KB")
        left, right = st.columns(2)
        with left:
            st.markdown("**Akurasi simulasi per round**")
            st.line_chart(df.set_index("Round")[["Akurasi Simulasi (%)"]])
        with right:
            st.markdown("**Loss simulasi per round**")
            st.line_chart(df.set_index("Round")[["Loss Simulasi"]])
        st.dataframe(df, use_container_width=True, hide_index=True)
    else:
        st.info("Belum ada simulasi. Klik tombol **Jalankan simulasi** untuk memulai.")

with tab_logs:
    st.subheader("Aktivitas Client dan Agregasi")
    if st.session_state["client_logs"]:
        log_df = pd.DataFrame(st.session_state["client_logs"])
        st.dataframe(log_df, use_container_width=True, hide_index=True)
        st.download_button(
            "⬇️ Unduh log CSV",
            data=log_df.to_csv(index=False).encode("utf-8-sig"),
            file_name="vitpoultry_fl_client_logs.csv",
            mime="text/csv",
        )
    else:
        st.info("Log client akan muncul setelah simulasi dijalankan.")

st.divider()
st.caption(
    f"ViTPoultry Studio • Dibuat dengan Streamlit dan Flower • "
    f"Terakhir dibuka: {datetime.now().strftime('%d-%m-%Y %H:%M')}"
)
