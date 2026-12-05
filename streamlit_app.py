"""ViTPoultry Studio v2.0 — Flower Federated Learning & Poultry Health AI.

Cloud-ready Streamlit application deployed at https://vitpoultry-flower.streamlit.app/.
Provides real gradient-descent Federated Learning (FedAvg, FedProx, FedAdam),
Dirichlet Non-IID farm partitioning, Gaussian Differential Privacy tracking,
comprehensive classification metrics, morphological poultry diagnosis with 14x14
patch attention heatmaps, mathematical framework, and 9 architecture diagrams.
"""

from __future__ import annotations

from datetime import datetime
import json
import os
import tempfile

os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "matplotlib"))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st

from fl_engine import (
    FLOWER_AVAILABLE,
    FLOWER_VERSION,
    create_federated_poultry_dataset,
    infer_poultry_image,
    run_federated_experiment,
)
import shutil

import web_app.db as poultry_db
from web_app.db import add_inspection, get_inspections, get_statistics, init_db

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def ensure_writable_db():
    """Ensure SQLite DB path is writable, falling back to temp dir if mounted read-only."""
    target = poultry_db.DB_PATH
    try:
        conn = poultry_db.sqlite3.connect(target, timeout=1.0)
        conn.execute("BEGIN IMMEDIATE;")
        conn.rollback()
        conn.close()
    except Exception:
        temp_db = os.path.join(tempfile.gettempdir(), "vitpoultry_health.db")
        if os.path.exists(target) and not os.path.exists(temp_db):
            try:
                shutil.copy2(target, temp_db)
            except Exception:
                pass
        poultry_db.DB_PATH = temp_db
SAMPLE_DIR = os.path.join(BASE_DIR, "web_app", "static", "sample_images")
DIAGRAMS_DIR = os.path.join(BASE_DIR, "diagrams")

SAMPLE_OPTIONS = {
    "Feses Sehat 1 (Urate Cap Normal)": "sample_healthy_1.jpg",
    "Feses Sehat 2 (Litter Kandang)": "sample_healthy_2.jpg",
    "Koksidiosis (Bercak Darah)": "sample_unhealthy_coccidiosis.jpg",
    "Salmonellosis (Diare Kehijauan)": "sample_unhealthy_salmonella.jpg",
}

DIAGRAM_LABELS = {
    "diagram_1_use_case.png": "1. Use Case Diagram",
    "diagram_2_activity.png": "2. Activity Diagram",
    "diagram_3_state_machine.png": "3. State Machine Diagram",
    "diagram_4_class.png": "4. Class Diagram",
    "diagram_5_object.png": "5. Object Diagram",
    "diagram_6_deployment.png": "6. Deployment Diagram",
    "diagram_7_sequence.png": "7. Sequence Diagram",
    "diagram_8_dfd.png": "8. Data Flow Diagram (DFD)",
    "diagram_9_erd.png": "9. Entity Relationship Diagram (ERD)",
}


def configure_page():
    """Configure Streamlit layout and custom styles."""
    st.set_page_config(
        page_title="ViTPoultry | Flower Federated Learning & Poultry AI",
        page_icon="🌸",
        layout="wide",
    )
    st.markdown(
        """
        <style>
          .main-title {font-size:2.1rem;font-weight:800;letter-spacing:-.03em;margin-bottom:0.15rem}
          div[data-testid="stMetric"] {background:#f8fafc;padding:12px 14px;border-radius:12px;border:1px solid #e2e8f0}
        </style>
        """,
        unsafe_allow_html=True,
    )


def init_state():
    """Initialize session state keys safely."""
    defaults = {
        "single_result": None,
        "benchmark_results": None,
        "trained_weights": None,
        "last_inference": None,
        "dataset_preview": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def render_confusion_matrix_figure(cm_vals: dict):
    """Render a 2x2 Confusion Matrix heatmap using matplotlib."""
    matrix = np.array([[cm_vals["tn"], cm_vals["fp"]], [cm_vals["fn"], cm_vals["tp"]]], dtype=np.int64)
    fig, ax = plt.subplots(figsize=(4.2, 3.4))
    im = ax.imshow(matrix, cmap="Greens")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Pred: Sehat (0)", "Pred: Sakit (1)"])
    ax.set_yticklabels(["Aktual: Sehat (0)", "Aktual: Sakit (1)"])
    ax.set_title("Confusion Matrix Uji Terpusat")

    labels = [["TN", "FP"], ["FN", "TP"]]
    thresh = matrix.max() / 2.0 if matrix.max() > 0 else 1
    for i in range(2):
        for j in range(2):
            color = "white" if matrix[i, j] > thresh else "#0f172a"
            ax.text(j, i, f"{labels[i][j]}\n{matrix[i, j]}", ha="center", va="center", color=color, fontweight="bold")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    return fig


def render_attention_figure(pil_img: Image.Image, heatmap: np.ndarray):
    """Render original poultry dropping image side-by-side with 14x14 ViT patch heatmap."""
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.6))
    resized = pil_img.convert("RGB").resize((224, 224))
    axes[0].imshow(resized)
    axes[0].set_title("Citra Asli (224×224)")
    axes[0].axis("off")

    axes[1].imshow(resized)
    heatmap_up = np.kron(heatmap, np.ones((16, 16)))
    axes[1].imshow(heatmap_up, cmap="jet", alpha=0.45)
    axes[1].set_title("Peta Atensi Patch ViT (14×14 = 196 Token)")
    axes[1].axis("off")
    fig.tight_layout()
    return fig


def render_benchmark_charts(results: dict[str, dict]):
    """Plot comparative Accuracy, F1-Score, Loss, and Client Drift across FL strategies."""
    frames = []
    for strat_name, res in results.items():
        df_s = pd.DataFrame(res["history"])
        frames.append(df_s)
    combined = pd.concat(frames, ignore_index=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Perbandingan Akurasi Global (%)**")
        st.line_chart(combined.pivot(index="Round", columns="Strategi", values="accuracy_pct"))
        st.markdown("**Perbandingan F1-Score (%)**")
        st.line_chart(combined.pivot(index="Round", columns="Strategi", values="f1_pct"))
    with c2:
        st.markdown("**Perbandingan Loss Terpusat (Log-Loss)**")
        st.line_chart(combined.pivot(index="Round", columns="Strategi", values="loss"))
        st.markdown("**Perbandingan Client Drift ||Δw||**")
        st.line_chart(combined.pivot(index="Round", columns="Strategi", values="Client Drift"))

    summary_rows = []
    for strat_name, res in results.items():
        fm = res["final_metrics"]
        summary_rows.append(
            {
                "Strategi": strat_name,
                "Accuracy (%)": fm["accuracy_pct"],
                "Precision (%)": fm["precision_pct"],
                "Recall (%)": fm["recall_pct"],
                "Specificity (%)": fm["specificity_pct"],
                "F1-Score (%)": fm["f1_pct"],
                "ROC-AUC": fm["roc_auc"],
                "Log-Loss": fm["loss"],
                "Client Drift": fm["Client Drift"],
                "Total BW (KB)": round(sum(h["Bandwidth (KB)"] for h in res["history"]), 2),
                "Privacy (ε)": fm["Epsilon (ε)"],
            }
        )
    st.subheader("Tabel Perbandingan Kinerja Akhir Multi-Strategi")
    st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)


def render_overview_tab(dataset: dict, config: dict):
    """Render architecture overview, farm Non-IID distribution, and system specs."""
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Server", "1 Aggregator")
    c2.metric("Klien (Farms)", str(len(dataset["clients"])))
    c3.metric("Strategi Aktif", config["strategy"])
    c4.metric("Distribusi Data", "IID" if config["iid"] else f"Non-IID (α={config['alpha']})")
    c5.metric("Heterogenitas (σ)", f"{dataset['heterogeneity_std']:.3f}")

    left, right = st.columns([1.25, 1])
    with left:
        st.subheader("Distribusi Data Lokal Antar Peternakan Mitra")
        dist_df = pd.DataFrame(
            [
                {
                    "Peternakan": c["name"].split("—")[0].strip(),
                    "Sehat (0)": c["healthy_count"],
                    "Terinfeksi (1)": c["unhealthy_count"],
                }
                for c in dataset["clients"]
            ]
        ).set_index("Peternakan")
        st.bar_chart(dist_df)
    with right:
        st.subheader("Topologi Flower Federated Learning")
        st.code(
            "Peternakan 1 (Blitar) ──┐\n"
            "Peternakan 2 (Bogor)  ──┼──> Flower Server (FedAvg/FedProx/FedAdam)\n"
            "Peternakan N (...)    ──┘        ▲                      │\n"
            "   [Data Mentah Lokal]           └─── Head (6.15 KB) ───┘\n"
            "   + Optional DP (C, σ)               Global Weights w^(t+1)",
            language="text",
        )
        st.markdown(
            """
            - **Flower Hub Acuan:** [@dianyo/vitpoultry](https://flower.ai/apps/dianyo/vitpoultry)
            - **Backbone Vision:** `ViT-Base-16` (86.5M params frozen; head `Linear(768, 2)` = 1,538 params / ~6.15 KB/round)
            - **Dataset Acuan:** `Dianyo/poultry-health` (Healthy vs Coccidiosis/Salmonellosis)
            """
        )


def render_simulation_tab(dataset: dict, config: dict):
    """Render single-strategy FL simulation and multi-strategy benchmark."""
    b1, b2, b3 = st.columns([1.3, 1.5, 0.8])
    run_single = b1.button("🚀 Jalankan Simulasi Tunggal", type="primary", use_container_width=True)
    run_bench = b2.button("⚖️ Benchmark FedAvg vs FedProx vs FedAdam", use_container_width=True)
    reset_btn = b3.button("🔄 Reset", use_container_width=True)

    if reset_btn:
        st.session_state["single_result"] = None
        st.session_state["benchmark_results"] = None
        st.session_state["trained_weights"] = None
        st.rerun()

    if run_single:
        with st.spinner(f"Menjalankan simulasi {config['strategy']} ({config['rounds']} round)..."):
            res = run_federated_experiment(
                dataset=dataset,
                strategy=config["strategy"],
                num_rounds=config["rounds"],
                participation=config["participation"],
                local_epochs=config["local_epochs"],
                lr=config["lr"],
                proximal_mu=config["proximal_mu"],
                dp_enabled=config["dp_enabled"],
                dp_clip=config["dp_clip"],
                dp_noise=config["dp_noise"],
                seed=config["seed"],
            )
            st.session_state["single_result"] = res
            st.session_state["trained_weights"] = res["final_weights"]
            st.success(f"Simulasi {config['strategy']} selesai! Bobot global aktif telah diperbarui untuk tab Deteksi Penyakit.")

    if run_bench:
        with st.spinner("Menjalankan benchmark FedAvg, FedProx, dan FedAdam pada partisi data yang identik..."):
            bench = {}
            for strat in ("FedAvg", "FedProx", "FedAdam"):
                bench[strat] = run_federated_experiment(
                    dataset=dataset,
                    strategy=strat,
                    num_rounds=config["rounds"],
                    participation=config["participation"],
                    local_epochs=config["local_epochs"],
                    lr=config["lr"],
                    proximal_mu=config["proximal_mu"],
                    dp_enabled=config["dp_enabled"],
                    dp_clip=config["dp_clip"],
                    dp_noise=config["dp_noise"],
                    seed=config["seed"],
                )
            st.session_state["benchmark_results"] = bench
            best_strat = max(bench, key=lambda s: bench[s]["final_metrics"]["f1_pct"])
            st.session_state["trained_weights"] = bench[best_strat]["final_weights"]
            st.success(f"Benchmark selesai! Strategi dengan F1-Score tertinggi pada konfigurasi ini: **{best_strat}**.")

    if st.session_state["single_result"] is not None:
        res = st.session_state["single_result"]
        df = pd.DataFrame(res["history"])
        fm = res["final_metrics"]
        prev = df.iloc[-2] if len(df) > 1 else df.iloc[0]

        st.subheader(f"Hasil Evaluasi Global — Strategi {res['strategy']}")
        m1, m2, m3, m4, m5, m6 = st.columns(6)
        m1.metric("Accuracy", f"{fm['accuracy_pct']}%", delta=f"{fm['accuracy_pct'] - prev['accuracy_pct']:+.2f}%" if len(df) > 1 else None)
        m2.metric("F1-Score", f"{fm['f1_pct']}%", delta=f"{fm['f1_pct'] - prev['f1_pct']:+.2f}%" if len(df) > 1 else None)
        m3.metric("ROC-AUC", f"{fm['roc_auc']:.4f}")
        m4.metric("Log-Loss", f"{fm['loss']:.4f}", delta=f"{fm['loss'] - prev['loss']:+.4f}" if len(df) > 1 else None, delta_color="inverse")
        m5.metric("Precision / Recall", f"{fm['precision_pct']}% / {fm['recall_pct']}%")
        m6.metric("Privacy (ε)", str(fm["Epsilon (ε)"]))

        c_left, c_mid, c_right = st.columns([1.2, 1.2, 1.0])
        with c_left:
            st.markdown("**Kurva Accuracy & F1-Score per Round**")
            st.line_chart(df.set_index("Round")[["accuracy_pct", "f1_pct"]])
        with c_mid:
            st.markdown("**Kurva Log-Loss & Client Drift per Round**")
            st.line_chart(df.set_index("Round")[["loss", "Client Drift"]])
        with c_right:
            st.pyplot(render_confusion_matrix_figure(fm))

        st.dataframe(df, use_container_width=True, hide_index=True)

    if st.session_state["benchmark_results"] is not None:
        st.divider()
        st.subheader("Benchmark Komparatif: FedAvg vs FedProx vs FedAdam")
        render_benchmark_charts(st.session_state["benchmark_results"])


def render_inference_tab():
    """Render poultry fecal diagnosis and 14x14 patch attention visualizer."""
    st.subheader("Deteksi Penyakit Unggas (Bobot FL Terlatih + Analisis Morfologi Feses)")
    col_src, col_ctrl = st.columns([1.25, 1.0])

    selected_img = None
    source_name = ""
    with col_src:
        method = st.radio("Sumber Citra Feses", ["Pilih Sampel Bawaan", "Upload Foto Sendiri"], horizontal=True)
        if method == "Pilih Sampel Bawaan":
            choice = st.selectbox("Pilih Contoh Sampel Uji", list(SAMPLE_OPTIONS.keys()))
            sample_path = os.path.join(SAMPLE_DIR, SAMPLE_OPTIONS[choice])
            if os.path.exists(sample_path):
                selected_img = Image.open(sample_path).convert("RGB")
                source_name = SAMPLE_OPTIONS[choice]
                st.image(selected_img, caption=choice, width=260)
            else:
                st.warning(f"Sampel tidak ditemukan di `{sample_path}`.")
        else:
            up = st.file_uploader("Upload foto kotoran unggas (JPG/PNG)", type=["jpg", "jpeg", "png"])
            if up is not None:
                selected_img = Image.open(up).convert("RGB")
                source_name = up.name
                st.image(selected_img, caption=up.name, width=260)

    with col_ctrl:
        farm_block = st.text_input("Lokasi Kandang", value="Kandang A (Broiler Blitar)")
        notes = st.text_area("Catatan Lapangan", placeholder="Misal: Pemeriksaan rutin pagi hari")
        run_inf = st.button("🔍 Analisis Citra Unggas", type="primary", disabled=selected_img is None)

    if run_inf and selected_img is not None:
        res = infer_poultry_image(selected_img, st.session_state["trained_weights"])
        add_inspection(
            {
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "farm_block": farm_block,
                "sample_source": source_name,
                "prediction": res["prediction"],
                "confidence": res["confidence"],
                "diagnosis": res["diagnosis"],
                "severity": res["severity"],
                "symptom": res["symptom"],
                "recommendations": " | ".join(res["recommendations"]),
                "image_filename": source_name,
                "notes": notes,
            }
        )
        st.session_state["last_inference"] = (selected_img, res)

    if st.session_state["last_inference"] is not None:
        inf_img, res = st.session_state["last_inference"]
        st.divider()
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Status Prediksi", res["prediction"])
        k2.metric("Confidence", f"{res['confidence']}%")
        k3.metric("Tingkat Keparahan", res["severity"])
        k4.metric("Sumber Bobot", "FL Trained" if "FL" in res["model_source"] else "Default")

        if res["is_unhealthy"]:
            st.error(f"**Diagnosis:** {res['diagnosis']} — {res['symptom']}")
        else:
            st.success(f"**Diagnosis:** {res['diagnosis']} — {res['symptom']}")

        c_fig, c_morph = st.columns([1.4, 1.0])
        with c_fig:
            st.pyplot(render_attention_figure(inf_img, res["heatmap"]))
        with c_morph:
            st.markdown("**Penanda Morfologi Feses Terukur:**")
            morph_df = pd.DataFrame(
                [
                    {"Indikator": "Rasio Hemoragik (Darah)", "Nilai": f"{res['morph']['blood_ratio'] * 100:.2f}%"},
                    {"Indikator": "Rasio Empedu (Diare Hijau-Kuning)", "Nilai": f"{res['morph']['bile_ratio'] * 100:.2f}%"},
                    {"Indikator": "Rasio Tudung Asam Urat (Normal)", "Nilai": f"{res['morph']['urate_ratio'] * 100:.2f}%"},
                    {"Indikator": "Rasio Massa Feses Padat", "Nilai": f"{res['morph']['firm_core_ratio'] * 100:.2f}%"},
                ]
            )
            st.dataframe(morph_df, use_container_width=True, hide_index=True)
            st.markdown("**Rekomendasi Tindakan Veteriner:**")
            for rec in res["recommendations"]:
                st.markdown(f"- {rec}")

    st.divider()
    stats = get_statistics()
    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Total Inspeksi", stats["total_inspections"])
    s2.metric("Sehat", stats["healthy_count"])
    s3.metric("Terinfeksi", stats["unhealthy_count"])
    s4.metric("Tingkat Kesehatan", f"{stats['health_rate_pct']}%")
    hist_rows = get_inspections(25)
    if hist_rows:
        st.dataframe(
            pd.DataFrame(hist_rows)[["timestamp", "farm_block", "sample_source", "prediction", "confidence", "diagnosis", "severity"]],
            use_container_width=True,
            hide_index=True,
        )


def render_framework_and_logs_tab():
    """Render mathematical formulations, 9 architecture diagrams, and exportable client logs."""
    st.subheader("Kerangka Matematis Sistem ViTPoultry-FL")
    st.markdown("**1. Objektif Global Federated Learning & Agregasi FedAvg:**")
    st.latex(r"\min_{w \in \mathbb{R}^d} F(w) = \sum_{k=1}^{K} \frac{n_k}{N} F_k(w), \quad w^{(t+1)} = \sum_{k \in S_t} \frac{n_k}{\sum_{j \in S_t} n_j} w_k^{(t)}")
    st.markdown("**2. Regularisasi Proksimal FedProx untuk Heterogenitas Non-IID ($\text{Dir}(\\alpha)$):**")
    st.latex(r"\min_{w_k} h_k(w_k; w^{(t)}) = F_k(w_k) + \frac{\mu}{2}\|w_k - w^{(t)}\|_2^2")
    st.markdown("**3. Server-Side Adaptive Momentum (FedAdam) & Privasi Diferensial (Gaussian DP):**")
    st.latex(r"\widetilde{\Delta}_k^{(t)} = \Delta_k^{(t)} \cdot \min\left(1, \frac{C}{\|\Delta_k^{(t)}\|_2}\right) + \mathcal{N}\!\left(0, \sigma_{\mathrm{DP}}^2 C^2 I\right)")

    st.divider()
    st.subheader("9 Diagram Arsitektur & Rekayasa Sistem")
    available = [f for f in DIAGRAM_LABELS if os.path.exists(os.path.join(DIAGRAMS_DIR, f))]
    if available:
        chosen = st.selectbox("Pilih Diagram Sistem", available, format_func=lambda x: DIAGRAM_LABELS[x])
        st.image(os.path.join(DIAGRAMS_DIR, chosen), caption=DIAGRAM_LABELS[chosen], use_container_width=True)
    else:
        st.info("Folder `diagrams/` tidak ditemukan.")

    st.divider()
    st.subheader("Log Aktivitas Klien & Ekspor Data Evaluasi")
    all_logs = []
    if st.session_state["single_result"] is not None:
        all_logs.extend(st.session_state["single_result"]["client_logs"])
    if st.session_state["benchmark_results"] is not None:
        for res in st.session_state["benchmark_results"].values():
            all_logs.extend(res["client_logs"])

    if all_logs:
        log_df = pd.DataFrame(all_logs)
        st.dataframe(log_df, use_container_width=True, hide_index=True)
        d1, d2 = st.columns(2)
        d1.download_button(
            "⬇️ Unduh Log Klien (CSV)",
            data=log_df.to_csv(index=False).encode("utf-8-sig"),
            file_name="vitpoultry_fl_client_logs.csv",
            mime="text/csv",
            use_container_width=True,
        )
        export_payload = {
            "single_result": st.session_state["single_result"]["history"] if st.session_state["single_result"] else None,
            "benchmark_summary": {
                k: v["final_metrics"] for k, v in st.session_state["benchmark_results"].items()
            }
            if st.session_state["benchmark_results"]
            else None,
        }
        d2.download_button(
            "⬇️ Unduh Ringkasan Evaluasi (JSON)",
            data=json.dumps(export_payload, indent=2, default=str).encode("utf-8"),
            file_name="vitpoultry_fl_evaluation.json",
            mime="application/json",
            use_container_width=True,
        )
    else:
        st.info("Jalankan simulasi atau benchmark pada tab Simulasi FL untuk menghasilkan log yang dapat diunduh.")


def main():
    configure_page()
    ensure_writable_db()
    init_db()
    init_state()

    st.markdown('<div class="main-title">🌸 ViTPoultry Studio v2.0</div>', unsafe_allow_html=True)
    st.caption("Privacy-Preserving Federated Learning (Flower) • Vision Transformer Morphological AI • Poultry Health")

    with st.sidebar:
        st.header("⚙️ Parameter Federated Learning")
        strategy = st.selectbox("Strategi Agregasi", ["FedAvg", "FedProx", "FedAdam"], index=1)
        rounds = st.slider("Jumlah Round Federasi (T)", 3, 25, 10)
        num_clients = st.slider("Jumlah Peternakan Mitra (K)", 2, 10, 5)
        participation = st.slider("Fraksi Partisipasi Klien (q)", 0.4, 1.0, 1.0, 0.1)
        local_epochs = st.slider("Local Epochs per Round (E)", 1, 10, 3)
        lr = st.select_slider("Learning Rate Lokal (η)", options=[0.02, 0.05, 0.1, 0.15, 0.25, 0.4], value=0.15)
        proximal_mu = st.slider("Koefisien Proksimal FedProx (μ)", 0.01, 0.5, 0.1, 0.01)

        st.subheader("📊 Heterogenitas Data")
        iid = st.checkbox("Gunakan Partisi IID", value=False)
        alpha = st.slider("Dirichlet Non-IID (α)", 0.1, 5.0, 0.4, 0.1, disabled=iid)
        samples_per_client = st.slider("Sampel per Klien", 40, 150, 80, 10)

        st.subheader("🔒 Differential Privacy (DP)")
        dp_enabled = st.checkbox("Aktifkan Gaussian DP", value=False)
        dp_clip = st.slider("Clipping Norm (C)", 0.5, 3.0, 1.0, 0.25, disabled=not dp_enabled)
        dp_noise = st.slider("Noise Multiplier (σ)", 0.10, 2.00, 0.60, 0.10, disabled=not dp_enabled)
        seed = st.number_input("Seed Reproduktibilitas", min_value=1, max_value=99999, value=42)

        st.divider()
        st.caption(f"Flower Engine: {'aktif · ' + str(FLOWER_VERSION) if FLOWER_AVAILABLE else 'NumPy fallback'}")

    config = {
        "strategy": strategy,
        "rounds": rounds,
        "num_clients": num_clients,
        "participation": participation,
        "local_epochs": local_epochs,
        "lr": float(lr),
        "proximal_mu": float(proximal_mu),
        "iid": iid,
        "alpha": float(alpha),
        "dp_enabled": dp_enabled,
        "dp_clip": float(dp_clip),
        "dp_noise": float(dp_noise),
        "seed": int(seed),
    }

    dataset = create_federated_poultry_dataset(
        num_clients=num_clients,
        alpha_dirichlet=float(alpha),
        samples_per_client=samples_per_client,
        iid=iid,
        seed=int(seed),
    )

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "🏠 Ringkasan & Partisi Data",
            "🌐 Simulasi & Benchmark FL",
            "🩺 Deteksi Penyakit & Heatmap",
            "📐 Matematika, 9 Diagram & Log",
        ]
    )
    with tab1:
        render_overview_tab(dataset, config)
    with tab2:
        render_simulation_tab(dataset, config)
    with tab3:
        render_inference_tab()
    with tab4:
        render_framework_and_logs_tab()

    st.divider()
    st.caption(f"ViTPoultry Studio v2.0 • Flower FL + Streamlit • {datetime.now().strftime('%d-%m-%Y %H:%M')}")


if __name__ == "__main__":
    main()
