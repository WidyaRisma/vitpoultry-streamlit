# ViTPoultry Studio — Deployment ke Streamlit Community Cloud

## File Utama Deployment
Streamlit Community Cloud diarahkan ke file `streamlit_app.py` pada root repository (`https://vitpoultry-flower.streamlit.app/`).

## Fitur & Pembaruan Sistem (v2.0)
1. **Simulasi & Benchmark Federated Learning (`fl_engine.py` + `flwr`):**
   - Mendukung 3 strategi agregasi nyata berbasis optimasi gradien: **FedAvg**, **FedProx** (regularisasi proksimal $\mu$ untuk data Non-IID), dan **FedAdam** (server adaptive momentum).
   - Partisi data **IID** dan **Non-IID Dirichlet ($\text{Dir}(\alpha)$)** untuk 2–10 peternakan mitra.
   - Dukungan **Gaussian Differential Privacy (DP)** dengan *gradient clipping* ($C$), *noise multiplier* ($\sigma$), dan estimasi anggaran privasi $(\epsilon, \delta)$.
   - Serialisasi parameter via `flwr.common.ndarrays_to_parameters` & `parameters_to_ndarrays`.
   - Mode **Benchmark Multi-Strategi** untuk membandingkan kurva konvergensi FedAvg vs FedProx vs FedAdam secara langsung.
2. **Evaluasi Metrik Lengkap:**
   - Accuracy, Precision, Recall (Sensitivity), Specificity, F1-Score, ROC-AUC, Binary Cross-Entropy Loss, Confusion Matrix, Client Drift $\|\Delta w\|$, dan efisiensi komunikasi (KB).
3. **Deteksi Kesehatan Unggas & Peta Atensi ViT 14×14:**
   - Analisis 4 sampel gambar feses unggas (`web_app/static/sample_images/`) atau unggahan foto JPG/PNG menggunakan bobot hasil pelatihan FL + penanda morfologi feses, lengkap dengan heatmap 14×14 patch dan riwayat inspeksi.
4. **Kerangka Matematis & 9 Diagram Arsitektur:**
   - Persamaan matematis formal dan penampil interaktif 9 diagram rekayasa (`diagrams/`).

## Langkah Publikasi / Update ke Streamlit Cloud
1. Ekstrak file ZIP project atau *push* seluruh perubahan ke repository GitHub terhubung (`vitpoultry-streamlit`).
2. Pastikan branch `main` dan **Main file path** adalah `streamlit_app.py`.
3. Streamlit Community Cloud (`https://share.streamlit.io/`) akan otomatis membangun ulang aplikasi menggunakan `requirements.txt`.
