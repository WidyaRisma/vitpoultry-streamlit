# 🐔 ViTPoultry Studio — AI Deteksi Kesehatan Unggas & Federated Learning

Aplikasi lengkap berbasis proyek Flower Hub [@dianyo/vitpoultry](https://flower.ai/apps/dianyo/vitpoultry) untuk **Deteksi Penyakit Unggas (Poultry Health AI)** menggunakan **Vision Transformer (ViT-Base-16)** dan arsitektur pelatihan terdesentralisasi **Federated Learning (Flower / flwr)** dengan dataset `Dianyo/poultry-health`.

---

## 🌟 Fitur Utama Aplikasi

1. **🩺 Web Studio Deteksi Penyakit (Inference GUI)**
   - Upload foto kotoran/feses ayam atau unggas secara langsung (Drag & Drop / Kamera).
   - Dilengkapi **4 contoh sampel uji 1-klik**: Feses Sehat (Asam Urat Normal), Feses Sehat (Litter), Koksidiosis (Berdarah), dan Salmonellosis (Diare Kehijauan).
   - Klasifikasi biner: **Sehat (Healthy)** vs **Terinfeksi (Unhealthy)** beserta tingkat keyakinan (confidence %).
   - **Peta Atensi ViT (14×14 = 196 Patch Heatmap)**: Visualisasi interaktif area gambar yang menjadi fokus perhatian Vision Transformer.
   - **Rekomendasi Tindakan Dokter Hewan / Peternak**: Panduan isolasi, pemberian antikoksidia/antibiotik, sanitasi litter, dan hidrasi elektrolit.

2. **🌐 Simulator Federated Learning (Flower Hub Engine)**
   - Visualisasi 10 peternakan mitra (SuperNodes) yang berpartisipasi dalam pelatihan terdesentralisasi.
   - Menjalankan agregasi bobot **FedAvg** antar putaran (rounds).
   - Grafik interaktif kurva Akurasi (%) dan Nilai Kerugian (Loss) terpusat.
   - Privasi penuh: foto kotoran ayam tidak pernah meninggalkan peternakan mitra; hanya bobot model kepala (~1,538 parameter / ~6 KB) yang ditransmisikan.

3. **⚡ REST API Siap Pakai**
   - Endpoint `POST /api/predict` untuk integrasi kamera CCTV kandang, perangkat IoT farm, atau aplikasi mobile peternak.
   - Endpoint `POST /api/federation/simulate-step` dan `GET /api/federation/status` untuk orkestrasi pelatihan FL.

---

## 🚀 Cara Menjalankan Aplikasi Web Studio

### Opsi 1: Menjalankan via Terminal (PowerShell / CMD)
Masuk ke direktori proyek dan jalankan:
```powershell
cd "C:\Users\HYPE AMD\.gemini\antigravity\scratch\vitpoultry"
python run_app.py
```
Buka browser di: **[http://127.0.0.1:5000](http://127.0.0.1:5000)**

### Opsi 2: Klik Ganda File Batch
Cukup klik ganda file **`run_app.bat`** di File Explorer. Browser akan terbuka otomatis mengarah ke aplikasi.

---

## 🌸 Menjalankan Simulasi Flower CLI Native

Untuk menjalankan simulasi federated learning asli bawaan Flower:

```powershell
cd "C:\Users\HYPE AMD\.gemini\antigravity\scratch\vitpoultry"
flwr run .
```

Anda juga dapat mengatur konfigurasi putaran atau ukuran batch:
```powershell
flwr run . --run-config "num-server-rounds=5 batch-size=32"
```

Setelah pelatihan selesai, model akhir tersimpan di `final_model.pt`.

---

## 📁 Struktur Direktori Proyek

```text
vitpoultry/
├── vitpoultry/               # Modul Utama Flower Framework
│   ├── __init__.py
│   ├── client_app.py         # Logika ClientApp (SuperNode)
│   ├── server_app.py         # Logika ServerApp & FedAvg
│   └── task.py               # Arsitektur ViT-Base-16 & transform
├── web_app/                  # Aplikasi Web Interaktif
│   ├── app.py                # Server Flask & API Endpoints
│   ├── templates/
│   │   └── index.html        # UI Dashboard Responsif (Tailwind + Chart.js)
│   └── static/
│       ├── js/app.js         # Interaksi Heatmap & Charts
│       └── sample_images/    # Foto Sampel Feses Sehat & Sakit
├── run_app.py                # Script Peluncur Server Web
├── run_app.bat               # Shortcut Windows (Klik 2x)
├── generate_samples.py       # Generator Sampel Uji
├── pyproject.toml            # Konfigurasi Dependensi Flower App
└── README.md                 # Dokumentasi Lengkap
```

---

## 🔬 Spesifikasi Model & Dataset

- **Backbone**: Vision Transformer `ViT-Base-16` (86.5 juta parameter total)
- **Pretrained Weights**: ImageNet-1K V1
- **Ukuran Patch**: 16×16 piksel (196 token patch per gambar 224×224)
- **Kepala Klasifikasi**: `Linear(in_features=768, out_features=2)` (1,538 parameter yang dilatih)
- **Dataset**: `Dianyo/poultry-health` (Hugging Face)
  - `0`: Healthy (Normal firm stool + uric acid cap)
  - `1`: Unhealthy (Coccidiosis / Salmonella / Enteritis)
- **Kebutuhan Memori Klien**: ~1 GB VRAM (sangat hemat karena backbone dibekukan)
