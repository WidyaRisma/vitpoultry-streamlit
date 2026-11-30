
# Deployment ke Streamlit Community Cloud

## File utama deployment
Streamlit Community Cloud harus diarahkan ke file `streamlit_app.py` pada root repository.

## Isi aplikasi
Dashboard ini menyediakan:
- Ringkasan arsitektur 1 server dan beberapa client.
- Simulasi round federasi.
- Agregasi parameter menggunakan weighted Federated Averaging (FedAvg).
- Grafik akurasi/loss simulasi dan tabel log client.
- Unduhan log client dalam format CSV.

**Penting:** metrik akurasi dan loss di dashboard deployment ini adalah metrik ilustratif untuk simulasi alur FedAvg. Dashboard ini tidak mengklaim telah menjalankan training ViT penuh pada dataset unggas. Kode Flower asli (`vitpoultry/`, `client_app.py`, `server_app.py`, `task.py`) tetap disertakan dalam repository.

## Langkah publikasi
1. Ekstrak ZIP project.
2. Buat repository baru di GitHub, misalnya `vitpoultry-streamlit`.
3. Upload seluruh isi folder project ke root repository (jangan upload folder ZIP-nya).
4. Buka https://share.streamlit.io/ dan login dengan GitHub.
5. Pilih **Create app**.
6. Pilih repository `vitpoultry-streamlit`, branch `main`, dan file utama `streamlit_app.py`.
7. Klik **Deploy**. Tunggu instalasi dependensi dan proses build selesai.
8. Salin URL publik `https://....streamlit.app` untuk dikumpulkan.

## Catatan dependensi
`requirements.txt` disiapkan khusus untuk dashboard Streamlit Cloud agar proses deployment lebih ringan.
`requirements-full.txt` menyimpan daftar dependensi aplikasi lokal sebelumnya. Untuk menjalankan training ViT/PyTorch penuh atau aplikasi lokal lama, gunakan dependensi lengkap dan ikuti dokumentasi project.
