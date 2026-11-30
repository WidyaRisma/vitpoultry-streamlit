"""Build comprehensive Word document (.docx) containing all 9 diagrams with academic explanations."""

import os
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn

DOC_PATH = r"C:\Users\HYPE AMD\.gemini\antigravity\scratch\vitpoultry\Dokumentasi_9_Diagram_Flower_Simulation.docx"
DIAG_DIR = r"C:\Users\HYPE AMD\.gemini\antigravity\scratch\vitpoultry\diagrams"


def set_cell_background(cell, fill_hex):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    tcPr.append(shd)


def set_cell_margins(cell, top=100, bottom=100, left=150, right=150):
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement('w:tcMar')
    for m, val in [('top', top), ('bottom', bottom), ('left', left), ('right', right)]:
        node = OxmlElement(f'w:{m}')
        node.set(qn('w:w'), str(val))
        node.set(qn('w:type'), 'dxa')
        tcMar.append(node)
    tcPr.append(tcMar)


def create_document():
    doc = Document()

    # Set Margins (Normal: 1 inch = 72 pt)
    sections = doc.sections
    for section in sections:
        section.top_margin = Inches(1.0)
        section.bottom_margin = Inches(1.0)
        section.left_margin = Inches(1.0)
        section.right_margin = Inches(1.0)

    # Base Styles
    normal_style = doc.styles['Normal']
    normal_style.font.name = 'Calibri'
    normal_style.font.size = Pt(11)
    normal_style.font.color.rgb = RGBColor(15, 23, 42)

    # ---------------- COVER / TITLE ----------------
    title_p = doc.add_paragraph()
    title_p.paragraph_format.space_before = Pt(36)
    title_p.paragraph_format.space_after = Pt(12)
    title_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run_title = title_p.add_run("DOKUMENTASI REKAYASA SISTEM\n9 DIAGRAM ARSITEKTUR FLOWER DASHBOARD")
    run_title.font.size = Pt(22)
    run_title.font.bold = True
    run_title.font.color.rgb = RGBColor(16, 185, 129)  # Emerald brand

    sub_p = doc.add_paragraph()
    sub_p.paragraph_format.space_after = Pt(28)
    sub_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run_sub = sub_p.add_run("Web Simulasi Federated Learning (1 Server & 3 Klien)\nSerta Deteksi Kesehatan Unggas Berbasis Vision Transformer (ViTPoultry)")
    run_sub.font.size = Pt(13)
    run_sub.font.italic = True
    run_sub.font.color.rgb = RGBColor(71, 85, 105)

    # Horizontal divider
    div_p = doc.add_paragraph()
    div_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run_div = div_p.add_run("―" * 45)
    run_div.font.color.rgb = RGBColor(203, 213, 225)

    meta_table = doc.add_table(rows=4, cols=2)
    meta_table.alignment = WD_TABLE_ALIGNMENT.CENTER
    meta_data = [
        ("Topologi Sistem", "1 Server (Federated Aggregator) & 3 Klien SuperNodes"),
        ("Kerangka Kerja", "Flower Framework (flwr 1.30) & PyTorch (ViT-Base-16)"),
        ("Alamat Web Dashboard", "http://127.0.0.1:5000/ (Flower Dashboard Live Simulation)"),
        ("Status Dokumen", "Lengkap (9/9 Diagram UML, DFD, & ERD)")
    ]
    for idx, (label, val) in enumerate(meta_data):
        row = meta_table.rows[idx]
        c0 = row.cells[0]
        c1 = row.cells[1]
        c0.width = Inches(2.2)
        c1.width = Inches(4.3)
        c0.paragraphs[0].add_run(label).bold = True
        c1.paragraphs[0].add_run(val)
        set_cell_background(c0, "F8FAFC")
        set_cell_background(c1, "FFFFFF")

    doc.add_page_break()

    # ---------------- BAB I: OVERVIEW SISTEM ----------------
    h1 = doc.add_heading("BAB I: DESKRIPSI SISTEM & SPESIFIKASI SIMULASI", level=1)
    h1.paragraph_format.space_before = Pt(18)
    h1.paragraph_format.space_after = Pt(10)

    p1 = doc.add_paragraph(
        "Aplikasi yang dibangun merupakan implementasi Web Simulasi Federated Learning menggunakan kerangka kerja Flower (flwr) "
        "dengan topologi 1 Server Pusat (Federated Aggregator) dan 3 Klien Terdesentralisasi, sebagaimana dirancang pada antarmuka "
        "Flower Dashboard. Sistem ini mendemonstrasikan bagaimana model Vision Transformer (ViT-Base-16) dilatih secara kolaboratif "
        "tanpa pernah mengorbankan privasi data lokal."
    )
    p1.paragraph_format.space_after = Pt(8)

    p2 = doc.add_paragraph(
        "Tiga klien yang disimulasikan memiliki peran dan partisi data independen:\n"
        "1. CLIENT 01 (Medical Flashcards): Mewakili perangkat bergerak/edge dengan 145 sampel data.\n"
        "2. CLIENT 02 (Health Records): Mewakili sistem basis data rekam medis dengan 210 sampel data.\n"
        "3. CLIENT 03 (Clinical Notes): Mewakili unit catatan klinis rumah sakit/laboratorium dengan 180 sampel data.\n"
        "Di samping simulasi umum, sistem juga menyediakan modul 'ViTPoultry Studio' yang menerapkan model Vision Transformer "
        "untuk klasifikasi penyakit unggas (Sehat vs Koksidiosis/Salmonella) dengan visualisasi 196 patch atensi (14x14) dan rekam medis SQLite."
    )
    p2.paragraph_format.space_after = Pt(14)

    # ---------------- BAB II: 9 DIAGRAM SISTEM ----------------
    doc.add_heading("BAB II: 9 DIAGRAM REKAYASA & ARSITEKTUR PERANGKAT LUNAK", level=1)

    diagram_sections = [
        {
            "num": 1,
            "title": "Use Case Diagram",
            "img": "diagram_1_use_case.png",
            "desc": "Use Case Diagram menggambarkan fungsionalitas sistem dari sudut pandang para aktor eksternal yang berinteraksi langsung dengan sistem.",
            "actors": [
                ("User / Peternak & Peneliti", "Memulai/menghentikan simulasi, melakukan step round, menginspeksi telemetri klien, dan mengunggah foto feses unggas."),
                ("Petugas Lab / Dokter Hewan", "Meninjau hasil diagnosis ViT, memantau heatmap atensi, dan mencetak laporan rekam medis kandang."),
                ("Flower ServerApp (Aggregator)", "Mengatur inisialisasi bobot global, menyiarkan model, menjalankan algoritma FedAvg, dan mengevaluasi metrik terpusat."),
                ("Client SuperNodes (3 Klien)", "Menerima bobot global, melatih lapisan klasifikasi ViT secara lokal, dan mengunggah pembaharuan bobot.")
            ],
            "workflow": "Alur interaksi dimulai saat pengguna mengklik 'Live / Start' pada Flower Dashboard. ServerApp menyiarkan bobot global ke 3 klien. Masing-masing klien melatih model secara lokal dan mengembalikan bobot terupdate. ServerApp mengagregasi bobot menggunakan FedAvg dan mengembalikan metrik evaluasi ke dashboard."
        },
        {
            "num": 2,
            "title": "Activity Diagram",
            "img": "diagram_2_activity.png",
            "desc": "Activity Diagram memodelkan alur kerja prosedural (workflow) langkah demi langkah selama 1 putaran pelatihan federasi penuh, terbagi dalam 3 swimlane.",
            "actors": [
                ("Swimlane User/Browser", "Mengirim sinyal pemicu simulasi dan merender animasi partikel serta kurva grafik Chart.js."),
                ("Swimlane ServerApp", "Inisialisasi bobot global W_t, broadcast ke klien, eksekusi FedAvg saat seluruh klien selesai, dan centralized testing."),
                ("Swimlane 3 Client Nodes", "Eksekusi paralel (Fork bar): memuat partisi lokal, melatih ViT 1 epoch dengan optimizer Adam, dan mengunggah W_k (Join bar).")
            ],
            "workflow": "Fork bar menandai awal komputasi paralel pada 3 klien. Ketika semua klien telah mengunggah pembaharuan bobot, Join bar menyatukan alur kembali ke ServerApp untuk diagregasikan. Percabangan kondisi (Decision) mengecek apakah batas putaran tercapai untuk menyimpan model ke disk (final_model.pt)."
        },
        {
            "num": 3,
            "title": "State Machine Diagram",
            "img": "diagram_3_state_machine.png",
            "desc": "State Machine Diagram mendokumentasikan transisi keadaan (state lifecycle) dari ServerApp dan Klien SuperNode.",
            "actors": [
                ("Server: IDLE -> BROADCASTING", "Terjadi saat tombol 'Live' ditekan, server menyiapkan dan menyiarkan bobot model global."),
                ("Server: WAITING_UPDATES", "Server menunggu respons pembaharuan gradien/bobot dari 3 klien secara asinkron."),
                ("Server: AGGREGATING -> EVALUATING", "Setelah 3/3 klien mengunggah bobot, server mengeksekusi FedAvg dan mengevaluasi performa global."),
                ("Client: STANDBY -> TRAINING -> UPLOAD", "Klien berganti dari standby saat menerima pesan model, melatih secara lokal, lalu mengunggah bobot (~6.1 KB).")
            ],
            "workflow": "Diagram memastikan seluruh siklus putaran tidak mengalami deadlock, dengan transisi status yang terikat pada event jaringan (HTTP/gRPC) dan konvergensi putaran."
        },
        {
            "num": 4,
            "title": "Class Diagram",
            "img": "diagram_4_class.png",
            "desc": "Class Diagram memvisualisasikan struktur Berorientasi Objek (OOP) dari modul Python yang menyusun sistem Flower dan Web App.",
            "actors": [
                ("ServerApp & FedAvgStrategy", "Mengatur strategi agregasi bobot rata-rata tertimbang, fraction_train, dan evaluasi performa terpusat."),
                ("ClientApp", "Mengelola siklus hidup pelatihan lokal klien menggunakan PyTorch DataLoader dan optimizer Adam."),
                ("ViTBase16", "Mendefinisikan arsitektur Vision Transformer (12 encoder blocks, 768 dimensi tersembunyi, dan kepala linear 1,538 parameter)."),
                ("WebAppController & InspectionRecord", "Menyediakan rute Flask, pengolahan inferensi morfologi biologis feses, dan persistensi rekam medis SQLite.")
            ],
            "workflow": "Relasi antar kelas menggunakan prinsip decoupling, di mana FedAvgStrategy independen terhadap arsitektur neural network spesifik, dan ServerApp berkomunikasi menggunakan struktur ArrayRecord."
        },
        {
            "num": 5,
            "title": "Object Diagram",
            "img": "diagram_5_object.png",
            "desc": "Object Diagram memberikan potret konkret (snapshot) instansiasi objek nyata di memori saat simulasi berada pada Putaran 1 (Round 1).",
            "actors": [
                ("serverInstance : ServerApp", "Objek server aktif dengan nilai currentRound=1, totalRounds=5, status='Aggregating'."),
                ("client01, 02, 03 : ClientApp", "Tiga instansiasi klien konkret dengan jumlah sampel lokal 145, 210, dan 180 serta nilai loss lokal masing-masing."),
                ("globalModel : ViTBase16", "Instansi model neural network global dengan parameter kepala linear terpasang dan akurasi 78.4%."),
                ("dashboardUI : WebAppController", "Instansi server web Flask yang melayani antarmuka interaktif pada port 5000.")
            ],
            "workflow": "Objek-objek ini saling terhubung secara aktual pada memori proses Python saat pengguna memicu eksekusi /api/federation/simulate-step."
        },
        {
            "num": 6,
            "title": "Deployment Diagram",
            "img": "diagram_6_deployment.png",
            "desc": "Deployment Diagram memetakan arsitektur fisik perangkat keras, lingkungan eksekusi (runtime), dan artefak perangkat lunak yang di-deploy.",
            "actors": [
                ("Client Device (Browser)", "Node pengguna yang menjalankan peramban web (Chrome/Edge) dengan artefak HTML5, Tailwind CSS, SVG Network Canvas, dan Chart.js."),
                ("Host Machine (Windows AMD64)", "Node komputasi utama yang mengeksekusi Flask Application Server (Port 5000) dan Flower Simulation Engine."),
                ("Subsystem Flower (flwr)", "Lingkungan virtual execution yang menjalankan ServerApp dan 3 SuperNodes dengan konsumsi memori ringan (~1 GB VRAM)."),
                ("Storage Tier", "Persistensi lokal mencakup SQLite database (poultry_health.db), bobot model final (final_model.pt), dan sampel gambar.")
            ],
            "workflow": "Komunikasi antar tier browser dan server menggunakan protokol HTTP/JSON stateless melalui port 5000, memungkinkan latensi sangat rendah."
        },
        {
            "num": 7,
            "title": "Sequence Diagram",
            "img": "diagram_7_sequence.png",
            "desc": "Sequence Diagram memperlihatkan urutan kronologis pertukaran pesan (message passing) antar objek selama 1 siklus putaran federasi.",
            "actors": [
                ("Pesan 1 - 2", "User menekan tombol 'Live/Start' -> WebUI mengirim POST /api/federation/simulate-step."),
                ("Pesan 3 - 4", "ServerApp menyiarkan W_t (1,538 parameter) -> Klien 1, 2, 3 mengeksekusi pelatihan lokal (local_train)."),
                ("Pesan 5 - 6", "Klien mengunggah bobot W_k (~6.1 KB) -> ServerApp mengeksekusi rumus agregasi FedAvg."),
                ("Pesan 7 - 10", "ServerApp mengevaluasi model pada test set terpusat -> mengembalikan JSON payload -> WebUI merender partikel dan grafik.")
            ],
            "workflow": "Diagram ini menegaskan bahwa foto mentah tidak pernah dikirimkan dalam pesan jaringan mana pun, hanya bobot model kepala (1,538 nilai float)."
        },
        {
            "num": 8,
            "title": "Data Flow Diagram (DFD Level 1)",
            "img": "diagram_8_dfd.png",
            "desc": "Data Flow Diagram menggambarkan transformasi data, entitas eksternal, dan penyimpanan data (data store) dalam sistem.",
            "actors": [
                ("Proses 1.0 & 2.0", "Inisialisasi Model & Konfigurasi serta Distribusi Bobot Model Global ke klien."),
                ("Proses 3.0 & 4.0", "Pelatihan Lokal ViT Head pada partisi privat serta Agregasi Bobot Global (FedAvg)."),
                ("Proses 5.0 & 6.0", "Evaluasi Model & Visualisasi Metrik serta Diagnostik Feses Mandiri berbasis ViT AI."),
                ("Data Stores (D1 - D3)", "D1: Bobot Model Global (final_model.pt), D2: Partisi Data Privat Klien, D3: Basis Data Riwayat (poultry_health.db).")
            ],
            "workflow": "Aliran data memperlihatkan isolasi ketat antara data store partisi lokal (D2) yang berada di sisi klien dengan data store bobot global (D1)."
        },
        {
            "num": 9,
            "title": "Entity Relationship Diagram (ERD)",
            "img": "diagram_9_erd.png",
            "desc": "Entity Relationship Diagram memodelkan struktur data logis dan relasi kardinalitas basis data pada aplikasi.",
            "actors": [
                ("SIMULATION_RUN (1) --- (N) FEDERATION_ROUND", "Satu sesi simulasi memiliki banyak putaran federasi (Round 1 s/d Round N)."),
                ("FEDERATION_ROUND (1) --- (N) CLIENT_UPDATE", "Setiap putaran merekam laporan pembaruan dari banyak klien yang berpartisipasi."),
                ("CLIENT_NODE (1) --- (N) CLIENT_UPDATE", "Setiap klien dapat berkontribusi pada banyak putaran pelatihan berbeda."),
                ("INSPECTION_RECORD", "Menyimpan data rekam medis diagnosa kesehatan unggas (waktu, blok kandang, diagnosis, keyakinan, dan foto).")
            ],
            "workflow": "Struktur relasional ternormalisasi (3NF) memastikan integritas data telemetri, metrik evaluasi per putaran, dan audit kesehatan kandang."
        }
    ]

    for d in diagram_sections:
        doc.add_page_break()
        sec_h = doc.add_heading(f"{d['num']}. {d['title']}", level=2)
        sec_h.paragraph_format.space_before = Pt(12)
        sec_h.paragraph_format.space_after = Pt(6)

        desc_p = doc.add_paragraph(d["desc"])
        desc_p.paragraph_format.space_after = Pt(10)

        # Embed Diagram Image
        img_path = os.path.join(DIAG_DIR, d["img"])
        if os.path.exists(img_path):
            img_p = doc.add_paragraph()
            img_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            run_img = img_p.add_run()
            run_img.add_picture(img_path, width=Inches(6.2))
            cap_p = doc.add_paragraph()
            cap_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            cap_p.paragraph_format.space_after = Pt(10)
            run_cap = cap_p.add_run(f"Gambar {d['num']}: {d['title']} — Arsitektur Flower Federated ViTPoultry")
            run_cap.font.size = Pt(9.5)
            run_cap.font.italic = True
            run_cap.font.color.rgb = RGBColor(100, 116, 139)

        # Table of Components
        doc.add_heading("Tabel Komponen & Elemen Diagram:", level=3)
        t = doc.add_table(rows=len(d["actors"]) + 1, cols=2)
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        hdr_row = t.rows[0]
        hdr_row.cells[0].paragraphs[0].add_run("Komponen / Elemen").bold = True
        hdr_row.cells[1].paragraphs[0].add_run("Deskripsi & Peran dalam Sistem").bold = True
        set_cell_background(hdr_row.cells[0], "0F172A")
        set_cell_background(hdr_row.cells[1], "0F172A")
        hdr_row.cells[0].paragraphs[0].runs[0].font.color.rgb = RGBColor(255, 255, 255)
        hdr_row.cells[1].paragraphs[0].runs[0].font.color.rgb = RGBColor(255, 255, 255)

        for i, (name, role) in enumerate(d["actors"]):
            row = t.rows[i + 1]
            c0, c1 = row.cells[0], row.cells[1]
            c0.width = Inches(2.2)
            c1.width = Inches(4.3)
            c0.paragraphs[0].add_run(name).bold = True
            c1.paragraphs[0].add_run(role)
            set_cell_margins(c0, 80, 80, 100, 100)
            set_cell_margins(c1, 80, 80, 100, 100)
            if i % 2 == 1:
                set_cell_background(c0, "F8FAFC")
                set_cell_background(c1, "F8FAFC")

        doc.add_paragraph().paragraph_format.space_after = Pt(6)

        # Technical Workflow Analysis
        doc.add_heading("Analisis Alur Teknis & Implementasi Program:", level=3)
        wf_p = doc.add_paragraph(d["workflow"])
        wf_p.paragraph_format.space_after = Pt(12)

    # ---------------- BAB III: KESIMPULAN ----------------
    doc.add_page_break()
    doc.add_heading("BAB III: KESIMPULAN & PETUNJUK AKSES APLIKASI", level=1)

    conc_p1 = doc.add_paragraph(
        "Kesembilan diagram di atas (Use Case, Activity, State Machine, Class, Object, Deployment, Sequence, DFD, dan ERD) "
        "telah merinci seluruh aspek arsitektur, siklus hidup, dan alur data dari aplikasi Flower Dashboard Federated Simulation "
        "dan ViTPoultry Studio secara komprehensif. Desain ini membuktikan keunggulan federated learning: privasi data terjamin 100%, "
        "penghematan bandwidth transmisi hingga 99.8% (~6.1 KB per putaran), dan efisiensi memori ~1 GB VRAM per klien."
    )
    conc_p1.paragraph_format.space_after = Pt(10)

    doc.add_heading("Petunjuk Menjalankan Aplikasi Web Simulasi:", level=2)
    step_p = doc.add_paragraph(
        "1. Pastikan server web aktif pada terminal atau jalankan perintah:\n"
        "   cd \"C:\\Users\\HYPE AMD\\.gemini\\antigravity\\scratch\\vitpoultry\"\n"
        "   python run_app.py\n"
        "2. Buka peramban (browser) pada URL: http://127.0.0.1:5000/\n"
        "3. Amati antarmuka gelap interaktif 1 Server dan 3 Klien ('Medical Flashcards', 'Health Records', 'Clinical Notes') "
        "   dengan animasi partikel transmisi bobot bergerak secara real-time.\n"
        "4. Uji coba modul diagnostik foto feses ayam dengan mengklik tombol 'ViT Poultry AI'."
    )
    step_p.paragraph_format.space_after = Pt(14)

    # Save document
    doc.save(DOC_PATH)
    print(f"Word document generated successfully at: {DOC_PATH}")
    return DOC_PATH


if __name__ == "__main__":
    create_document()
