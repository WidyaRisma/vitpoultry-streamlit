"""Generate 9 high-resolution diagram graphics for Flower Federated Simulation & ViTPoultry."""

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches

DIAG_DIR = r"C:\Users\HYPE AMD\.gemini\antigravity\scratch\vitpoultry\diagrams"
os.makedirs(DIAG_DIR, exist_ok=True)


def save_fig(fig, filename):
    filepath = os.path.join(DIAG_DIR, filename)
    fig.savefig(filepath, dpi=300, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved: {filepath}")
    return filepath


# ================= 1. USE CASE DIAGRAM =================
def draw_use_case():
    fig, ax = plt.subplots(figsize=(12, 8), facecolor="#f8fafc")
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 10)
    ax.axis("off")

    # System boundary box
    sys_box = patches.FancyBboxPatch((3.2, 0.5), 5.6, 9.0, boxstyle="round,pad=0.2",
                                    facecolor="#ffffff", edgecolor="#0f172a", linewidth=2)
    ax.add_patch(sys_box)
    ax.text(6.0, 9.2, "Sistem Flower Dashboard & ViTPoultry Studio", fontsize=12, fontweight="bold",
            ha="center", color="#0f172a")

    # Actors
    def draw_actor(x, y, name, color="#1e293b"):
        ax.plot(x, y+0.4, 'o', ms=16, color=color, fillstyle="full")
        ax.plot([x, x], [y+0.25, y-0.2], color=color, lw=2.5)
        ax.plot([x-0.25, x+0.25], [y+0.1, y+0.1], color=color, lw=2.5)
        ax.plot([x, x-0.2], [y-0.2, y-0.5], color=color, lw=2.5)
        ax.plot([x, x+0.2], [y-0.2, y-0.5], color=color, lw=2.5)
        ax.text(x, y-0.75, name, fontsize=9.5, fontweight="bold", ha="center", color=color)

    draw_actor(1.5, 7.5, "User / Peternak\n& Peneliti")
    draw_actor(1.5, 2.5, "Petugas Lab /\nDokter Hewan")
    draw_actor(10.5, 7.0, "Flower ServerApp\n(Aggregator)")
    draw_actor(10.5, 2.8, "Client Nodes\n(3 SuperNodes)")

    # Use Cases
    use_cases = [
        (6.0, 8.4, "UC01: Inisialisasi Topologi 1S-3C", "#e0e7ff"),
        (6.0, 7.5, "UC02: Jalankan / Hentikan Simulasi FL", "#e0e7ff"),
        (6.0, 6.6, "UC03: Broadcast Bobot Model Global", "#dcfce7"),
        (6.0, 5.7, "UC04: Pelatihan Lokal ViT (Adam)", "#fef3c7"),
        (6.0, 4.8, "UC05: Upload Bobot Head (~6.1 KB)", "#fef3c7"),
        (6.0, 3.9, "UC06: Agregasi Bobot (FedAvg)", "#dcfce7"),
        (6.0, 3.0, "UC07: Evaluasi Akurasi & Loss Terpusat", "#dcfce7"),
        (6.0, 2.1, "UC08: Inspeksi Telemetri Node Klien", "#e0e7ff"),
        (6.0, 1.2, "UC09: Deteksi Penyakit Unggas (ViT AI)", "#ffe4e6"),
    ]

    for x, y, label, bg in use_cases:
        ellipse = patches.FancyBboxPatch((x-2.2, y-0.32), 4.4, 0.64, boxstyle="round,pad=0.15",
                                         facecolor=bg, edgecolor="#334155", linewidth=1.2)
        ax.add_patch(ellipse)
        ax.text(x, y, label, fontsize=9, fontweight="semibold", ha="center", va="center", color="#0f172a")

    # Connectors
    # User to UC01, UC02, UC08, UC09
    ax.annotate("", xy=(3.8, 8.4), xytext=(1.8, 7.5), arrowprops=dict(arrowstyle="-", color="#475569", lw=1.2))
    ax.annotate("", xy=(3.8, 7.5), xytext=(1.8, 7.5), arrowprops=dict(arrowstyle="-", color="#475569", lw=1.2))
    ax.annotate("", xy=(3.8, 2.1), xytext=(1.8, 7.5), arrowprops=dict(arrowstyle="-", color="#475569", lw=1.2))
    ax.annotate("", xy=(3.8, 1.2), xytext=(1.8, 2.5), arrowprops=dict(arrowstyle="-", color="#475569", lw=1.2))

    # ServerApp to UC01, UC03, UC06, UC07
    ax.annotate("", xy=(8.2, 8.4), xytext=(10.2, 7.0), arrowprops=dict(arrowstyle="-", color="#10b981", lw=1.2))
    ax.annotate("", xy=(8.2, 6.6), xytext=(10.2, 7.0), arrowprops=dict(arrowstyle="-", color="#10b981", lw=1.2))
    ax.annotate("", xy=(8.2, 3.9), xytext=(10.2, 7.0), arrowprops=dict(arrowstyle="-", color="#10b981", lw=1.2))
    ax.annotate("", xy=(8.2, 3.0), xytext=(10.2, 7.0), arrowprops=dict(arrowstyle="-", color="#10b981", lw=1.2))

    # Client SuperNodes to UC04, UC05
    ax.annotate("", xy=(8.2, 5.7), xytext=(10.2, 2.8), arrowprops=dict(arrowstyle="-", color="#f59e0b", lw=1.2))
    ax.annotate("", xy=(8.2, 4.8), xytext=(10.2, 2.8), arrowprops=dict(arrowstyle="-", color="#f59e0b", lw=1.2))

    ax.set_title("1. Use Case Diagram — Flower Federated Simulation & ViTPoultry", fontsize=14, fontweight="bold", pad=15)
    return save_fig(fig, "diagram_1_use_case.png")


# ================= 2. ACTIVITY DIAGRAM =================
def draw_activity():
    fig, ax = plt.subplots(figsize=(12, 10), facecolor="#f8fafc")
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 12)
    ax.axis("off")

    # Swimlanes
    ax.plot([4.0, 4.0], [0.5, 11.2], color="#cbd5e1", lw=1.5, ls="--")
    ax.plot([8.0, 8.0], [0.5, 11.2], color="#cbd5e1", lw=1.5, ls="--")

    # Swimlane Headers
    ax.text(2.0, 11.4, "USER / BROWSER", fontsize=11, fontweight="bold", ha="center", color="#0f172a")
    ax.text(6.0, 11.4, "FLOWER SERVERAPP (AGGREGATOR)", fontsize=11, fontweight="bold", ha="center", color="#10b981")
    ax.text(10.0, 11.4, "3 CLIENT SUPERNODES", fontsize=11, fontweight="bold", ha="center", color="#8b5cf6")

    def box(x, y, text, bg="#ffffff", border="#475569", w=3.4, h=0.7):
        b = patches.FancyBboxPatch((x - w/2, y - h/2), w, h, boxstyle="round,pad=0.1",
                                   facecolor=bg, edgecolor=border, lw=1.4)
        ax.add_patch(b)
        ax.text(x, y, text, fontsize=8.5, ha="center", va="center", fontweight="medium", color="#0f172a")

    # Start Node
    start = patches.Circle((2.0, 10.6), 0.22, facecolor="#0f172a")
    ax.add_patch(start)

    # Actions
    box(2.0, 9.8, "Pilih Mode Simulasi\n& Klik 'Live / Start'")
    box(6.0, 9.8, "Inisialisasi Model ViT-Base-16\n& Freeze Backbone")
    box(6.0, 8.5, "Broadcast Bobot Global W_t\n(Linear Head 1,538 Param)", bg="#dcfce7", border="#10b981")

    # Fork bar
    ax.plot([8.4, 11.6], [7.7, 7.7], color="#0f172a", lw=4)

    # Clients in parallel
    box(10.0, 6.8, "Client 1, 2, 3 Muat Partisi Data\nLokal & Ekstrak 196 Patch", bg="#ede9fe", border="#8b5cf6")
    box(10.0, 5.6, "Latih Kepala Klasifikasi\n1 Epoch (Adam, lr=0.01)", bg="#ede9fe", border="#8b5cf6")
    box(10.0, 4.4, "Upload Bobot Lokal W_k\n(~6.1 KB per Klien)", bg="#ede9fe", border="#8b5cf6")

    # Join bar
    ax.plot([8.4, 11.6], [3.6, 3.6], color="#0f172a", lw=4)

    box(6.0, 3.6, "Agregasi Bobot Global:\nFedAvg Strategy", bg="#dcfce7", border="#10b981")
    box(6.0, 2.4, "Evaluasi Model Terpusat\n(Hitung Akurasi & Loss)", bg="#dcfce7", border="#10b981")
    box(2.0, 2.4, "Tampilkan Animasi Partikel,\nKurva Metrik & Log Telemetri")

    # Decision Diamond
    diamond = patches.RegularPolygon((6.0, 1.2), numVertices=4, radius=0.45, facecolor="#fef08a", edgecolor="#ca8a04", lw=1.5)
    ax.add_patch(diamond)
    ax.text(6.0, 1.2, "R == Max?", fontsize=8, ha="center", va="center", fontweight="bold")

    # Final Node
    end_outer = patches.Circle((6.0, 0.3), 0.22, facecolor="none", edgecolor="#0f172a", lw=1.5)
    end_inner = patches.Circle((6.0, 0.3), 0.14, facecolor="#0f172a")
    ax.add_patch(end_outer)
    ax.add_patch(end_inner)
    ax.text(6.6, 0.3, "Simpan final_model.pt", fontsize=8, color="#0f172a", va="center")

    # Arrows
    def arrow(x1, y1, x2, y2, label=""):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", color="#334155", lw=1.3))
        if label:
            ax.text((x1+x2)/2 + 0.15, (y1+y2)/2, label, fontsize=8, fontweight="bold", color="#0f172a")

    arrow(2.0, 10.38, 2.0, 10.15)
    arrow(3.7, 9.8, 4.3, 9.8)
    arrow(6.0, 9.45, 6.0, 8.85)
    arrow(6.0, 8.15, 10.0, 7.7)
    arrow(10.0, 7.7, 10.0, 7.15)
    arrow(10.0, 6.45, 10.0, 5.95)
    arrow(10.0, 5.25, 10.0, 4.75)
    arrow(10.0, 4.05, 10.0, 3.6)
    arrow(8.4, 3.6, 7.7, 3.6)
    arrow(6.0, 3.25, 6.0, 2.75)
    arrow(4.3, 2.4, 3.7, 2.4)
    arrow(6.0, 2.05, 6.0, 1.65)
    arrow(6.0, 0.75, 6.0, 0.52, "Ya")

    # Loopback arrow for (Tidak)
    ax.annotate("", xy=(7.7, 8.5), xytext=(6.45, 1.2),
                arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.3, connectionstyle="angle,angleA=0,angleB=90,rad=5"))
    ax.text(7.2, 1.35, "Tidak (R < Max)", fontsize=8, fontweight="bold", color="#dc2626")

    ax.set_title("2. Activity Diagram — Alur 1 Putaran Pelatihan Federated Learning", fontsize=14, fontweight="bold", pad=15)
    return save_fig(fig, "diagram_2_activity.png")


# ================= 3. STATE MACHINE DIAGRAM =================
def draw_state_machine():
    fig, ax = plt.subplots(figsize=(12, 8), facecolor="#f8fafc")
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 8)
    ax.axis("off")

    # Region 1: Server State Machine
    srv_region = patches.FancyBboxPatch((0.5, 4.2), 11.0, 3.5, boxstyle="round,pad=0.15",
                                        facecolor="#f0fdf4", edgecolor="#10b981", lw=1.5)
    ax.add_patch(srv_region)
    ax.text(0.8, 7.4, "STATE MACHINE: FLOWER SERVERAPP (AGGREGATOR)", fontsize=10.5, fontweight="bold", color="#065f46")

    def state_box(x, y, name, sub="", bg="#ffffff", border="#0f172a", w=2.0, h=0.9):
        b = patches.FancyBboxPatch((x-w/2, y-h/2), w, h, boxstyle="round,pad=0.1",
                                   facecolor=bg, edgecolor=border, lw=1.3)
        ax.add_patch(b)
        ax.text(x, y+0.12, name, fontsize=8.5, fontweight="bold", ha="center", va="center", color="#0f172a")
        if sub:
            ax.text(x, y-0.18, sub, fontsize=7.5, ha="center", va="center", color="#475569")

    # Server States
    state_box(1.5, 5.8, "IDLE", "Menunggu Start", bg="#ffffff")
    state_box(3.8, 5.8, "BROADCASTING", "Kirim W_t ke Klien", bg="#dcfce7", border="#10b981")
    state_box(6.2, 5.8, "WAITING_UPDATES", "Tunggu Delta Klien", bg="#fef3c7", border="#d97706")
    state_box(8.5, 5.8, "AGGREGATING", "Eksekusi FedAvg", bg="#dbeafe", border="#2563eb")
    state_box(10.6, 5.8, "EVALUATING", "Hitung Acc & Loss", bg="#ede9fe", border="#7c3aed")

    def arrow_s(x1, y1, x2, y2, text=""):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", color="#0f172a", lw=1.2))
        if text:
            ax.text((x1+x2)/2, (y1+y2)/2 + 0.15, text, fontsize=7.5, ha="center", color="#0f172a", fontweight="medium")

    arrow_s(2.5, 5.8, 2.8, 5.8, "Start / Live")
    arrow_s(4.8, 5.8, 5.2, 5.8, "Sent")
    arrow_s(7.2, 5.8, 7.5, 5.8, "Received 3/3")
    arrow_s(9.5, 5.8, 9.6, 5.8, "Aggregated")

    # Loopback from Evaluating to Broadcasting
    ax.annotate("", xy=(3.8, 6.25), xytext=(10.6, 6.25),
                arrowprops=dict(arrowstyle="->", color="#059669", lw=1.2, connectionstyle="arc3,rad=-0.25"))
    ax.text(7.2, 6.9, "Round < Total [Next Round]", fontsize=8, fontweight="bold", color="#059669")

    # Region 2: Client SuperNode State Machine
    cli_region = patches.FancyBboxPatch((0.5, 0.4), 11.0, 3.5, boxstyle="round,pad=0.15",
                                        facecolor="#faf5ff", edgecolor="#a855f7", lw=1.5)
    ax.add_patch(cli_region)
    ax.text(0.8, 3.6, "STATE MACHINE: CLIENT SUPERNODE (MEDICAL / FARM DATA)", fontsize=10.5, fontweight="bold", color="#581c87")

    state_box(1.5, 2.0, "STANDBY", "Data Terpartisi", bg="#ffffff")
    state_box(4.0, 2.0, "RECEIVING_MODEL", "Download Bobot Global", bg="#f3e8ff", border="#9333ea")
    state_box(6.8, 2.0, "LOCAL_TRAINING", "Fine-tune ViT Head", bg="#fef3c7", border="#d97706")
    state_box(9.8, 2.0, "UPLOADING_WEIGHTS", "Kirim ~6.1 KB ke Server", bg="#dcfce7", border="#16a34a")

    arrow_s(2.5, 2.0, 3.0, 2.0, "Msg Inbound")
    arrow_s(5.0, 2.0, 5.8, 2.0, "Weights Loaded")
    arrow_s(7.8, 2.0, 8.8, 2.0, "Loss Computed")

    # Loopback
    ax.annotate("", xy=(1.5, 1.55), xytext=(9.8, 1.55),
                arrowprops=dict(arrowstyle="->", color="#6b21a8", lw=1.2, connectionstyle="arc3,rad=-0.25"))
    ax.text(5.5, 0.9, "ACK Received [Kembali Standby]", fontsize=8, fontweight="bold", color="#6b21a8")

    ax.set_title("3. State Machine Diagram — Siklus Status ServerApp & ClientNode", fontsize=14, fontweight="bold", pad=15)
    return save_fig(fig, "diagram_3_state_machine.png")


# ================= 4. CLASS DIAGRAM =================
def draw_class_diagram():
    fig, ax = plt.subplots(figsize=(13, 9), facecolor="#f8fafc")
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 9)
    ax.axis("off")

    def uml_class(x, y, name, attrs, methods, w=3.4, h=2.2, color="#dbeafe", bcolor="#1d4ed8"):
        box = patches.FancyBboxPatch((x-w/2, y-h/2), w, h, boxstyle="round,pad=0.08",
                                     facecolor="#ffffff", edgecolor=bcolor, lw=1.5)
        ax.add_patch(box)
        # Header
        header = patches.Rectangle((x-w/2, y+h/2-0.45), w, 0.45, facecolor=color, edgecolor=bcolor, lw=1.2)
        ax.add_patch(header)
        ax.text(x, y+h/2-0.25, name, fontsize=9.5, fontweight="bold", ha="center", va="center", color="#0f172a")

        # Attributes
        curr_y = y+h/2 - 0.65
        for a in attrs:
            ax.text(x-w/2+0.15, curr_y, a, fontsize=7.8, fontfamily="monospace", color="#334155")
            curr_y -= 0.22

        # Separator line
        ax.plot([x-w/2, x+w/2], [curr_y+0.05, curr_y+0.05], color=bcolor, lw=0.8)
        curr_y -= 0.15

        # Methods
        for m in methods:
            ax.text(x-w/2+0.15, curr_y, m, fontsize=7.8, fontfamily="monospace", color="#1e293b")
            curr_y -= 0.22

    # Classes
    uml_class(2.2, 7.4, "ServerApp",
              ["- num_rounds: int", "- strategy: FedAvg", "- current_weights: ArrayRecord"],
              ["+ main(grid, context)", "+ evaluate_fn(test_set)"],
              w=3.4, h=2.0, color="#dcfce7", bcolor="#15803d")

    uml_class(6.5, 7.4, "FedAvgStrategy",
              ["+ fraction_train: float = 0.5", "+ fraction_eval: float = 0.0"],
              ["+ start(grid, initial_arrays)", "+ aggregate_fit(results)", "+ aggregate_eval(results)"],
              w=3.6, h=2.0, color="#dcfce7", bcolor="#15803d")

    uml_class(10.8, 7.4, "MetricRecord",
              ["+ accuracy: float", "+ loss: float", "+ metrics_dict: dict"],
              ["+ to_dict(): dict", "+ log_summary()"],
              w=3.0, h=1.8, color="#e0e7ff", bcolor="#3730a3")

    uml_class(2.2, 4.4, "ClientApp",
              ["- node_config: dict", "- run_config: dict", "- model: ViT_B_16"],
              ["+ train(msg, context): Message", "+ trainer(net, loader, opt)", "+ test(net, loader)"],
              w=3.4, h=2.2, color="#f3e8ff", bcolor="#7e22ce")

    uml_class(6.5, 4.4, "ViTBase16",
              ["- weights: ViT_B_16_Weights", "- patch_size: int = 16", "+ heads: Linear(768, 2)"],
              ["+ get_model(num_classes=2)", "+ forward(x: Tensor)", "+ freeze_backbone()"],
              w=3.6, h=2.2, color="#fef3c7", bcolor="#b45309")

    uml_class(10.8, 4.4, "FederatedDataset",
              ["- dataset_name: str", "- partitioner: IidPartitioner"],
              ["+ load_partition(id): Dataset", "+ with_transform(fn)"],
              w=3.0, h=2.0, color="#fee2e2", bcolor="#b91c1c")

    uml_class(4.3, 1.4, "WebAppController",
              ["- fl_state: dict", "- model_cache: dict", "- port: int = 5000"],
              ["+ predict(image, sample)", "+ simulate_step()", "+ get_info()", "+ get_history()"],
              w=3.8, h=2.2, color="#e2e8f0", bcolor="#334155")

    uml_class(8.8, 1.4, "InspectionRecord",
              ["+ id: int", "+ timestamp: str", "+ diagnosis: str", "+ confidence: float"],
              ["+ add_inspection()", "+ get_inspections()", "+ get_statistics()"],
              w=3.8, h=2.0, color="#f1f5f9", bcolor="#475569")

    # Connecting relations
    def conn(x1, y1, x2, y2, label=""):
        ax.plot([x1, x2], [y1, y2], color="#334155", lw=1.3)
        if label:
            ax.text((x1+x2)/2, (y1+y2)/2+0.12, label, fontsize=8, ha="center", color="#334155", fontweight="bold")

    conn(3.9, 7.4, 4.7, 7.4, "1 uses 1")
    conn(8.3, 7.4, 9.3, 7.4, "returns")
    conn(2.2, 6.4, 2.2, 5.5, "manages")
    conn(4.7, 4.4, 3.9, 4.4, "loads")
    conn(8.3, 4.4, 9.3, 4.4, "partitions")
    conn(4.3, 2.5, 4.3, 3.3, "triggers")
    conn(6.2, 1.4, 6.9, 1.4, "logs to")

    ax.set_title("4. Class Diagram — Struktur Kelas & Komponen OOP Arsitektur ViTPoultry", fontsize=14, fontweight="bold", pad=15)
    return save_fig(fig, "diagram_4_class.png")


# ================= 5. OBJECT DIAGRAM =================
def draw_object_diagram():
    fig, ax = plt.subplots(figsize=(12, 8), facecolor="#f8fafc")
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 8)
    ax.axis("off")

    def obj_card(x, y, name, class_name, vals, w=3.4, h=1.8, color="#ffffff", bcolor="#0f172a"):
        b = patches.FancyBboxPatch((x-w/2, y-h/2), w, h, boxstyle="round,pad=0.1",
                                   facecolor=color, edgecolor=bcolor, lw=1.5)
        ax.add_patch(b)
        ax.text(x, y+h/2-0.22, f"{name} : {class_name}", fontsize=9, fontweight="bold",
                ha="center", color="#0f172a")
        ax.plot([x-w/2+0.1, x+w/2-0.1], [y+h/2-0.38, y+h/2-0.38], color=bcolor, lw=1)
        curr_y = y+h/2-0.6
        for k, v in vals:
            ax.text(x-w/2+0.2, curr_y, f"{k} = {v}", fontsize=8, fontfamily="monospace", color="#334155")
            curr_y -= 0.22

    obj_card(6.0, 6.8, "serverInstance", "ServerApp",
             [("currentRound", "1"), ("totalRounds", "5"), ("status", "'Aggregating'")],
             color="#dcfce7", bcolor="#15803d")

    obj_card(2.0, 6.8, "fedAvgStrat", "FedAvgStrategy",
             [("fractionTrain", "1.0"), ("numClients", "3"), ("minFitClients", "3")],
             color="#dcfce7", bcolor="#15803d")

    obj_card(10.0, 6.8, "globalModel", "ViTBase16",
             [("weightsState", "'LinearHead (1538)'"), ("device", "'cpu'"), ("accuracy", "78.4%")],
             color="#fef3c7", bcolor="#b45309")

    obj_card(2.0, 3.2, "client01", "ClientApp",
             [("clientName", "'Medical Flashcards'"), ("samples", "145"), ("localLoss", "0.2520"), ("status", "'Uploading'")],
             color="#f3e8ff", bcolor="#7e22ce")

    obj_card(6.0, 3.2, "client02", "ClientApp",
             [("clientName", "'Health Records'"), ("samples", "210"), ("localLoss", "0.2380"), ("status", "'Uploading'")],
             color="#fef3c7", bcolor="#d97706")

    obj_card(10.0, 3.2, "client03", "ClientApp",
             [("clientName", "'Clinical Notes'"), ("samples", "180"), ("localLoss", "0.2450"), ("status", "'Uploading'")],
             color="#fee2e2", bcolor="#dc2626")

    obj_card(6.0, 0.8, "dashboardUI", "WebAppController",
             [("port", "5000"), ("viewMode", "'3 Clients'"), ("phase", "'Aggregating'")],
             color="#e2e8f0", bcolor="#475569")

    # Connectors
    ax.plot([3.7, 4.3], [6.8, 6.8], color="#0f172a", lw=1.2)
    ax.plot([7.7, 8.3], [6.8, 6.8], color="#0f172a", lw=1.2)

    ax.plot([6.0, 2.0], [5.9, 4.1], color="#7e22ce", lw=1.2, ls="--")
    ax.plot([6.0, 6.0], [5.9, 4.1], color="#d97706", lw=1.2, ls="--")
    ax.plot([6.0, 10.0], [5.9, 4.1], color="#dc2626", lw=1.2, ls="--")

    ax.plot([6.0, 6.0], [2.3, 1.7], color="#475569", lw=1.2)

    ax.set_title("5. Object Diagram — Snapshot Runtime Instansiasi Objek pada Putaran 1", fontsize=14, fontweight="bold", pad=15)
    return save_fig(fig, "diagram_5_object.png")


# ================= 6. DEPLOYMENT DIAGRAM =================
def draw_deployment_diagram():
    fig, ax = plt.subplots(figsize=(12, 8), facecolor="#f8fafc")
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 8)
    ax.axis("off")

    def node_3d(x, y, w, h, name, color="#ffffff", bcolor="#0f172a"):
        # Base box
        b = patches.Rectangle((x, y), w, h, facecolor=color, edgecolor=bcolor, lw=1.5)
        ax.add_patch(b)
        # Top 3D face
        top = patches.Polygon([[x, y+h], [x+0.25, y+h+0.25], [x+w+0.25, y+h+0.25], [x+w, y+h]],
                              facecolor="#e2e8f0", edgecolor=bcolor, lw=1.2)
        ax.add_patch(top)
        # Right 3D face
        right = patches.Polygon([[x+w, y], [x+w+0.25, y+0.25], [x+w+0.25, y+h+0.25], [x+w, y+h]],
                                facecolor="#cbd5e1", edgecolor=bcolor, lw=1.2)
        ax.add_patch(right)
        ax.text(x+w/2, y+h-0.3, f"<<device>>\n{name}", fontsize=9, fontweight="bold", ha="center", color="#0f172a")

    # 1. Client Browser Node
    node_3d(0.8, 3.5, 3.0, 3.5, "Client Device (Browser)", color="#f8fafc")
    ax.text(2.3, 5.5, "[Artifact: Web App UI]\n- HTML5 / Tailwind\n- Network Canvas SVG\n- Chart.js Dashboard",
            fontsize=8, ha="center", color="#334155", bbox=dict(boxstyle="square", fc="#ffffff", ec="#94a3b8"))

    # 2. Host Windows Machine (Application Server)
    node_3d(4.6, 1.2, 6.8, 6.0, "Host System (Windows AMD64)", color="#f0fdf4", bcolor="#059669")

    # Inside Host: Flask Web Server Tier
    b_flask = patches.Rectangle((4.9, 4.6), 6.2, 2.0, facecolor="#ffffff", edgecolor="#10b981", lw=1.3)
    ax.add_patch(b_flask)
    ax.text(8.0, 6.25, "<<execution environment>>\nFlask HTTP Server (:5000)", fontsize=8.5, fontweight="bold", ha="center")
    ax.text(8.0, 5.25, "- app.py (Inference Engine & API)\n- static/js/app.js & templates/index.html\n- PyTorch CPU Runtime (torch 2.5.1, torchvision 0.20)",
            fontsize=8, ha="center", color="#334155")

    # Inside Host: Flower Simulation Tier
    b_flwr = patches.Rectangle((4.9, 1.6), 3.2, 2.6, facecolor="#ffffff", edgecolor="#6366f1", lw=1.3)
    ax.add_patch(b_flwr)
    ax.text(6.5, 3.8, "<<subsystem>>\nFlower Framework (flwr)", fontsize=8.5, fontweight="bold", ha="center", color="#4338ca")
    ax.text(6.5, 2.7, "- ServerApp (FedAvg)\n- 3 SuperNodes (Local Clients)\n- Memory ~1 GB VRAM\n- ViT Head Tuning (Linear 768->2)",
            fontsize=7.8, ha="center", color="#334155")

    # Inside Host: Persistence Storage Tier
    b_db = patches.Rectangle((8.4, 1.6), 2.7, 2.6, facecolor="#ffffff", edgecolor="#d97706", lw=1.3)
    ax.add_patch(b_db)
    ax.text(9.75, 3.8, "<<database / storage>>\nLocal Storage", fontsize=8.5, fontweight="bold", ha="center", color="#b45309")
    ax.text(9.75, 2.7, "- poultry_health.db (SQLite)\n- final_model.pt (Weights)\n- Dataset: Dianyo/poultry-health\n- static/sample_images/",
            fontsize=7.8, ha="center", color="#334155")

    # Communication Line between Browser and Host Server
    ax.annotate("", xy=(4.6, 5.5), xytext=(3.8, 5.5),
                arrowprops=dict(arrowstyle="<->", color="#0284c7", lw=2))
    ax.text(4.2, 5.8, "HTTP / JSON\n(:5000)", fontsize=8, fontweight="bold", ha="center", color="#0284c7")

    ax.set_title("6. Deployment Diagram — Arsitektur Fisik & Lingkungan Eksekusi Sistem", fontsize=14, fontweight="bold", pad=15)
    return save_fig(fig, "diagram_6_deployment.png")


# ================= 7. SEQUENCE DIAGRAM =================
def draw_sequence_diagram():
    fig, ax = plt.subplots(figsize=(13, 9), facecolor="#f8fafc")
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 11)
    ax.axis("off")

    lifelines = [
        (1.5, "User /\nBrowser"),
        (4.2, "WebApp\nController"),
        (7.0, "Flower ServerApp\n(FedAvg)"),
        (9.8, "Client 1, 2, 3\n(SuperNodes)"),
        (12.0, "TestSet\nEvaluator")
    ]

    for x, title in lifelines:
        box = patches.FancyBboxPatch((x-0.9, 9.8), 1.8, 0.9, boxstyle="round,pad=0.1",
                                     facecolor="#1e293b", edgecolor="#0f172a")
        ax.add_patch(box)
        ax.text(x, 10.25, title, fontsize=8.5, fontweight="bold", ha="center", va="center", color="#ffffff")
        # Dashed line
        ax.plot([x, x], [0.8, 9.8], color="#94a3b8", lw=1.2, ls="--")

    def msg(y, x1, x2, text, color="#0f172a", dash=False):
        ls = "--" if dash else "-"
        ax.annotate("", xy=(x2, y), xytext=(x1, y),
                    arrowprops=dict(arrowstyle="->", color=color, lw=1.3, linestyle=ls))
        ax.text((x1+x2)/2, y+0.18, text, fontsize=7.8, ha="center", color=color, fontweight="semibold")

    # Sequence of interactions
    msg(9.0, 1.5, 4.2, "1: Klik 'Live / Start' Simulasi")
    msg(8.2, 4.2, 7.0, "2: POST /api/federation/simulate-step")
    msg(7.4, 7.0, 9.8, "3: Broadcast Model Head W_t (1538 params)", color="#15803d")

    # Self activation loop on Client
    act_client = patches.Rectangle((9.7, 5.8), 0.2, 1.4, facecolor="#fef3c7", edgecolor="#d97706")
    ax.add_patch(act_client)
    ax.text(10.1, 6.5, "4: Local Training (1 epoch)\nAdam lr=0.01, hitung loss", fontsize=7.5, color="#b45309")

    msg(5.2, 9.8, 7.0, "5: Upload Local Weights W_k (~6.1 KB)", color="#7e22ce")

    # Server aggregation self-action
    act_server = patches.Rectangle((6.9, 3.8), 0.2, 1.2, facecolor="#dcfce7", edgecolor="#15803d")
    ax.add_patch(act_server)
    ax.text(5.5, 4.4, "6: FedAvg Aggregation\nW_{t+1} = sum(n_k/N * W_k)", fontsize=7.5, color="#15803d")

    msg(3.5, 7.0, 12.0, "7: Evaluate(W_{t+1}) on test set")
    msg(2.7, 12.0, 7.0, "8: Return {accuracy: 78.4%, loss: 0.241}", dash=True)
    msg(1.9, 7.0, 4.2, "9: Response JSON payload", dash=True)
    msg(1.1, 4.2, 1.5, "10: Update SVG Particles, Metrics & Chart", dash=True)

    ax.set_title("7. Sequence Diagram — Pertukaran Pesan Selama 1 Putaran Simulasi", fontsize=14, fontweight="bold", pad=15)
    return save_fig(fig, "diagram_7_sequence.png")


# ================= 8. DATA FLOW DIAGRAM (DFD) =================
def draw_dfd_diagram():
    fig, ax = plt.subplots(figsize=(13, 9), facecolor="#f8fafc")
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 9)
    ax.axis("off")

    def ext_entity(x, y, text):
        b = patches.Rectangle((x-1.1, y-0.6), 2.2, 1.2, facecolor="#1e293b", edgecolor="#0f172a", lw=1.5)
        ax.add_patch(b)
        ax.text(x, y, text, fontsize=9, fontweight="bold", ha="center", va="center", color="#ffffff")

    def process(x, y, num, text, color="#dcfce7", bcolor="#15803d"):
        c = patches.Circle((x, y), 0.85, facecolor=color, edgecolor=bcolor, lw=1.5)
        ax.add_patch(c)
        ax.text(x, y+0.25, num, fontsize=9, fontweight="bold", ha="center", color=bcolor)
        ax.text(x, y-0.15, text, fontsize=7.5, ha="center", color="#0f172a", fontweight="medium")

    def datastore(x, y, d_id, text):
        ax.plot([x-1.5, x+1.5], [y+0.4, y+0.4], color="#0f172a", lw=1.4)
        ax.plot([x-1.5, x+1.5], [y-0.4, y-0.4], color="#0f172a", lw=1.4)
        ax.fill_between([x-1.5, x+1.5], y-0.38, y+0.38, color="#ffffff")
        ax.text(x-1.1, y, d_id, fontsize=8.5, fontweight="bold", va="center", color="#b45309")
        ax.text(x+0.2, y, text, fontsize=8, va="center", color="#0f172a")

    ext_entity(1.6, 7.5, "USER /\nPETERNAK")
    ext_entity(11.4, 7.5, "3 CLIENT\nSUPERNODES")

    process(4.8, 7.5, "1.0", "Inisialisasi &\nKonfigurasi")
    process(8.2, 7.5, "2.0", "Distribusi\nBobot Global")
    process(11.4, 4.0, "3.0", "Pelatihan Lokal\nViT Head")
    process(8.2, 4.0, "4.0", "Agregasi Bobot\n(FedAvg)")
    process(4.8, 4.0, "5.0", "Evaluasi Model\n& Visualisasi")
    process(1.6, 4.0, "6.0", "Diagnostik Feses\nViT AI")

    datastore(4.8, 1.4, "D1", "Bobot Model Global (final_model.pt)")
    datastore(8.2, 1.4, "D2", "Partisi Data Privat Klien")
    datastore(11.4, 1.4, "D3", "Basis Data Riwayat (SQLite)")

    def flow(x1, y1, x2, y2, text=""):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", color="#334155", lw=1.2))
        if text:
            ax.text((x1+x2)/2, (y1+y2)/2+0.12, text, fontsize=7.2, ha="center", color="#334155", fontweight="semibold")

    flow(2.7, 7.5, 3.95, 7.5, "Start / Config")
    flow(5.65, 7.5, 7.35, 7.5, "Model Ready")
    flow(9.05, 7.5, 10.3, 7.5, "W_t (~6 KB)")
    flow(11.4, 6.9, 11.4, 4.85, "Partisi Data")
    flow(10.55, 4.0, 9.05, 4.0, "Bobot Delta W_k")
    flow(7.35, 4.0, 5.65, 4.0, "W_{t+1} Teragregasi")
    flow(3.95, 4.0, 2.7, 4.0, "Metrik Acc & Loss")
    flow(1.6, 6.9, 1.6, 4.85, "Upload Foto Feses")
    flow(1.6, 3.15, 4.0, 1.6, "Hasil Diagnosis")

    ax.set_title("8. Data Flow Diagram (DFD Level 1) — Aliran Data Sistem Federated ViTPoultry", fontsize=14, fontweight="bold", pad=15)
    return save_fig(fig, "diagram_8_dfd.png")


# ================= 9. ENTITY RELATIONSHIP DIAGRAM (ERD) =================
def draw_erd_diagram():
    fig, ax = plt.subplots(figsize=(13, 9), facecolor="#f8fafc")
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 9)
    ax.axis("off")

    def entity_table(x, y, name, fields, w=3.4, h=2.5, color="#dbeafe", bcolor="#1e40af"):
        box = patches.FancyBboxPatch((x-w/2, y-h/2), w, h, boxstyle="round,pad=0.08",
                                     facecolor="#ffffff", edgecolor=bcolor, lw=1.5)
        ax.add_patch(box)
        header = patches.Rectangle((x-w/2, y+h/2-0.45), w, 0.45, facecolor=color, edgecolor=bcolor, lw=1.2)
        ax.add_patch(header)
        ax.text(x, y+h/2-0.23, name, fontsize=9.5, fontweight="bold", ha="center", va="center", color="#0f172a")

        curr_y = y+h/2 - 0.7
        for key, fname, ftype in fields:
            key_color = "#dc2626" if "PK" in key else ("#2563eb" if "FK" in key else "#64748b")
            ax.text(x-w/2+0.15, curr_y, key, fontsize=7.5, fontweight="bold", color=key_color)
            ax.text(x-w/2+0.8, curr_y, fname, fontsize=7.5, fontfamily="monospace", color="#0f172a")
            ax.text(x+w/2-0.15, curr_y, ftype, fontsize=7.2, fontfamily="monospace", ha="right", color="#64748b")
            curr_y -= 0.26

    # 1. SIMULATION_RUN
    entity_table(2.3, 7.0, "SIMULATION_RUN",
                 [("PK", "id_sim", "INTEGER"),
                  ("", "start_time", "DATETIME"),
                  ("", "total_rounds", "INTEGER"),
                  ("", "strategy", "VARCHAR(30)"),
                  ("", "status", "VARCHAR(20)")],
                 w=3.6, h=2.0, color="#dcfce7", bcolor="#15803d")

    # 2. FEDERATION_ROUND
    entity_table(7.0, 7.0, "FEDERATION_ROUND",
                 [("PK", "id_round", "INTEGER"),
                  ("FK", "id_sim", "INTEGER"),
                  ("", "round_num", "INTEGER"),
                  ("", "accuracy", "FLOAT"),
                  ("", "loss", "FLOAT"),
                  ("", "timestamp", "DATETIME")],
                 w=3.8, h=2.3, color="#dcfce7", bcolor="#15803d")

    # 3. CLIENT_NODE
    entity_table(11.0, 3.5, "CLIENT_NODE",
                 [("PK", "id_client", "INTEGER"),
                  ("", "client_code", "VARCHAR(20)"),
                  ("", "name", "VARCHAR(60)"),
                  ("", "role", "VARCHAR(50)"),
                  ("", "samples_count", "INTEGER"),
                  ("", "vram_mb", "INTEGER")],
                 w=3.4, h=2.5, color="#f3e8ff", bcolor="#7e22ce")

    # 4. CLIENT_UPDATE
    entity_table(7.0, 3.5, "CLIENT_UPDATE",
                 [("PK", "id_update", "INTEGER"),
                  ("FK", "id_round", "INTEGER"),
                  ("FK", "id_client", "INTEGER"),
                  ("", "local_loss", "FLOAT"),
                  ("", "param_bytes", "INTEGER"),
                  ("", "upload_time", "DATETIME")],
                 w=3.8, h=2.4, color="#fef3c7", bcolor="#b45309")

    # 5. INSPECTION_RECORD
    entity_table(2.3, 3.2, "INSPECTION_RECORD",
                 [("PK", "id", "INTEGER"),
                  ("", "timestamp", "DATETIME"),
                  ("", "farm_block", "VARCHAR(60)"),
                  ("", "prediction", "VARCHAR(30)"),
                  ("", "confidence", "FLOAT"),
                  ("", "diagnosis", "TEXT"),
                  ("", "severity", "VARCHAR(20)"),
                  ("", "image_path", "TEXT")],
                 w=3.8, h=2.9, color="#fee2e2", bcolor="#b91c1c")

    # Cardinality Lines
    def card_line(x1, y1, x2, y2, c1, c2):
        ax.plot([x1, x2], [y1, y2], color="#0f172a", lw=1.4)
        ax.text(x1+0.1, y1+0.1, c1, fontsize=8, fontweight="bold", color="#dc2626")
        ax.text(x2-0.2, y2+0.1, c2, fontsize=8, fontweight="bold", color="#dc2626")

    card_line(4.1, 7.0, 5.1, 7.0, "1", "N")
    card_line(7.0, 5.85, 7.0, 4.7, "1", "N")
    card_line(9.3, 3.5, 8.9, 3.5, "1", "N")

    ax.set_title("9. Entity Relationship Diagram (ERD) — Skema Basis Data & Entitas Sistem", fontsize=14, fontweight="bold", pad=15)
    return save_fig(fig, "diagram_9_erd.png")


def generate_all():
    print("Generating all 9 diagrams...")
    draw_use_case()
    draw_activity()
    draw_state_machine()
    draw_class_diagram()
    draw_object_diagram()
    draw_deployment_diagram()
    draw_sequence_diagram()
    draw_dfd_diagram()
    draw_erd_diagram()
    print("All 9 diagrams generated successfully in", DIAG_DIR)

if __name__ == "__main__":
    generate_all()
