"""ViTPoultry Federated Server (1 Server & 3 Clients architecture).

Orchestrates federated learning across 3 poultry clients using FedAvg.
Saves the aggregated global weights to final_model.pt.
"""

import argparse
from collections import OrderedDict
import os
import sys
import torch
import flwr as fl

# Ensure UTF-8 output handling
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from dataset_manager import get_server_eval_dataloader
from vitpoultry.task import get_model, test

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FINAL_MODEL_PATH = os.path.join(BASE_DIR, "final_model.pt")


def fit_config(server_round: int):
    """Return training configuration dict sent to clients each round."""
    return {
        "server_round": server_round,
        "local_epochs": 1,
    }


def fit_metrics_aggregation_fn(metrics):
    """Aggregate training loss from 3 clients weighted by sample count."""
    if not metrics:
        return {}
    losses = [num_examples * m.get("train_loss", 0.0) for num_examples, m in metrics]
    examples = [num_examples for num_examples, _ in metrics]
    total_examples = sum(examples)
    if total_examples == 0:
        return {}
    avg_loss = sum(losses) / total_examples
    return {"train_loss": avg_loss}


def evaluate_metrics_aggregation_fn(metrics):
    """Aggregate local evaluation metrics from 3 clients."""
    if not metrics:
        return {}
    accuracies = [num_examples * m.get("accuracy", 0.0) for num_examples, m in metrics]
    examples = [num_examples for num_examples, _ in metrics]
    total_examples = sum(examples)
    if total_examples == 0:
        return {}
    avg_acc = sum(accuracies) / total_examples
    return {"accuracy": avg_acc}


def get_evaluate_fn(testloader, save_path=FINAL_MODEL_PATH):
    """Return centralized evaluation function called by Flower after each round."""

    def evaluate(server_round: int, parameters: fl.common.NDArrays, config: dict):
        model = get_model(num_classes=2).to(DEVICE)
        params_dict = zip(model.heads.state_dict().keys(), parameters)
        state_dict = OrderedDict({k: torch.tensor(v) for k, v in params_dict})
        model.heads.load_state_dict(state_dict, strict=True)

        loss, accuracy = test(model, testloader, device=DEVICE)

        print("\n" + "=" * 65)
        print(f" [SERVER] HASIL EVALUASI GLOBAL TERPUSAT — PUTARAN {server_round}")
        print(f"  * Centralized Loss     : {loss:.4f}")
        print(f"  * Centralized Accuracy : {accuracy * 100:.2f}%")
        print(f"  * Test Samples Evaluated: {len(testloader.dataset)}")
        print("=" * 65)

        if server_round > 0:
            torch.save(state_dict, save_path)
            print(f" [SERVER] Model global berhasil diperbarui & disimpan di:\n   {save_path}")

        return loss, {"accuracy": accuracy}

    return evaluate


def main():
    parser = argparse.ArgumentParser(description="Flower ViTPoultry Server")
    parser.add_argument("--server-address", type=str, default="0.0.0.0:8080", help="Address to listen on (default: 0.0.0.0:8080)")
    parser.add_argument("--num-rounds", type=int, default=3, help="Number of federated learning rounds (default: 3)")
    parser.add_argument("--min-clients", type=int, default=3, help="Minimum clients required (default: 3)")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size for centralized evaluation")
    args = parser.parse_args()

    print("=" * 70)
    print("      🌸 FLOWER FEDERATED SERVER — ViTPoultry (1 Server & 3 Clients) 🌸")
    print("=" * 70)
    print(f"  * Alamat Server         : {args.server_address}")
    print(f"  * Jumlah Putaran (Round): {args.num_rounds}")
    print(f"  * Syarat Klien Minimum  : {args.min_clients} Klien Terhubung")
    print(f"  * Arsitektur Model      : Vision Transformer ViT-Base-16")
    print(f"  * Strategi Agregasi     : FedAvg (Federated Averaging)")
    print(f"  * Output Bobot Akhir    : {FINAL_MODEL_PATH}")
    print("=" * 70)

    # Centralized evaluation loader on Server
    eval_loader = get_server_eval_dataloader(batch_size=args.batch_size)
    print(f"[SERVER] Centralized test dataset dimuat ({len(eval_loader.dataset)} sampel evaluasi).")

    # Initial global model
    initial_model = get_model(num_classes=2).to(DEVICE)
    initial_head_weights = [val.cpu().numpy() for _, val in initial_model.heads.state_dict().items()]
    initial_parameters = fl.common.ndarrays_to_parameters(initial_head_weights)

    strategy = fl.server.strategy.FedAvg(
        fraction_fit=1.0,  # 100% of available clients (all 3)
        fraction_evaluate=1.0,
        min_fit_clients=args.min_clients,
        min_evaluate_clients=args.min_clients,
        min_available_clients=args.min_clients,
        evaluate_fn=get_evaluate_fn(eval_loader, FINAL_MODEL_PATH),
        on_fit_config_fn=fit_config,
        initial_parameters=initial_parameters,
        fit_metrics_aggregation_fn=fit_metrics_aggregation_fn,
        evaluate_metrics_aggregation_fn=evaluate_metrics_aggregation_fn,
    )

    print(f"\n[SERVER] Server mendengarkan koneksi 3 klien di gRPC port {args.server_address}...")
    print(f"[SERVER] Menunggu 3 klien bergabung (Client 1, Client 2, Client 3)...\n")

    history = fl.server.start_server(
        server_address=args.server_address,
        config=fl.server.ServerConfig(num_rounds=args.num_rounds),
        strategy=strategy,
    )

    print("\n" + "=" * 70)
    print("      🎉 PELATIHAN FEDERATED LEARNING 1 SERVER & 3 KLIEN SELESAI 🎉")
    print("=" * 70)
    print(f"Model akhir telah disimpan di: {FINAL_MODEL_PATH}")
    if history and history.metrics_centralized:
        print("\nRiwayat Akurasi Evaluasi Terpusat per Putaran:")
        if "accuracy" in history.metrics_centralized:
            for r, acc in history.metrics_centralized["accuracy"]:
                print(f"  - Round {r}: {acc * 100:.2f}%")
    print("=" * 70)


if __name__ == "__main__":
    main()
