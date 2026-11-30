"""ViTPoultry Federated Client (1 Server & 3 Clients architecture).

Connects to the Flower central server via gRPC and trains local ViT-Base-16 classification head.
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

from dataset_manager import CLIENT_NAMES, get_client_dataloader
from vitpoultry.task import get_model, test, trainer

# Determine compute device
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


class ViTPoultryClient(fl.client.NumPyClient):
    """Flower NumPyClient for Poultry Health fine-tuning."""

    def __init__(self, client_id: int, client_name: str, batch_size: int = 16, epochs: int = 1, lr: float = 0.01):
        self.client_id = client_id
        self.client_name = client_name
        self.epochs = epochs
        self.lr = lr
        self.batch_size = batch_size

        # Load ViT-Base-16 with frozen backbone & trainable head
        self.model = get_model(num_classes=2).to(DEVICE)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)

        # Local DataLoaders
        self.trainloader = get_client_dataloader(client_id, batch_size=batch_size, is_train=True)
        self.valloader = get_client_dataloader(client_id, batch_size=batch_size, is_train=False)

        print(f"[{self.client_name}] Initialized with {len(self.trainloader.dataset)} train samples & {len(self.valloader.dataset)} val samples on {DEVICE}.")

    def get_parameters(self, config):
        """Extract classification head parameters as a list of NumPy arrays."""
        return [val.cpu().numpy() for _, val in self.model.heads.state_dict().items()]

    def set_parameters(self, parameters):
        """Load received global parameters into local classification head."""
        params_dict = zip(self.model.heads.state_dict().keys(), parameters)
        state_dict = OrderedDict({k: torch.tensor(v) for k, v in params_dict})
        self.model.heads.load_state_dict(state_dict, strict=True)

    def fit(self, parameters, config):
        """Train local model using global weights received from server."""
        server_round = config.get("server_round", "?")
        print(f"\n[{self.client_name}] === Memulai Pelatihan Lokal (Putaran Server {server_round}) ===")
        self.set_parameters(parameters)

        local_epochs = int(config.get("local_epochs", self.epochs))
        loss = trainer(self.model, self.trainloader, self.optimizer, epochs=local_epochs, device=DEVICE)

        print(f"[{self.client_name}] Selesai Putaran {server_round} | Local Train Loss: {loss:.4f} | Sampel: {len(self.trainloader.dataset)}")
        updated_params = self.get_parameters(config)
        return updated_params, len(self.trainloader.dataset), {"train_loss": float(loss)}

    def evaluate(self, parameters, config):
        """Evaluate received global parameters on local validation set."""
        self.set_parameters(parameters)
        loss, accuracy = test(self.model, self.valloader, device=DEVICE)
        print(f"[{self.client_name}] Evaluasi Lokal | Loss: {loss:.4f} | Akurasi: {accuracy * 100:.2f}%")
        return float(loss), len(self.valloader.dataset), {"accuracy": float(accuracy)}


def main():
    parser = argparse.ArgumentParser(description="Flower ViTPoultry Client")
    parser.add_argument("--client-id", type=int, required=True, choices=[1, 2, 3], help="Client ID (1, 2, or 3)")
    parser.add_argument("--server-address", type=str, default="127.0.0.1:8080", help="Flower Server Address (e.g., 127.0.0.1:8080)")
    parser.add_argument("--epochs", type=int, default=1, help="Local epochs per round")
    parser.add_argument("--batch-size", type=int, default=16, help="Local batch size")
    parser.add_argument("--lr", type=float, default=0.01, help="Learning rate")
    args = parser.parse_args()

    client_name = CLIENT_NAMES.get(args.client_id, f"Client-{args.client_id}")

    print("=" * 65)
    print(f"  [FLOWER CLIENT {args.client_id}] {client_name}")
    print(f"  Server Target : {args.server_address}")
    print(f"  Model         : Vision Transformer ViT-Base-16")
    print(f"  Local Epochs  : {args.epochs}")
    print("=" * 65)
    print(f"Menghubungkan ke Server Flower di {args.server_address}...")

    client = ViTPoultryClient(
        client_id=args.client_id,
        client_name=client_name,
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
    )

    fl.client.start_numpy_client(
        server_address=args.server_address,
        client=client,
    )
    print(f"\n[{client_name}] Pelatihan Federated Learning Selesai. Koneksi ditutup.")


if __name__ == "__main__":
    main()
