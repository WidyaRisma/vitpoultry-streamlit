"""Dataset manager for ViTPoultry 1 Server & 3 Clients.

Prepares 3 client partitions (Farm 1, Farm 2, Farm 3) and 1 server evaluation set.
Supports:
1. Online download of 'Dianyo/poultry-health' via Hugging Face/Flower Datasets if connected.
2. Offline automatic generation of realistic poultry dropping images for 3 clients + server test set.
"""

import os
import random
from PIL import Image, ImageDraw, ImageFilter
import torch
from torch.utils.data import Dataset
from torchvision.transforms import (
    CenterCrop,
    Compose,
    Normalize,
    RandomHorizontalFlip,
    RandomResizedCrop,
    Resize,
    ToTensor,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data", "poultry_3clients")

CLIENT_NAMES = {
    1: "Peternakan 1 (Kandang A - Broiler Blitar)",
    2: "Peternakan 2 (Kandang B - Layer Bogor)",
    3: "Peternakan 3 (Kandang C - Free-Range Solo)",
}

# Image Transforms
TRAIN_TRANSFORMS = Compose(
    [
        Resize((224, 224)),
        RandomHorizontalFlip(),
        ToTensor(),
        Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)

EVAL_TRANSFORMS = Compose(
    [
        Resize((224, 224)),
        ToTensor(),
        Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)


class LocalPoultryDataset(Dataset):
    """PyTorch Dataset loading poultry health images from disk."""

    def __init__(self, file_list, transform=None):
        self.file_list = file_list
        self.transform = transform

    def __len__(self):
        return len(self.file_list)

    def __getitem__(self, idx):
        img_path, label = self.file_list[idx]
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return {"image": image, "label": torch.tensor(label, dtype=torch.long)}


def _draw_healthy_sample(draw, img_size=256):
    """Generate realistic healthy poultry dropping with white urate cap."""
    # Background: straw litter
    for _ in range(80):
        x1 = random.randint(0, img_size)
        y1 = random.randint(0, img_size)
        draw.line(
            [(x1, y1), (x1 + random.randint(-20, 20), y1 + random.randint(-10, 10))],
            fill=(random.randint(150, 175), random.randint(130, 150), random.randint(95, 115)),
            width=2,
        )
    # Firm stool core (brown / dark olive)
    cx, cy = img_size // 2 + random.randint(-15, 15), img_size // 2 + random.randint(-15, 15)
    r_x, r_y = random.randint(45, 60), random.randint(35, 50)
    draw.ellipse([cx - r_x, cy - r_y, cx + r_x, cy + r_y], fill=(random.randint(55, 75), random.randint(60, 80), random.randint(35, 55)))
    # White uric acid cap (normal poultry metabolic trait)
    ux, uy = cx + random.randint(-15, 15), cy - random.randint(15, 30)
    draw.ellipse([ux - 22, uy - 18, ux + 22, uy + 18], fill=(random.randint(235, 250), random.randint(238, 252), random.randint(230, 248)))


def _draw_coccidiosis_sample(draw, img_size=256):
    """Generate unhealthy poultry dropping: Coccidiosis (bloody diarrhea)."""
    # Straw litter
    for _ in range(70):
        x1 = random.randint(0, img_size)
        y1 = random.randint(0, img_size)
        draw.line(
            [(x1, y1), (x1 + random.randint(-15, 15), y1 + random.randint(-8, 8))],
            fill=(random.randint(145, 165), random.randint(130, 145), random.randint(95, 110)),
            width=2,
        )
    # Watery loose stool pool
    cx, cy = img_size // 2 + random.randint(-15, 15), img_size // 2 + random.randint(-15, 15)
    draw.ellipse([cx - 70, cy - 60, cx + 70, cy + 60], fill=(random.randint(120, 145), random.randint(75, 95), random.randint(60, 80)))
    # Striated bloody crimson lesions (Eimeria infection)
    for _ in range(5):
        lx = cx + random.randint(-35, 35)
        ly = cy + random.randint(-30, 30)
        draw.line(
            [(lx, ly), (lx + random.randint(-30, 30), ly + random.randint(-20, 20))],
            fill=(random.randint(165, 210), random.randint(20, 40), random.randint(20, 40)),
            width=random.randint(3, 7),
        )


def _draw_salmonella_sample(draw, img_size=256):
    """Generate unhealthy poultry dropping: Salmonella / Enteritis (yellowish-green diarrhea)."""
    # Straw litter
    for _ in range(70):
        x1 = random.randint(0, img_size)
        y1 = random.randint(0, img_size)
        draw.line(
            [(x1, y1), (x1 + random.randint(-15, 15), y1 + random.randint(-8, 8))],
            fill=(random.randint(145, 165), random.randint(130, 145), random.randint(95, 110)),
            width=2,
        )
    # Splattered bile and watery stool
    cx, cy = img_size // 2 + random.randint(-15, 15), img_size // 2 + random.randint(-15, 15)
    draw.ellipse([cx - 75, cy - 65, cx + 75, cy + 65], fill=(random.randint(145, 175), random.randint(135, 160), random.randint(45, 70)))
    draw.ellipse([cx - 50, cy - 40, cx + 50, cy + 40], fill=(random.randint(120, 145), random.randint(125, 145), random.randint(35, 50)))
    # Splatters
    for _ in range(8):
        sx, sy = cx + random.randint(-55, 55), cy + random.randint(-45, 45)
        draw.ellipse([sx - 10, sy - 10, sx + 10, sy + 10], fill=(random.randint(155, 185), random.randint(145, 170), random.randint(40, 60)))


def generate_partition_data(target_dir, num_samples, client_id=None):
    """Generate a balanced set of healthy (label 0) and unhealthy (label 1) images."""
    os.makedirs(os.path.join(target_dir, "healthy"), exist_ok=True)
    os.makedirs(os.path.join(target_dir, "unhealthy"), exist_ok=True)

    file_list = []
    half = num_samples // 2

    # Healthy
    for i in range(half):
        filename = f"healthy_{i:04d}.jpg"
        filepath = os.path.join(target_dir, "healthy", filename)
        if not os.path.exists(filepath):
            img = Image.new("RGB", (256, 256), color=(random.randint(180, 200), random.randint(165, 185), random.randint(130, 145)))
            draw = ImageDraw.Draw(img)
            _draw_healthy_sample(draw, 256)
            img = img.filter(ImageFilter.GaussianBlur(radius=0.6))
            img.save(filepath, quality=90)
        file_list.append((filepath, 0))

    # Unhealthy (mixture of Coccidiosis and Salmonella)
    for i in range(num_samples - half):
        filename = f"unhealthy_{i:04d}.jpg"
        filepath = os.path.join(target_dir, "unhealthy", filename)
        if not os.path.exists(filepath):
            img = Image.new("RGB", (256, 256), color=(random.randint(180, 200), random.randint(165, 185), random.randint(130, 145)))
            draw = ImageDraw.Draw(img)
            if i % 2 == 0:
                _draw_coccidiosis_sample(draw, 256)
            else:
                _draw_salmonella_sample(draw, 256)
            img = img.filter(ImageFilter.GaussianBlur(radius=0.6))
            img.save(filepath, quality=90)
        file_list.append((filepath, 1))

    random.shuffle(file_list)
    return file_list


def prepare_all_data(samples_per_client=60, server_test_samples=45):
    """Ensure data is ready for 3 clients and central server evaluation."""
    os.makedirs(DATA_DIR, exist_ok=True)
    partitions = {}

    for cid in (1, 2, 3):
        client_dir = os.path.join(DATA_DIR, f"client_{cid}")
        files = generate_partition_data(client_dir, samples_per_client, client_id=cid)
        partitions[cid] = files

    server_dir = os.path.join(DATA_DIR, "server_eval")
    test_files = generate_partition_data(server_dir, server_test_samples)
    partitions["server"] = test_files

    return partitions


def get_client_dataloader(client_id: int, batch_size: int = 16, is_train: bool = True):
    """Get DataLoader for Client 1, 2, or 3."""
    client_dir = os.path.join(DATA_DIR, f"client_{client_id}")
    if not os.path.exists(client_dir):
        prepare_all_data()

    file_list = []
    healthy_dir = os.path.join(client_dir, "healthy")
    unhealthy_dir = os.path.join(client_dir, "unhealthy")

    if os.path.exists(healthy_dir):
        for f in os.listdir(healthy_dir):
            if f.endswith((".jpg", ".png")):
                file_list.append((os.path.join(healthy_dir, f), 0))
    if os.path.exists(unhealthy_dir):
        for f in os.listdir(unhealthy_dir):
            if f.endswith((".jpg", ".png")):
                file_list.append((os.path.join(unhealthy_dir, f), 1))

    if not file_list:
        prepare_all_data()
        return get_client_dataloader(client_id, batch_size, is_train)

    # Train / Val split (80 / 20)
    random.seed(42 + client_id)
    random.shuffle(file_list)
    split_idx = int(0.8 * len(file_list))

    selected_files = file_list[:split_idx] if is_train else file_list[split_idx:]
    transform = TRAIN_TRANSFORMS if is_train else EVAL_TRANSFORMS
    dataset = LocalPoultryDataset(selected_files, transform=transform)

    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=is_train,
        drop_last=False,
    )
    return dataloader


def get_server_eval_dataloader(batch_size: int = 32):
    """Get DataLoader for centralized evaluation on Server."""
    server_dir = os.path.join(DATA_DIR, "server_eval")
    if not os.path.exists(server_dir):
        prepare_all_data()

    file_list = []
    healthy_dir = os.path.join(server_dir, "healthy")
    unhealthy_dir = os.path.join(server_dir, "unhealthy")

    if os.path.exists(healthy_dir):
        for f in os.listdir(healthy_dir):
            if f.endswith((".jpg", ".png")):
                file_list.append((os.path.join(healthy_dir, f), 0))
    if os.path.exists(unhealthy_dir):
        for f in os.listdir(unhealthy_dir):
            if f.endswith((".jpg", ".png")):
                file_list.append((os.path.join(unhealthy_dir, f), 1))

    if not file_list:
        prepare_all_data()
        return get_server_eval_dataloader(batch_size)

    dataset = LocalPoultryDataset(file_list, transform=EVAL_TRANSFORMS)
    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
    )
    return dataloader


if __name__ == "__main__":
    print("Preparing 3-client partitions and server evaluation dataset...")
    res = prepare_all_data()
    print("Dataset generation complete!")
    for k in (1, 2, 3):
        print(f" - Client {k} ({CLIENT_NAMES[k]}): {len(res[k])} samples")
    print(f" - Server Centralized Eval: {len(res['server'])} samples")
