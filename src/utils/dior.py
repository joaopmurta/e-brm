"""
Dataset DIOR para o detector (fine-tuning e avaliação). Detector.md, seções 3 e 6.

Estrutura esperada em data/raw/DIOR (a do download do Kaggle):
  ImageSets/Main/{train,val,test}.txt
  JPEGImages-trainval/JPEGImages-trainval/*.jpg     JPEGImages-test/JPEGImages-test/*.jpg
  Annotations/Annotations/Horizontal Bounding Boxes/*.xml
"""
import os
import random
import hashlib
import xml.etree.ElementTree as ET

import torch
from PIL import Image
import torch.nn.functional as F_torch
from torchvision.transforms import functional as F
from torchvision.transforms import ColorJitter

from src.utils.graph_utils import AERIAL_CLASSES

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DIOR_DIR = os.path.join(PROJECT_ROOT, "data", "raw", "DIOR")


def _primeira_pasta(candidatas, extensao, descricao):
    for p in candidatas:
        if os.path.isdir(p) and any(f.endswith(extensao) for f in os.listdir(p)):
            return p
    raise FileNotFoundError(f"[!] Pasta com {descricao} não encontrada. Procurei em: {candidatas}")

class DIORDataset(torch.utils.data.Dataset):
    def __init__(self, split, root_dir=DIOR_DIR, augment=False, max_imagens=None, seed=42):
        """
        split: 'train', 'val' ou 'test' (as listas oficiais em ImageSets/Main).
        augment: aplica as transformações de treino (só no conjunto de treino).
        """
        self.augment = augment
        self.sorteio = random.Random(seed)
        self.cor = ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2)

        sufixo = "test" if split == "test" else "trainval"
        self.imgs_dir = _primeira_pasta([os.path.join(root_dir, f"JPEGImages-{sufixo}", f"JPEGImages-{sufixo}"),
                                         os.path.join(root_dir, f"JPEGImages-{sufixo}"),
                                         os.path.join(root_dir, "JPEGImages")], ".jpg", "imagens .jpg")
        self.annots_dir = _primeira_pasta([os.path.join(root_dir, "Annotations", "Annotations", "Horizontal Bounding Boxes"),
                                           os.path.join(root_dir, "Annotations", "Horizontal Bounding Boxes"),
                                           os.path.join(root_dir, "Annotations")], ".xml", "anotações .xml")
        with open(os.path.join(root_dir, "ImageSets", "Main", f"{split}.txt")) as f:
            self.ids = sorted(linha.strip() for linha in f if linha.strip())
        if max_imagens:
            self.ids = self.ids[:max_imagens]

        self.class_to_idx = {cls_name: i for i, cls_name in enumerate(AERIAL_CLASSES)}
        # [DM6] Nomes do XML que não estão em AERIAL_CLASSES são contados, não descartados em silêncio.
        self.ignorados = {}

    def hash_da_lista(self):
        return hashlib.sha256("\n".join(self.ids).encode()).hexdigest()

    def ler_anotacao(self, img_id, W, H):
        boxes, labels = [], []
        for obj in ET.parse(os.path.join(self.annots_dir, f"{img_id}.xml")).getroot().findall('object'):
            name = obj.find('name').text
            if name not in self.class_to_idx:
                self.ignorados[name] = self.ignorados.get(name, 0) + 1
                continue
            bndbox = obj.find('bndbox')
            xmin, ymin, xmax, ymax = (float(bndbox.find(k).text) for k in ("xmin", "ymin", "xmax", "ymax"))
            xmin, xmax = sorted((max(0.0, min(xmin, W - 1.0)), max(0.0, min(xmax, W - 1.0))))
            ymin, ymax = sorted((max(0.0, min(ymin, H - 1.0)), max(0.0, min(ymax, H - 1.0))))
            if (xmax - xmin) >= 4.0 and (ymax - ymin) >= 4.0:
                boxes.append([xmin, ymin, xmax, ymax])
                labels.append(self.class_to_idx[name])
        return (torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4), torch.tensor(labels, dtype=torch.int64))

    def aumentar(self, img, boxes):
        """
        [DM5] Flips, rotação de 90°, variação de cor e, com probabilidade 0,5, redução para
        256-512 px seguida de ampliação de volta, que imita as imagens do MLRSNet (256 px
        ampliados pelo detector). A escala aleatória é feita pelo próprio modelo (min_size
        sorteado a cada lote, ver finetune_detector.py). `img` é um tensor [3, H, W].
        """
        _, H, W = img.shape
        if self.sorteio.random() < 0.5:                       # flip horizontal
            img = img.flip(-1)
            boxes = torch.stack([W - boxes[:, 2], boxes[:, 1], W - boxes[:, 0], boxes[:, 3]], dim=1)
        if self.sorteio.random() < 0.5:                       # flip vertical
            img = img.flip(-2)
            boxes = torch.stack([boxes[:, 0], H - boxes[:, 3], boxes[:, 2], H - boxes[:, 1]], dim=1)
        for _ in range(self.sorteio.randrange(4)):            # rotações de 90° (anti-horário)
            img = img.rot90(1, dims=(-2, -1))
            boxes = torch.stack([boxes[:, 1], W - boxes[:, 2], boxes[:, 3], W - boxes[:, 0]], dim=1)
            H, W = W, H
        img = self.cor(img)
        if self.sorteio.random() < 0.5:
            lado = self.sorteio.randint(256, 512)
            pequena = F_torch.interpolate(img[None], size=(lado, lado), mode="bilinear", align_corners=False, antialias=True)
            img = F_torch.interpolate(pequena, size=(H, W), mode="bilinear", align_corners=False)[0].clamp(0, 1)
        return img, boxes

    def __getitem__(self, idx):
        img_id = self.ids[idx]
        img = Image.open(os.path.join(self.imgs_dir, f"{img_id}.jpg")).convert("RGB")
        W, H = img.size
        boxes, labels = self.ler_anotacao(img_id, W, H)
        img_tensor = F.to_tensor(img)
        if self.augment:
            img_tensor, boxes = self.aumentar(img_tensor, boxes)
        return img_tensor, {"boxes": boxes, "labels": labels, "image_id": torch.tensor([idx])}

    def __len__(self):
        return len(self.ids)

def collate_fn(batch):
    return tuple(zip(*batch))
