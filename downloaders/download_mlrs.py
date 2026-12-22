"""
Baixa o MLRSNet do Kaggle para data/raw/MLRSNet/.

    python downloaders/download_mlrs.py
"""
import os
import sys
from kaggle_utils import RAW_DIR, baixar, conferir

DESTINO = os.path.join(RAW_DIR, "MLRSNet")
# Identificador do repositório no Kaggle que contém o MLRSNet completo
DATASET = "vigneshwar472/mlrs-net"

def main():
    print("Iniciando o download do MLRSNet...")
    if not baixar(DATASET, DESTINO):
        sys.exit(1)
    ok = conferir(DESTINO, {
        "images": "46 pastas de classe com os .jpg; lida pela geração dos grafos",
        "labels": "um .csv por classe (image_id, labels); lido pelo fine-tuning do CLIP e pelo treino",
    })
    if ok:
        n_classes = len([d for d in os.listdir(os.path.join(DESTINO, "images")) if os.path.isdir(os.path.join(DESTINO, "images", d))])
        print(f"{n_classes} classes de cena em images/ (esperado: 46).")
        print("A pasta splits/ que vem no download NÃO é usada: o projeto usa data/split.json (item 1.1-A do documento do pipeline).")
    sys.exit(0 if ok else 1)

if __name__ == "__main__":
    main()
