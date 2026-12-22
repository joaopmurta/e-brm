"""
Baixa o DIOR do Kaggle para data/raw/DIOR/ (usado só no fine-tuning e na avaliação do detector).

    python downloaders/download_dior.py
"""
import os
import sys
from kaggle_utils import RAW_DIR, baixar, conferir

DESTINO = os.path.join(RAW_DIR, "DIOR")
# Identificador de um repositório no Kaggle que contém o DIOR
DATASET = "larbisck/dior-dataset"

def main():
    print("Iniciando o download do dataset DIOR...")
    if not baixar(DATASET, DESTINO):
        sys.exit(1)
    # Os caminhos que src/utils/dior.py lê.
    ok = conferir(DESTINO, {
        os.path.join("ImageSets", "Main", "train.txt"): "lista oficial de treino",
        os.path.join("ImageSets", "Main", "val.txt"): "lista oficial de validação",
        os.path.join("ImageSets", "Main", "test.txt"): "lista oficial de teste",
        os.path.join("JPEGImages-trainval", "JPEGImages-trainval"): "imagens de treino e validação",
        os.path.join("JPEGImages-test", "JPEGImages-test"): "imagens de teste",
        os.path.join("Annotations", "Annotations", "Horizontal Bounding Boxes"): "anotações .xml (caixas horizontais)",
    })
    sys.exit(0 if ok else 1)

if __name__ == "__main__":
    main()
