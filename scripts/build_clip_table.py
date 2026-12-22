"""
Gera a tabela do CLIP por classe do detector (item 2.10).

    python scripts/build_clip_table.py --detector dior --clip cru

Grava data/clip_tables/clip_table_{detector}_{clip}.pt. Roda uma vez por detector e por
variante do CLIP; o gerador de grafos não usa o CLIP.
"""
import os
import sys
import argparse
import torch

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.utils.clip_table import gerar_tabela, CLASSES_DO_DETECTOR

def main():
    parser = argparse.ArgumentParser(description="Tabela de embeddings do CLIP por classe do detector")
    parser.add_argument("--detector", required=True, choices=sorted(CLASSES_DO_DETECTOR))
    parser.add_argument("--clip", required=True, choices=["cru", "finetunado"])
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    caminho = gerar_tabela(args.detector, args.clip, device=device)

    arquivo = torch.load(caminho, map_location="cpu")
    print(f"Tabela gravada em {caminho}: {tuple(arquivo['tabela'].shape)}")
    for rotulo, prompt in zip(arquivo["classes"], arquivo["prompts"]):
        if prompt is not None:
            print(f"  {rotulo:28s} -> {prompt}")

if __name__ == "__main__":
    main()
