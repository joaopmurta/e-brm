"""
Avaliação do CLIP (documento do CLIP, seção 7). Rode antes e depois do fine-tuning.

    python scripts/eval_clip.py --clip cru
    python scripts/eval_clip.py --clip finetunado

Mede, nas imagens de VALIDAÇÃO do split.json:
  - zero-shot de cena (46 prompts) e recuperação imagem <-> texto (R@1 e R@5);
e, sem imagens, a sanidade dos embeddings de classe do detector (os mesmos da tabela):
  - norma de cada vetor e os vizinhos mais parecidos de cada classe.

Grava data/validacao/clip_{variante}/metricas.json, zero_shot_por_cena.csv e vizinhos_{detector}.csv.
"""
import os
import sys
import csv
import json
import argparse

import torch
from transformers import CLIPProcessor, CLIPModel

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(PROJECT_ROOT)
from src.utils.clip_eval import amostras_do_split, embeddings_de_imagens, embeddings_de_texto, avaliar
from src.utils.clip_injector import resolver_caminho_clip
from src.utils.clip_table import prompts_do_detector, CLASSES_DO_DETECTOR


def main():
    parser = argparse.ArgumentParser(description="Avaliação do CLIP na validação do MLRSNet")
    parser.add_argument("--clip", required=True, choices=["cru", "finetunado"])
    parser.add_argument("--split", default="validation", choices=["train", "validation"],
                        help="Conjunto avaliado. O teste nunca é usado aqui")
    parser.add_argument("--max_por_classe", type=int, default=None, help="Limita as imagens por cena (execução de teste)")
    args = parser.parse_args()

    caminho = resolver_caminho_clip(args.clip)
    if not os.path.isdir(caminho) or not os.listdir(caminho):
        raise SystemExit(f"\n[ERRO] Pasta do CLIP ({args.clip}) não encontrada ou vazia: {caminho}")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = CLIPModel.from_pretrained(caminho).to(device).eval()
    processor = CLIPProcessor.from_pretrained(caminho)

    saida = os.path.join(PROJECT_ROOT, "data", "validacao", f"clip_{args.clip}")
    os.makedirs(saida, exist_ok=True)

    amostras, classes = amostras_do_split(args.split, args.max_por_classe)
    emb_imagens = embeddings_de_imagens(model, processor, [c for c, _, _ in amostras], device)
    metricas, por_cena = avaliar(model, processor, emb_imagens, amostras, classes, device)
    metricas.update({"clip": args.clip, "caminho": os.path.relpath(caminho, PROJECT_ROOT), "split": args.split,
                     "projection_dim": model.config.projection_dim})

    # Sanidade dos embeddings de classe do detector (seção 7 do documento do CLIP).
    for detector in sorted(CLASSES_DO_DETECTOR):
        prompts = prompts_do_detector(detector)
        nomes = [n for n, p in zip(CLASSES_DO_DETECTOR[detector], prompts) if p is not None]
        emb = embeddings_de_texto(model, processor, [p for p in prompts if p is not None], device)
        similaridade = emb @ emb.T
        fora_da_diagonal = similaridade[~torch.eye(len(nomes), dtype=torch.bool)]
        metricas[f"classes_{detector}"] = {
            "norma_min": float(emb.norm(dim=1).min()), "norma_max": float(emb.norm(dim=1).max()),
            "similaridade_media_entre_classes": float(fora_da_diagonal.mean()),
            "similaridade_max_entre_classes": float(fora_da_diagonal.max()),
        }
        with open(os.path.join(saida, f"vizinhos_{detector}.csv"), "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["classe", "vizinho_1", "sim_1", "vizinho_2", "sim_2", "vizinho_3", "sim_3"])
            for i, nome in enumerate(nomes):
                topo = similaridade[i].topk(min(4, len(nomes)))
                vizinhos = [(nomes[j], round(float(s), 3)) for s, j in zip(topo.values, topo.indices) if j != i][:3]
                writer.writerow([nome] + [valor for par in vizinhos for valor in par])

    with open(os.path.join(saida, "metricas.json"), "w", encoding="utf-8") as f:
        json.dump(metricas, f, indent=2, ensure_ascii=False)
    with open(os.path.join(saida, "zero_shot_por_cena.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["classe_cena", "acuracia_zero_shot"])
        writer.writerows(sorted(((c, round(a, 4)) for c, a in por_cena.items()), key=lambda par: par[1]))

    print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in metricas.items()}, indent=2, ensure_ascii=False))
    print(f"\nRelatórios em {saida}")

if __name__ == "__main__":
    main()
