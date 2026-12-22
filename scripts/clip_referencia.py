"""
Referência: o CLIP classificando a cena sozinho, sem grafo (decisão do usuário em 10/11/2026, Proximos_passos.md
passo 9). Responde à pergunta "por que não usar só o CLIP?". Não decide nada no método; é uma linha de referência.

    python scripts/clip_referencia.py embeddings      # vetores de imagem de todas as imagens do split.json (CPU ou GPU)
    python scripts/clip_referencia.py avaliar         # zero-shot cru e finetunado, e sonda linear, no teste
    python scripts/clip_referencia.py metricas        # acurácia balanceada, kappa e F1 da sonda, das previsões gravadas

O CLIP vê a imagem original inteira (torre de imagem do ViT-B/32 + projeção). A torre de imagem ficou congelada no
fine-tuning (models/clip_specialized/manifest.json), então os vetores de imagem são os mesmos para o cru e o
finetunado; o subcomando `avaliar` confere isso em algumas imagens.

Três classificadores, todos sobre o mesmo vetor de imagem:
  - zero-shot cru: a cena cujo prompt ("A satellite image of {cena}.") tem o vetor de texto mais parecido, com o
    CLIP sem ajuste;
  - zero-shot finetunado: o mesmo, com a torre de texto do CLIP finetunado (que treinou com as 63.952 imagens de
    treino; nenhuma de validação ou de teste);
  - sonda linear: regressão logística sobre o vetor de imagem, treinada no treino do piloto (13.800 imagens) para a
    comparação com o piloto e no treino completo (63.952) para os finais; C escolhido na validação correspondente.
O teste sai sem as 20 imagens vistas na inspeção, como em scripts/test.py.

Grava em data/validacao/clip_referencia/: metricas.json e preds_{classificador}_{piloto|completo}.csv (imagem,
classe_verdadeira, classe_predita, acertou), no formato das previsões do scripts/test.py.
Os vetores de imagem ficam em data/clip_referencia/emb_imagens.pt (não vão para o git).
"""
import os
import sys
import json
import argparse

import numpy as np
import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(PROJECT_ROOT)
from src.utils.clip_eval import embeddings_de_imagens, embeddings_de_texto
from src.utils.clip_injector import resolver_caminho_clip
from src.utils.clip_table import TEMPLATE_CENA, com_artigo
from src.utils import tabelas

SPLIT_DIR = os.path.join(PROJECT_ROOT, "data")
DATA_DIR = os.path.join(PROJECT_ROOT, "data", "raw", "MLRSNet", "images")
EMB = os.path.join(PROJECT_ROOT, "data", "clip_referencia", "emb_imagens.pt")
SAIDA = os.path.join(PROJECT_ROOT, "data", "validacao", "clip_referencia")
GRADE_C = (0.1, 1.0, 10.0, 100.0)


def ler_split(nome):
    with open(os.path.join(SPLIT_DIR, nome), encoding="utf-8") as f:
        return json.load(f)


def lista(split, conjunto):
    """[(imagem sem extensão, classe, caminho)] de um conjunto, na ordem classe, arquivo."""
    return [(os.path.splitext(a)[0], c, os.path.join(DATA_DIR, c, a))
            for c in split["classes"] for a in sorted(split["splits"][conjunto].get(c, []))]


def carregar_clip(variante, device):
    from transformers import CLIPModel, CLIPProcessor
    caminho = resolver_caminho_clip(variante)
    if not os.path.isdir(caminho) or not os.listdir(caminho):
        raise SystemExit(f"\n[ERRO] Pasta do CLIP ({variante}) não encontrada ou vazia: {caminho}")
    return CLIPModel.from_pretrained(caminho).to(device).eval(), CLIPProcessor.from_pretrained(caminho)


def cmd_embeddings(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(max(1, os.cpu_count() - 1))
    model, processor = carregar_clip("cru", device)
    split = ler_split("split.json")
    feito = torch.load(EMB) if os.path.isfile(EMB) else {}
    for conjunto in ("test", "validation", "train"):
        if conjunto in feito:
            print(f"{conjunto}: já existe ({len(feito[conjunto]['imagens'])} imagens)")
            continue
        itens = lista(split, conjunto)
        with torch.no_grad():
            emb = embeddings_de_imagens(model, processor, [p for _, _, p in itens], device, batch_size=64, descricao=conjunto)
        feito[conjunto] = {"imagens": [n for n, _, _ in itens], "classes": [c for _, c, _ in itens], "emb": emb.half()}
        os.makedirs(os.path.dirname(EMB), exist_ok=True)
        torch.save(feito, EMB + ".tmp")
        os.replace(EMB + ".tmp", EMB)
        print(f"{conjunto}: {len(itens)} imagens gravadas")


def prever_zero_shot(variante, emb, classes, device):
    model, processor = carregar_clip(variante, device)
    prompts = [TEMPLATE_CENA.format(cena=com_artigo(c.replace("_", " "))) for c in classes]
    texto = embeddings_de_texto(model, processor, prompts, device).float()
    return (emb.float() @ texto.T).argmax(dim=1).numpy()


def conferir_torre_de_imagem(device, n=8):
    """O vetor de imagem do CLIP finetunado deve ser o do cru (torre de imagem congelada)."""
    split = ler_split("split.json")
    caminhos = [p for _, _, p in lista(split, "validation")[:n]]
    vetores = []
    for variante in ("cru", "finetunado"):
        model, processor = carregar_clip(variante, device)
        with torch.no_grad():
            vetores.append(embeddings_de_imagens(model, processor, caminhos, device, descricao=f"conferência {variante}"))
    diferenca = float((vetores[0] - vetores[1]).abs().max())
    print(f"Torre de imagem, cru contra finetunado: diferença máxima {diferenca:.2e} em {n} imagens")
    return diferenca


def gravar_preds(nome, imagens, verdadeiras, preditas, classes):
    import csv
    os.makedirs(SAIDA, exist_ok=True)
    with open(os.path.join(SAIDA, f"preds_{nome}.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["imagem", "classe_verdadeira", "classe_predita", "acertou"])
        for img, v, p in zip(imagens, verdadeiras, preditas):
            w.writerow([img, classes[v], classes[p], int(v == p)])


def metricas_das_preds(nome):
    """Métricas de cena de um preds_{nome}.csv, com as mesmas funções de src/utils/metrics.py (o teste dos grafos)."""
    import pandas as pd
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, cohen_kappa_score, f1_score
    p = pd.read_csv(os.path.join(SAIDA, f"preds_{nome}.csv"))
    v, q = p["classe_verdadeira"], p["classe_predita"]
    return {"acc": float(accuracy_score(v, q)), "acc_balanceada": float(balanced_accuracy_score(v, q)),
            "kappa": float(cohen_kappa_score(v, q)), "f1_macro_cena": float(f1_score(v, q, average="macro", zero_division=0))}


def cmd_metricas(args=None):
    """Acrescenta ao metricas.json a acurácia balanceada (média das acurácias por cena), o kappa e o F1 macro da sonda (16/11/2026)."""
    caminho = os.path.join(SAIDA, "metricas.json")
    with open(caminho, encoding="utf-8") as f:
        metricas = json.load(f)
    for escala in ("piloto", "completo"):
        m = metricas_das_preds(f"sonda_{escala}")
        if abs(m["acc"] - metricas[escala]["sonda_teste"]) > 1e-9:
            raise SystemExit(f"\n[ERRO] preds_sonda_{escala}.csv não bate com a acurácia do metricas.json.")
        metricas[escala].update({f"sonda_teste_{k}": v for k, v in m.items() if k != "acc"})
        print(escala, {k: round(100 * v, 2) for k, v in m.items()})
    with open(caminho, "w", encoding="utf-8") as f:
        json.dump(metricas, f, indent=1)
    print(f"Gravado em {caminho}")


def cmd_avaliar(args):
    from sklearn.linear_model import LogisticRegression
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if not os.path.isfile(EMB):
        raise SystemExit("\n[ERRO] Rode antes: python scripts/clip_referencia.py embeddings")
    emb = torch.load(EMB)
    split_total, split_piloto = ler_split("split.json"), ler_split("split_500.json")
    classes = split_total["classes"]
    idx = {c: i for i, c in enumerate(classes)}
    vistas = tabelas.imagens_vistas_no_teste()

    def conjunto(nome_conjunto, split=None):
        """(imagens, rótulos, vetores) do conjunto; com `split`, só as imagens dele (o piloto)."""
        d = emb[nome_conjunto]
        manter = None if split is None else {n for n, _, _ in lista(split, nome_conjunto)}
        sel = [k for k, n in enumerate(d["imagens"]) if (manter is None or n in manter)
               and not (nome_conjunto == "test" and n in vistas)]
        return ([d["imagens"][k] for k in sel], np.array([idx[d["classes"][k]] for k in sel]),
                d["emb"][sel].float())

    metricas = {"torre_de_imagem_diferenca_max": conferir_torre_de_imagem(device)}
    for escala, split in (("piloto", split_piloto), ("completo", None)):
        img_te, y_te, x_te = conjunto("test", split)
        img_va, y_va, x_va = conjunto("validation", split)
        img_tr, y_tr, x_tr = conjunto("train", split)
        m = {"n_treino": len(y_tr), "n_validacao": len(y_va), "n_teste": len(y_te)}
        for variante in ("cru", "finetunado"):
            p = prever_zero_shot(variante, x_te, classes, device)
            m[f"zero_shot_{variante}_teste"] = float((p == y_te).mean())
            gravar_preds(f"zero_shot_{variante}_{escala}", img_te, y_te, p, classes)
        melhor = None
        for C in GRADE_C:
            sonda = LogisticRegression(C=C, max_iter=3000).fit(x_tr.numpy(), y_tr)
            acc_va = float((sonda.predict(x_va.numpy()) == y_va).mean())
            m[f"sonda_C{C:g}_validacao"] = acc_va
            if melhor is None or acc_va > melhor[0]:
                melhor = (acc_va, C, sonda)
        p = melhor[2].predict(x_te.numpy())
        m.update({"sonda_C": melhor[1], "sonda_validacao": melhor[0], "sonda_teste": float((p == y_te).mean())})
        gravar_preds(f"sonda_{escala}", img_te, y_te, p, classes)
        metricas[escala] = m
        print(escala, json.dumps(m, indent=1))
    with open(os.path.join(SAIDA, "metricas.json"), "w", encoding="utf-8") as f:
        json.dump(metricas, f, indent=1)
    print(f"\nGravado em {SAIDA}")
    cmd_metricas()


def main():
    parser = argparse.ArgumentParser(description="O CLIP sozinho como referência (sem grafo)")
    sub = parser.add_subparsers(dest="comando", required=True)
    sub.add_parser("embeddings", help="Vetores de imagem do CLIP de todas as imagens do split.json")
    sub.add_parser("avaliar", help="Zero-shot cru e finetunado e sonda linear, no teste do piloto e no completo")
    sub.add_parser("metricas", help="Acurácia balanceada, kappa e F1 macro da sonda, a partir das previsões gravadas")
    args = parser.parse_args()
    {"embeddings": cmd_embeddings, "avaliar": cmd_avaliar, "metricas": cmd_metricas}[args.comando](args)


if __name__ == "__main__":
    main()
