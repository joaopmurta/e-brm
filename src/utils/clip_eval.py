"""
Embeddings e métricas do CLIP, usados pelo fine-tuning (scripts/finetune_clip.py) e pela
avaliação (scripts/eval_clip.py). Documento do CLIP, seções 6 e 7.
"""
import os
import ast
import json
import torch
import pandas as pd
from PIL import Image
from tqdm import tqdm

from src.utils.clip_table import TEMPLATE_CENA, TEMPLATE_CENA_OBJETOS, com_artigo

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DATA_DIR = os.path.join(PROJECT_ROOT, "data", "raw", "MLRSNet")
SPLIT_JSON = os.path.join(PROJECT_ROOT, "data", "split.json")


def amostras_do_split(split_name, max_por_classe=None, split_json=SPLIT_JSON, data_dir=DATA_DIR):
    """
    Lista de (caminho da imagem, cena, tags de objeto) de um conjunto do split.json. As tags
    vêm de data/raw/MLRSNet/labels/{cena}.csv (colunas image_id, labels).
    `max_por_classe` pega só as primeiras de cada cena (execuções rápidas).
    """
    with open(split_json, encoding="utf-8") as f:
        split = json.load(f)
    amostras = []
    for cena in split["classes"]:
        arquivos = sorted(split["splits"][split_name].get(cena, []))[:max_por_classe]
        rotulos = pd.read_csv(os.path.join(data_dir, "labels", f"{cena}.csv")).set_index("image_id")["labels"]
        for arquivo in arquivos:
            tags = ast.literal_eval(rotulos[os.path.splitext(arquivo)[0]])
            amostras.append((os.path.join(data_dir, "images", cena, arquivo), cena, tags))
    return amostras, split["classes"]

def texto_para_embedding(model, inputs):
    """
    Encoder de texto + projeção, normalizado. É o que get_text_features faz no transformers
    4.x; escrito por extenso porque, no 5.x, ele deixou de devolver um tensor.
    """
    saida = model.text_model(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"])
    features = model.text_projection(saida.pooler_output)
    return features / features.norm(p=2, dim=-1, keepdim=True)

@torch.no_grad()
def embeddings_de_texto(model, processor, textos, device, batch_size=256):
    partes = []
    for i in range(0, len(textos), batch_size):
        inputs = processor(text=textos[i:i + batch_size], return_tensors="pt", padding=True, truncation=True).to(device)
        partes.append(texto_para_embedding(model, inputs).float().cpu())
    return torch.cat(partes)

@torch.no_grad()
def embeddings_de_imagens(model, processor, caminhos, device, batch_size=128, descricao="Imagens"):
    """Encoder de imagem + projeção, normalizado. [n, 512] em CPU."""
    partes = []
    for i in tqdm(range(0, len(caminhos), batch_size), desc=descricao):
        imagens = [Image.open(c).convert("RGB") for c in caminhos[i:i + batch_size]]
        pixels = processor(images=imagens, return_tensors="pt")["pixel_values"].to(device)
        features = model.visual_projection(model.vision_model(pixel_values=pixels).pooler_output)
        partes.append((features / features.norm(p=2, dim=-1, keepdim=True)).float().cpu())
    return torch.cat(partes)

def legenda_fixa(cena, tags):
    """Legenda determinística de uma imagem (cena + tags em ordem alfabética), usada na recuperação."""
    cena = com_artigo(cena.replace("_", " "))
    objetos = ", ".join(sorted(tag.replace("_", " ") for tag in tags))
    return TEMPLATE_CENA_OBJETOS.format(cena=cena, objetos=objetos) if objetos else TEMPLATE_CENA.format(cena=cena)

@torch.no_grad()
def avaliar(model, processor, emb_imagens, amostras, classes, device):
    """
    Métricas sobre um conjunto cujas imagens já foram codificadas (`emb_imagens`):
      - zero-shot de cena: a imagem é classificada pelo prompt de cena mais parecido (46 prompts);
      - recuperação imagem -> texto e texto -> imagem (R@1 e R@5) sobre as legendas distintas.
        Várias imagens podem ter a mesma legenda: o acerto é recuperar UMA legenda/imagem correta.
    """
    model.eval()
    # Zero-shot de cena
    prompts = [TEMPLATE_CENA.format(cena=com_artigo(c.replace("_", " "))) for c in classes]
    emb_cenas = embeddings_de_texto(model, processor, prompts, device)
    indice_da_cena = {c: i for i, c in enumerate(classes)}
    alvo = torch.tensor([indice_da_cena[cena] for _, cena, _ in amostras])
    predito = (emb_imagens @ emb_cenas.T).argmax(dim=1)
    acertos = predito == alvo
    por_cena = {c: float(acertos[alvo == i].float().mean()) for c, i in indice_da_cena.items() if (alvo == i).any()}

    # Recuperação
    legendas = [legenda_fixa(cena, tags) for _, cena, tags in amostras]
    distintas = sorted(set(legendas))
    indice_da_legenda = {l: i for i, l in enumerate(distintas)}
    alvo_legenda = torch.tensor([indice_da_legenda[l] for l in legendas])
    emb_legendas = embeddings_de_texto(model, processor, distintas, device)
    similaridade = emb_imagens @ emb_legendas.T                      # [imagens, legendas]

    k = min(5, len(distintas))
    topo_textos = similaridade.topk(k, dim=1).indices                # para cada imagem, as legendas mais parecidas
    i2t = topo_textos == alvo_legenda[:, None]
    topo_imagens = similaridade.T.topk(min(5, len(amostras)), dim=1).indices   # para cada legenda, as imagens mais parecidas
    t2i = alvo_legenda[topo_imagens] == torch.arange(len(distintas))[:, None]

    return {
        "n_imagens": len(amostras), "n_legendas_distintas": len(distintas),
        "zero_shot_cena": float(acertos.float().mean()),
        "zero_shot_cena_balanceada": sum(por_cena.values()) / len(por_cena),
        "i2t_R@1": float(i2t[:, 0].float().mean()), "i2t_R@5": float(i2t.any(dim=1).float().mean()),
        "t2i_R@1": float(t2i[:, 0].float().mean()), "t2i_R@5": float(t2i.any(dim=1).float().mean()),
    }, por_cena
