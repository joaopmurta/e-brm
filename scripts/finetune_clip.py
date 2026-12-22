"""
Fine-tuning do CLIP no MLRSNet (documento do CLIP, seção 6).

    python scripts/finetune_clip.py                       # padrão: 8 épocas, lote 256
    python scripts/finetune_clip.py --epochs 5 --lr 1e-5 --saida models/clip_specialized

O que treina: SÓ a torre de texto (e a projeção de texto). A torre de imagem fica congelada,
porque o GNN usa apenas o embedding de texto da classe detectada. Com a torre de imagem
congelada, as imagens são codificadas UMA vez no início e o treino roda só sobre texto.

Dados: imagens de TREINO do split.json; o melhor checkpoint é escolhido na VALIDAÇÃO.
Nenhuma imagem de teste é usada.

Saída (pasta --saida): modelo e processador do melhor checkpoint + manifest.json com
hiperparâmetros, hash do split e as métricas antes e depois. Em seguida, gere a tabela:
    python scripts/build_clip_table.py --detector dior --clip finetunado
"""
import os
import sys
import json
import math
import random
import argparse
from datetime import datetime

import torch
import torch.nn.functional as F
from transformers import CLIPProcessor, CLIPModel

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(PROJECT_ROOT)
# As legendas vêm do mesmo módulo que gera a tabela do CLIP, para os textos do treino e
# os da tabela terem a mesma forma (item 2.10 do Data_Pipeline_Validation.md).
from src.utils.clip_table import legenda_finetuning, TEMPLATE_CENA, TEMPLATE_OBJETOS, TEMPLATE_CENA_OBJETOS, MAX_TAGS_LEGENDA
from src.utils.clip_eval import amostras_do_split, embeddings_de_imagens, texto_para_embedding, avaliar, SPLIT_JSON
from src.utils.clip_injector import resolver_caminho_clip
from src.utils.manifest import sha256_arquivo, descrever_ambiente


def perda_contrastiva(emb_imagens, emb_textos, legendas, logit_scale):
    """
    Perda do CLIP com VÁRIOS positivos: duas imagens do lote com a MESMA legenda (por exemplo
    "A satellite image of an airport.") são positivas uma da outra. Na perda original, cada
    uma seria um negativo da outra, e o treino empurraria para longe textos idênticos.
    """
    logits = logit_scale * emb_imagens @ emb_textos.T                 # [B, B]
    indice = {}
    grupos = torch.tensor([indice.setdefault(l, len(indice)) for l in legendas], device=logits.device)
    positivos = (grupos[:, None] == grupos[None, :]).float()
    alvo = positivos / positivos.sum(dim=1, keepdim=True)             # distribuição uniforme sobre os positivos
    perda_i2t = -(alvo * F.log_softmax(logits, dim=1)).sum(dim=1).mean()
    perda_t2i = -(alvo * F.log_softmax(logits.T, dim=1)).sum(dim=1).mean()
    return (perda_i2t + perda_t2i) / 2

def grupos_de_parametros(model, weight_decay):
    """Weight decay só nos pesos: biases, LayerNorm e logit_scale ficam de fora (padrão do CLIP)."""
    com, sem = [], []
    for nome, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (sem if p.ndim < 2 or "logit_scale" in nome else com).append(p)
    return [{"params": com, "weight_decay": weight_decay}, {"params": sem, "weight_decay": 0.0}]

def main():
    parser = argparse.ArgumentParser(description="Fine-tuning da torre de texto do CLIP no MLRSNet")
    parser.add_argument("--saida", default=resolver_caminho_clip("finetunado"), help="Pasta do modelo finetunado")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch_size", type=int, default=256, help="Quanto maior, mais negativos por passo")
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--weight_decay", type=float, default=0.1)
    parser.add_argument("--warmup", type=float, default=0.1, help="Fração dos passos com aquecimento linear")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_por_classe", type=int, default=None, help="Limita as imagens por cena (execução de teste)")
    parser.add_argument("--overwrite", action="store_true", help="Permite gravar em uma pasta --saida que já tem um modelo")
    args = parser.parse_args()

    if os.path.isdir(args.saida) and os.listdir(args.saida) and not args.overwrite:
        raise SystemExit(f"\n[ERRO] {args.saida} já tem um modelo. Use --overwrite ou outra --saida.")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    base = resolver_caminho_clip("cru")
    print(f"[*] Dispositivo: {device} | modelo base: {base}")
    model = CLIPModel.from_pretrained(base).to(device)
    processor = CLIPProcessor.from_pretrained(base)

    # Torre de imagem congelada: só o texto treina.
    for nome, p in model.named_parameters():
        p.requires_grad = nome.startswith(("text_model.", "text_projection.")) or nome == "logit_scale"

    treino, classes = amostras_do_split("train", args.max_por_classe)
    validacao, _ = amostras_do_split("validation", args.max_por_classe)
    print(f"[*] {len(treino)} imagens de treino, {len(validacao)} de validação")

    # As imagens passam pelo encoder uma única vez (ele não muda durante o treino).
    model.eval()
    emb_treino = embeddings_de_imagens(model, processor, [c for c, _, _ in treino], device, descricao="Codificando treino")
    emb_validacao = embeddings_de_imagens(model, processor, [c for c, _, _ in validacao], device, descricao="Codificando validação")

    antes, _ = avaliar(model, processor, emb_validacao, validacao, classes, device)
    print(f"[*] Validação ANTES: {json.dumps({k: round(v, 4) for k, v in antes.items()})}")

    passos_por_epoca = math.ceil(len(treino) / args.batch_size)
    total_passos = passos_por_epoca * args.epochs
    passos_warmup = max(1, int(args.warmup * total_passos))
    optimizer = torch.optim.AdamW(grupos_de_parametros(model, args.weight_decay), lr=args.lr)
    # Aquecimento linear e depois cosseno até zero.
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda p: (p + 1) / passos_warmup if p < passos_warmup
                                                  else 0.5 * (1 + math.cos(math.pi * (p - passos_warmup) / max(1, total_passos - passos_warmup))))
    usar_amp = device == "cuda"
    scaler = torch.amp.GradScaler(enabled=usar_amp)
    sorteio = random.Random(args.seed)

    # O critério de seleção é a recuperação imagem -> texto (R@5) na validação: é o que mede o
    # alinhamento do texto com as imagens. O zero-shot de cena fica registrado ao lado.
    criterio = "i2t_R@5"
    melhor, historico = {"epoca": 0, **antes}, []
    os.makedirs(args.saida, exist_ok=True)

    for epoca in range(1, args.epochs + 1):
        model.train()
        ordem = list(range(len(treino)))
        sorteio.shuffle(ordem)
        soma = 0.0
        for inicio in range(0, len(ordem), args.batch_size):
            indices = ordem[inicio:inicio + args.batch_size]
            # Legenda sorteada a cada passo entre os três formatos de clip_table.py, com as tags embaralhadas.
            legendas = [legenda_finetuning(treino[i][1], list(treino[i][2]), sorteio) for i in indices]
            inputs = processor(text=legendas, return_tensors="pt", padding=True, truncation=True).to(device)
            with torch.autocast(device_type=device, enabled=usar_amp):
                emb_textos = texto_para_embedding(model, inputs)
                perda = perda_contrastiva(emb_treino[indices].to(device), emb_textos.float(), legendas,
                                          model.logit_scale.exp().clamp(max=100))
            if not torch.isfinite(perda):
                raise SystemExit(f"\n[ERRO] Perda não finita na época {epoca}. Treino interrompido; nada foi sobrescrito.")
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(perda).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            soma += float(perda)

        metricas, _ = avaliar(model, processor, emb_validacao, validacao, classes, device)
        linha = {"epoca": epoca, "perda_treino": soma / passos_por_epoca, **metricas}
        historico.append(linha)
        print(f"[*] Época {epoca}/{args.epochs} | perda {linha['perda_treino']:.4f} | zero-shot {metricas['zero_shot_cena']:.4f} | "
              f"i2t R@5 {metricas['i2t_R@5']:.4f} | t2i R@5 {metricas['t2i_R@5']:.4f}")

        if metricas[criterio] > melhor[criterio]:
            melhor = {"epoca": epoca, **metricas}
            model.save_pretrained(args.saida)
            processor.save_pretrained(args.saida)

    if melhor["epoca"] == 0:
        print(f"\n[!] Nenhuma época superou o CLIP cru em {criterio} na validação. NENHUM modelo foi salvo.")
    manifesto = {
        "modelo_base": os.path.relpath(base, PROJECT_ROOT),
        "treinado": "torre de texto + text_projection + logit_scale (torre de imagem congelada)",
        "hiperparametros": {k: v for k, v in vars(args).items() if k not in ("saida", "overwrite")},
        "legendas": {"templates": [TEMPLATE_CENA, TEMPLATE_OBJETOS, TEMPLATE_CENA_OBJETOS], "max_tags": MAX_TAGS_LEGENDA},
        "dados": {"split_sha256": sha256_arquivo(SPLIT_JSON), "n_treino": len(treino), "n_validacao": len(validacao)},
        "criterio_de_selecao": criterio,
        "validacao_antes": antes,
        "melhor": melhor,
        "historico": historico,
        "ambiente": descrever_ambiente(PROJECT_ROOT),
        "data": datetime.now().isoformat(timespec="seconds"),
    }
    with open(os.path.join(args.saida, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifesto, f, indent=2, ensure_ascii=False)

    if melhor["epoca"] > 0:
        print(f"\n[+] Melhor época: {melhor['epoca']} ({criterio} {antes[criterio]:.4f} -> {melhor[criterio]:.4f}). Salvo em {args.saida}")
        print("[+] Gere a tabela: python scripts/build_clip_table.py --detector dior --clip finetunado")

if __name__ == "__main__":
    main()
