"""
Fine-tuning do Faster R-CNN no DIOR (Detector.md, seção 6).

    python scripts/finetune_detector.py --amp                 # 12 épocas, lote 4
    python scripts/finetune_detector.py --epochs 1 --max_imagens 16 --saida /tmp/teste   # teste rápido
    python scripts/finetune_detector.py --amp --retomar      # continua da última época concluída

Treina no `train` do DIOR e escolhe o melhor checkpoint pelo mAP@0,5 no `val`.

Saída (pasta --saida, padrão saved_models/dior/):
  best.pth       melhor mAP@0,5 na validação (é o que a geração dos grafos carrega)
  last.pth       última época
  checkpoint.pth estado completo da última época (modelo, otimizador, agendador, histórico),
                 para o --retomar. Sessões com tempo limitado (Kaggle, 12 h) perdem no máximo uma época
  classes.json   lista de classes, na ordem dos índices
  manifest.json  semente, hash das listas de imagens, hiperparâmetros, versões e histórico
"""
import os
import sys
import json
import math
import random
import argparse
from datetime import datetime

import numpy as np
import torch
import torchvision
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torch.utils.data import DataLoader

# Os workers do DataLoader passam os tensores por memória compartilhada. Na estratégia padrão,
# cada tensor em trânsito ocupa um descritor de arquivo, e o limite do servidor (ulimit -n,
# 1.024 no Ubuntu 16.04) estourou na validação. "file_system" não usa descritores.
torch.multiprocessing.set_sharing_strategy("file_system")

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(PROJECT_ROOT)
from src.utils.graph_utils import AERIAL_CLASSES
from src.utils.dior import DIORDataset, collate_fn
from src.utils.detection_eval import mean_average_precision, prever
from src.utils.manifest import descrever_ambiente

# [Escala] Durante o treino, o modelo sorteia a cada lote o lado para o qual redimensiona
# as imagens (de 0,5x a 1,5x dos 800 px do DIOR). Na avaliação, o lado é fixo em 800.
# O maior lado sorteado é ajustável (--escala_max): com 8 GB de GPU, imagens densas (centenas
# de veículos) em 1.200 px podem estourar a memória.
MIN_SIZE_TREINO = tuple(range(400, 1201, 80))
MIN_SIZE_AVALIACAO = (800,)


def get_model_object_detection(num_classes):
    weights = torchvision.models.detection.FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT
    model = torchvision.models.detection.fasterrcnn_resnet50_fpn_v2(weights=weights)

    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)

    return model

def modo_treino(model):
    """
    [DM2] model.train() com TODAS as BatchNorm em eval(). Na variante v2 do torchvision as
    BatchNorm são comuns (não congeladas): com lote de 4, as estatísticas eram atualizadas
    com poucas imagens e chegaram a NaN, o que inutilizou os pesos do fine-tuning antigo.
    Em eval(), elas usam as estatísticas do pré-treino; os pesos (gamma, beta) seguem treinando.
    """
    model.train()
    for modulo in model.modules():
        if isinstance(modulo, torch.nn.BatchNorm2d):
            modulo.eval()
    model.transform.min_size = tuple(t for t in MIN_SIZE_TREINO if t <= ESCALA_MAX)

ESCALA_MAX = 1200

def sem_memoria(erro):
    """
    Falta de memória na GPU. No driver 465 do servidor, o PyTorch 2.4 tenta chamar uma função do
    NVML que esse driver não tem ao montar a mensagem de falta de memória, e o erro chega como
    "nvmlDeviceGetNvLinkRemoteDeviceType ... undefined symbol". As duas formas contam.
    """
    texto = str(erro)
    return isinstance(erro, torch.cuda.OutOfMemoryError) or "out of memory" in texto or "nvmlDeviceGet" in texto

def pesos_finitos(model):
    return all(torch.isfinite(v).all() for v in model.state_dict().values() if v.is_floating_point())

# Hiperparâmetros que precisam ser iguais para continuar um treino. Os que ficam de fora
# (--num_workers, --saida, --overwrite) podem mudar entre sessões sem alterar o resultado.
HP_DO_CHECKPOINT = ("epochs", "batch_size", "lr", "weight_decay", "warmup_iters", "clip_grad",
                    "amp", "seed", "escala_max", "max_imagens", "max_val")

def salvar_checkpoint(caminho, **estado):
    """Gravação atômica: uma sessão que cai no meio do torch.save não deixa um checkpoint pela metade."""
    temporario = caminho + ".tmp"
    torch.save(estado, temporario)
    os.replace(temporario, caminho)

def main():
    parser = argparse.ArgumentParser(description="Fine-tuning do detector no DIOR")
    parser.add_argument("--saida", default=os.path.join(PROJECT_ROOT, "saved_models", "dior"))
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=0.005)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--warmup_iters", type=int, default=500)
    parser.add_argument("--clip_grad", type=float, default=10.0, help="Norma máxima do gradiente")
    parser.add_argument("--amp", action="store_true", help="Precisão mista (só com GPU)")
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--escala_max", type=int, default=1200,
                        help="Maior lado (min_size) sorteado no treino; a escala vai de 400 até este valor. Abaixe se faltar memória")
    parser.add_argument("--max_imagens", type=int, default=None, help="Limita treino e validação (execução de teste)")
    parser.add_argument("--max_val", type=int, default=1000,
                        help="Imagens de validação usadas a cada época (sorteadas uma vez, com a semente). 0 = todas as 5.863")
    parser.add_argument("--overwrite", action="store_true", help="Permite gravar em uma pasta --saida que já tem pesos")
    parser.add_argument("--retomar", action="store_true",
                        help="Continua do checkpoint.pth de --saida, com os mesmos hiperparâmetros")
    args = parser.parse_args()

    caminho_checkpoint = os.path.join(args.saida, "checkpoint.pth")
    if args.retomar and not os.path.exists(caminho_checkpoint):
        raise SystemExit(f"\n[ERRO] --retomar: {caminho_checkpoint} não existe.")
    if os.path.exists(os.path.join(args.saida, "best.pth")) and not (args.overwrite or args.retomar):
        raise SystemExit(f"\n[ERRO] {args.saida} já tem um best.pth. Use --retomar, --overwrite ou outra --saida.")
    os.makedirs(args.saida, exist_ok=True)

    # [DM7] Semente única.
    global ESCALA_MAX
    ESCALA_MAX = args.escala_max
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    usar_amp = args.amp and device.type == "cuda"
    print(f"[*] Treinando no dispositivo: {device} | AMP: {usar_amp}")

    treino = DIORDataset("train", augment=True, max_imagens=args.max_imagens, seed=args.seed)
    validacao = DIORDataset("val", max_imagens=args.max_imagens)
    # A validação a cada época serve só para escolher o melhor checkpoint. Com todas as 5.863
    # imagens ela leva cerca de meia hora por época; uma amostra fixa de 1.000 basta para isso.
    # A medida final do detector é a do DIOR-test (scripts/eval_detector.py --dior).
    if args.max_val and len(validacao) > args.max_val:
        validacao.ids = sorted(random.Random(args.seed).sample(validacao.ids, args.max_val))
    print(f"[*] {len(treino)} imagens de treino, {len(validacao)} de validação")
    loader_treino = DataLoader(treino, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers,
                               collate_fn=collate_fn, drop_last=True)
    loader_validacao = DataLoader(validacao, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers,
                                  collate_fn=collate_fn)

    num_classes = len(AERIAL_CLASSES)
    model = get_model_object_detection(num_classes).to(device)

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params, lr=args.lr, momentum=0.9, weight_decay=args.weight_decay)
    # [DM1] Aquecimento linear e depois degraus (x0,1) em 70% e 90% do treino.
    total_iters = len(loader_treino) * args.epochs
    def fator_lr(it):
        if it < args.warmup_iters:
            return (it + 1) / args.warmup_iters
        return 0.1 ** sum(it >= marco * total_iters for marco in (0.7, 0.9))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, fator_lr)
    scaler = torch.amp.GradScaler(enabled=usar_amp)

    with open(os.path.join(args.saida, "classes.json"), "w", encoding="utf-8") as f:
        json.dump(AERIAL_CLASSES, f, indent=2)

    historico, melhor, retomadas = [], {"epoca": 0, "mAP50": -1.0}, []
    primeira_epoca = 1
    if args.retomar:
        estado = torch.load(caminho_checkpoint, map_location=device, weights_only=False)
        diferentes = {hp: (estado["hiperparametros"][hp], getattr(args, hp)) for hp in HP_DO_CHECKPOINT
                      if estado["hiperparametros"][hp] != getattr(args, hp)}
        if diferentes:
            raise SystemExit(f"\n[ERRO] --retomar com hiperparâmetros diferentes do checkpoint (checkpoint, agora): {diferentes}")
        model.load_state_dict(estado["model"])
        optimizer.load_state_dict(estado["optimizer"])
        scheduler.load_state_dict(estado["scheduler"])
        scaler.load_state_dict(estado["scaler"])
        historico, melhor, retomadas = estado["historico"], estado["melhor"], estado["retomadas"]
        # Os estados dos geradores aleatórios voltam também: a ordem dos lotes e o augmentation
        # das próximas épocas seguem a mesma sequência de um treino sem interrupção.
        random.setstate(estado["rng_python"]); np.random.set_state(estado["rng_numpy"])
        torch.set_rng_state(estado["rng_torch"]); treino.sorteio.setstate(estado["rng_augmentation"])
        if device.type == "cuda" and estado["rng_cuda"] is not None:
            torch.cuda.set_rng_state_all(estado["rng_cuda"])
        primeira_epoca = estado["epoca"] + 1
        retomadas.append({"apos_epoca": estado["epoca"], "data": datetime.now().isoformat(timespec="seconds")})
        print(f"[*] Retomando depois da época {estado['epoca']} (melhor até agora: época {melhor['epoca']}, "
              f"mAP@0,5 = {melhor['mAP50']:.4f})")
        if primeira_epoca > args.epochs:
            print("[*] O treino já estava completo.")
    print(f"[*] Fine-Tuning por {args.epochs} épocas, a partir da época {primeira_epoca}...")

    for epoch in range(primeira_epoca, args.epochs + 1):
        modo_treino(model)
        somas, n_passos, n_pulados, sem_memoria_ids = {}, 0, 0, []

        for i, (images, targets) in enumerate(loader_treino):
            # [DM4] Imagens sem nenhuma caixa válida saem do lote; um lote de 1 imagem é aceito.
            validos = [idx for idx, t in enumerate(targets) if len(t["boxes"]) > 0]
            if not validos:
                continue
            images = [images[idx].to(device) for idx in validos]
            targets = [{k: v.to(device) for k, v in targets[idx].items()} for idx in validos]

            try:
                with torch.autocast(device_type=device.type, enabled=usar_amp):
                    loss_dict = model(images, targets)
                    losses = sum(loss for loss in loss_dict.values())
            except RuntimeError as erro:
                if not sem_memoria(erro):
                    raise
                # Um lote que não cabe na GPU é pulado e registrado (vai para o manifesto). Se
                # isso virar rotina, o treino para: aí é preciso diminuir --escala_max ou o lote.
                sem_memoria_ids += [treino.ids[int(t["image_id"])] for t in targets]
                optimizer.zero_grad(set_to_none=True)
                del images, targets
                torch.cuda.empty_cache()
                if len(sem_memoria_ids) > 100:
                    raise SystemExit(f"\n[ERRO] Falta de memória em {len(sem_memoria_ids)} imagens na época {epoch}. "
                                     f"Rode de novo com --escala_max menor (por exemplo 1000) ou --batch_size 1.")
                continue

            if not torch.isfinite(losses):
                n_pulados += 1
                optimizer.zero_grad(set_to_none=True)
                if n_pulados > 20:
                    raise SystemExit(f"\n[ERRO] Perda não finita em {n_pulados} lotes da época {epoch}. Treino interrompido.")
                continue

            optimizer.zero_grad(set_to_none=True)
            scaler.scale(losses).backward()
            # [DM3] Corte da norma do gradiente, com unscale_ antes (necessário com AMP).
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(params, args.clip_grad)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            n_passos += 1
            for nome, valor in loss_dict.items():
                somas[nome] = somas.get(nome, 0.0) + float(valor)
            if i % 50 == 0:
                componentes = " | ".join(f"{nome.replace('loss_', '')} {float(valor):.3f}" for nome, valor in loss_dict.items())
                print(f"Época [{epoch}/{args.epochs}] | Batch [{i}/{len(loader_treino)}] | lr {scheduler.get_last_lr()[0]:.5f} | "
                      f"Loss: {float(losses):.4f} ({componentes})")

        # Um treino que divergiu não pode virar um arquivo de pesos.
        if not pesos_finitos(model):
            raise SystemExit(f"\n[ERRO] Pesos com NaN ou inf ao fim da época {epoch}. Nada foi salvo nesta época.")

        model.transform.min_size = MIN_SIZE_AVALIACAO
        predicoes, gabaritos = prever(model, loader_validacao, device, descricao=f"Validação da época {epoch}")
        mAP, por_classe = mean_average_precision(predicoes, gabaritos, num_classes)

        if sem_memoria_ids:
            print(f"[!] Época {epoch}: {len(sem_memoria_ids)} imagens puladas por falta de memória na GPU.")
        linha = {"epoca": epoch, "mAP50": mAP, "lotes_pulados": n_pulados, "imagens_sem_memoria": sem_memoria_ids,
                 **{nome: soma / max(1, n_passos) for nome, soma in somas.items()}}
        historico.append(linha)
        print(f"--- Fim da Época {epoch} | Perda média: {sum(somas.values()) / max(1, n_passos):.4f} | mAP@0,5 (val): {mAP:.4f} ---\n")

        # [DM9] Só o melhor e o último.
        torch.save(model.state_dict(), os.path.join(args.saida, "last.pth"))
        if mAP > melhor["mAP50"]:
            melhor = {"epoca": epoch, "mAP50": mAP,
                      "AP50_por_classe": {AERIAL_CLASSES[c]: round(ap, 4) for c, (ap, _) in por_classe.items()}}
            torch.save(model.state_dict(), os.path.join(args.saida, "best.pth"))

        manifesto = {
            "modelo": "fasterrcnn_resnet50_fpn_v2 (torchvision), pré-treinado no COCO, cabeça trocada",
            "classes": AERIAL_CLASSES,
            "hiperparametros": {k: v for k, v in vars(args).items() if k not in ("saida", "overwrite")},
            "min_size_treino": [t for t in MIN_SIZE_TREINO if t <= ESCALA_MAX], "min_size_avaliacao": MIN_SIZE_AVALIACAO,
            "batchnorm": "em eval() durante o treino",
            "dados": {"treino": len(treino), "validacao": len(validacao),
                      "hash_treino": treino.hash_da_lista(), "hash_validacao": validacao.hash_da_lista(),
                      "nomes_ignorados_no_xml": treino.ignorados},
            "melhor": melhor, "historico": historico, "retomadas": retomadas,
            "ambiente": descrever_ambiente(PROJECT_ROOT),
            "data": datetime.now().isoformat(timespec="seconds"),
        }
        with open(os.path.join(args.saida, "manifest.json"), "w", encoding="utf-8") as f:
            json.dump(manifesto, f, indent=2, ensure_ascii=False)

        # Por último: o checkpoint só existe depois que best.pth, last.pth e o manifesto da época estão gravados.
        salvar_checkpoint(caminho_checkpoint, epoca=epoch, model=model.state_dict(), optimizer=optimizer.state_dict(),
                          scheduler=scheduler.state_dict(), scaler=scaler.state_dict(),
                          historico=historico, melhor=melhor, retomadas=retomadas,
                          hiperparametros={hp: getattr(args, hp) for hp in HP_DO_CHECKPOINT},
                          rng_python=random.getstate(), rng_numpy=np.random.get_state(), rng_torch=torch.get_rng_state(),
                          rng_augmentation=treino.sorteio.getstate(),
                          rng_cuda=torch.cuda.get_rng_state_all() if device.type == "cuda" else None)

    if treino.ignorados:
        print(f"[!] Nomes de classe do XML fora de AERIAL_CLASSES (objetos ignorados): {treino.ignorados}")
    print(f"[*] Melhor época: {melhor['epoca']} (mAP@0,5 = {melhor['mAP50']:.4f}). Pesos em '{args.saida}'")

if __name__ == "__main__":
    main()
