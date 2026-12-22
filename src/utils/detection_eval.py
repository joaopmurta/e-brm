"""
mAP@0,5 para o detector (Detector.md, seção 7a), sem dependências externas.

AP por classe no estilo PASCAL VOC (área sob a curva precisão x revocação, com a precisão
tornada monotônica). Opcionalmente por tamanho do objeto, com as faixas do COCO.
"""
import torch
from torchvision.ops import box_iou

# Faixas de área (em pixels²) do COCO: pequeno < 32², médio < 96², grande >= 96².
FAIXAS = {"pequeno": (0, 32 ** 2), "medio": (32 ** 2, 96 ** 2), "grande": (96 ** 2, float("inf"))}


def _area(boxes):
    return (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])

def average_precision(predicoes, gabaritos, classe, iou_min=0.5, faixa=None):
    """
    AP de uma classe. `predicoes` e `gabaritos`: listas (uma posição por imagem) de dicts com
    boxes [n, 4], labels [n] e, nas predições, scores [n].
    Com `faixa` = (área mínima, área máxima), só os objetos dessa faixa contam; os de fora
    são ignorados (casar com um deles não é acerto nem erro).
    Devolve (AP, número de objetos de referência), ou (None, 0) se a classe não tem objetos.
    """
    registros, n_referencia = [], 0     # registros: (score, acerto ou não)
    for pred, gab in zip(predicoes, gabaritos):
        gt = gab["boxes"][gab["labels"] == classe]
        ignorar_gt = torch.zeros(len(gt), dtype=torch.bool)
        if faixa is not None:
            ignorar_gt = (_area(gt) < faixa[0]) | (_area(gt) >= faixa[1])
        n_referencia += int((~ignorar_gt).sum())

        da_classe = pred["labels"] == classe
        boxes, scores = pred["boxes"][da_classe], pred["scores"][da_classe]
        ordem = scores.argsort(descending=True)
        boxes, scores = boxes[ordem], scores[ordem]
        usado = torch.zeros(len(gt), dtype=torch.bool)
        ious = box_iou(boxes, gt) if len(gt) and len(boxes) else torch.zeros(len(boxes), len(gt))

        for i in range(len(boxes)):
            melhor_iou, j = (ious[i].masked_fill(usado, -1).max(dim=0) if len(gt) else (torch.tensor(-1.0), None))
            if j is not None and melhor_iou >= iou_min:
                usado[j] = True
                if not ignorar_gt[j]:
                    registros.append((float(scores[i]), True))
            else:
                # Erro, a menos que a própria caixa esteja fora da faixa de tamanho avaliada.
                fora = faixa is not None and not (faixa[0] <= float(_area(boxes[i:i + 1])) < faixa[1])
                if not fora:
                    registros.append((float(scores[i]), False))

    if n_referencia == 0:
        return None, 0
    if not registros:
        return 0.0, n_referencia
    registros.sort(key=lambda r: -r[0])
    acertos = torch.tensor([r[1] for r in registros], dtype=torch.float)
    tp, fp = acertos.cumsum(0), (1 - acertos).cumsum(0)
    revocacao = torch.cat([torch.tensor([0.0]), tp / n_referencia, torch.tensor([1.0])])
    precisao = torch.cat([torch.tensor([0.0]), tp / (tp + fp), torch.tensor([0.0])])
    precisao = precisao.flip(0).cummax(0).values.flip(0)          # envelope monotônico
    return float(((revocacao[1:] - revocacao[:-1]) * precisao[1:]).sum()), n_referencia

def mean_average_precision(predicoes, gabaritos, n_classes, iou_min=0.5, faixa=None):
    """mAP sobre as classes 1..n_classes-1 que têm objetos. Devolve (mAP, {classe: (AP, n objetos)})."""
    por_classe = {}
    for classe in range(1, n_classes):
        ap, n = average_precision(predicoes, gabaritos, classe, iou_min, faixa)
        if ap is not None:
            por_classe[classe] = (ap, n)
    media = sum(ap for ap, _ in por_classe.values()) / len(por_classe) if por_classe else 0.0
    return media, por_classe

@torch.no_grad()
def prever(model, loader, device, descricao="Avaliando"):
    """Roda o detector em um DataLoader de (imagens, alvos). Devolve (predições, gabaritos), tudo em CPU."""
    from tqdm import tqdm
    model.eval()
    predicoes, gabaritos = [], []
    for imagens, alvos in tqdm(loader, desc=descricao):
        saidas = model([img.to(device) for img in imagens])
        predicoes += [{k: v.cpu() for k, v in s.items()} for s in saidas]
        # .clone(): os alvos chegam dos processos do DataLoader em memória compartilhada, e cada
        # tensor guardado assim mantém um arquivo aberto. Acumulando milhares (a validação inteira),
        # o processo estoura o limite de arquivos abertos ("Too many open files"). A cópia libera.
        gabaritos += [{"boxes": a["boxes"].clone(), "labels": a["labels"].clone()} for a in alvos]
    return predicoes, gabaritos
