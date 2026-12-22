"""
Peças comuns ao treino e ao teste: semente, criação do modelo, perda conjunta e a passagem de
um lote pelo modelo (Train_Test_Validation.md e Model_Validation.md).
"""
import random
import numpy as np
import torch
import torch.nn as nn
from torch_geometric.loader import DataLoader

from src import hparams as hp
from src.utils.clip_table import montar_clip
from models.brm import BRMv2
from models.gcn import GCN

MODELOS = {"brm": BRMv2, "gcn": GCN}


def set_seed(seed):
    """[P9] Uma função única. O scatter do GatedGCN não é determinístico: mesma semente dá resultados próximos, não idênticos."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def criar_modelo(modelo, cfg, n_cenas):
    """[P10] As dimensões vêm das constantes e da configuração, não de um grafo de exemplo."""
    extra = {}
    if cfg.get("n_classes_imagem"):
        if modelo != "brm":
            raise SystemExit(f"\n[ERRO] A configuração '{cfg['config_id']}' (vetor das classes da imagem) só existe no BRM.")
        extra["n_classes_imagem"] = cfg["n_classes_imagem"]
    return MODELOS[modelo](hp.VIS_DIM, n_cenas, hp.NUM_OBJECT_CLASSES, edge_feature_size=1, embedding_size=hp.EMBEDDING_SIZE,
                           use_clip=cfg["use_clip"], use_is_object=cfg["use_is_object"], clip_dim=hp.CLIP_DIM,
                           dropout=hp.DROPOUT, ffn_residual=hp.FFN_RESIDUAL, **extra)

def contar_parametros(model):
    """Total e por módulo de primeiro nível (para ver, por exemplo, o custo do ramo do CLIP)."""
    por_modulo = {nome: sum(p.numel() for p in modulo.parameters() if p.requires_grad) for nome, modulo in model.named_children()}
    return sum(p.numel() for p in model.parameters() if p.requires_grad), por_modulo

def criar_loader(grafos, embaralhar, seed=0):
    # [3.7] Os grafos estão em memória: sem processos de leitura. O Generator fixa o embaralhamento.
    gerador = torch.Generator().manual_seed(seed)
    return DataLoader(grafos, batch_size=hp.BATCH_SIZE, shuffle=embaralhar, num_workers=0, generator=gerador)

def forward_lote(model, lote, tabela_clip, cfg):
    """
    O vetor do CLIP de cada nó é montado aqui, por lote e já no dispositivo: tabela[obj_class]
    nos nós-objeto, zeros no fundo. Guardá-lo em cada grafo custaria ~100 KB por imagem.
    """
    clip = montar_clip(lote.obj_class, tabela_clip) if cfg["use_clip"] else None
    extra = {"classes_imagem": lote.classes_imagem} if cfg.get("n_classes_imagem") else {}
    return model(lote.x, lote.edge_index, lote.edge_attr, lote.batch, clip=clip, is_object=lote.is_object, **extra)

@torch.no_grad()
def prever(model, loader, tabela_clip, cfg, device):
    """Logits e alvos de um conjunto inteiro, acumulados no dispositivo e trazidos para a CPU uma vez só."""
    model.eval()
    cena, objetos, y, y_obj = [], [], [], []
    for lote in loader:
        lote = lote.to(device)
        logits_cena, logits_objetos = forward_lote(model, lote, tabela_clip, cfg)
        cena.append(logits_cena); objetos.append(logits_objetos); y.append(lote.y); y_obj.append(lote.y_obj)
    return torch.cat(cena).cpu(), torch.cat(objetos).cpu(), torch.cat(y).cpu(), torch.cat(y_obj).cpu()

def pos_weight_do_treino(grafos):
    """[3.3] negativos / positivos por tag, medido SÓ no treino, com teto. Tags sem positivos ficam com peso 1."""
    y = torch.cat([g.y_obj for g in grafos])
    positivos = y.sum(dim=0)
    peso = (len(y) - positivos) / positivos.clamp(min=1)
    return torch.where(positivos > 0, peso.clamp(max=hp.POS_WEIGHT_MAX), torch.ones_like(peso))

class JointLoss(nn.Module):
    """
    Perda de cena + lambda * perda de objetos (Model_Validation.md, item 3.5).
    Com lambda = 0 a cabeça de objetos não é treinada, e o estudo "só cena" mostra se ela
    esconde ou não o efeito do E-RAG.
    """
    def __init__(self, lambda_obj, pos_weight=None):
        super().__init__()
        self.lambda_obj = lambda_obj
        self.scene_loss_fn = nn.CrossEntropyLoss()
        self.object_loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    def forward(self, logits_scene, targets_scene, logits_objects, targets_objects):
        loss_scene = self.scene_loss_fn(logits_scene, targets_scene)
        if self.lambda_obj == 0:
            return loss_scene, loss_scene, torch.zeros((), device=loss_scene.device)
        loss_objects = self.object_loss_fn(logits_objects, targets_objects.float())
        return loss_scene + self.lambda_obj * loss_objects, loss_scene, loss_objects
