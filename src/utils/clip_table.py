"""
Tabela do CLIP por classe do detector (itens 2.10 e 2.11 do Data_Pipeline_Validation.md).

O grafo guarda só `obj_class` (índice da classe do detector em cada nó-objeto, -1 no fundo).
O vetor de 512 posições de cada nó é montado no Dataset, por `tabela[obj_class]`. Assim,
trocar o CLIP cru pelo finetunado, por um vetor aleatório, por rótulos embaralhados ou por
zeros não exige regerar grafos.

  1. scripts/build_clip_table.py grava data/clip_tables/clip_table_{detector}_{variante}.pt
     (uma vez por detector e por variante do CLIP).
  2. O Dataset chama carregar_tabela(modo, detector) uma vez e montar_clip(...) por grafo.

Modos (campo `clip` do configs.yaml):
  cru | finetunado   tabela gravada pelo script
  aleatorio          controle k: vetor aleatório fixo por classe do detector
  embaralhado        controle l: tabela do CLIP cru + embaralhar_obj_class() no Dataset
  zeros | nenhum     controle j / sem CLIP: tudo zero
"""
import os
import zlib
import torch

from src.utils.graph_utils import COCO_CLASSES, AERIAL_CLASSES

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
CLIP_TABLES_DIR = os.path.join(PROJECT_ROOT, "data", "clip_tables")
CLIP_DIM = 512

CLASSES_DO_DETECTOR = {"coco": COCO_CLASSES, "dior": AERIAL_CLASSES}
# Linhas da lista de classes que não são objetos: ficam zeradas na tabela.
SEM_FRASE = ("__background__", "N/A")

# Os três formatos de legenda do fine-tuning do CLIP (documento do CLIP, seção 6). Ficam
# AQUI, em um só lugar, porque a tabela e o fine-tuning têm de usar o mesmo texto: o
# encoder finetunado só representa bem frases com a forma das que viu no treino.
TEMPLATE_CENA = "A satellite image of {cena}."
TEMPLATE_OBJETOS = "A satellite image containing {objetos}."
TEMPLATE_CENA_OBJETOS = "A satellite image of {cena} containing {objetos}."

# A tabela usa o formato "só objetos", com um único objeto. É o mesmo texto para todas as
# classes e todas as variantes do CLIP (cru e finetunado). {frase} já vem com artigo.
TEMPLATE = TEMPLATE_OBJETOS.replace("{objetos}", "{frase}")

# Limite de tags por legenda no fine-tuning (o MLRSNet tem de 1 a 13 por imagem).
MAX_TAGS_LEGENDA = 8

# [2.10] rótulo do detector -> frase, com o artigo certo. O DIOR é explícito porque os
# rótulos vêm colados ("baseballfield"); passar o rótulo cru ao CLIP gera um token raro.
FRASES_DIOR = {
    "airplane": "an airplane",
    "airport": "an airport",
    "baseballfield": "a baseball field",
    "basketballcourt": "a basketball court",
    "bridge": "a bridge",
    "chimney": "a chimney",
    "dam": "a dam",
    "Expressway-Service-area": "an expressway service area",
    "Expressway-toll-station": "an expressway toll station",
    "golffield": "a golf field",
    "groundtrackfield": "a ground track field",
    "harbor": "a harbor",
    "overpass": "an overpass",
    "ship": "a ship",
    "stadium": "a stadium",
    "storagetank": "a storage tank",
    "tenniscourt": "a tennis court",
    "trainstation": "a train station",
    "vehicle": "a vehicle",
    "windmill": "a windmill",
}
# Os rótulos do COCO já são palavras separadas: só falta o artigo ("a"/"an" pela primeira
# letra). As exceções são os plurais, que não levam artigo.
FRASES_COCO_EXCECOES = {"skis": "skis", "scissors": "scissors"}

def com_artigo(texto):
    return ("an " if texto[0].lower() in "aeiou" else "a ") + texto

def frase_da_classe(detector, rotulo):
    if detector == "dior":
        return FRASES_DIOR[rotulo]
    if rotulo in FRASES_COCO_EXCECOES:
        return FRASES_COCO_EXCECOES[rotulo]
    return com_artigo(rotulo)

def legenda_finetuning(cena, tags, sorteio):
    """
    Legenda de uma imagem do MLRSNet para o fine-tuning do CLIP: um dos três formatos,
    sorteado por amostra, com as tags em ordem embaralhada. `sorteio` é um random.Random.
    O formato "só objetos" é o mesmo da tabela, então o encoder finetunado vê no treino
    a forma de frase que vai receber depois.
    """
    cena = com_artigo(cena.replace("_", " "))
    tags = [tag.replace("_", " ") for tag in tags]
    sorteio.shuffle(tags)
    objetos = ", ".join(tags[:MAX_TAGS_LEGENDA])
    if not objetos:
        return TEMPLATE_CENA.format(cena=cena)
    template = sorteio.choice([TEMPLATE_CENA, TEMPLATE_OBJETOS, TEMPLATE_CENA_OBJETOS])
    return template.format(cena=cena, objetos=objetos)

def prompts_do_detector(detector):
    """Um prompt por linha da lista de classes do detector; None nas linhas sem objeto."""
    return [None if rotulo in SEM_FRASE else TEMPLATE.format(frase=frase_da_classe(detector, rotulo))
            for rotulo in CLASSES_DO_DETECTOR[detector]]

def caminho_tabela(detector, variante):
    return os.path.join(CLIP_TABLES_DIR, f"clip_table_{detector}_{variante}.pt")

def gerar_tabela(detector, variante, device="cpu"):
    """Calcula os embeddings uma vez por classe e grava a tabela. Chamado pelo script."""
    from src.utils.clip_injector import ContextInjector, resolver_caminho_clip

    prompts = prompts_do_detector(detector)
    validos = [i for i, p in enumerate(prompts) if p is not None]
    injector = ContextInjector(device=device, variante=variante)

    # [n_classes_do_detector, 512], na ordem da lista de classes: a linha i é a classe i.
    tabela = torch.zeros(len(prompts), CLIP_DIM)
    tabela[validos] = injector.text_embeddings([prompts[i] for i in validos]).cpu()

    os.makedirs(CLIP_TABLES_DIR, exist_ok=True)
    caminho = caminho_tabela(detector, variante)
    torch.save({
        "tabela": tabela,
        "detector": detector,
        "variante": variante,
        "classes": list(CLASSES_DO_DETECTOR[detector]),
        "prompts": prompts,
        "template": TEMPLATE,
        "clip": os.path.relpath(resolver_caminho_clip(variante), PROJECT_ROOT),
    }, caminho)
    return caminho

def carregar_tabela(modo, detector, seed=0):
    """
    Tabela [n_classes_do_detector, 512] do modo pedido (ver a lista no topo do arquivo).
    As linhas sem objeto (__background__, N/A) são sempre zero.
    """
    classes = CLASSES_DO_DETECTOR[detector]

    if modo in ("zeros", "nenhum"):
        return torch.zeros(len(classes), CLIP_DIM)

    if modo == "aleatorio":
        # [2.11] Um vetor aleatório FIXO por classe do DETECTOR, com norma 1 como o CLIP.
        # Nunca por classe de cena: isso entregaria ao modelo o rótulo que ele tem de prever.
        gerador = torch.Generator().manual_seed(seed)
        tabela = torch.randn(len(classes), CLIP_DIM, generator=gerador)
        tabela = tabela / tabela.norm(p=2, dim=-1, keepdim=True)
        tabela[[i for i, rotulo in enumerate(classes) if rotulo in SEM_FRASE]] = 0
        return tabela

    variante = "cru" if modo == "embaralhado" else modo
    if variante not in ("cru", "finetunado"):
        raise ValueError(f"modo de CLIP desconhecido: {modo!r}")
    caminho = caminho_tabela(detector, variante)
    if not os.path.isfile(caminho):
        raise SystemExit(f"\n[ERRO] Tabela do CLIP não encontrada: {caminho}\n"
                         f"Gere com: python scripts/build_clip_table.py --detector {detector} --clip {variante}")
    arquivo = torch.load(caminho, map_location="cpu")
    if arquivo["classes"] != list(classes):
        raise SystemExit(f"\n[ERRO] {caminho} foi gerada com outra lista de classes. Gere de novo.")
    return arquivo["tabela"]

def montar_clip(obj_class, tabela):
    """Vetor do CLIP de cada nó: tabela[obj_class] nos nós-objeto, zeros nos nós de fundo. [N, 512]"""
    clip = torch.zeros(obj_class.shape[0], tabela.shape[1], device=obj_class.device)
    eh_objeto = obj_class >= 0
    clip[eh_objeto] = tabela[obj_class[eh_objeto]]
    return clip

def embaralhar_obj_class(obj_class, nome, classes_detectadas, seed=0):
    """
    [2.11] Controle l: mantém os nós-objeto e troca o rótulo de cada um por um sorteado
    entre TODAS as detecções (`classes_detectadas`: tensor 1-D com o obj_class de todos os
    nós-objeto do conjunto de treino). A frequência de cada classe é preservada; o que se
    perde é a ligação entre o nó e o seu rótulo. O sorteio é fixo por imagem (nome + seed).
    """
    novo = obj_class.clone()
    eh_objeto = obj_class >= 0
    gerador = torch.Generator().manual_seed(zlib.crc32(f"{nome}_{seed}".encode()))
    sorteio = torch.randint(len(classes_detectadas), (int(eh_objeto.sum()),), generator=gerador)
    novo[eh_objeto] = classes_detectadas[sorteio]
    return novo
