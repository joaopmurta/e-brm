import os
import csv
import json
import zlib
import time
import yaml
import socket
from contextlib import contextmanager
import random
import argparse
import numpy as np
import torch
import cv2
import psutil
from tqdm import tqdm
from glob import glob
import multiprocessing
from multiprocessing import Pool
from PIL import Image
import torchvision.transforms as T
import traceback # <-- Adicionado para revelar erros ocultos

import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from src.utils.graph_utils import (build_base_rag, build_enhanced_base_graph_from_rag, ErroEtapa, etapa,
                                   COCO_CLASSES, AERIAL_CLASSES, PARAMS_ERAG, SegmentadorSAM)
from src.utils.manifest import preparar_pasta, sha256_arquivo
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "models", "u2net")))
# [2.2] O import do U2-Net não é mais engolido em silêncio. O erro fica guardado e é
# levantado por checar_prerequisitos() ANTES de qualquer processamento. Não é
# levantado aqui porque a Fase 1 (só RAG) não precisa do U2-Net.
try:
    from u2net import U2NET
    ERRO_IMPORT_U2NET = None
except ImportError as e:
    U2NET = None
    ERRO_IMPORT_U2NET = e

# ==========================================
# CONFIGURAÇÕES GERAIS E CAMINHOS
# ==========================================
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DATA_DIR = os.path.join(PROJECT_ROOT, "data", "raw", "MLRSNet", "images")
PROCESSED_DIR = os.path.join(PROJECT_ROOT, "data", "processed")
# [2.4] Os splits gerados na Etapa 1: split.json (completo) e split_{N}.json (subsets).
SPLIT_DIR = os.path.join(PROJECT_ROOT, "data")
# [2.6] Valores fixos de infraestrutura: ficam aqui, não na linha de comando.
CONFIGS_PATH = os.path.join(PROJECT_ROOT, "configs.yaml")
# Nome da pasta do RAG base em data/processed/, compartilhada por todas as configurações.
PASTA_RAG = "RAG"
# Limiar de confiança padrão de cada detector. O --conf troca.
# COCO: avaliação no MLRSNet (maior F1 de presença; no empate, menos detecções nas cenas de paisagem). Detector.md.
# DIOR: 0,6, decidido em 5/11/2026 pela regra de precisão da inspeção (o menor de 0,6/0,7/0,8 com pelo menos 90%
# de caixas certas: 154/171 = 90,1%), para não incluir caixas falsas; também o maior F1 e a maior precisão no
# MLRSNet entre 0,5 e 0,8. Proximos_passos.md, passo 3; Registro_de_decisoes.md.
CONF_DO_DETECTOR = {"coco": 0.15, "dior": 0.6}
# SAM no lugar do U2-Net (configuração s, exploratória, 23/12/2026). O modelo é o ViT-H, o maior dos três; EBRM_SAM_TIPO=vit_b
# troca pelo menor, só para testar o código na CPU (o sha256 dos pesos vai para o manifesto, então um teste não se confunde
# com a geração de verdade).
SAM_TIPO = os.environ.get("EBRM_SAM_TIPO", "vit_h")
SAM_ARQUIVOS = {"vit_h": "sam_vit_h_4b8939.pth", "vit_l": "sam_vit_l_0b3195.pth", "vit_b": "sam_vit_b_01ec64.pth"}
U2NET_PESOS = {
    "cru": os.path.join(PROJECT_ROOT, 'saved_models', 'u2net', 'u2net.pth'),
    "finetunado": os.path.join(PROJECT_ROOT, 'saved_models', 'u2net_finetuned', 'u2net.pth'),
    "sam": os.path.join(PROJECT_ROOT, 'saved_models', 'sam', SAM_ARQUIVOS[SAM_TIPO]),
}
# `pesos: None` = pesos do COCO baixados pelo torchvision.
DETECTORES = {
    "coco": {"pesos": None, "classes": COCO_CLASSES},
    # best.pth: melhor mAP@0,5 na validação do DIOR (scripts/finetune_detector.py).
    "dior": {"pesos": os.path.join(PROJECT_ROOT, 'saved_models', 'dior', 'best.pth'),
             "classes": AERIAL_CLASSES},
}
# Sementes iniciais do DISF. Era o valor padrão escondido em build_base_rag; fica aqui
# para entrar no manifesto.
NUM_INIT_SEEDS = 2000
# Workers da Fase 2. Cada um carrega o detector e o U2-Net inteiros, então o número é fixo
# e pequeno, com ou sem GPU (antes, sem GPU, eram n_cpus - 2 e a memória estourava).
# EBRM_WORKERS_FASE2 troca o número (não muda os grafos): o notebook 05 usa 1, porque dois SAM ViT-H na mesma GPU
# arriscam faltar memória.
WORKERS_FASE2 = int(os.environ.get("EBRM_WORKERS_FASE2", "2"))
TAREFAS_POR_WORKER = 500  # imagens antes de trocar o processo (ver executar_fase)

worker_detector = None
worker_u2net = None
worker_classes = None
device = None

# ==========================================
# FALHAR CEDO (item 2.2)
# ==========================================
def exigir_arquivo(caminho, descricao):
    """Para a execução com mensagem clara se o arquivo não existir ou estiver vazio."""
    if not os.path.isfile(caminho) or os.path.getsize(caminho) == 0:
        raise SystemExit(f"\n[ERRO] {descricao} não encontrado ou vazio: {caminho}")

def carregar_pesos(caminho, descricao, device):
    """
    Lê um state_dict e para a execução se houver NaN ou inf nos pesos. Um treino que
    divergiu salva pesos com NaN; o detector carregado assim não devolve nenhuma caixa,
    sem erro, e o E-RAG sai idêntico ao RAG.
    """
    exigir_arquivo(caminho, descricao)
    # Sempre na CPU: o load_state_dict copia os valores para o modelo, que depois vai para o
    # dispositivo. Carregar direto na GPU ocuparia a memória duas vezes por um instante.
    pesos = torch.load(caminho, map_location="cpu")
    invalidos = [nome for nome, valor in pesos.items() if valor.is_floating_point() and not torch.isfinite(valor).all()]
    if invalidos:
        raise SystemExit(f"\n[ERRO] {descricao}: {len(invalidos)} de {len(pesos)} tensores têm NaN ou inf "
                         f"(por exemplo {invalidos[0]}). O treino que gerou {caminho} divergiu.")
    return pesos

def checar_prerequisitos(cfg):
    """
    Roda no processo principal, antes das fases. Sem isto, um modelo faltando só
    aparecia dentro dos workers: o U2-Net seguia com pesos aleatórios, e um import
    quebrado fazia o Pool reiniciar workers em loop (parecia travamento).
    """
    if cfg["u2net"] == "sam":
        try:
            import segment_anything  # noqa: F401
        except ImportError as e:
            raise SystemExit(f"\n[ERRO] A configuração '{cfg['config_id']}' usa o SAM, e o pacote segment-anything não abre ({e}).")
        carregar_pesos(U2NET_PESOS["sam"], f"Pesos do SAM ({SAM_TIPO})", "cpu")
    elif cfg["u2net"] != "nenhum":
        if U2NET is None:
            raise SystemExit(
                f"\n[ERRO] Não foi possível importar o U2-Net ({ERRO_IMPORT_U2NET}).\n"
                f"Esperado: {os.path.join(PROJECT_ROOT, 'models', 'u2net', 'u2net.py')}"
            )
        carregar_pesos(U2NET_PESOS[cfg["u2net"]], f"Pesos do U2-Net ({cfg['u2net']})", "cpu")
    pesos_detector = DETECTORES[cfg["detector"]]["pesos"]
    if pesos_detector is not None:
        carregar_pesos(pesos_detector, f"Pesos do detector ({cfg['detector']})", "cpu")

# ==========================================
# CONFIGURAÇÕES DA MATRIZ DE ABLAÇÃO (item 2.6)
# ==========================================
def carregar_config(config_id):
    """
    Lê a configuração `config_id` do configs.yaml e confere se o gerador sabe produzi-la.
    Tudo que descreve uma configuração vem do arquivo; a linha de comando só escolhe qual.
    """
    exigir_arquivo(CONFIGS_PATH, "Arquivo de configurações")
    with open(CONFIGS_PATH, encoding="utf-8") as f:
        configs = yaml.safe_load(f)

    # O YAML lê chaves como `n` ou `y` como booleanos; os IDs são sempre texto.
    configs = {("n" if k is False else "y" if k is True else str(k)): v for k, v in configs.items()}
    if PASTA_RAG in configs:
        raise SystemExit(f"\n[ERRO] '{PASTA_RAG}' é o nome da pasta do RAG base e não pode ser um config_id.")
    if config_id not in configs:
        raise SystemExit(f"\n[ERRO] Especifique --config_id. Disponíveis em configs.yaml: {sorted(configs)}")

    cfg = dict(configs[config_id])
    cfg["config_id"] = config_id

    if "graphs_from" in cfg:
        # Não é erro: a configuração só muda algo no treino e reaproveita grafos de outra.
        print(f"A configuração '{config_id}' não gera grafos: reaproveita os de '{cfg['graphs_from']}'.\n"
              f"Gere com --config_id {cfg['graphs_from']}.")
        raise SystemExit(0)

    if cfg.get("grafo") == "rag":
        return cfg
    if cfg.get("grafo") != "erag":
        raise SystemExit(f"\n[ERRO] Configuração '{config_id}': campo `grafo` deve ser rag ou erag.")

    # [2.9] O campo `clip` não é lido aqui: o CLIP saiu do gerador e é montado no Dataset.
    permitidos = {"detector": sorted(DETECTORES), "u2net": sorted(U2NET_PESOS) + ["nenhum"],
                  "no_objeto": ["mascara", "caixa"]}
    for campo, valores in permitidos.items():
        if cfg.get(campo) not in valores:
            raise SystemExit(f"\n[ERRO] Configuração '{config_id}': {campo}={cfg.get(campo)!r} (aceitos: {valores}).")
    # [2.8] O nó-objeto vem da máscara do U2-Net ou da caixa inteira (sem U2-Net), nunca um meio-termo.
    if (cfg["no_objeto"] == "caixa") != (cfg["u2net"] == "nenhum"):
        raise SystemExit(f"\n[ERRO] Configuração '{config_id}': `no_objeto: caixa` exige `u2net: nenhum`, e vice-versa.")
    if "conf" in cfg and not (isinstance(cfg["conf"], (int, float)) and 0 < cfg["conf"] < 1):
        raise SystemExit(f"\n[ERRO] Configuração '{config_id}': conf={cfg['conf']!r} (precisa ser um número entre 0 e 1).")
    return cfg

def conf_da_config(cfg):
    """Limiar do detector de uma configuração de E-RAG: o campo `conf` do configs.yaml, se houver, senão o padrão do detector."""
    return float(cfg["conf"]) if "conf" in cfg else CONF_DO_DETECTOR[cfg["detector"]]

# ==========================================
# SPLIT DETERMINÍSTICO (item 2.4)
# ==========================================
def _ler_json(caminho):
    with open(caminho, encoding="utf-8") as f:
        return json.load(f)

def carregar_split(subset, checar_imagens=True):
    """
    Lê a lista de imagens do arquivo de split em vez de varrer as pastas com glob.
    Devolve (lista de (caminho, índice da classe, nome do split), caminho do split.json).
    A ordem é fixa: split, depois classe, depois nome do arquivo.
    """
    caminho_total = os.path.join(SPLIT_DIR, "split.json")
    exigir_arquivo(caminho_total, "Arquivo de split")
    split_total = _ler_json(caminho_total)
    split = split_total

    if subset > 0:
        caminho_subset = os.path.join(SPLIT_DIR, f"split_{subset}.json")
        if not os.path.isfile(caminho_subset):
            disponiveis = sorted(os.path.basename(p) for p in glob(os.path.join(SPLIT_DIR, "split_*.json")))
            raise SystemExit(f"\n[ERRO] Subset não encontrado: {caminho_subset}\nDisponíveis: {disponiveis}")
        split = _ler_json(caminho_subset)

        # [2.6] A pasta de saída é a mesma com ou sem --subset, e o nome do split entra no
        # nome do arquivo. Então cada imagem do subset tem de estar no MESMO conjunto
        # (treino/validação/teste) que tem no split.json.
        conjunto_total = {(cls, arq): sp for sp, por_classe in split_total["splits"].items()
                          for cls, arqs in por_classe.items() for arq in arqs}
        divergentes = [(cls, arq) for sp, por_classe in split["splits"].items()
                       for cls, arqs in por_classe.items() for arq in arqs
                       if conjunto_total.get((cls, arq)) != sp]
        if divergentes or split["classes"] != split_total["classes"]:
            raise SystemExit(
                f"\n[ERRO] split_{subset}.json não é coerente com o split.json "
                f"({len(divergentes)} imagens em outro conjunto ou ausentes). Primeiras: {divergentes[:3]}"
            )

    # O índice da classe vem da lista do próprio split, não de os.listdir.
    class_to_idx = {cls: i for i, cls in enumerate(split["classes"])}

    imagens = []
    for split_name in sorted(split["splits"]):
        for cls in split["classes"]:
            for arquivo in sorted(split["splits"][split_name].get(cls, [])):
                imagens.append((os.path.join(DATA_DIR, cls, arquivo), class_to_idx[cls], split_name))

    # [2.2] Falha cedo se o dataset não estiver onde o split diz. (A validação dos grafos
    # só precisa da lista, não das imagens, e desliga esta checagem.)
    faltando = [img for img, _, _ in imagens if not os.path.isfile(img)] if checar_imagens else []
    if faltando:
        raise SystemExit(
            f"\n[ERRO] {len(faltando)} de {len(imagens)} imagens do split não existem em {DATA_DIR}.\n"
            f"Primeiras: {faltando[:3]}"
        )
    return imagens, caminho_total

def seed_da_imagem(nome_arquivo, k=0):
    # [2.4] crc32 dá o mesmo valor em qualquer processo. O hash() do Python é sorteado a
    # cada processo, então a Fase 1 e a Fase 2 recebiam seeds diferentes para a mesma imagem.
    return zlib.crc32(f"{nome_arquivo}_{k}".encode())

# ==========================================
# REGISTRO DE RESULTADOS POR IMAGEM (item 2.3)
# ==========================================
def ler_imagem(img_path):
    img_bgr = cv2.imread(img_path)
    if img_bgr is None:
        # cv2.imread não levanta erro: devolve None para arquivo ausente ou corrompido.
        raise IOError("cv2.imread não conseguiu ler a imagem (ausente ou corrompida)")
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

def salvar_atomico(data_graph, caminho_salvar):
    """
    Escreve em um arquivo temporário e só então renomeia. Se o processo cair no meio da
    escrita, sobra um .tmp (ignorado) em vez de um .pt truncado, que o `if exists`
    pularia para sempre.
    """
    caminho_tmp = f"{caminho_salvar}.tmp{os.getpid()}"
    torch.save(data_graph, caminho_tmp, pickle_protocol=4)
    os.replace(caminho_tmp, caminho_salvar)

def caminho_mascara(caminho_pt):
    """[2.13] O mapa de rótulos de cada grafo fica em masks/, com o mesmo nome do .pt."""
    pasta, arquivo = os.path.split(caminho_pt)
    return os.path.join(pasta, "masks", arquivo[:-len(".pt")] + ".npz")

def salvar_mascara(mapa, caminho_npz):
    """Mapa de rótulos em int16, comprimido. Mesma escrita atômica dos grafos."""
    caminho_tmp = f"{caminho_npz}.tmp{os.getpid()}"
    with open(caminho_tmp, "wb") as f:
        np.savez_compressed(f, mask=mapa.astype(np.int16))
    os.replace(caminho_tmp, caminho_npz)

# [2.12] Colunas do estatisticas.csv de cada pasta (uma linha por imagem gerada).
CAMPOS_RAG = ["imagem", "classe_cena", "split", "n_nos", "n_arestas",
              "t_leitura", "t_montagem", "t_salvamento"]
CAMPOS_ERAG = ["imagem", "classe_cena", "split", "n_superpixels", "n_caixas", "n_caixas_validas",
               "rej_nms", "rej_limite", "rej_contida", "rej_sem_objeto", "rej_area_pequena", "rej_area_grande",
               "rej_desalinhada", "rej_sobreposto", "n_caixa_inteira",
               "n_nos_objeto", "frac_pixels_objeto", "n_nos", "n_arestas",
               "n_superpixels_partidos", "n_restos_fundidos", "deteccoes", "nos_objeto",
               "t_leitura", "t_detector", "t_u2net", "t_montagem", "t_salvamento"]

def linha_base(img_path, split_name, data_graph):
    return {"imagem": data_graph.name, "classe_cena": os.path.basename(os.path.dirname(img_path)),
            "split": split_name, "n_nos": data_graph.x.shape[0], "n_arestas": data_graph.edge_index.shape[1] // 2}

def caminho_grafo(out_dir, prefixo, split_name, global_label_idx, img_path):
    """Nome do .pt de uma imagem. Em um só lugar, porque os workers e o --dry_run precisam concordar."""
    nome_arquivo = os.path.basename(img_path).split('.')[0]
    return os.path.join(out_dir, f'{prefixo}_{split_name}_{global_label_idx}_{nome_arquivo}.pt')

def resultado(status, img_path, linha=None):
    """status: 'ok' (gerou agora) ou 'pulada' (o .pt já existia). `linha`: linha do estatisticas.csv."""
    return {"status": status, "imagem": img_path, "linha": linha}

def resultado_falha(img_path, erro):
    original = erro.original
    tb = traceback.format_exception(type(original), original, original.__traceback__)
    # Traceback resumido: só as últimas linhas, em uma linha de CSV.
    resumo = " | ".join(linha.strip() for linha in "".join(tb).strip().splitlines()[-6:])
    return {
        "status": "falha", "imagem": img_path, "etapa": erro.etapa,
        "excecao": type(original).__name__, "mensagem": str(original), "traceback": resumo,
    }

def carregar_detector(nome, device, min_size=PARAMS_ERAG["detector_min_size"]):
    """[2.6] Detector pelo nome do campo `detector` (coco | dior). Devolve (modelo, lista de classes)."""
    from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2, FasterRCNN_ResNet50_FPN_V2_Weights
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

    detector_info = DETECTORES[nome]
    if detector_info["pesos"] is None:
        # 1. Carrega o modelo puro, destreinado (91 classes originais do COCO)
        detector = fasterrcnn_resnet50_fpn_v2(weights=FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT)
    else:
        # Mesma arquitetura do scripts/finetune_detector.py: a cabeça é trocada pelo número
        # de classes do DIOR e todos os pesos vêm do arquivo finetunado.
        detector = fasterrcnn_resnet50_fpn_v2(weights=None, weights_backbone=None)
        in_features = detector.roi_heads.box_predictor.cls_score.in_features
        detector.roi_heads.box_predictor = FastRCNNPredictor(in_features, len(detector_info["classes"]))
        detector.load_state_dict(carregar_pesos(detector_info["pesos"], f"Pesos do detector ({nome})", device))
    # O detector redimensiona a imagem antes de detectar (lado menor = min_size). O padrão do
    # torchvision, 800, amplia as imagens de 256 px em ~3x. Fica explícito e vai para o manifesto.
    detector.transform.min_size = (min_size,)
    detector.transform.max_size = max(detector.transform.max_size, min_size)
    detector.to(device)
    detector.eval()
    return detector, detector_info["classes"]

def carregar_u2net(variante, device):
    """U2-Net pela variante do campo `u2net` (cru | finetunado | nenhum). Com `nenhum`, devolve None."""
    # [2.8] Com `u2net: nenhum` (no_objeto: caixa), o nó-objeto é a caixa inteira.
    if variante == "nenhum":
        return None
    if variante == "sam":
        from segment_anything import sam_model_registry
        modelo = sam_model_registry[SAM_TIPO](checkpoint=None)
        modelo.load_state_dict(carregar_pesos(U2NET_PESOS["sam"], f"Pesos do SAM ({SAM_TIPO})", device))
        modelo.to(device)
        modelo.eval()
        return SegmentadorSAM(modelo)
    if U2NET is None:
        raise SystemExit(
            f"\n[ERRO] Não foi possível importar o U2-Net ({ERRO_IMPORT_U2NET}).\n"
            f"Esperado: {os.path.join(PROJECT_ROOT, 'models', 'u2net', 'u2net.py')}"
        )
    u2net = U2NET(3, 1)
    # [2.2] Antes havia um `if os.path.exists(...)`: sem o arquivo, o U2-Net rodava com
    # pesos aleatórios e gerava máscaras sem sentido, sem nenhum aviso.
    u2net.load_state_dict(carregar_pesos(U2NET_PESOS[variante], f"Pesos do U2-Net ({variante})", device))
    u2net.to(device)
    u2net.eval()
    return u2net

def init_worker_vision(cfg):
    """Fase 2 (GPU): Inicializa o detector e o U2-Net da configuração. [2.10] O CLIP saiu do gerador."""
    global worker_detector, worker_u2net, worker_classes, device

    torch.set_num_threads(1)
    cv2.setNumThreads(0)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Os carregadores são funções à parte porque o scripts/inspect_graphs.py também os usa.
    worker_detector, worker_classes = carregar_detector(cfg["detector"], device)  # min_size de PARAMS_ERAG
    worker_u2net = carregar_u2net(cfg["u2net"], device)

def init_worker_cpu():
    """Fase 1 (CPU): Evita travamentos silenciosos do OpenCV."""
    cv2.setNumThreads(0)
    torch.set_num_threads(1)

def apply_augmentation(itr_image, k, base_nodes, seed_val):
    np.random.seed(seed_val)
    random.seed(seed_val)
    torch.manual_seed(seed_val)

    image = np.copy(itr_image)
    current_nodes = base_nodes
    img_pil = Image.fromarray(itr_image)
    if k == 1: image = np.array(T.RandomRotation((270,270))(img_pil))
    return image, current_nodes

# ==========================================
# WORKERS DE PROCESSAMENTO
# ==========================================
# [2.3] Os workers devolvem um dicionário (ver resultado / resultado_falha) em vez de
# True/False. Cada passo fica dentro de `with etapa("...")`, então a falha chega ao
# falhas.csv com o nome da etapa em que ocorreu.
def worker_phase1_rag(args):
    img_path, global_label_idx, split_name, out_dir, target_nodes = args
    try:
        nome_arquivo = os.path.basename(img_path).split('.')[0]
        caminho_salvar = caminho_grafo(out_dir, "RAG", split_name, global_label_idx, img_path)

        if os.path.exists(caminho_salvar):
            return resultado("pulada", img_path)

        t0 = time.perf_counter()
        with etapa("leitura"):
            img_rgb = ler_imagem(img_path)
        t1 = time.perf_counter()
        with etapa("montagem_grafo"):
            seed_val = seed_da_imagem(nome_arquivo)
            aug_img, current_nodes = apply_augmentation(img_rgb, 0, target_nodes, seed_val)
            # As assertions do item 2.5 estão dentro de build_base_rag.
            data_graph, mapa = build_base_rag(aug_img, global_label_idx, nome_arquivo,
                                              num_init_seeds=NUM_INIT_SEEDS, n_nodes=current_nodes)
        t2 = time.perf_counter()
        with etapa("salvamento"):
            # [2.13] A máscara vai primeiro: o .pt é o que marca a imagem como pronta.
            salvar_mascara(mapa, caminho_mascara(caminho_salvar))
            salvar_atomico(data_graph, caminho_salvar)
        t3 = time.perf_counter()

        # [2.12] Linha do estatisticas.csv.
        linha = linha_base(img_path, split_name, data_graph)
        linha.update({"t_leitura": round(t1 - t0, 4), "t_montagem": round(t2 - t1, 4), "t_salvamento": round(t3 - t2, 4)})
        return resultado("ok", img_path, linha=linha)
    except ErroEtapa as e:
        return resultado_falha(img_path, e)

def worker_phase2_erag(args):
    img_path, global_label_idx, split_name, out_dir_rag, out_dir_erag, base_conf, target_nodes = args
    global worker_detector, worker_u2net, worker_classes, device
    try:
        nome_arquivo = os.path.basename(img_path).split('.')[0]

        # [2.6] Sem o sufixo _clip/_noclip: a pasta da configuração já diz o que o grafo contém,
        # e os nomes passam a casar um a um com os do RAG.
        rag_path = caminho_grafo(out_dir_rag, "RAG", split_name, global_label_idx, img_path)
        caminho_salvar = caminho_grafo(out_dir_erag, "ERAG", split_name, global_label_idx, img_path)

        if os.path.exists(caminho_salvar):
            return resultado("pulada", img_path)

        t0 = time.perf_counter()
        with etapa("leitura"):
            # [2.3] Antes, RAG ausente era pulado em silêncio e contava como sucesso.
            if not os.path.exists(rag_path):
                raise FileNotFoundError(f"RAG base ausente: {rag_path}")
            img_rgb = ler_imagem(img_path)

            # [2.13] Do RAG, a Fase 2 só precisa do mapa de superpixels, que fica em masks/.
            # O .pt do RAG não é mais carregado aqui (o torch.load de um Data muda de
            # comportamento entre versões do PyTorch).
            with np.load(caminho_mascara(rag_path)) as arquivo:
                asegments = arquivo["mask"]
        t1 = time.perf_counter()

        # O detector e o U2-Net marcam as próprias etapas dentro de graph_utils;
        # o que sobrar de erro neste bloco é da montagem do grafo.
        with etapa("montagem_grafo"):
            seed_val = seed_da_imagem(nome_arquivo)
            aug_img, current_nodes = apply_augmentation(img_rgb, 0, target_nodes, seed_val)

            # [2.7][2.8] Devolve também as contagens da imagem (caixas, rejeições, nós-objeto).
            erag_graph, mapa, stats = build_enhanced_base_graph_from_rag(
                asegments=asegments,
                image_rgb=aug_img,
                global_label_idx=global_label_idx,
                image_idx=nome_arquivo,
                detector=worker_detector,
                u2net=worker_u2net,
                conf_threshold=base_conf,
                device=device,
                class_names=worker_classes
            )
        t2 = time.perf_counter()
        with etapa("salvamento"):
            salvar_mascara(mapa, caminho_mascara(caminho_salvar))
            salvar_atomico(erag_graph, caminho_salvar)
        t3 = time.perf_counter()

        # [2.12] Linha do estatisticas.csv: contagens do E-RAG, detecções e tempos por etapa.
        linha = linha_base(img_path, split_name, erag_graph)
        linha.update({k: v for k, v in stats.items() if k in CAMPOS_ERAG})
        linha.update({
            "n_superpixels": int(asegments.max()),
            "frac_pixels_objeto": round(stats["frac_pixels_objeto"], 4),
            # Tudo que o detector achou acima do conf: classe:score
            "deteccoes": "|".join(f"{worker_classes[c]}:{s:.3f}" for c, s in zip(stats["det_classes"], stats["det_scores"])),
            # Só o que virou nó-objeto: classe:score:área em pixels
            "nos_objeto": "|".join(f"{worker_classes[c]}:{s:.3f}:{a}" for c, s, a in
                                   zip(stats["obj_classes"], stats["obj_scores"], stats["obj_areas"])),
            "t_leitura": round(t1 - t0, 4), "t_detector": round(stats["t_detector"], 4), "t_u2net": round(stats["t_u2net"], 4),
            "t_montagem": round(t2 - t1 - stats["t_detector"] - stats["t_u2net"], 4), "t_salvamento": round(t3 - t2, 4),
        })
        return resultado("ok", img_path, linha=linha)
    except ErroEtapa as e:
        return resultado_falha(img_path, e)
    finally:
        torch.cuda.empty_cache()

@contextmanager
def trava_da_pasta(pasta):
    """
    Impede duas gerações de escreverem na mesma pasta ao mesmo tempo (por exemplo, duas
    configurações de E-RAG gerando juntas os RAGs que faltam). A trava é um arquivo .lock,
    criado de forma atômica e apagado ao fim da fase.
    """
    caminho = os.path.join(pasta, ".lock")
    try:
        descritor = os.open(caminho, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        with open(caminho, encoding="utf-8") as f:
            dono = f.read().strip()
        maquina, _, pid = dono.partition(":")
        # Trava deixada por uma execução que morreu nesta mesma máquina: pode ser removida.
        if maquina == socket.gethostname() and pid.isdigit() and not psutil.pid_exists(int(pid)):
            os.remove(caminho)
            descritor = os.open(caminho, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        else:
            raise SystemExit(f"\n[ERRO] Outra geração está escrevendo em {pasta} ({dono}).\n"
                             f"Espere ela terminar. Se não houver nenhuma rodando, apague {caminho}.")
    with os.fdopen(descritor, "w", encoding="utf-8") as f:
        f.write(f"{socket.gethostname()}:{os.getpid()}")
    try:
        yield
    finally:
        os.remove(caminho)

# ==========================================
# CLASSE ORQUESTRADORA
# ==========================================
class DatasetBuilderSequencial:
    def __init__(self, config_id, target_nodes, base_conf, subset, overwrite=False, dry_run=False):
        self.raw_dir = DATA_DIR
        self.target_nodes = target_nodes
        self.subset = subset
        self.cfg = carregar_config(config_id)
        self.gera_erag = self.cfg["grafo"] == "erag"

        # [2.6] --conf só vale para configurações com detector. Ordem: --conf, o campo `conf` da configuração
        # (a i3 do teste da certeza das caixas) e o padrão do detector.
        if self.gera_erag:
            self.base_conf = conf_da_config(self.cfg) if base_conf is None else base_conf
        else:
            self.base_conf = None
            if base_conf is not None:
                print(f"[AVISO] --conf ignorado: a configuração '{config_id}' não usa detector.")

        # [2.6] Pastas derivadas, sem argumento e independentes do --subset:
        #   processed/RAG/N_{target_nodes}          RAG base, gerado uma vez, usado por todas as configurações
        #   processed/{config_id}/N_{target_nodes}  E-RAG da configuração
        # O --subset só escolhe quais imagens gerar; rodar depois sem ele pula o que já existe.
        self.dir_rag = os.path.join(PROCESSED_DIR, PASTA_RAG, f"N_{self.target_nodes}")
        self.dir_erag = os.path.join(PROCESSED_DIR, config_id, f"N_{self.target_nodes}") if self.gera_erag else None

        # [2.2] Tudo que pode faltar é conferido antes de criar pastas ou processar imagens.
        if self.gera_erag:
            checar_prerequisitos(self.cfg)
        # [2.4] A lista de imagens e o split de cada uma vêm do arquivo de split.
        self.imagens, caminho_split = carregar_split(self.subset)

        self.imprimir_plano()
        if dry_run:
            raise SystemExit(0)

        # [2.1] Um manifesto por pasta. O do RAG não depende de conf/detector. O hash é sempre
        # o do split.json (os subsets derivam dele), para a pasta servir com ou sem --subset.
        config_rag = {
            "grafo": "rag",
            "target_nodes": self.target_nodes,
            "num_init_seeds": NUM_INIT_SEEDS,
            "split_sha256": sha256_arquivo(caminho_split),
            "augment": False,
        }
        # [2.6] --overwrite só regera a pasta da configuração pedida: com a configuração a,
        # o RAG base; com uma configuração de E-RAG, só o E-RAG (o RAG base é preservado).
        overwrite_rag = overwrite and not self.gera_erag
        if overwrite_rag:
            derivados = sorted(os.path.relpath(os.path.dirname(m), PROCESSED_DIR)
                               for m in glob(os.path.join(PROCESSED_DIR, "*", f"N_{self.target_nodes}", "manifest.json"))
                               if os.path.dirname(m) != self.dir_rag)
            if derivados:
                print(f"[AVISO] Estas pastas de E-RAG foram derivadas do RAG que será regerado: {derivados}")
        preparar_pasta(self.dir_rag, config_rag, PROJECT_ROOT, overwrite=overwrite_rag)
        os.makedirs(os.path.join(self.dir_rag, "masks"), exist_ok=True)

        if self.gera_erag:
            pesos_detector = DETECTORES[self.cfg["detector"]]["pesos"]
            u2net_pesos = U2NET_PESOS.get(self.cfg["u2net"])
            config_erag = dict(config_rag)
            config_erag.update({
                "grafo": "erag",
                "config_id": config_id,
                "conf": self.base_conf,
                "detector": self.cfg["detector"],
                "detector_pesos": ("torchvision fasterrcnn_resnet50_fpn_v2 (COCO DEFAULT)" if pesos_detector is None
                                   else os.path.relpath(pesos_detector, PROJECT_ROOT)),
                "detector_sha256": None if pesos_detector is None else sha256_arquivo(pesos_detector),
                "u2net": self.cfg["u2net"],
                "u2net_pesos": None if u2net_pesos is None else os.path.relpath(u2net_pesos, PROJECT_ROOT),
                "u2net_sha256": None if u2net_pesos is None else sha256_arquivo(u2net_pesos),
                "no_objeto": self.cfg["no_objeto"],
            })
            # [2.7][2.8] Limiares e política de rejeição são hiperparâmetros: ficam registrados
            # e, se mudarem, a pasta tem de ser regerada. O `clip` não entra: saiu do grafo (2.9).
            config_erag.update(PARAMS_ERAG)
            preparar_pasta(self.dir_erag, config_erag, PROJECT_ROOT, overwrite=overwrite)
            os.makedirs(os.path.join(self.dir_erag, "masks"), exist_ok=True)

    def imprimir_plano(self):
        """[2.6] Resumo do que será feito. Com --dry_run, a execução para logo depois."""
        def existentes(pasta, prefixo):
            return sum(os.path.exists(caminho_grafo(pasta, prefixo, sp, idx, img)) for img, idx, sp in self.imagens)

        total = len(self.imagens)
        print("=" * 70)
        print(f"Configuração : {self.cfg['config_id']} - {self.cfg.get('descricao', '')}")
        print(f"Imagens      : {total} " + (f"(subset de {self.subset} por classe)" if self.subset > 0 else "(dataset completo)"))
        print(f"target_nodes : {self.target_nodes}" + (f" | conf: {self.base_conf}" if self.gera_erag else ""))
        n_rag = existentes(self.dir_rag, "RAG")
        print(f"RAG base     : {self.dir_rag}\n               {n_rag} já existem, {total - n_rag} a gerar")
        if self.gera_erag:
            n_erag = existentes(self.dir_erag, "ERAG")
            print(f"E-RAG        : {self.dir_erag}\n               {n_erag} já existem, {total - n_erag} a gerar")
        print("=" * 70)

    def executar_fase(self, titulo, worker, args_fase, pasta, campos, n_workers, initializer, initargs=()):
        """
        [2.3] Roda um Pool, agrega os resultados dos workers, grava o falhas.csv da pasta
        e imprime o resumo. Devolve as linhas de estatística e o número de falhas.
        """
        print(f"\n{titulo}")
        resultados = []
        # [2.12] estatisticas.csv: uma linha por imagem GERADA, acrescentada assim que o worker
        # termina. É em modo "append" porque as imagens puladas já têm a linha de quando foram
        # geradas; e, se a execução cair no meio, as linhas já escritas não se perdem.
        caminho_stats = os.path.join(pasta, "estatisticas.csv")
        novo = not os.path.exists(caminho_stats) or os.path.getsize(caminho_stats) == 0
        # maxtasksperchild: cada worker é trocado por um novo a cada TAREFAS_POR_WORKER imagens. A
        # Fase 1 vaza ~0,7 MB por imagem (medido no WSL; provavelmente na extensão em C do DISF), e
        # com milhares de imagens por worker a memória acabava. O resultado de cada imagem não muda.
        with open(caminho_stats, "a", newline="", encoding="utf-8") as f_stats, \
                Pool(processes=n_workers, initializer=initializer, initargs=initargs,
                     maxtasksperchild=TAREFAS_POR_WORKER) as pool:
            writer_stats = csv.DictWriter(f_stats, fieldnames=campos)
            if novo:
                writer_stats.writeheader()
            for r in tqdm(pool.imap_unordered(worker, args_fase), total=len(args_fase)):
                resultados.append(r)
                if r["status"] == "ok":
                    writer_stats.writerow(r["linha"])
                    f_stats.flush()

        ok = [r["linha"] for r in resultados if r["status"] == "ok"]
        puladas = [r for r in resultados if r["status"] == "pulada"]
        falhas = sorted((r for r in resultados if r["status"] == "falha"), key=lambda r: r["imagem"])

        # Reescrito a cada execução (mesmo vazio): imagens que falharam são tentadas de novo
        # na próxima, então o arquivo sempre reflete o estado da última execução.
        caminho_falhas = os.path.join(pasta, "falhas.csv")
        with open(caminho_falhas, "w", newline="", encoding="utf-8") as f:
            campos = ["imagem", "etapa", "excecao", "mensagem", "traceback"]
            writer = csv.DictWriter(f, fieldnames=campos, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(falhas)

        print(f"  n_ok: {len(ok)} / n_falhas: {len(falhas)} / n_puladas (já existiam): {len(puladas)}")
        # [2.12] Cada .pt tem de ter a sua linha no estatisticas.csv. A diferença só aparece se
        # uma execução anterior foi morta entre salvar um grafo e escrever a linha dele.
        with open(caminho_stats, encoding="utf-8") as f:
            n_linhas = sum(1 for _ in csv.DictReader(f))
        n_grafos = len(glob(os.path.join(pasta, "*.pt")))
        if n_linhas != n_grafos:
            print(f"  [AVISO] {n_grafos} grafos na pasta, mas {n_linhas} linhas no estatisticas.csv.")
        if falhas:
            por_etapa = {}
            for r in falhas:
                por_etapa[r["etapa"]] = por_etapa.get(r["etapa"], 0) + 1
            print(f"  Falhas por etapa: {por_etapa} -> {caminho_falhas}")
        return ok, len(falhas)

    def run_pools(self, workers_fase1=None, workers_fase2=WORKERS_FASE2):
        imagens = self.imagens

        n_cpus = psutil.cpu_count(logical=False)
        gpu_workers = workers_fase2
        cpu_workers = workers_fase1 or max(2, n_cpus - 1)

        # [2.6] A Fase 1 roda sempre: uma configuração de E-RAG depende do RAG base das mesmas
        # imagens. É idempotente, então só gera o que ainda não existe na pasta compartilhada.
        # [2.4] O nome do split vem do arquivo de split (antes era fixo em 'train').
        # Só as imagens sem RAG entram na Fase 1. Com o RAG base completo, ela nem começa, e
        # várias configurações de E-RAG podem rodar ao mesmo tempo sem tocar na pasta do RAG.
        args_fase1 = [(img, idx, split_name, self.dir_rag, self.target_nodes) for img, idx, split_name in imagens
                      if not os.path.exists(caminho_grafo(self.dir_rag, "RAG", split_name, idx, img))]
        ok, n_falhas = [], 0
        if args_fase1:
            with trava_da_pasta(self.dir_rag):
                ok, n_falhas = self.executar_fase("[Fase 1/2] Gerando RAGs Base (DISF)...",
                                                  worker_phase1_rag, args_fase1, self.dir_rag, CAMPOS_RAG, cpu_workers, init_worker_cpu)
        else:
            print(f"\n[Fase 1/2] RAG base completo para estas {len(imagens)} imagens.")

        # [2.5] O DISF pode entregar um número de nós diferente do pedido. Não é erro, mas
        # precisa aparecer. O resumo cobre os grafos gerados nesta execução; o registro por
        # imagem é a coluna n_nos do estatisticas.csv.
        diferentes = [r["n_nos"] for r in ok if r["n_nos"] != self.target_nodes]
        if diferentes:
            print(f"  DISF: {len(diferentes)} de {len(ok)} grafos com número de nós diferente de {self.target_nodes} "
                  f"(mín {min(diferentes)}, máx {max(diferentes)})")

        if self.gera_erag:
            args_fase2 = [(img, idx, split_name, self.dir_rag, self.dir_erag, self.base_conf, self.target_nodes) for img, idx, split_name in imagens]
            with trava_da_pasta(self.dir_erag):
                ok_2, n_falhas_2 = self.executar_fase(f"[Fase 2/2] Gerando E-RAGs da configuração {self.cfg['config_id']}...",
                                                      worker_phase2_erag, args_fase2, self.dir_erag, CAMPOS_ERAG, gpu_workers,
                                                      init_worker_vision, (self.cfg,))
            n_falhas += n_falhas_2

            # [2.7][2.8] Totais das contagens por imagem, só para os grafos gerados nesta
            # execução. O registro por imagem está no estatisticas.csv.
            if ok_2:
                total = {chave: sum(r[chave] for r in ok_2) for chave in CAMPOS_ERAG if chave.startswith(("n_", "rej_"))}
                sem_objeto = sum(r["n_nos_objeto"] == 0 for r in ok_2)
                print(f"  Caixas acima do conf: {total['n_caixas']} | válidas (>= {PARAMS_ERAG['min_caixa_px']} px): {total['n_caixas_validas']}")
                print(f"  Rejeitadas: sem objeto no U2-Net {total['rej_sem_objeto']} | máscara pequena {total['rej_area_pequena']} | "
                      f"máscara grande {total['rej_area_grande']} | máscara desalinhada {total['rej_desalinhada']} | "
                      f"contidas em outra da mesma classe {total['rej_contida']} | sobrepostas {total['rej_sobreposto']}")
                print(f"  Objetos com a caixa inteira como máscara (classe de região, sem U2-Net ou máscara rejeitada): {total['n_caixa_inteira']}")
                print(f"  Nós-objeto: {total['n_nos_objeto']} | imagens sem nenhum nó-objeto: {sem_objeto} de {len(ok_2)}")
                print(f"  Superpixels partidos: {total['n_superpixels_partidos']} | restos fundidos: {total['n_restos_fundidos']}")

        return n_falhas

if __name__ == "__main__":
    # [2.6] A linha de comando só escolhe QUAL configuração e QUANTO do dataset.
    # O que descreve a configuração (detector, U2-Net, CLIP...) vem do configs.yaml.
    parser = argparse.ArgumentParser(description="Geração de RAG / E-RAG (MLRSNet)")
    parser.add_argument("--config_id", default=None, help="ID da configuração no configs.yaml (obrigatório)")
    parser.add_argument("--subset", type=int, default=0, help="N imagens por classe (usa data/split_N.json). Sem ele, dataset completo")
    parser.add_argument("--target_nodes", type=int, default=50, help="Número de superpixels do DISF")
    parser.add_argument("--conf", type=float, default=None, help=f"Limiar do detector (padrão por detector: {CONF_DO_DETECTOR}); ignorado sem detector")
    parser.add_argument("--overwrite", action="store_true", help="Apaga e regera a pasta da configuração pedida")
    parser.add_argument("--dry_run", action="store_true", help="Só imprime o plano, sem processar nada")
    # Quantos processos, não o que eles geram: os grafos são os mesmos, e nada disto vai para o manifesto.
    parser.add_argument("--workers_fase1", type=int, default=None,
                        help="Processos da Fase 1 (RAG). Padrão: núcleos físicos - 1. Abaixe se faltar memória")
    parser.add_argument("--workers_fase2", type=int, default=WORKERS_FASE2, help="Processos da Fase 2 (E-RAG)")
    args = parser.parse_args()

    multiprocessing.set_start_method('spawn', force=True)
    builder = DatasetBuilderSequencial(
        config_id=args.config_id,
        target_nodes=args.target_nodes,
        base_conf=args.conf,
        subset=args.subset,
        overwrite=args.overwrite,
        dry_run=args.dry_run
    )
    n_falhas = builder.run_pools(args.workers_fase1, args.workers_fase2)
    # [2.3] Código de saída diferente de zero quando houve falha, para scripts que encadeiam etapas.
    sys.exit(1 if n_falhas else 0)
