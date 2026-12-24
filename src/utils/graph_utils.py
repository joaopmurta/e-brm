from contextlib import contextmanager
import os
import time
import cv2
import numpy as np
import torch
from torchvision.ops import nms
from scipy import ndimage
from disf import DISF_Superpixels
from skimage.measure import label as rotular_componentes, regionprops
import torchvision.transforms as T
from torch_geometric.data import Data
import torch.nn.functional as F_torch
from PIL import Image

NP_TORCH_FLOAT_DTYPE = np.float32
NP_TORCH_LONG_DTYPE = np.int64

# Recortes por chamada do U2-Net. Não muda o grafo (a saída de um recorte não depende do lote),
# por isso fica fora do PARAMS_ERAG e do manifesto. Na CPU, um lote de 16 recortes de 320x320
# passa de 4 GB de memória e derrubou o WSL de 8 GB; lá use U2NET_LOTE=2, por exemplo.
U2NET_LOTE = int(os.environ.get("U2NET_LOTE", "16"))

# ==========================================
# ETAPAS DE ERRO (item 2.3)
# ==========================================
class ErroEtapa(Exception):
    """Erro que carrega a etapa do pipeline em que ocorreu (vai para o falhas.csv)."""
    def __init__(self, etapa, original):
        super().__init__(f"{type(original).__name__}: {original}")
        self.etapa = etapa
        self.original = original

@contextmanager
def etapa(nome):
    """
    Marca um trecho com o nome da etapa: `with etapa("detector"): ...`
    Qualquer exceção dentro do bloco vira ErroEtapa(nome). Se o erro já veio marcado
    por um bloco interno, a marca interna (mais específica) é mantida.
    """
    try:
        yield
    except ErroEtapa:
        raise
    except Exception as e:
        raise ErroEtapa(nome, e) from e

# ==========================================
# ASSERTIONS DO GRAFO (item 2.5)
# ==========================================
def _checar(condicao, mensagem):
    # Não usa `assert` porque ele é desligado quando o Python roda com -O.
    if not condicao:
        raise AssertionError(mensagem)

def checar_rotulos_contiguos(asegments):
    """
    Os rótulos têm de ser exatamente 1..K. O regionprops devolve uma linha por rótulo
    EXISTENTE; se faltar um rótulo no meio, a linha i de `x` deixa de ser o nó i das
    arestas e o grafo fica errado sem nenhum erro aparecer.
    """
    rotulos = np.unique(asegments)
    K = int(rotulos.max())
    _checar(np.array_equal(rotulos, np.arange(1, K + 1)),
            f"rótulos de superpixel não contíguos: {len(rotulos)} rótulos distintos, máximo {K}")
    return K

def checar_grafo(x, edge_index, n_nos):
    """Coerência entre features e arestas. `n_nos` é o número de nós esperado."""
    _checar(x.shape[0] == n_nos, f"x tem {x.shape[0]} linhas, esperado {n_nos}")
    _checar(bool(torch.isfinite(x).all()), "x contém NaN ou inf")
    if edge_index.size(1) > 0:
        _checar(int(edge_index.min()) >= 0 and int(edge_index.max()) < n_nos,
                f"edge_index fora do intervalo [0, {n_nos - 1}]: mín {int(edge_index.min())}, máx {int(edge_index.max())}")
        _checar(bool((edge_index[0] != edge_index[1]).all()), "edge_index contém self-loop")
        pares = set(map(tuple, edge_index.t().tolist()))
        _checar(all((v, u) in pares for u, v in pares), "edge_index não é simétrico")

# ==========================================
# CATEGORIAS DO COCO (Modelo Cru)
# ==========================================
COCO_CLASSES = [
    '__background__', 'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus',
    'train', 'truck', 'boat', 'traffic light', 'fire hydrant', 'N/A', 'stop sign',
    'parking meter', 'bench', 'bird', 'cat', 'dog', 'horse', 'sheep', 'cow',
    'elephant', 'bear', 'zebra', 'giraffe', 'N/A', 'backpack', 'umbrella', 'N/A', 'N/A',
    'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball',
    'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 'tennis racket',
    'bottle', 'N/A', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl',
    'banana', 'apple', 'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza',
    'donut', 'cake', 'chair', 'couch', 'potted plant', 'bed', 'N/A', 'dining table',
    'N/A', 'N/A', 'toilet', 'N/A', 'tv', 'laptop', 'mouse', 'remote', 'keyboard', 'cell phone',
    'microwave', 'oven', 'toaster', 'sink', 'refrigerator', 'N/A', 'book',
    'clock', 'vase', 'scissors', 'teddy bear', 'hair drier', 'toothbrush'
]

# ==========================================
# CATEGORIAS DO DIOR (Modelo Fine-Tuned)
# ==========================================
AERIAL_CLASSES = [
    '__background__', 'airplane', 'airport', 'baseballfield', 'basketballcourt', 'bridge', 
    'chimney', 'dam', 'Expressway-Service-area', 'Expressway-toll-station', 
    'golffield', 'groundtrackfield', 'harbor', 'overpass', 'ship', 
    'stadium', 'storagetank', 'tenniscourt', 'trainstation', 'vehicle', 'windmill'
]

# ==========================================
# HIPERPARÂMETROS DO E-RAG (itens 2.7 e 2.8)
# ==========================================
# Todos entram no manifesto do E-RAG: mudar qualquer um exige regerar a pasta.
# Valores finais do piloto, fixados em 5 de novembro de 2026 pela inspeção visual (passos 3 e 4 do
# Proximos_passos.md; resultado em Inspecao_resultado.md, parte A; índice em Registro_de_decisoes.md).
PARAMS_ERAG = {
    # Lado para o qual o detector redimensiona a imagem. 256 = sem ampliar as imagens do MLRSNet.
    # Escolhido pela avaliação do detector (Detector.md, "Escolha de conf e min_size"): o padrão do
    # torchvision (800, que amplia a imagem em ~3x) deu F1 de presença pior nos dois detectores.
    "detector_min_size": 256,
    "min_caixa_px": 10,            # caixa com largura ou altura menor que isto é ignorada
    # Contexto em volta da caixa no recorte do U2-Net (fração do lado, por lado). 0,25 com manter a proporção
    # venceu a regra do passo 3 (maior B/C nos lotes 1 a 3: 66/154 = 42,9% com conf 0,6, sem empate).
    "u2net_margem": 0.25,
    "u2net_manter_proporcao": True,   # True: o recorte vai para 320x320 sem deformar, com preenchimento (U2net.md, G3)
    # True: o lado menor do recorte cresce até o maior, com pixels da própria imagem (U2net.md, 4.3).
    # Mantém a proporção sem a faixa de preenchimento; só deforma ou preenche o que a borda da imagem cortar.
    "u2net_recorte_quadrado": False,
    # Classes do detector cujo nó-objeto é a caixa inteira, sem U2-Net (regiões: U2net.md G10, Detector.md D5).
    # Regra do passo 4: só stadium teve a caixa como melhor representação na maioria das imagens (3 de 5);
    # groundtrackfield, harbor e airport ficam com a máscara. A inspeção usou groundtrackfield, harbor e stadium.
    "classes_caixa_inteira": ["stadium"],
    "u2net_limiar": 0.5,           # limiar sobre a saída d0 (sigmoide, em [0, 1])
    "u2net_area_min": 0.05,        # X: máscara menor que esta fração da caixa é rejeitada
    # Y: saída do U2-Net acima do limiar em mais que esta fração do RECORTE (caixa + margem) é rejeitada.
    # É medida no recorte, e não na caixa: uma quadra alinhada à caixa a preenche inteira com a máscara certa.
    "u2net_area_max": 0.95,
    "u2net_mascara_na_margem": True,  # True: a máscara pode sair da caixa, até o recorte com margem; False: é cortada na caixa
    # IoU mínimo entre o retângulo envolvente da máscara e a caixa. Abaixo disto, o U2-Net marcou outra
    # coisa (um vizinho, uma rebarba) e não o objeto da caixa. 0 desliga.
    "u2net_iou_min": 0.5,
    # Política ao rejeitar a máscara: "descartar" o objeto, usar a "caixa" inteira, ou "caixa_se_score"
    # (caixa inteira só quando o score do detector é pelo menos `u2net_rejeicao_score_min`).
    # caixa_se_score: decisão do usuário (4/11/2026), mantida pelo teste da caixa inteira (5/11): a caixa quase não
    # traz aparência do objeto, mas é uma detecção real e entra pelo rótulo; descartar tiraria 42% dos nós-objeto.
    "u2net_rejeicao": "caixa_se_score",
    "u2net_rejeicao_score_min": 0.8,
    # Caixa da MESMA classe de outra de maior score, com interseção maior que esta fração da menor das
    # duas, é descartada (navio "dentro" do navio). O NMS não pega: o IoU de caixas aninhadas é baixo. None desliga.
    "contencao_mesma_classe": 0.8,
    "min_resto_px": 30,            # resto de superpixel (ou de objeto) menor que isto não vira nó
    # Objeto que perdeu pixels para outros de maior score só vira nó se sobrar esta fração da máscara. 0 desliga.
    "min_fracao_restante": 0.5,
    # [2.16] Extras opcionais, DESLIGADOS por padrão (None). Ligar muda os grafos.
    "nms_iou": None,               # NMS independente de classe: descarta a caixa de menor score quando o IoU passa disto
    "max_objetos": None,           # limite de caixas por imagem (as de maior score)
}

# ==========================================
# LAYOUT DOS TENSORES DO GRAFO (item 2.9)
# ==========================================
# Vale para o RAG e para o E-RAG. N = número de nós, E = número de arestas (direcionadas).
#
#   x          [N, 18] float  Features visuais BRUTAS (a normalização é do modelo). Os nomes, na
#                             ordem, estão em FEATURES_DO_NO; a escolha está no item 2.9 do
#                             Data_Pipeline_Validation.md (estudo de scripts/etapa1/feature_study.py):
#                               0..2   média de R, G, B dos pixels do nó            (0 a 255)
#                               3..5   desvio padrão de R, G, B                     (0 a ~128)
#                               6      x do centroide, em pixels                    (0 a largura-1)
#                               7      y do centroide, em pixels                    (0 a altura-1)
#                               8      área do nó / área da imagem                  (0 a 1)
#                               9      excentricidade da elipse equivalente         (0 = círculo, 1 = linha)
#                               10     solidez: área / área do casco convexo        (0 a 1)
#                               11     extensão: área / área da caixa envolvente    (0 a 1)
#                               12     proporção da caixa: lado menor / lado maior  (0 a 1)
#                               13     média da magnitude do gradiente (Sobel)      (>= 0)
#                               14     desvio da magnitude do gradiente             (>= 0)
#                               15..17 média de L, a, b (Lab de 8 bits do OpenCV)   (0 a 255)
#   is_object  [N, 1]  float  1 nos nós-objeto, 0 nos nós de fundo. No RAG, tudo zero.
#   obj_class  [N]     long   Índice da classe na lista do detector (COCO_CLASSES ou
#                             AERIAL_CLASSES) nos nós-objeto; -1 nos nós de fundo.
#   edge_index [2, E]  long   Simétrico, sem self-loops. Vizinhança de 8 pixels.
#   edge_attr  [E, 1]  float  Distância entre centroides / diagonal da imagem (0 a 1). Nunca None.
#   y          [1]     long   Classe de cena.
#   name       str            Nome da imagem (sem extensão).
#
# [2.13] O mapa de rótulos [H, W] (o pixel de valor i+1 pertence ao nó i) NÃO fica no .pt:
# não é feature e pesaria 128 KB por grafo no DataLoader. É salvo à parte, em
# masks/{mesmo nome}.npz, para construir o E-RAG e para a inspeção visual.
#
# O vetor do CLIP NÃO é gravado no grafo: é montado no Dataset por tabela[obj_class]
# (src/utils/clip_table.py).

# ==========================================
# GRAFO A PARTIR DO MAPA DE RÓTULOS (item 2.8)
# ==========================================
def adjacencia(rotulos):
    """
    Pares de nós vizinhos, lidos direto do mapa de rótulos: dois nós são vizinhos se algum
    pixel de um encosta em um pixel do outro (horizontal, vertical ou diagonal, a mesma
    vizinhança de 8 que o rag_mean_color do skimage usava). Devolve [P, 2], base 0, u < v.
    """
    pares = []
    for a, b in ((rotulos[:, :-1], rotulos[:, 1:]), (rotulos[:-1, :], rotulos[1:, :]),
                 (rotulos[:-1, :-1], rotulos[1:, 1:]), (rotulos[:-1, 1:], rotulos[1:, :-1])):
        diferentes = a != b
        pares.append(np.stack([a[diferentes], b[diferentes]], axis=1))
    pares = np.concatenate(pares)
    if len(pares) == 0:
        return np.empty((0, 2), dtype=NP_TORCH_LONG_DTYPE)
    return np.unique(np.sort(pares, axis=1), axis=0).astype(NP_TORCH_LONG_DTYPE) - 1

# Features de cada nó, na ordem das colunas de `x`, por grupo (item 2.9).
GRUPOS_DE_FEATURES = {
    "base": ["r_media", "g_media", "b_media", "r_desvio", "g_desvio", "b_desvio", "cx", "cy"],
    "area": ["area_frac"],
    "forma": ["excentricidade", "solidez", "extensao", "proporcao_da_caixa"],
    "textura": ["gradiente_media", "gradiente_desvio"],
    "lab": ["l_media", "a_media", "b_lab_media"],
}
FEATURES_DO_NO = [nome for grupo in GRUPOS_DE_FEATURES.values() for nome in grupo]

def features_dos_nos(image_rgb, rotulos):
    """
    Matriz [N, 18] das features de cada nó de um mapa de rótulos 1..N, calculadas com os
    pixels do próprio nó. Usada pelo RAG, pelo E-RAG e pelo scripts/etapa1/feature_study.py.
    O centroide fica nas colunas 6 e 7 (o atributo das arestas depende disso).
    """
    altura, largura = rotulos.shape
    cinza = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gradiente = np.hypot(cv2.Sobel(cinza, cv2.CV_32F, 1, 0), cv2.Sobel(cinza, cv2.CV_32F, 0, 1))
    lab = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)

    linhas = []
    for regiao in regionprops(rotulos):                 # em ordem de rótulo: 1, 2, ..., N
        y_coords, x_coords = regiao.coords[:, 0], regiao.coords[:, 1]
        rgb_pixels = image_rgb[y_coords, x_coords]
        gradiente_do_no = gradiente[y_coords, x_coords]
        y0, x0, y1, x1 = regiao.bbox
        # Em regiões de um ou dois pixels o casco convexo tem área zero: a razão vira 1.
        forma = np.nan_to_num([regiao.eccentricity, regiao.solidity, regiao.extent,
                               min(x1 - x0, y1 - y0) / max(x1 - x0, y1 - y0)], nan=1.0, posinf=1.0)
        linhas.append(np.concatenate([
            np.mean(rgb_pixels, axis=0), np.std(rgb_pixels, axis=0),
            [np.mean(x_coords), np.mean(y_coords)],
            [regiao.area / (altura * largura)],
            np.clip(forma, 0.0, 1.0),
            [gradiente_do_no.mean(), gradiente_do_no.std()],
            lab[y_coords, x_coords].mean(axis=0),
        ]))
    return np.stack(linhas).astype(np.float32)

def grafo_do_mapa(image_rgb, rotulos, y, name, obj_class=None):
    """
    Monta o Data a partir de um mapa de rótulos 1..N (o nó i é o rótulo i+1). É a ÚNICA
    função que calcula features e arestas, usada pelo RAG e pelo E-RAG: as features de
    cada nó vêm dos pixels do próprio nó, e as arestas vêm do próprio mapa. Assim, um
    E-RAG sem nenhum nó-objeto é idêntico ao RAG da mesma imagem.
    """
    height, width = rotulos.shape
    # [2.5] N é o número real de nós; os rótulos têm de ser contíguos.
    N = checar_rotulos_contiguos(rotulos)

    x = torch.tensor(features_dos_nos(image_rgb, rotulos), dtype=torch.float)

    pares = adjacencia(rotulos)
    if len(pares) > 0:
        full_edges = np.vstack([pares, pares[:, [1, 0]]])
        edge_index = torch.tensor(full_edges.T, dtype=torch.long).contiguous()

        centros = x[:, 6:8].numpy()
        dists = np.linalg.norm(centros[full_edges[:, 0]] - centros[full_edges[:, 1]], axis=1)
        edge_attr = torch.tensor(dists / np.sqrt(height**2 + width**2), dtype=torch.float).unsqueeze(1)
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long)
        edge_attr = torch.empty((0, 1), dtype=torch.float)

    if obj_class is None:
        obj_class = np.full(N, -1)
    obj_class = torch.tensor(obj_class, dtype=torch.long)
    is_object = (obj_class >= 0).float().unsqueeze(1)

    # [2.5] Features, arestas e rótulos têm de concordar no número de nós.
    checar_grafo(x, edge_index, N)
    _checar(obj_class.shape[0] == N, f"obj_class tem {obj_class.shape[0]} posições, esperado {N}")

    # [2.9] Layout de cada tensor: ver o comentário "LAYOUT DOS TENSORES DO GRAFO" acima.
    return Data(
        x=x,
        edge_index=edge_index,
        edge_attr=edge_attr,
        y=y,
        is_object=is_object,
        obj_class=obj_class,
        name=name,
    )

# ==========================================
# 1. RAG BASE COMUM (DISF)
# ==========================================
def build_base_rag(image_rgb, global_label_idx, image_idx, num_init_seeds=2000, n_nodes=50):
    asegments, _ = DISF_Superpixels(np.int32(image_rgb), num_init_seeds, n_nodes)
    asegments = asegments + 1

    y = torch.tensor([global_label_idx], dtype=torch.long)
    # [2.13] Devolve o grafo e, à parte, o mapa de superpixels (salvo em masks/).
    return grafo_do_mapa(image_rgb, asegments, y, name=image_idx), asegments

# ==========================================
# 2. ENHANCED BASE GRAPH (E-RAG)
# ==========================================
def limpar_mascara(mascara, dentro=None):
    """
    [2.8] Fica só o maior componente conexo da máscara, com os buracos preenchidos.
    Com `dentro` (máscara booleana da caixa), "maior" é quem tem mais pixels dentro da caixa: um
    vizinho grande que só encosta nela não ganha do objeto. Sem nenhum pixel na caixa, devolve vazio.
    """
    componentes, n = rotular_componentes(mascara, connectivity=2, return_num=True)
    if n == 0:
        return mascara
    areas = np.bincount(componentes.ravel() if dentro is None else componentes[dentro], minlength=n + 1)[1:]
    if areas.max() == 0:
        return np.zeros_like(mascara)
    return ndimage.binary_fill_holes(componentes == (1 + int(np.argmax(areas))))

def iou_envolvente(mascara, caixa):
    """IoU entre o retângulo envolvente da máscara e a caixa (x1, y1, x2, y2), nas mesmas coordenadas."""
    ys, xs = np.nonzero(mascara)
    if len(ys) == 0:
        return 0.0
    x1, y1, x2, y2 = caixa
    mx1, my1, mx2, my2 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
    inter = max(0, min(mx2, x2) - max(mx1, x1)) * max(0, min(my2, y2) - max(my1, y1))
    return float(inter / ((mx2 - mx1) * (my2 - my1) + (x2 - x1) * (y2 - y1) - inter))

def contida_em(caixa, outra):
    """Fração da MENOR das duas caixas (x1, y1, x2, y2) que está na interseção."""
    inter = max(0, min(caixa[2], outra[2]) - max(caixa[0], outra[0])) * max(0, min(caixa[3], outra[3]) - max(caixa[1], outra[1]))
    area = lambda c: (c[2] - c[0]) * (c[3] - c[1])
    return inter / max(1, min(area(caixa), area(outra)))

def regiao_do_recorte(caixa, largura, altura, margem, quadrado):
    """
    Região (cx1, cy1, cx2, cy2) da imagem que vai para o U2-Net: a caixa mais a margem de contexto
    (fração do lado, por lado), limitada à imagem.
    [U2net.md, 4.3] Com `quadrado`, o lado menor cresce até o maior, em volta do mesmo centro; se
    passar da borda, a janela desliza para dentro da imagem (e só é cortada se não couber).
    """
    x1, y1, x2, y2 = caixa
    margem_x, margem_y = int(round((x2 - x1) * margem)), int(round((y2 - y1) * margem))
    cx1, cy1 = max(0, x1 - margem_x), max(0, y1 - margem_y)
    cx2, cy2 = min(largura, x2 + margem_x), min(altura, y2 + margem_y)
    if quadrado:
        lado = max(cx2 - cx1, cy2 - cy1)
        def esticar(a, b, limite):
            tamanho = min(lado, limite)
            inicio = min(max(0, (a + b - tamanho) // 2), limite - tamanho)
            return inicio, inicio + tamanho
        (cx1, cx2), (cy1, cy2) = esticar(cx1, cx2, largura), esticar(cy1, cy2, altura)
    return int(cx1), int(cy1), int(cx2), int(cy2)

def recorte_para_u2net(crop_img, manter_proporcao):
    """
    Prepara o recorte para o U2-Net (320x320, normalização do ImageNet). Devolve o tensor e a
    região (y0, y1, x0, x1) do quadro de 320x320 que corresponde ao recorte.
    [U2net.md, G3] Com `manter_proporcao`, o recorte é redimensionado sem deformar (lado maior
    = 320) e centralizado; o resto do quadro fica na cor média do ImageNet (zero depois da
    normalização). Sem isso, uma caixa 100x20 é esticada até virar um quadrado.
    """
    normalizar = T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    crop_pil = Image.fromarray(crop_img)
    if not manter_proporcao:
        return normalizar(T.ToTensor()(T.Resize((320, 320))(crop_pil))).unsqueeze(0), (0, 320, 0, 320)
    altura, largura = crop_img.shape[:2]
    escala = 320 / max(altura, largura)
    nova_h, nova_w = max(1, round(altura * escala)), max(1, round(largura * escala))
    y0, x0 = (320 - nova_h) // 2, (320 - nova_w) // 2
    quadro = torch.zeros(1, 3, 320, 320)
    quadro[0, :, y0:y0 + nova_h, x0:x0 + nova_w] = normalizar(T.ToTensor()(T.Resize((nova_h, nova_w))(crop_pil)))
    return quadro, (y0, y0 + nova_h, x0, x0 + nova_w)

class SegmentadorSAM:
    """
    SAM (Segment Anything) guiado pela caixa do detector, no lugar do U2-Net (configuração s, exploratória,
    23/12/2026). Recebe a imagem inteira e as caixas, e devolve uma máscara binária por caixa, nas coordenadas
    da imagem. A máscara passa pelas MESMAS regras de rejeição do U2-Net (PARAMS_ERAG), recortada à mesma
    região (caixa + margem): a única diferença entre s e e é o segmentador.
    """
    def __init__(self, modelo):
        from segment_anything import SamPredictor
        self.preditor = SamPredictor(modelo)

    def mascaras(self, image_rgb, caixas):
        """`caixas`: lista de (x1, y1, x2, y2) em pixels. Devolve (máscaras [B, H, W] bool, IoU previsto [B])."""
        with torch.no_grad():
            self.preditor.set_image(image_rgb)
            caixas_t = torch.tensor(caixas, dtype=torch.float, device=self.preditor.device)
            caixas_t = self.preditor.transform.apply_boxes_torch(caixas_t, image_rgb.shape[:2])
            mascaras, iou, _ = self.preditor.predict_torch(point_coords=None, point_labels=None, boxes=caixas_t,
                                                           multimask_output=False)
        return mascaras[:, 0].cpu().numpy(), iou[:, 0].cpu().numpy()

def detectar_objetos(image_rgb, detector, u2net, conf_threshold, device='cpu', params=PARAMS_ERAG, detalhes=None, class_names=None):
    """
    Detector + U2-Net. Devolve a lista de objetos candidatos, do maior para o menor score,
    cada um com a máscara já nas coordenadas da imagem, e as contagens do que foi rejeitado.
    Com `u2net=None` (no_objeto: caixa), a máscara é a caixa inteira. Com um SegmentadorSAM no lugar do
    U2-Net (configuração s), a máscara vem do SAM guiado pela caixa, e o resto é igual.

    `detalhes`: lista opcional que recebe um registro por caixa acima do conf, inclusive as
    rejeitadas (caixa, classe, score, motivo, saída do U2-Net). Só a inspeção visual usa.
    `class_names`: lista de classes do detector; só é necessária se `classes_caixa_inteira`
    não estiver vazia.
    """
    height, width, _ = image_rgb.shape

    img_tensor = T.ToTensor()(image_rgb).unsqueeze(0).to(device)
    # [2.3] Erro aqui entra no falhas.csv com a etapa "detector".
    t0 = time.perf_counter()
    with etapa("detector"), torch.no_grad():
        preds = detector(img_tensor)[0]
    t_detector = time.perf_counter() - t0

    keep = preds['scores'] >= conf_threshold
    scores = preds['scores'][keep].cpu().numpy()
    boxes_float = preds['boxes'][keep].cpu()
    boxes = boxes_float.numpy().astype(int)
    labels = preds['labels'][keep].cpu().numpy()

    # [2.12] Tudo que foi detectado acima do conf, antes de qualquer filtro (histograma do item 3.3).
    stats = {"n_caixas": int(len(boxes)), "n_caixas_validas": 0, "rej_nms": 0, "rej_limite": 0,
             "rej_contida": 0, "rej_sem_objeto": 0, "rej_area_pequena": 0, "rej_area_grande": 0,
             "rej_desalinhada": 0, "n_caixa_inteira": 0,
             "det_classes": [int(c) for c in labels], "det_scores": [float(v) for v in scores],
             "t_detector": t_detector, "t_u2net": 0.0}
    objetos = []

    # [2.16] NMS independente de classe: a mesma região não recebe duas caixas de classes
    # diferentes (por exemplo "boat" e "surfboard").
    permitidas = set(range(len(boxes)))
    if params["nms_iou"] is not None and len(boxes) > 0:
        permitidas = set(nms(boxes_float, torch.tensor(scores), params["nms_iou"]).tolist())
        stats["rej_nms"] = len(boxes) - len(permitidas)
    n_usadas = 0

    # [2.8] Do maior para o menor score: quem tem mais confiança escolhe os pixels primeiro.
    # Primeira passada: filtra as caixas e prepara os recortes do U2-Net.
    candidatos = []     # (registro, geometria do recorte ou None), na ordem de score
    recortes = []       # tensores [1, 3, 320, 320] dos candidatos que passam pelo U2-Net
    usa_sam = isinstance(u2net, SegmentadorSAM)
    caixas_sam = []     # caixas que passam pelo SAM (configuração s), na mesma ordem dos candidatos
    for i in np.argsort(-scores, kind="stable"):
        box = boxes[i]
        x1, y1, x2, y2 = max(0, box[0]), max(0, box[1]), min(width, box[2]), min(height, box[3])
        # `motivo`: por que a caixa foi rejeitada (None = aceita). `prob`: saída do U2-Net no recorte.
        registro = {"caixa": (int(x1), int(y1), int(x2), int(y2)), "classe": int(labels[i]), "score": float(scores[i]),
                    "motivo": None, "prob": None, "recorte": None, "d0_max": None, "fracao": None, "iou": None,
                    "caixa_inteira": False, "mantido": False}
        if detalhes is not None:
            detalhes.append(registro)

        if int(i) not in permitidas:
            registro["motivo"] = "rej_nms"
            continue
        # [2.16] Limite de caixas por imagem, para evitar dezenas de objetos espúrios.
        if params["max_objetos"] is not None and n_usadas >= params["max_objetos"]:
            stats["rej_limite"] += 1
            registro["motivo"] = "rej_limite"
            continue
        n_usadas += 1

        if (x2 - x1) < params["min_caixa_px"] or (y2 - y1) < params["min_caixa_px"]:
            registro["motivo"] = "rej_caixa_pequena"
            continue
        stats["n_caixas_validas"] += 1

        # [U2net.md, 4.3] O detector às vezes devolve a mesma classe duas vezes no mesmo objeto, uma
        # caixa dentro da outra. Fica a de maior score (as anteriores, nesta ordem).
        if params["contencao_mesma_classe"] is not None and any(
                r["classe"] == registro["classe"] and contida_em(registro["caixa"], r["caixa"]) >= params["contencao_mesma_classe"]
                for r, _ in candidatos):
            stats["rej_contida"] += 1
            registro["motivo"] = "rej_contida"
            continue

        # [U2net.md G10 / Detector.md D5] Classes de região (aeroporto, estádio, porto...) não têm
        # um "objeto saliente" bem definido: para elas, o nó-objeto é a caixa inteira.
        if params["classes_caixa_inteira"]:
            _checar(class_names is not None, "`classes_caixa_inteira` não está vazia: detectar_objetos precisa de `class_names`")
        caixa_inteira = bool(params["classes_caixa_inteira"]) and class_names[int(labels[i])] in params["classes_caixa_inteira"]
        geometria = None
        if u2net is None or caixa_inteira:
            registro["caixa_inteira"] = True
        else:
            # [U2net.md, G2] O recorte pode levar uma margem de contexto em volta da caixa: o
            # U2-Net é um detector de saliência e precisa ver fundo em volta do objeto.
            cx1, cy1, cx2, cy2 = regiao_do_recorte(registro["caixa"], width, height, params["u2net_margem"],
                                                   params["u2net_recorte_quadrado"])
            if usa_sam:
                # O SAM vê a imagem inteira e recebe a caixa; a região do recorte só delimita até onde a
                # máscara pode ir (a mesma região da máscara do U2-Net com u2net_mascara_na_margem).
                geometria = (cx1, cy1, cx2, cy2, None, len(caixas_sam))
                caixas_sam.append(registro["caixa"])
            else:
                crop_tensor, quadro = recorte_para_u2net(image_rgb[cy1:cy2, cx1:cx2], params["u2net_manter_proporcao"])
                geometria = (cx1, cy1, cx2, cy2, quadro, len(recortes))
                recortes.append(crop_tensor)
        candidatos.append((registro, geometria))

    # [2.16, U2-Net em lote] Todos os recortes da imagem passam pelo U2-Net de uma vez (em grupos
    # de até U2NET_LOTE), em vez de uma chamada por caixa. O modelo está em eval(), então a saída de
    # cada recorte não depende dos outros do lote: o resultado é o mesmo, só mais rápido na GPU.
    saidas = []
    for inicio in range(0, len(recortes), U2NET_LOTE):
        lote = torch.cat(recortes[inicio:inicio + U2NET_LOTE]).to(device)
        # [2.3] Erro aqui entra no falhas.csv com a etapa "u2net".
        t0 = time.perf_counter()
        # ATENÇÃO (CPU): com o backend MKL-DNN ligado e mais de uma thread, as convoluções
        # dilatadas do U2-Net devolvem valores errados e diferentes a cada chamada (medido no
        # torch 2.4.1+cpu: a mesma entrada deu máximos de 0,0 a 0,67, contra 1,0 com uma thread).
        # Desligar o MKL-DNN só nesta chamada resolve; na GPU não muda nada. Ver U2net.md, seção 4.2.
        with etapa("u2net"), torch.no_grad(), torch.backends.mkldnn.flags(enabled=False):
            d0 = u2net(lote)[0]
        stats["t_u2net"] += time.perf_counter() - t0
        saidas.append(d0[:, 0])
    saidas = torch.cat(saidas) if saidas else None
    # Configuração s: uma chamada do SAM por imagem, com todas as caixas.
    mascaras_sam = iou_sam = None
    if caixas_sam:
        t0 = time.perf_counter()
        with etapa("sam"):
            mascaras_sam, iou_sam = u2net.mascaras(image_rgb, caixas_sam)
        stats["t_u2net"] += time.perf_counter() - t0

    # Segunda passada, na mesma ordem de score: regras de rejeição e máscara de cada caixa.
    for registro, geometria in candidatos:
        x1, y1, x2, y2 = registro["caixa"]
        # Nas coordenadas da imagem. Sem U2-Net (ou em classe de região), a máscara é a caixa inteira.
        mascara = np.zeros((height, width), dtype=bool)
        mascara[y1:y2, x1:x2] = True
        if geometria is not None:
            cx1, cy1, cx2, cy2, quadro, posicao = geometria
            if quadro is None:
                # SAM: a máscara já é binária e está nas coordenadas da imagem; fica a parte do recorte, como
                # uma "probabilidade" 0/1, e as regras abaixo valem sem mudança.
                prob = mascaras_sam[posicao, cy1:cy2, cx1:cx2].astype(np.float32)
                registro["iou_sam"] = float(iou_sam[posicao])
            else:
                qy0, qy1, qx0, qx1 = quadro
                # [2.7] d0 já é um sigmoide em [0, 1] (ver o forward do U2NET). O min-max que
                # havia aqui esticava QUALQUER saída até 1: mesmo em um recorte sem objeto
                # (floresta, campo), o ponto "menos fraco" virava 1 e gerava uma máscara.
                mask_pred = saidas[posicao:posicao + 1, qy0:qy1, qx0:qx1]      # só a parte do quadro que é o recorte
                mask_pred = F_torch.interpolate(mask_pred.unsqueeze(0), size=(cy2-cy1, cx2-cx1), mode='bilinear', align_corners=False)
                prob = mask_pred.squeeze(0).squeeze(0).cpu().numpy()           # o recorte inteiro, com a margem
            na_caixa = np.zeros(prob.shape, dtype=bool)
            na_caixa[y1-cy1:y2-cy1, x1-cx1:x2-cx1] = True
            # O objeto tem de aparecer DENTRO da caixa: saliência só na margem não conta.
            d0_max = float(prob[na_caixa].max())
            registro["prob"], registro["recorte"], registro["d0_max"] = prob, (cx1, cy1, cx2, cy2), d0_max

            # [2.7] Regras de rejeição, na ordem. Cada uma é contada.
            motivo = None
            if d0_max < params["u2net_limiar"]:
                motivo = "rej_sem_objeto"       # o U2-Net não achou objeto na caixa
            else:
                binaria = prob > params["u2net_limiar"]
                fracao_recorte = binaria.mean()
                if not params["u2net_mascara_na_margem"]:
                    binaria = binaria & na_caixa
                # [U2net.md, 4.3] Entre os componentes, fica o que tem mais pixels dentro da caixa.
                mask_bool = limpar_mascara(binaria, na_caixa)
                fracao = (mask_bool & na_caixa).sum() / na_caixa.sum()
                registro["fracao"] = float(fracao)
                registro["iou"] = iou_envolvente(mask_bool, (x1 - cx1, y1 - cy1, x2 - cx1, y2 - cy1))
                if fracao < params["u2net_area_min"]:
                    motivo = "rej_area_pequena"
                elif fracao_recorte > params["u2net_area_max"]:
                    motivo = "rej_area_grande"  # o U2-Net marcou o recorte todo: não separou objeto de fundo
                elif registro["iou"] < params["u2net_iou_min"]:
                    motivo = "rej_desalinhada"  # a máscara não é do objeto da caixa (vizinho, rebarba, só um pedaço)

            if motivo is None:
                mascara[:] = False
                mascara[cy1:cy2, cx1:cx2] = mask_bool
            else:
                stats[motivo] += 1
                registro["motivo"] = motivo
                usar_caixa = params["u2net_rejeicao"] == "caixa" or (
                    params["u2net_rejeicao"] == "caixa_se_score" and registro["score"] >= params["u2net_rejeicao_score_min"])
                if not usar_caixa:
                    continue
                registro["caixa_inteira"] = True

        stats["n_caixa_inteira"] += int(registro["caixa_inteira"])
        registro["mascara"] = mascara
        objetos.append(registro)

    return objetos, stats

def montar_mapa_erag(image_rgb, asegments, objetos, min_resto_px=PARAMS_ERAG["min_resto_px"],
                     min_fracao_restante=PARAMS_ERAG["min_fracao_restante"]):
    """
    [2.8] Insere os objetos no mapa de superpixels. `objetos` vem em ordem de prioridade.
    Devolve (mapa de rótulos 1..N, obj_class por nó, contagens). Os nós de fundo vêm
    primeiro, na ordem original dos superpixels; os nós-objeto vêm no fim.

    Não depende do detector nem do U2-Net, então é testável com máscaras sintéticas
    (tests/test_graph_utils.py).
    """
    mapa = asegments.astype(np.int32).copy()
    proximo_id = int(mapa.max()) + 1
    stats = {"rej_sobreposto": 0, "n_nos_objeto": 0, "n_superpixels_partidos": 0, "n_restos_fundidos": 0}

    # 1) Cada objeto escreve um id novo nos pixels da sua máscara, SUBTRAINDO-os dos
    #    superpixels. `claimed` impede que dois objetos disputem o mesmo pixel.
    claimed = np.zeros(mapa.shape, dtype=bool)
    classe_do_objeto = {}
    score_do_objeto = {}
    for obj in objetos:
        mascara = obj["mascara"] & ~claimed
        # [U2net.md, 4.3] Se sobrou pouco da máscara, o que sobrou é uma rebarba, não o objeto. E o
        # que sobrou pode ter virado pedaços soltos: fica só o maior.
        rebarba = mascara.sum() < min_fracao_restante * obj["mascara"].sum()
        if claimed[obj["mascara"]].any():
            mascara = limpar_mascara(mascara) & ~claimed
        if rebarba or mascara.sum() < min_resto_px:
            stats["rej_sobreposto"] += 1   # sobrou quase nada depois dos objetos anteriores
            obj["motivo"] = "rej_sobreposto"
            continue
        obj["mantido"] = True
        mapa[mascara] = proximo_id
        claimed |= mascara
        classe_do_objeto[proximo_id] = obj["classe"]
        score_do_objeto[proximo_id] = obj["score"]
        proximo_id += 1
    stats["n_nos_objeto"] = len(classe_do_objeto)

    # 2) Restos: só os superpixels que perderam pixels são reexaminados (os demais ficam
    #    como o DISF os entregou). Um superpixel partido em pedaços desconexos vira um nó
    #    por pedaço.
    pedacos = []
    for sp in (np.unique(asegments[claimed]) if claimed.any() else []):
        resto = mapa == sp
        if not resto.any():
            continue                       # o objeto engoliu o superpixel inteiro
        componentes, n = rotular_componentes(resto, connectivity=2, return_num=True)
        pedacos.append(int(sp))
        if n > 1:
            stats["n_superpixels_partidos"] += 1
        for c in range(2, n + 1):
            mapa[componentes == c] = proximo_id
            pedacos.append(proximo_id)
            proximo_id += 1

    # 3) Um resto pequeno demais é fundido ao vizinho de cor média mais parecida. Prefere
    #    vizinhos de fundo, para não sujar a máscara do objeto; só entra no objeto se
    #    estiver cercado por ele.
    for pid in sorted(pedacos, key=lambda i: int((mapa == i).sum())):
        regiao = mapa == pid
        area = int(regiao.sum())
        if area == 0 or area >= min_resto_px:
            continue
        borda = ndimage.binary_dilation(regiao, structure=np.ones((3, 3), dtype=bool)) & ~regiao
        vizinhos = [int(v) for v in np.unique(mapa[borda])]
        if not vizinhos:
            continue
        de_fundo = [v for v in vizinhos if v not in classe_do_objeto]
        cor = image_rgb[regiao].mean(axis=0)
        destino = min(de_fundo or vizinhos, key=lambda v: np.linalg.norm(image_rgb[mapa == v].mean(axis=0) - cor))
        mapa[regiao] = destino
        stats["n_restos_fundidos"] += 1

    # 4) Reindexa tudo para 1..N: fundo primeiro, objetos no fim.
    ids_fundo = [int(i) for i in np.unique(mapa) if int(i) not in classe_do_objeto]
    ids_objeto = list(classe_do_objeto)
    tabela = np.zeros(proximo_id, dtype=np.int32)
    tabela[ids_fundo + ids_objeto] = np.arange(1, len(ids_fundo) + len(ids_objeto) + 1)
    obj_class = np.array([-1] * len(ids_fundo) + [classe_do_objeto[i] for i in ids_objeto])

    # [2.12] Um registro por nó-objeto final: classe, score e área em pixels (já com os restos fundidos).
    stats["obj_classes"] = [classe_do_objeto[i] for i in ids_objeto]
    stats["obj_scores"] = [score_do_objeto[i] for i in ids_objeto]
    stats["obj_areas"] = [int((mapa == i).sum()) for i in ids_objeto]
    stats["frac_pixels_objeto"] = sum(stats["obj_areas"]) / mapa.size
    return tabela[mapa], obj_class, stats

def build_enhanced_base_graph_from_rag(asegments, image_rgb, global_label_idx, image_idx, detector, u2net, conf_threshold, device='cpu', params=PARAMS_ERAG, class_names=None):
    """
    E-RAG a partir do mapa de superpixels do RAG base da mesma imagem (masks/).
    Devolve (Data, mapa de rótulos final, estatísticas da imagem).
    O nó-objeto é formado pelos PIXELS da máscara (item 2.8), não por superpixels inteiros.
    """

    objetos, stats = detectar_objetos(image_rgb, detector, u2net, conf_threshold, device, params, class_names=class_names)
    rotulos, obj_class, stats_mapa = montar_mapa_erag(image_rgb, asegments, objetos, params["min_resto_px"], params["min_fracao_restante"])
    stats.update(stats_mapa)

    y = torch.tensor([global_label_idx], dtype=torch.long)
    data = grafo_do_mapa(image_rgb, rotulos, y, image_idx, obj_class=obj_class)
    return data, rotulos, stats
