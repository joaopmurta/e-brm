"""
Inspeção visual do pipeline RAG / E-RAG (item 3.6 do Data_Pipeline_Validation.md).

Roda o pipeline AO VIVO sobre uma imagem do split (não lê data/processed), com o mesmo
código da geração (graph_utils.py), e mostra cada etapa:

  1. Original
  2. Superpixels do DISF (as bordas do RAG)
  3. Caixas do detector, com classe e score: verde = virou nó-objeto, vermelho = rejeitada
  4. Saída do U2-Net dentro de cada caixa (mapa de calor) e o contorno da máscara final
  5. E-RAG final: nós de fundo, nós-objeto coloridos e, se pedido, as arestas

Interface (padrão), abre em http://127.0.0.1:7860 :
    python scripts/inspect_graphs.py
    python scripts/inspect_graphs.py --subset 500 --port 7861

Em um servidor remoto, encaminhe a porta:  ssh -L 7860:127.0.0.1:7860 usuario@servidor

Painéis em lote, sem interface (um PNG por imagem + deteccoes.csv):
    python scripts/inspect_graphs.py --lote --subset 500 --classes airplane forest --n_por_classe 3 --detector dior --conf 0.3
    python scripts/inspect_graphs.py --lote --subset 500 --imagens airplane_163 bridge_215 --pasta data/inspecao/rodadas/passo3
Na mesma --pasta, o CSV da rodada mantém as linhas das outras imagens e refaz só as das imagens desta execução.
"""
import os
import sys
import csv
import zlib
import random
import argparse
from datetime import datetime

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from skimage.segmentation import find_boundaries

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(PROJECT_ROOT)
sys.path.append(os.path.join(PROJECT_ROOT, "src", "graph_builder"))
import dataset_parallel as dp
from src.utils.graph_utils import (PARAMS_ERAG, build_base_rag, detectar_objetos, montar_mapa_erag,
                                   grafo_do_mapa)

SAIDA_DIR = os.path.join(PROJECT_ROOT, "data", "inspecao")
MARCACOES_CSV = os.path.join(SAIDA_DIR, "marcacoes.csv")

# Valores com que a inspeção dos passos 3 e 4 (lotes 1 a 3) foi feita, antes de o PARAMS_ERAG final ser fixado
# (5/11/2026). As ferramentas da inspeção (shell/inspecao_rodadas.sh, fichas, sorteio) usam estes, e não os padrões
# da geração, para os painéis, as fichas e os sorteios continuarem reproduzíveis.
CONF_DA_INSPECAO = 0.5
REGIOES_DA_INSPECAO = ["groundtrackfield", "harbor", "stadium"]

ESCALA = 3  # os painéis são desenhados em 3x (256 -> 768 px) para as bordas e os textos ficarem legíveis
VERDE, VERMELHO, AMARELO, BRANCO = (60, 220, 90), (240, 70, 70), (255, 230, 60), (255, 255, 255)
CORES_OBJETO = [(230, 60, 60), (60, 140, 240), (60, 200, 110), (240, 160, 40), (170, 90, 230),
                (40, 200, 210), (240, 100, 180), (150, 190, 40)]
ROTULO_MOTIVO = {
    None: "nó-objeto",
    "rej_nms": "rejeitada: NMS",
    "rej_limite": "rejeitada: limite de objetos",
    "rej_caixa_pequena": "rejeitada: caixa pequena",
    "rej_contida": "rejeitada: contida em outra da mesma classe",
    "rej_sem_objeto": "rejeitada: U2-Net não achou objeto",
    "rej_area_pequena": "rejeitada: máscara pequena",
    "rej_area_grande": "rejeitada: máscara grande",
    "rej_desalinhada": "rejeitada: máscara fora do objeto da caixa",
    "rej_sobreposto": "rejeitada: sobreposta a outro objeto",
}
# Opções de "ao rejeitar a máscara" da interface -> u2net_rejeicao
REJEICAO = {"descartar o objeto": "descartar", "usar a caixa inteira": "caixa",
            "caixa inteira só com score alto": "caixa_se_score"}
# Opções de nó-objeto da interface -> (variante do U2-Net, no_objeto)
NO_OBJETO = {"máscara do U2-Net cru": "cru", "máscara do U2-Net finetunado": "finetunado", "caixa inteira (sem U2-Net)": "nenhum"}

try:
    FONTE = ImageFont.load_default(size=15)
except Exception:  # Pillow antigo, ou sem FreeType utilizável no sistema: cai na fonte bitmap embutida
    FONTE = ImageFont.load_default()


# ==========================================
# MODELOS (carregados uma vez e com cache das saídas)
# ==========================================
class ComCache:
    """
    Guarda a saída do modelo por entrada. Mexer em um controle que não muda a entrada
    (por exemplo o conf, ou os limiares do U2-Net) não roda o modelo de novo.
    """
    def __init__(self, modelo, maximo=512):
        self.modelo, self.maximo, self.cache = modelo, maximo, {}

    def __call__(self, tensor):
        chave = zlib.crc32(tensor.detach().cpu().numpy().tobytes())
        if chave not in self.cache:
            if len(self.cache) >= self.maximo:
                self.cache.pop(next(iter(self.cache)))
            self.cache[chave] = self.modelo(tensor)
        return self.cache[chave]

class Modelos:
    def __init__(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.modelos_detector, self.detectores, self.u2nets, self.segmentos = {}, {}, {}, {}

    def detector(self, nome, min_size):
        """Um cache de saídas por (detector, min_size); o modelo em si é carregado uma vez por nome."""
        if nome not in self.modelos_detector:
            self.modelos_detector[nome] = dp.carregar_detector(nome, self.device)
        modelo, classes = self.modelos_detector[nome]
        if (nome, min_size) not in self.detectores:
            def detectar(tensor):
                modelo.transform.min_size = (min_size,)
                return modelo(tensor)
            self.detectores[(nome, min_size)] = ComCache(detectar)
        return self.detectores[(nome, min_size)], classes

    def u2net(self, variante):
        if variante not in self.u2nets:
            modelo = dp.carregar_u2net(variante, self.device)
            self.u2nets[variante] = None if modelo is None else ComCache(modelo)
        return self.u2nets[variante]

    def rag(self, img_path, image_rgb, target_nodes):
        chave = (img_path, target_nodes)
        if chave not in self.segmentos:
            nome = os.path.basename(img_path).split('.')[0]
            self.segmentos[chave] = build_base_rag(image_rgb, 0, nome, num_init_seeds=dp.NUM_INIT_SEEDS, n_nodes=target_nodes)
        return self.segmentos[chave]


# ==========================================
# PIPELINE DE UMA IMAGEM
# ==========================================
def opcoes_padrao():
    """Os mesmos valores da geração da configuração e: detector DIOR, conf padrão dele e PARAMS_ERAG."""
    opcoes = dict(PARAMS_ERAG)
    opcoes.update({"target_nodes": 50, "detector": "dior", "conf": dp.CONF_DO_DETECTOR["dior"], "u2net": "cru"})
    return opcoes

def processar(img_path, modelos, opcoes):
    """Roda RAG -> detector -> U2-Net -> E-RAG com as opções dadas. Mesmo código da geração."""
    image_rgb = dp.ler_imagem(img_path)
    rag, segmentos = modelos.rag(img_path, image_rgb, opcoes["target_nodes"])
    detector, classes = modelos.detector(opcoes["detector"], opcoes["detector_min_size"])
    u2net = modelos.u2net(opcoes["u2net"])
    params = {k: opcoes[k] for k in PARAMS_ERAG}

    detalhes = []
    objetos, stats = detectar_objetos(image_rgb, detector, u2net, opcoes["conf"], modelos.device, params,
                                      detalhes=detalhes, class_names=classes)
    rotulos, obj_class, stats_mapa = montar_mapa_erag(image_rgb, segmentos, objetos, params["min_resto_px"],
                                                      params["min_fracao_restante"])
    stats.update(stats_mapa)
    erag = grafo_do_mapa(image_rgb, rotulos, rag.y, rag.name, obj_class=obj_class)

    # Nó final de cada objeto mantido: os nós-objeto vêm no fim, na ordem em que foram aceitos.
    n_fundo = int((obj_class < 0).sum())
    for k, obj in enumerate(o for o in objetos if o["mantido"]):
        obj["no"] = n_fundo + k
        obj["area_final"] = int((rotulos == obj["no"] + 1).sum())
    return {"imagem": image_rgb, "segmentos": segmentos, "rag": rag, "erag": erag, "rotulos": rotulos,
            "detalhes": detalhes, "stats": stats, "classes": classes, "u2net": opcoes["u2net"]}


# ==========================================
# DESENHO DOS PAINÉIS
# ==========================================
def ampliar(image_rgb):
    lado = (image_rgb.shape[1] * ESCALA, image_rgb.shape[0] * ESCALA)
    return cv2.resize(image_rgb, lado, interpolation=cv2.INTER_CUBIC)

def ampliar_mapa(mapa):
    return np.kron(mapa, np.ones((ESCALA, ESCALA), dtype=mapa.dtype))

def escrever(img, textos):
    """textos: lista de (x, y, texto, cor). Cada texto ganha um fundo escuro."""
    pil = Image.fromarray(img)
    desenho = ImageDraw.Draw(pil)
    for x, y, texto, cor in textos:
        x, y = max(2, min(x, img.shape[1] - 8 * len(texto))), max(2, min(y, img.shape[0] - 20))
        x0, y0, x1, y1 = desenho.textbbox((x, y), texto, font=FONTE)
        desenho.rectangle((x0 - 2, y0 - 2, x1 + 2, y1 + 2), fill=(0, 0, 0))
        desenho.text((x, y), texto, fill=cor, font=FONTE)
    return np.array(pil)

def caixa_ampliada(registro):
    return tuple(v * ESCALA for v in registro["caixa"])

def painel_rag(r):
    img = ampliar(r["imagem"])
    img[find_boundaries(ampliar_mapa(r["segmentos"]), mode="inner")] = AMARELO
    return img

def painel_detector(r):
    img = ampliar(r["imagem"])
    textos = []
    # Do menor para o maior score, para a caixa mais confiante ficar por cima.
    for i, d in reversed(list(enumerate(r["detalhes"]))):
        x1, y1, x2, y2 = caixa_ampliada(d)
        cor = VERDE if d["mantido"] else VERMELHO
        cv2.rectangle(img, (x1, y1), (x2 - 1, y2 - 1), cor, 2)
        textos.append((x1 + 3, y1 + 2, f"{i + 1} {r['classes'][d['classe']]} {d['score']:.2f}", cor))
    return escrever(img, textos)

def painel_u2net(r):
    img = (ampliar(r["imagem"]) * 0.35).astype(np.uint8)
    textos = []
    for i, d in reversed(list(enumerate(r["detalhes"]))):
        x1, y1, x2, y2 = caixa_ampliada(d)
        cor = VERDE if d["mantido"] else VERMELHO
        if d["prob"] is not None:
            # Saída bruta do U2-Net (d0, em [0, 1]) no recorte inteiro, com a margem: azul = 0, vermelho = 1.
            rx1, ry1, rx2, ry2 = (v * ESCALA for v in d["recorte"])
            calor = cv2.applyColorMap((np.clip(d["prob"], 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_JET)
            calor = cv2.resize(cv2.cvtColor(calor, cv2.COLOR_BGR2RGB), (rx2 - rx1, ry2 - ry1), interpolation=cv2.INTER_LINEAR)
            img[ry1:ry2, rx1:rx2] = (0.25 * img[ry1:ry2, rx1:rx2] + 0.75 * calor).astype(np.uint8)
            textos.append((x1 + 3, y1 + 2, f"{i + 1} máx {d['d0_max']:.2f}", cor))
        cv2.rectangle(img, (x1, y1), (x2 - 1, y2 - 1), cor, 1)
    # Contorno da máscara de cada objeto que virou nó (já limpa e sem os pixels de outros objetos).
    for d in r["detalhes"]:
        if d["mantido"]:
            img[find_boundaries(ampliar_mapa((r["rotulos"] == d["no"] + 1).astype(np.uint8)), mode="inner")] = BRANCO
    if r["u2net"] == "nenhum":
        textos.append((6, 6, "sem U2-Net: o nó-objeto é a caixa inteira", BRANCO))
    return escrever(img, textos)

def painel_erag(r, mostrar_arestas):
    img = ampliar(r["imagem"])
    rotulos = ampliar_mapa(r["rotulos"])
    textos = []
    mantidos = [d for d in r["detalhes"] if d["mantido"]]
    for k, d in enumerate(mantidos):
        cor = CORES_OBJETO[k % len(CORES_OBJETO)]
        regiao = rotulos == d["no"] + 1
        img[regiao] = (0.5 * img[regiao] + 0.5 * np.array(cor)).astype(np.uint8)
    img[find_boundaries(rotulos, mode="inner")] = AMARELO
    for k, d in enumerate(mantidos):
        img[find_boundaries((rotulos == d["no"] + 1).astype(np.uint8), mode="outer")] = BRANCO

    centros = (r["erag"].x[:, 6:8].numpy() * ESCALA).astype(int)
    if mostrar_arestas:
        for u, v in r["erag"].edge_index.t().tolist():
            if u < v:
                cv2.line(img, tuple(centros[u]), tuple(centros[v]), (255, 255, 255), 1, cv2.LINE_AA)
        for i, (cx, cy) in enumerate(centros):
            eh_objeto = r["erag"].is_object[i, 0] > 0
            cv2.circle(img, (int(cx), int(cy)), 6 if eh_objeto else 3, VERMELHO if eh_objeto else (20, 20, 20), -1)
    for k, d in enumerate(mantidos):
        cx, cy = centros[d["no"]]
        textos.append((int(cx) + 8, int(cy) - 8, r["classes"][d["classe"]], BRANCO))
    return escrever(img, textos)

def resultado_da_caixa(d):
    if not d["mantido"]:
        return ROTULO_MOTIVO[d["motivo"]]
    if not d["caixa_inteira"]:
        return "nó-objeto"
    # Caixa inteira no lugar da máscara: classe de região, sem U2-Net, ou máscara rejeitada com score alto.
    return "nó-objeto (caixa inteira)" if d["motivo"] is None else f"nó-objeto (caixa inteira; máscara {ROTULO_MOTIVO[d['motivo']]})"

def tabela_deteccoes(r):
    linhas = []
    for i, d in enumerate(r["detalhes"]):
        x1, y1, x2, y2 = d["caixa"]
        linhas.append([i + 1, r["classes"][d["classe"]], round(d["score"], 3), f"{x2 - x1}x{y2 - y1}",
                       "" if d["d0_max"] is None else round(d["d0_max"], 3),
                       "" if d["fracao"] is None else round(d["fracao"], 3),
                       "" if d["iou"] is None else round(d["iou"], 3),
                       resultado_da_caixa(d),
                       d.get("area_final", "")])
    return linhas

COLUNAS_TABELA = ["#", "classe", "score", "caixa (px)", "U2-Net máx", "máscara / caixa", "IoU máscara-caixa", "resultado", "área final (px)"]

def resumo(r, opcoes):
    s, erag = r["stats"], r["erag"]
    return (
        f"**{erag.name}** · DISF pediu {opcoes['target_nodes']} superpixels e entregou **{r['rag'].x.shape[0]}** · "
        f"E-RAG com **{erag.x.shape[0]} nós** ({int(erag.is_object.sum())} nós-objeto) e {erag.edge_index.shape[1] // 2} arestas\n\n"
        f"Caixas acima do conf: **{s['n_caixas']}** (válidas: {s['n_caixas_validas']}) · rejeitadas: "
        f"U2-Net sem objeto {s['rej_sem_objeto']}, máscara pequena {s['rej_area_pequena']}, máscara grande {s['rej_area_grande']}, "
        f"máscara desalinhada {s['rej_desalinhada']}, contidas {s['rej_contida']}, "
        f"sobrepostas {s['rej_sobreposto']}, NMS {s['rej_nms']}, limite {s['rej_limite']} · "
        f"caixa inteira como máscara: {s['n_caixa_inteira']}\n\n"
        f"Pixels em objetos: {100 * s['frac_pixels_objeto']:.1f}% · superpixels partidos: {s['n_superpixels_partidos']} · "
        f"restos fundidos: {s['n_restos_fundidos']} · detector {s['t_detector']:.2f}s, U2-Net {s['t_u2net']:.2f}s"
    )

def paineis(r, mostrar_arestas=False):
    return [ampliar(r["imagem"]), painel_rag(r), painel_detector(r), painel_u2net(r), painel_erag(r, mostrar_arestas)]

TITULOS = ["1. Original", "2. Superpixels (DISF)", "3. Detector", "4. U2-Net", "5. E-RAG final"]


# ==========================================
# IMAGENS DO SPLIT
# ==========================================
def imagens_por_classe(subset):
    """{classe: {nome: caminho}} com as imagens do split.json (ou do split_{subset}.json)."""
    imagens, _ = dp.carregar_split(subset)
    por_classe = {}
    for caminho, _, _ in imagens:
        classe = os.path.basename(os.path.dirname(caminho))
        por_classe.setdefault(classe, {})[os.path.basename(caminho).split('.')[0]] = caminho
    return {classe: dict(sorted(nomes.items())) for classe, nomes in por_classe.items()}


# ==========================================
# MODO EM LOTE
# ==========================================
def descrever_recorte(opcoes):
    """Rótulo da rodada, no nome do arquivo e na faixa do painel: margem, proporção e recorte quadrado."""
    sim_nao = lambda v: "sim" if v else "nao"
    return (f"margem-{opcoes['u2net_margem']:.2f}__proporcao-{sim_nao(opcoes['u2net_manter_proporcao'])}"
            f"__quadrado-{sim_nao(opcoes['u2net_recorte_quadrado'])}")

# As 5 rodadas da inspeção (Proximos_passos.md, passo 3): (margem, manter proporção, recorte quadrado).
RODADAS_PADRAO = [(0.25, False, False), (0.25, True, False), (0.5, False, False), (0.5, True, False), (0.25, False, True)]

def rodar_lote(args, por_classe, modelos, rodadas=None):
    """
    Painéis em lote. `rodadas`: lista de (margem, manter proporção, recorte quadrado); sem ela, a rodada dos argumentos.
    A imagem é o laço de fora: cada imagem sai com todas as rodadas antes da próxima, e os superpixels e o detector
    (com cache em `modelos`) são calculados uma vez por imagem.
    """
    rodadas = rodadas or [(args.margem, args.manter_proporcao, args.recorte_quadrado)]
    lista_opcoes = []
    for margem, proporcao, quadrado in rodadas:
        opcoes = opcoes_padrao()
        opcoes.update({"target_nodes": args.target_nodes, "detector": args.detector, "u2net": args.u2net,
                       "conf": dp.CONF_DO_DETECTOR[args.detector] if args.conf is None else args.conf,
                       "u2net_margem": margem, "detector_min_size": args.min_size,
                       "u2net_manter_proporcao": proporcao, "u2net_recorte_quadrado": quadrado})
        if args.regioes is not None:
            opcoes["classes_caixa_inteira"] = args.regioes
        lista_opcoes.append(opcoes)
    pasta = args.pasta or os.path.join(SAIDA_DIR, "paineis", datetime.now().strftime("%Y%m%d_%H%M%S"))
    os.makedirs(pasta, exist_ok=True)

    # As imagens: dadas pelo nome (--imagens) ou sorteadas, n por classe, na ordem das classes.
    if args.imagens:
        classe_de = {nome: classe for classe, nomes in por_classe.items() for nome in nomes}
        fora = [nome for nome in args.imagens if nome not in classe_de]
        if fora:
            raise SystemExit(f"Imagens fora do split: {fora}")
        escolhidas = [(classe_de[nome], nome) for nome in args.imagens]
    else:
        sorteio = random.Random(args.seed)
        escolhidas = []
        for classe in (args.classes or sorted(por_classe)):
            nomes = list(por_classe[classe])
            escolhidas += [(classe, nome) for nome in sorted(sorteio.sample(nomes, min(args.n_por_classe, len(nomes))))]

    # Um CSV por rodada; os PNGs ficam numa pasta por classe, para comparar as rodadas da mesma imagem.
    # As linhas de imagens de outras execuções na mesma pasta ficam no CSV; as das imagens desta execução são refeitas.
    cabecalho_csv = ["imagem", "classe_cena", "rodada"] + COLUNAS_TABELA
    refeitas = {nome for _, nome in escolhidas}
    csvs = []
    for opcoes in lista_opcoes:
        caminho_csv = os.path.join(pasta, f"deteccoes__{descrever_recorte(opcoes)}.csv")
        linhas_csv = []
        if os.path.exists(caminho_csv):
            with open(caminho_csv, newline="", encoding="utf-8") as f:
                leitor = csv.reader(f)
                if next(leitor, None) != cabecalho_csv:
                    raise SystemExit(f"{caminho_csv} tem outras colunas; use outra --pasta")
                linhas_csv = [linha for linha in leitor if linha[0] not in refeitas]
        csvs.append((caminho_csv, linhas_csv))

    for classe, nome in escolhidas:
        os.makedirs(os.path.join(pasta, classe), exist_ok=True)
        id_imagem = nome[len(classe) + 1:] if nome.startswith(classe + "_") else nome
        for opcoes, (caminho_csv, linhas_csv) in zip(lista_opcoes, csvs):
            rodada = descrever_recorte(opcoes)
            r = processar(por_classe[classe][nome], modelos, opcoes)
            faixas = []
            for titulo, painel in zip(TITULOS, paineis(r, args.arestas)):
                cabecalho = escrever(np.zeros((28, painel.shape[1], 3), dtype=np.uint8), [(6, 5, titulo, BRANCO)])
                faixas.append(np.vstack([cabecalho, painel]))
            corpo = np.hstack(faixas)
            regioes = ", ".join(opcoes["classes_caixa_inteira"]) or "nenhuma"
            faixa = escrever(np.zeros((34, corpo.shape[1], 3), dtype=np.uint8),
                             [(6, 8, f"classe {classe} | imagem {id_imagem} | margem {opcoes['u2net_margem']:.2f} | "
                                     f"manter proporcao: {'sim' if opcoes['u2net_manter_proporcao'] else 'nao'} | "
                                     f"recorte quadrado: {'sim' if opcoes['u2net_recorte_quadrado'] else 'nao'} | "
                                     f"caixa inteira: {regioes} | conf {opcoes['conf']}", BRANCO)])
            arquivo = f"{classe}__{id_imagem}__{rodada}.png"
            Image.fromarray(np.vstack([faixa, corpo])).save(os.path.join(pasta, classe, arquivo))
            linhas_csv += [[nome, classe, rodada] + linha for linha in tabela_deteccoes(r)]
            # Regravado a cada painel (arquivo temporário + rename): o CSV acompanha os PNGs mesmo se a execução parar.
            with open(caminho_csv + ".tmp", "w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerows([cabecalho_csv] + linhas_csv)
            os.replace(caminho_csv + ".tmp", caminho_csv)
            print(f"{arquivo}: {r['stats']['n_caixas']} caixas, {r['stats']['n_nos_objeto']} nós-objeto", flush=True)
        print(f"PRONTA {nome}", flush=True)
    print(f"\nPainéis e CSVs das rodadas em {pasta}")


# ==========================================
# INTERFACE
# ==========================================
def montar_interface(por_classe, modelos, subset):
    import gradio as gr

    classes_cena = sorted(por_classe)
    padrao = opcoes_padrao()
    detectores = sorted(dp.DETECTORES)

    def ler_opcoes(target_nodes, detector, min_size, conf, no_objeto, margem, proporcao, regioes, limiar, area_min, area_max, rejeicao,
                   min_resto, min_caixa, usar_nms, nms_iou, max_objetos,
                   quadrado, na_margem, iou_min, score_min, usar_contencao, contencao, fracao_restante):
        return {"target_nodes": int(target_nodes), "detector": detector, "detector_min_size": int(min_size),
                "conf": float(conf), "u2net": NO_OBJETO[no_objeto],
                "u2net_margem": float(margem), "u2net_manter_proporcao": bool(proporcao),
                "u2net_recorte_quadrado": bool(quadrado), "u2net_mascara_na_margem": bool(na_margem),
                "u2net_iou_min": float(iou_min), "u2net_rejeicao_score_min": float(score_min),
                "contencao_mesma_classe": float(contencao) if usar_contencao else None,
                "min_fracao_restante": float(fracao_restante),
                "classes_caixa_inteira": [c.strip() for c in (regioes or "").split(",") if c.strip()],
                "u2net_limiar": float(limiar), "u2net_area_min": float(area_min), "u2net_area_max": float(area_max),
                "u2net_rejeicao": REJEICAO[rejeicao],
                "min_resto_px": int(min_resto), "min_caixa_px": int(min_caixa),
                "nms_iou": float(nms_iou) if usar_nms else None,
                "max_objetos": int(max_objetos) if max_objetos and int(max_objetos) > 0 else None}

    def gerar(classe, nome, mostrar_arestas, *controles):
        if not classe or not nome:
            raise gr.Error("Escolha uma classe e uma imagem.")
        opcoes = ler_opcoes(*controles)
        try:
            r = processar(por_classe[classe][nome], modelos, opcoes)
        except SystemExit as e:  # pesos ou código de modelo faltando (mensagem do gerador)
            raise gr.Error(str(e).strip())
        return paineis(r, mostrar_arestas) + [resumo(r, opcoes), tabela_deteccoes(r)]

    def trocar_classe(classe):
        nomes = list(por_classe[classe])
        return gr.update(choices=nomes, value=nomes[0])

    def vizinha(classe, nome, passo):
        nomes = list(por_classe[classe])
        return nomes[(nomes.index(nome) + passo) % len(nomes)]

    def aleatoria():
        classe = random.choice(classes_cena)
        nomes = list(por_classe[classe])
        return classe, gr.update(choices=nomes, value=random.choice(nomes))

    def salvar_marcacao(classe, nome, caixa_ok, mascara_ok, rotulo_ok, superpixels_ok, observacao, *controles):
        """
        [3.6] Uma linha por imagem E por conjunto de parâmetros, para citar no TCC. Marcar de novo
        a mesma imagem com os mesmos parâmetros SUBSTITUI a linha anterior (não acumula repetidas);
        com parâmetros diferentes, é uma linha nova, porque é outra comparação.
        """
        opcoes = ler_opcoes(*controles)
        os.makedirs(SAIDA_DIR, exist_ok=True)
        linha = {"data_hora": datetime.now().isoformat(timespec="seconds"), "imagem": nome, "classe_cena": classe,
                 **opcoes, "caixa_no_objeto": caixa_ok, "mascara_no_contorno": mascara_ok,
                 "rotulo_faz_sentido": rotulo_ok, "superpixels_razoaveis": superpixels_ok, "observacao": observacao}
        # O CSV grava None como vazio; a chave compara os valores já como texto, do jeito que ficam no arquivo.
        chave = lambda l: (l["imagem"],) + tuple("" if l[k] is None else str(l[k]) for k in opcoes)
        anteriores = []
        if os.path.exists(MARCACOES_CSV):
            with open(MARCACOES_CSV, newline="", encoding="utf-8") as f:
                leitor = csv.DictReader(f)
                if leitor.fieldnames == list(linha):
                    anteriores = [l for l in leitor if chave(l) != chave(linha)]
                else:
                    # Arquivo de uma versão anterior da interface, com outras colunas: é guardado à parte.
                    os.replace(MARCACOES_CSV, MARCACOES_CSV[:-4] + f"_antigo_{datetime.now():%Y%m%d_%H%M%S}.csv")
        temporario = MARCACOES_CSV + ".tmp"
        with open(temporario, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(linha))
            writer.writeheader()
            writer.writerows(anteriores + [linha])
        os.replace(temporario, MARCACOES_CSV)
        return f"Marcação de **{nome}** salva em `{os.path.relpath(MARCACOES_CSV, PROJECT_ROOT)}`."

    origem = f"split_{subset}.json" if subset > 0 else "split.json"
    with gr.Blocks(title="Inspeção RAG / E-RAG") as demo:
        gr.Markdown(f"## Inspeção visual do RAG / E-RAG\nImagens de `{origem}` · dispositivo: `{modelos.device}` · "
                    "o pipeline roda ao vivo, com o mesmo código da geração.")
        with gr.Row():
            with gr.Column(scale=1, min_width=320):
                gr.Markdown("### Imagem")
                classe = gr.Dropdown(classes_cena, value=classes_cena[0], label="Classe de cena")
                nome = gr.Dropdown(list(por_classe[classes_cena[0]]), value=next(iter(por_classe[classes_cena[0]])), label="Imagem")
                with gr.Row():
                    anterior = gr.Button("◀ Anterior", size="sm")
                    proxima = gr.Button("Próxima ▶", size="sm")
                    sorteada = gr.Button("Aleatória", size="sm")

                gr.Markdown("### RAG")
                target_nodes = gr.Slider(10, 300, value=padrao["target_nodes"], step=10, label="target_nodes (superpixels do DISF)")

                gr.Markdown("### Detector")
                detector = gr.Radio(detectores, value=padrao["detector"], label="Detector",
                                    info="coco = Faster R-CNN cru · dior = finetunado no DIOR")
                min_size = gr.Radio([256, 512, 800], value=padrao["detector_min_size"], label="min_size do detector",
                                    info="Lado para o qual a imagem de 256 px é redimensionada antes de detectar")
                conf = gr.Slider(0.05, 0.95, value=padrao["conf"], step=0.05, label="conf (limiar do detector)")

                gr.Markdown("### Nó-objeto")
                no_objeto = gr.Radio(list(NO_OBJETO), value=list(NO_OBJETO)[0], label="De onde vem o nó-objeto")
                margem = gr.Slider(0.0, 1.0, value=padrao["u2net_margem"], step=0.05, label="Margem de contexto do recorte",
                                   info="Fração do lado da caixa acrescentada de cada lado antes do U2-Net")
                proporcao = gr.Checkbox(value=padrao["u2net_manter_proporcao"], label="Manter a proporção do recorte",
                                        info="Sem deformar a caixa para 320x320 (preenche o resto)")
                quadrado = gr.Checkbox(value=padrao["u2net_recorte_quadrado"], label="Recorte quadrado com contexto real",
                                       info="O lado menor do recorte cresce até o maior, com pixels da imagem (sem preenchimento)")
                na_margem = gr.Checkbox(value=padrao["u2net_mascara_na_margem"], label="A máscara pode sair da caixa",
                                        info="Até o recorte com margem. Desligado: a máscara é cortada na caixa")
                limiar = gr.Slider(0.05, 0.95, value=padrao["u2net_limiar"], step=0.05, label="Limiar do U2-Net",
                                   info="Sobre a saída d0. Máximo abaixo disto = sem objeto")
                area_min = gr.Slider(0.0, 0.5, value=padrao["u2net_area_min"], step=0.01, label="Área mínima da máscara (fração da caixa)")
                area_max = gr.Slider(0.5, 1.0, value=padrao["u2net_area_max"], step=0.01, label="Área máxima da máscara (fração do recorte com margem)")
                iou_min = gr.Slider(0.0, 0.9, value=padrao["u2net_iou_min"], step=0.05, label="IoU mínimo máscara-caixa",
                                    info="Entre o retângulo envolvente da máscara e a caixa. Abaixo disto, a máscara não é do objeto. 0 desliga")
                rejeicao = gr.Radio(list(REJEICAO), value=next(k for k, v in REJEICAO.items() if v == padrao["u2net_rejeicao"]),
                                    label="Ao rejeitar a máscara")
                score_min = gr.Slider(0.05, 1.0, value=padrao["u2net_rejeicao_score_min"], step=0.05,
                                      label="Score mínimo para usar a caixa inteira",
                                      info="Só vale na opção 'caixa inteira só com score alto'")

                with gr.Accordion("Avançado", open=False):
                    min_resto = gr.Slider(0, 200, value=padrao["min_resto_px"], step=5, label="min_resto_px (resto de superpixel que não vira nó)")
                    min_caixa = gr.Slider(1, 40, value=padrao["min_caixa_px"], step=1, label="min_caixa_px (lado mínimo da caixa)")
                    usar_nms = gr.Checkbox(value=False, label="NMS entre classes")
                    nms_iou = gr.Slider(0.1, 0.9, value=0.5, step=0.05, label="IoU do NMS")
                    max_objetos = gr.Number(value=0, precision=0, label="Máximo de objetos por imagem (0 = sem limite)")
                    usar_contencao = gr.Checkbox(value=padrao["contencao_mesma_classe"] is not None,
                                                 label="Descartar caixa contida em outra da mesma classe")
                    contencao = gr.Slider(0.5, 1.0, value=padrao["contencao_mesma_classe"] or 0.8, step=0.05,
                                          label="Fração da caixa menor dentro da outra")
                    fracao_restante = gr.Slider(0.0, 1.0, value=padrao["min_fracao_restante"], step=0.05,
                                                label="Fração mínima da máscara que sobra depois dos outros objetos",
                                                info="Abaixo disto, o que sobrou é uma rebarba e não vira nó. 0 desliga")
                    regioes = gr.Textbox(value=", ".join(padrao["classes_caixa_inteira"]), label="Classes com caixa inteira (sem U2-Net)",
                                         info="Nomes do detector separados por vírgula. Ex.: airport, stadium, harbor")

                mostrar_arestas = gr.Checkbox(value=False, label="Mostrar arestas e centroides no E-RAG")
                botao = gr.Button("Gerar", variant="primary")

            with gr.Column(scale=3):
                texto_resumo = gr.Markdown()
                with gr.Row():
                    imagens = [gr.Image(label=titulo, type="numpy", format="png", interactive=False) for titulo in TITULOS[:3]]
                with gr.Row():
                    imagens += [gr.Image(label=titulo, type="numpy", format="png", interactive=False) for titulo in TITULOS[3:]]
                    with gr.Column():
                        gr.Markdown(
                            "**Legenda**\n\n- Amarelo: bordas dos nós\n- Verde: caixa que virou nó-objeto\n"
                            "- Vermelho: caixa rejeitada (motivo na tabela)\n- Mapa de calor: saída do U2-Net (azul 0, vermelho 1)\n"
                            "- Branco: contorno do nó-objeto final")
                tabela = gr.Dataframe(headers=COLUNAS_TABELA, label="Detecções acima do conf (o # é o número na caixa)", interactive=False)

                gr.Markdown("### Marcação desta imagem (item 3.6)")
                with gr.Row():
                    respostas = ["sim", "não", "não se aplica"]
                    caixa_ok = gr.Radio(respostas, label="A caixa está no objeto?")
                    mascara_ok = gr.Radio(respostas, label="A máscara acompanha o contorno?")
                    rotulo_ok = gr.Radio(respostas, label="O rótulo faz sentido?")
                    superpixels_ok = gr.Radio(respostas, label="Os superpixels vizinhos ficaram razoáveis?")
                observacao = gr.Textbox(label="Observação", lines=1)
                salvar = gr.Button("Salvar marcação")
                aviso = gr.Markdown()

        controles = [target_nodes, detector, min_size, conf, no_objeto, margem, proporcao, regioes, limiar, area_min, area_max, rejeicao,
                     min_resto, min_caixa, usar_nms, nms_iou, max_objetos,
                     quadrado, na_margem, iou_min, score_min, usar_contencao, contencao, fracao_restante]
        entradas = [classe, nome, mostrar_arestas] + controles
        saidas = imagens + [texto_resumo, tabela]

        # Qualquer mudança regenera os painéis: ao soltar um slider, ao trocar uma opção ou a imagem.
        botao.click(gerar, entradas, saidas)
        nome.change(gerar, entradas, saidas)
        for slider in (target_nodes, conf, margem, limiar, area_min, area_max, min_resto, min_caixa, nms_iou,
                       iou_min, score_min, contencao, fracao_restante):
            slider.release(gerar, entradas, saidas)
        for opcao in (detector, min_size, no_objeto, proporcao, rejeicao, usar_nms, mostrar_arestas, max_objetos,
                      quadrado, na_margem, usar_contencao):
            opcao.change(gerar, entradas, saidas)

        regioes.submit(gerar, entradas, saidas)
        # Ao trocar de detector, o conf vai para o padrão dele (os dois têm limiares diferentes).
        detector.change(lambda d: dp.CONF_DO_DETECTOR[d], detector, conf)
        classe.change(trocar_classe, classe, nome)
        anterior.click(lambda c, n: vizinha(c, n, -1), [classe, nome], nome)
        proxima.click(lambda c, n: vizinha(c, n, +1), [classe, nome], nome)
        sorteada.click(aleatoria, None, [classe, nome])
        salvar.click(salvar_marcacao, [classe, nome, caixa_ok, mascara_ok, rotulo_ok, superpixels_ok, observacao] + controles, aviso)
        demo.load(gerar, entradas, saidas)
    return demo


def main():
    parser = argparse.ArgumentParser(description="Inspeção visual do RAG / E-RAG")
    parser.add_argument("--subset", type=int, default=0, help="Usa as imagens de data/split_N.json. Sem ele, o split completo")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--lote", action="store_true", help="Sem interface: salva um PNG por imagem em data/inspecao/paineis/")
    lote = parser.add_argument_group("opções do modo --lote")
    lote.add_argument("--classes", nargs="*", help="Classes de cena (padrão: todas)")
    lote.add_argument("--imagens", nargs="*", help="Nomes das imagens (ex.: airplane_163), no lugar do sorteio por classe")
    lote.add_argument("--n_por_classe", type=int, default=2)
    lote.add_argument("--seed", type=int, default=0)
    lote.add_argument("--detector", default="dior", choices=sorted(dp.DETECTORES))
    lote.add_argument("--u2net", default="cru", choices=["cru", "finetunado", "nenhum"])
    lote.add_argument("--conf", type=float, default=None, help="Limiar do detector (padrão: o do detector escolhido)")
    lote.add_argument("--min_size", type=int, default=PARAMS_ERAG["detector_min_size"], help="min_size do detector")
    lote.add_argument("--margem", type=float, default=PARAMS_ERAG["u2net_margem"], help="Margem de contexto do recorte do U2-Net")
    # --x / --no-x: o padrão vem do PARAMS_ERAG, e as rodadas da inspeção dizem os dois valores explicitamente.
    lote.add_argument("--manter_proporcao", action=argparse.BooleanOptionalAction, default=PARAMS_ERAG["u2net_manter_proporcao"],
                      help="Recorte do U2-Net sem deformar, com preenchimento")
    lote.add_argument("--recorte_quadrado", action=argparse.BooleanOptionalAction, default=PARAMS_ERAG["u2net_recorte_quadrado"],
                      help="Recorte quadrado em volta da caixa")
    lote.add_argument("--regioes", nargs="*", default=None,
                      help="Classes do detector com caixa inteira como nó (padrão: as do PARAMS_ERAG; sem nomes: nenhuma)")
    lote.add_argument("--pasta", default=None, help="Pasta de saída (padrão: data/inspecao/paineis/<data_hora>)")
    lote.add_argument("--target_nodes", type=int, default=50)
    lote.add_argument("--arestas", action="store_true", help="Desenha arestas e centroides no painel do E-RAG")
    lote.add_argument("--rodadas_padrao", action="store_true",
                      help="As 5 rodadas da inspeção num processo só (superpixels e detector calculados uma vez por imagem): "
                           "margem 0,25 e 0,5, com e sem manter a proporção, e recorte quadrado com margem 0,25")
    args = parser.parse_args()

    por_classe = imagens_por_classe(args.subset)
    modelos = Modelos()
    if args.lote and args.rodadas_padrao:
        rodar_lote(args, por_classe, modelos, RODADAS_PADRAO)
    elif args.lote:
        rodar_lote(args, por_classe, modelos)
    else:
        montar_interface(por_classe, modelos, args.subset).launch(server_name=args.host, server_port=args.port)

if __name__ == "__main__":
    main()
