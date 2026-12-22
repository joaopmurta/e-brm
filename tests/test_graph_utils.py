"""
Testes do item 2.8 com imagens sintéticas (sem detector e sem U2-Net).

    python tests/test_graph_utils.py        (ou: pytest tests/)
"""
import os
import sys
import numpy as np
import torch

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.utils.graph_utils import (montar_mapa_erag, grafo_do_mapa, limpar_mascara, detectar_objetos, regiao_do_recorte,
                                   iou_envolvente, contida_em, PARAMS_ERAG)
import random
from src.utils.clip_table import (montar_clip, embaralhar_obj_class, carregar_tabela, prompts_do_detector,
                                  legenda_finetuning)

Y = torch.tensor([0])

def cena(lado=64, celula=16):
    """Imagem de ruído e uma grade de superpixels quadrados (lado/celula)^2, rótulos 1..K."""
    rng = np.random.default_rng(0)
    imagem = rng.integers(0, 256, (lado, lado, 3)).astype(np.uint8)
    linhas, colunas = np.indices((lado, lado)) // celula
    return imagem, (linhas * (lado // celula) + colunas + 1).astype(np.int32)

def objeto(lado, y1, y2, x1, x2, classe=5):
    mascara = np.zeros((lado, lado), dtype=bool)
    mascara[y1:y2, x1:x2] = True
    return {"mascara": mascara, "classe": classe, "score": 0.9}

def montar(imagem, segmentos, objetos):
    rotulos, obj_class, stats = montar_mapa_erag(imagem, segmentos, objetos, min_resto_px=30)
    # grafo_do_mapa roda as assertions do item 2.5: rótulos contíguos, índices no
    # intervalo, sem self-loops, arestas simétricas.
    return rotulos, obj_class, stats, grafo_do_mapa(imagem, rotulos, Y, "teste", obj_class=obj_class)

def test_sem_objetos_e_igual_ao_rag():
    imagem, segmentos = cena()
    rotulos, obj_class, stats, erag = montar(imagem, segmentos, [])
    rag = grafo_do_mapa(imagem, segmentos, Y, "teste")
    assert np.array_equal(rotulos, segmentos)
    assert torch.equal(erag.x, rag.x) and torch.equal(erag.edge_index, rag.edge_index)
    assert erag.is_object.sum() == 0 and (erag.obj_class == -1).all()

def test_um_quadrado_sobre_o_fundo():
    imagem, segmentos = cena()
    # Quadrado 20x20 no meio: corta 4 superpixels, não engole nenhum.
    rotulos, obj_class, stats, g = montar(imagem, segmentos, [objeto(64, 22, 42, 22, 42)])
    assert g.x.shape[0] == 16 + 1
    assert stats["n_nos_objeto"] == 1 and g.is_object.sum() == 1
    assert g.obj_class.tolist() == [-1] * 16 + [5]            # objeto no fim
    assert (rotulos == 17).sum() == 20 * 20                    # o nó-objeto é exatamente a máscara
    # A feature do nó-objeto vem dos pixels da máscara: centroide no centro do quadrado.
    assert torch.allclose(g.x[16, 6:8], torch.tensor([31.5, 31.5]))
    assert g.edge_attr.shape == (g.edge_index.shape[1], 1)

def test_dois_objetos_sobrepostos():
    imagem, segmentos = cena()
    primeiro = objeto(64, 10, 30, 10, 30, classe=3)
    segundo = objeto(64, 20, 40, 20, 40, classe=7)             # sobrepõe 10x10 do primeiro
    rotulos, obj_class, stats, g = montar(imagem, segmentos, [primeiro, segundo])
    assert stats["n_nos_objeto"] == 2
    assert g.obj_class[-2:].tolist() == [3, 7]
    assert (rotulos == rotulos.max() - 1).sum() == 400         # o primeiro fica inteiro
    assert (rotulos == rotulos.max()).sum() == 400 - 100       # o segundo perde a sobreposição

def test_objeto_totalmente_coberto_e_rejeitado():
    imagem, segmentos = cena()
    grande = objeto(64, 10, 40, 10, 40, classe=3)
    dentro = objeto(64, 15, 25, 15, 25, classe=7)
    rotulos, obj_class, stats, g = montar(imagem, segmentos, [grande, dentro])
    assert stats["n_nos_objeto"] == 1 and stats["rej_sobreposto"] == 1

def test_objeto_engole_superpixel_inteiro():
    imagem, segmentos = cena()
    # Cobre exatamente os 4 superpixels centrais: eles somem, sobram 12 de fundo + 1 objeto.
    rotulos, obj_class, stats, g = montar(imagem, segmentos, [objeto(64, 16, 48, 16, 48)])
    assert g.x.shape[0] == 12 + 1
    assert stats["n_restos_fundidos"] == 0

def test_resto_pequeno_e_fundido_ao_fundo():
    imagem, segmentos = cena()
    # Deixa só uma faixa de 1 px (16 px) do superpixel 1: menor que 30 px, é fundida a um vizinho.
    rotulos, obj_class, stats, g = montar(imagem, segmentos, [objeto(64, 0, 16, 0, 15)])
    assert stats["n_restos_fundidos"] == 1
    assert g.x.shape[0] == 15 + 1
    assert (rotulos == rotulos.max()).sum() == 16 * 15         # o resto não entrou no objeto

def test_superpixel_partido_vira_dois_nos():
    imagem, segmentos = cena()
    # Faixa vertical que corta o superpixel 1 ao meio: dois pedaços de 16x6 = 96 px.
    rotulos, obj_class, stats, g = montar(imagem, segmentos, [objeto(64, 0, 16, 6, 10)])
    assert stats["n_superpixels_partidos"] == 1
    assert g.x.shape[0] == 16 + 1 + 1

def test_objeto_cobre_a_imagem_inteira():
    imagem, segmentos = cena()
    rotulos, obj_class, stats, g = montar(imagem, segmentos, [objeto(64, 0, 64, 0, 64)])
    assert g.x.shape[0] == 1 and g.edge_index.shape == (2, 0) and g.edge_attr.shape == (0, 1)

def test_limpar_mascara():
    mascara = np.zeros((20, 20), dtype=bool)
    mascara[2:12, 2:12] = True
    mascara[5:8, 5:8] = False        # buraco
    mascara[16:18, 16:18] = True     # componente menor, solto
    limpa = limpar_mascara(mascara)
    assert limpa.sum() == 100 and not limpa[16:18, 16:18].any()

def test_limpar_mascara_prefere_o_componente_da_caixa():
    mascara = np.zeros((20, 40), dtype=bool)
    mascara[2:18, 20:40] = True      # vizinho grande, que só encosta na caixa (2 colunas)
    mascara[6:12, 4:12] = True       # objeto menor, inteiro dentro da caixa
    caixa = np.zeros((20, 40), dtype=bool)
    caixa[:, :22] = True
    assert limpar_mascara(mascara).sum() == 16 * 20                       # sem a caixa: o maior
    limpa = limpar_mascara(mascara, caixa)
    assert limpa.sum() == 6 * 8 and limpa[6:12, 4:12].all()               # com a caixa: o objeto dela
    assert not limpar_mascara(mascara, np.zeros((20, 40), dtype=bool)).any()

def test_rebarba_depois_do_claimed_nao_vira_no():
    imagem, segmentos = cena()
    primeiro = objeto(64, 10, 40, 10, 40, classe=3)
    segundo = objeto(64, 10, 40, 20, 44, classe=7)             # só 4 colunas (120 px de 720) ficam fora do primeiro
    rotulos, obj_class, stats, g = montar(imagem, segmentos, [primeiro, segundo])
    assert stats["n_nos_objeto"] == 1 and stats["rej_sobreposto"] == 1
    # Com a regra desligada, a rebarba vira nó (o comportamento antigo).
    _, _, stats = montar_mapa_erag(imagem, segmentos, [objeto(64, 10, 40, 10, 40), objeto(64, 10, 40, 20, 44)],
                                      min_resto_px=30, min_fracao_restante=0)
    assert stats["n_nos_objeto"] == 2

def test_objeto_partido_fica_com_o_maior_pedaco():
    imagem, segmentos = cena()
    faixa = objeto(64, 0, 64, 28, 34, classe=3)                # corta o segundo em dois pedaços
    largo = objeto(64, 20, 40, 4, 60, classe=7)                # 24 colunas à esquerda, 26 à direita
    rotulos, obj_class, stats, g = montar(imagem, segmentos, [faixa, largo])
    assert stats["n_nos_objeto"] == 2
    assert (rotulos == rotulos.max()).sum() == 20 * 26

def test_regiao_do_recorte():
    assert regiao_do_recorte((100, 100, 140, 120), 256, 256, 0.25, False) == (90, 95, 150, 125)
    assert regiao_do_recorte((100, 100, 140, 120), 256, 256, 0.25, True) == (90, 80, 150, 140)      # 60x60, mesmo centro
    assert regiao_do_recorte((0, 0, 40, 20), 256, 256, 0.0, True) == (0, 0, 40, 40)                 # desliza para dentro
    assert regiao_do_recorte((10, 0, 250, 30), 256, 100, 0.0, True) == (10, 0, 250, 100)            # não cabe: corta

def test_iou_envolvente_e_contencao():
    mascara = np.zeros((40, 40), dtype=bool)
    mascara[10:20, 10:30] = True
    assert iou_envolvente(mascara, (10, 10, 30, 20)) == 1.0
    assert iou_envolvente(mascara, (10, 10, 30, 30)) == 0.5
    assert iou_envolvente(np.zeros((40, 40), dtype=bool), (0, 0, 10, 10)) == 0.0
    assert contida_em((12, 12, 18, 18), (10, 10, 30, 30)) == 1.0 and contida_em((0, 0, 10, 10), (5, 0, 15, 10)) == 0.5

# Detector e U2-Net de mentira, para testar as regras de `detectar_objetos` sem pesos: o detector
# devolve as caixas dadas e o "U2-Net" marca como objeto tudo que é claro no recorte.
def detector_falso(caixas, scores, classes):
    return lambda x: [{"boxes": torch.tensor(caixas, dtype=torch.float32).reshape(-1, 4),
                       "scores": torch.tensor(scores), "labels": torch.tensor(classes)}]

u2net_falso = lambda lote: [(lote[:, :1] > 0).float()]
CLASSES = ["__background__", "a", "b", "c"]

def detectar(imagem, caixas, scores, classes, **mudancas):
    params = {**PARAMS_ERAG, "classes_caixa_inteira": ["c"], "u2net_margem": 0.5, **mudancas}
    detalhes = []
    objetos, stats = detectar_objetos(imagem, detector_falso(caixas, scores, classes), u2net_falso, 0.1,
                                      params=params, detalhes=detalhes, class_names=CLASSES)
    return objetos, stats, detalhes

def quadro_preto(lado=128):
    return np.zeros((lado, lado, 3), dtype=np.uint8)

def test_objeto_que_enche_a_caixa_e_aceito():
    imagem = quadro_preto()
    imagem[40:60, 30:90] = 255                                 # "quadra" alinhada à caixa
    objetos, stats, _ = detectar(imagem, [[30, 40, 90, 60]], [0.6], [1])
    assert stats["rej_area_grande"] == 0 and len(objetos) == 1
    assert abs(int(objetos[0]["mascara"].sum()) - 20 * 60) < 150           # a máscara é a quadra
    # Sem margem, o recorte é a caixa e a regra antiga volta: a máscara enche o recorte.
    _, stats, _ = detectar(imagem, [[30, 40, 90, 60]], [0.6], [1], u2net_margem=0.0)
    assert stats["rej_area_grande"] == 1

def test_mascara_pode_sair_da_caixa():
    imagem = quadro_preto()
    imagem[40:60, 30:90] = 255
    caixa = [[36, 40, 84, 60]]                                 # a caixa perdeu 6 px do objeto de cada lado
    objetos, _, _ = detectar(imagem, caixa, [0.6], [1])
    assert objetos[0]["mascara"][45:55, 31:35].all()
    objetos, _, _ = detectar(imagem, caixa, [0.6], [1], u2net_mascara_na_margem=False)
    assert not objetos[0]["mascara"][:, :36].any()

def test_mascara_do_vizinho_e_rejeitada():
    imagem = quadro_preto()
    imagem[30:70, 70:110] = 255                                # vizinho claro, que entra 6 px na caixa
    caixa = [[36, 30, 76, 70]]                                 # caixa de um objeto que o "U2-Net" não vê
    objetos, stats, detalhes = detectar(imagem, caixa, [0.6], [1])
    assert stats["rej_desalinhada"] == 1 and not objetos and detalhes[0]["iou"] < 0.5
    # Score alto: o objeto fica, com a caixa inteira no lugar da máscara.
    objetos, stats, detalhes = detectar(imagem, caixa, [0.9], [1])
    assert stats["rej_desalinhada"] == 1 and stats["n_caixa_inteira"] == 1 and detalhes[0]["caixa_inteira"]
    assert objetos[0]["mascara"].sum() == 40 * 40
    objetos, _, _ = detectar(imagem, caixa, [0.9], [1], u2net_rejeicao="descartar")
    assert not objetos

def test_caixa_contida_da_mesma_classe():
    imagem = quadro_preto()
    imagem[30:90, 30:90] = 255
    caixas, scores = [[26, 26, 94, 94], [40, 40, 70, 70]], [0.7, 0.6]
    objetos, stats, detalhes = detectar(imagem, caixas, scores, [1, 1])
    assert stats["rej_contida"] == 1 and len(objetos) == 1 and detalhes[1]["motivo"] == "rej_contida"
    _, stats, _ = detectar(imagem, caixas, scores, [1, 2])     # classes diferentes: aninhamento legítimo
    assert stats["rej_contida"] == 0
    _, stats, _ = detectar(imagem, caixas, scores, [1, 1], contencao_mesma_classe=None)
    assert stats["rej_contida"] == 0

def test_classe_de_regiao_usa_a_caixa_inteira():
    imagem = quadro_preto()
    imagem[50:60, 50:60] = 255
    objetos, stats, detalhes = detectar(imagem, [[30, 30, 90, 90]], [0.6], [3])
    assert objetos[0]["mascara"].sum() == 60 * 60 and detalhes[0]["prob"] is None and stats["n_caixa_inteira"] == 1

def test_clip_montado_fora_do_grafo():
    obj_class = torch.tensor([-1, -1, 3, 7])
    tabela = carregar_tabela("aleatorio", "dior")
    clip = montar_clip(obj_class, tabela)
    assert clip.shape == (4, 512)
    assert (clip[:2] == 0).all() and torch.equal(clip[2], tabela[3]) and torch.equal(clip[3], tabela[7])
    assert torch.equal(tabela, carregar_tabela("aleatorio", "dior"))     # fixo entre chamadas
    assert (tabela[0] == 0).all()                                        # __background__
    assert (montar_clip(obj_class, carregar_tabela("zeros", "dior")) == 0).all()

def test_rotulos_embaralhados():
    obj_class = torch.tensor([-1, 3, -1, 7])
    pool = torch.tensor([1, 1, 2, 14, 14, 14, 19])
    novo = embaralhar_obj_class(obj_class, "airplane_10", pool)
    assert novo[[0, 2]].tolist() == [-1, -1]                             # o fundo não muda
    assert all(int(c) in pool.tolist() for c in novo[[1, 3]])
    assert torch.equal(novo, embaralhar_obj_class(obj_class, "airplane_10", pool))

def test_prompts():
    dior = prompts_do_detector("dior")
    assert dior[0] is None and dior[1] == "A satellite image containing an airplane."
    assert "A satellite image containing a storage tank." in dior
    coco = prompts_do_detector("coco")
    assert "A satellite image containing an umbrella." in coco and "A satellite image containing skis." in coco
    assert coco[12] is None                                              # N/A

def test_legendas_do_finetuning_usam_o_formato_da_tabela():
    legendas = {legenda_finetuning("baseball_diamond", ["trees", "bare_soil"], random.Random(i)) for i in range(40)}
    assert len(legendas) > 3                                             # formatos e ordens variam
    assert all(l.startswith("A satellite image ") and l.endswith(".") and "_" not in l for l in legendas)
    assert any(l.startswith("A satellite image containing ") for l in legendas)   # o formato da tabela aparece
    assert any(l.startswith("A satellite image of a baseball diamond") for l in legendas)
    assert legenda_finetuning("airport", [], random.Random(0)) == "A satellite image of an airport."

if __name__ == "__main__":
    testes = [f for nome, f in sorted(globals().items()) if nome.startswith("test_")]
    for teste in testes:
        teste()
        print(f"ok  {teste.__name__}")
    print(f"{len(testes)} testes passaram")
