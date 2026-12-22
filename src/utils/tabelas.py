"""
Tabelas auxiliares do MLRSNet, lidas pela validação dos grafos, pela avaliação do detector,
pelo treino/teste e pela análise.

  data/raw/MLRSNet/labels/{cena}.csv   tags de objeto de cada imagem (colunas image_id, labels)
  data/tabelas/tabela_1_4.csv                  tipo e escala de objeto de cada classe de cena
                                       (item 1.4 do Data_Pipeline_Validation.md)
  data/tabelas/tabela_1_5.csv                  tag do MLRSNet -> classe equivalente do COCO e do DIOR
                                       (item 1.5; colunas tag_MLRSNet, equivalente_COCO, equivalente_DIOR)

As duas tabelas são OPCIONAIS: sem elas, as colunas que dependem delas saem vazias.
A 1.5 é escrita à mão; a 1.4 e as demais de data/tabelas/ são geradas por scripts/etapa1/build_tables.py.
"""
import os
import ast
import csv
from collections import defaultdict

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
LABELS_DIR = os.path.join(PROJECT_ROOT, "data", "raw", "MLRSNet", "labels")
TABELA_TIPOS = os.path.join(PROJECT_ROOT, "data", "tabelas", "tabela_1_4.csv")
TABELA_TAGS = os.path.join(PROJECT_ROOT, "data", "tabelas", "tabela_1_5.csv")
# Imagens de teste vistas na inspeção visual (achado de 5/11/2026, Proximos_passos.md passo 3): saem das métricas de teste.
TABELA_VISTAS = os.path.join(PROJECT_ROOT, "data", "tabelas", "imagens_vistas_no_teste.csv")
SEM_EQUIVALENTE = ("", "x", "nenhuma", "nenhum", "-", "none")


def _ler(caminho):
    with open(caminho, encoding="utf-8-sig") as f:   # utf-8-sig: as planilhas exportam com BOM
        return list(csv.DictReader(f))

def tipos_de_cena(caminho=None):
    """{classe de cena: tipo} (objeto-central, sem-objeto/landscape, mista). {} se a tabela não existir."""
    caminho = caminho or TABELA_TIPOS
    if not os.path.isfile(caminho):
        return {}
    return {linha["Scene Class"]: linha["Our Category"] for linha in _ler(caminho)}

def imagens_vistas_no_teste(caminho=None):
    """
    Nomes (sem extensão) das imagens de teste vistas na inspeção visual, que saem das métricas de teste.
    Sem a tabela, erro: o teste incluiria em silêncio imagens usadas numa decisão de método.
    """
    caminho = caminho or TABELA_VISTAS
    if not os.path.isfile(caminho):
        raise FileNotFoundError(f"{caminho} não existe: é a lista das imagens de teste vistas na inspeção "
                                "(Proximos_passos.md, passo 3), que saem das métricas de teste")
    return {os.path.splitext(linha["arquivo"])[0] for linha in _ler(caminho)}

def escalas_de_cena(caminho=None):
    """{classe de cena: escala do objeto} (pequeno, medio, grande), para as hipóteses H1 e H2. {} se não existir."""
    caminho = caminho or TABELA_TIPOS
    if not os.path.isfile(caminho):
        return {}
    return {linha["Scene Class"]: linha.get("Object scale", "") for linha in _ler(caminho)}

def mapa_de_tags(nome_detector, caminho=None):
    """{classe do detector: conjunto de tags do MLRSNet equivalentes}. None se a tabela do item 1.5 não existir."""
    caminho = caminho or TABELA_TAGS
    if not os.path.isfile(caminho):
        return None
    coluna = {"coco": "equivalente_COCO", "dior": "equivalente_DIOR"}[nome_detector]
    mapa = defaultdict(set)
    for linha in _ler(caminho):
        equivalente = (linha.get(coluna) or "").strip()
        if equivalente.lower() not in SEM_EQUIVALENTE:
            mapa[equivalente].add(linha["tag_MLRSNet"].strip())
    return dict(mapa)

def tags_por_imagem(cenas, labels_dir=None):
    """{nome da imagem (sem extensão): lista de tags}, lendo o .csv de cada classe de cena pedida."""
    labels_dir = labels_dir or LABELS_DIR
    tags = {}
    for cena in cenas:
        for linha in _ler(os.path.join(labels_dir, f"{cena}.csv")):
            tags[linha["image_id"]] = ast.literal_eval(linha["labels"])
    return tags
