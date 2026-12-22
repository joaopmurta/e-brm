"""
Fichas ampliadas para a anotação da inspeção visual (Proximos_passos.md, passos 3 e 4) por um segundo avaliador.

    python scripts/fichas_inspecao.py passo3 [--imagens airplane_163 ...]

Para cada imagem com caixas em data/inspecao/rodadas/<etapa>/, junta numa figura, caixa por caixa, os recortes
ampliados dos painéis das 5 rodadas: na primeira linha, o original com a caixa e a saída do U2-Net (painel 4) de
cada rodada; na segunda, o detector (painel 3) e o E-RAG final (painel 5) de cada rodada. Embaixo de cada recorte,
o resultado da caixa naquela rodada (do deteccoes__<rodada>.csv). Caixas com o mesmo resultado antes do U2-Net em
todas as rodadas (caixa pequena, contida, classe de região) entram só com o recorte do original, numa grade no fim.

As coordenadas das caixas não estão no CSV: o detector roda de novo (o mesmo da inspeção, determinístico) e cada
caixa é casada com a linha do CSV pela ordem, conferindo classe, score e tamanho. Saída em
data/inspecao/rodadas/fichas/<etapa>/<classe>__<id>__<n>.png, além de uma visão geral (painéis 1 e 3).
"""
import argparse
import csv
import glob
import os
import sys
import unicodedata
from collections import defaultdict

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image, ImageDraw, ImageFont

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(PROJECT_ROOT)
sys.path.append(os.path.join(PROJECT_ROOT, "src", "graph_builder"))
import dataset_parallel as dp
from src.utils.graph_utils import PARAMS_ERAG
from inspect_graphs import CONF_DA_INSPECAO, ESCALA, Modelos, imagens_por_classe

RODADAS_DIR = os.path.join(PROJECT_ROOT, "data", "inspecao", "rodadas")
RODADAS = [("margem-0.25__proporcao-nao__quadrado-nao", "m0.25"),
           ("margem-0.25__proporcao-nao__quadrado-sim", "m0.25 quadrado"),
           ("margem-0.25__proporcao-sim__quadrado-nao", "m0.25 proporção"),
           ("margem-0.50__proporcao-nao__quadrado-nao", "m0.50"),
           ("margem-0.50__proporcao-sim__quadrado-nao", "m0.50 proporção")]
LADO_PAINEL, TOPO = 256 * ESCALA, 62     # cada painel tem 768 px; faixa do cabeçalho (34) + título do painel (28)
CELULA, LEGENDA = 170, 30
FIXOS = ("rejeitada: caixa pequena", "rejeitada: contida em outra da mesma classe", "rejeitada: NMS",
         "rejeitada: limite de objetos", "nó-objeto (caixa inteira)")
try:
    FONTE = ImageFont.load_default(size=13)
except Exception:
    FONTE = ImageFont.load_default()


def sem_acento(texto):
    """A fonte embutida do Pillow não tem acentos: sem isso, 'MÁSCARA' sai com um quadrado no lugar do Á."""
    return unicodedata.normalize("NFKD", texto).encode("ascii", "ignore").decode()


def curto(resultado):
    """Resultado da caixa em poucas palavras, para caber embaixo do recorte."""
    trocas = [("nó-objeto (caixa inteira; máscara rejeitada: ", "CAIXA INTEIRA ("), ("nó-objeto (caixa inteira)", "CAIXA (região)"),
              ("nó-objeto", "MÁSCARA"), ("rejeitada: ", "rej: "), ("U2-Net não achou objeto", "sem objeto"),
              ("máscara fora do objeto da caixa", "fora da caixa"), ("contida em outra da mesma classe", "contida"),
              ("sobreposta a outro objeto", "sobreposta")]
    for de, para in trocas:
        resultado = resultado.replace(de, para)
    return resultado


def ler_csvs(etapa):
    """{imagem: {rodada: [linhas]}}."""
    por_imagem = defaultdict(dict)
    for caminho in glob.glob(os.path.join(RODADAS_DIR, etapa, "deteccoes__*.csv")):
        with open(caminho, encoding="utf-8") as f:
            for linha in csv.DictReader(f):
                por_imagem[linha["imagem"]].setdefault(linha["rodada"], []).append(linha)
    return por_imagem


def caixas_do_detector(caminho, detector, classes, device):
    """[(x1, y1, x2, y2, classe, score)] acima do conf da inspeção, do maior para o menor score, como no detectar_objetos."""
    imagem = dp.ler_imagem(caminho)
    with torch.no_grad():
        preds = detector(T.ToTensor()(imagem).unsqueeze(0).to(device))[0]
    manter = preds["scores"] >= CONF_DA_INSPECAO   # o conf com que os painéis (e os CSVs) foram gerados
    caixas = preds["boxes"][manter].cpu().numpy().astype(int)
    rotulos, scores = preds["labels"][manter].cpu().numpy(), preds["scores"][manter].cpu().numpy()
    ordem = np.argsort(-scores, kind="stable")
    return [(*caixas[i], classes[int(rotulos[i])], float(scores[i])) for i in ordem]


def casar(linhas, caixas, nome):
    """Confere que a i-ésima caixa do detector é a linha '#' = i do CSV (classe, score e tamanho)."""
    if len(linhas) != len(caixas):
        raise SystemExit(f"{nome}: {len(linhas)} linhas no CSV e {len(caixas)} caixas no detector")
    for linha, (x1, y1, x2, y2, classe, score) in zip(sorted(linhas, key=lambda l: int(l["#"])), caixas):
        if (linha["classe"] != classe or abs(float(linha["score"]) - score) > 6e-4
                or linha["caixa (px)"] != f"{x2 - x1}x{y2 - y1}"):
            raise SystemExit(f"{nome}: caixa #{linha['#']} não casa ({linha['classe']} {linha['score']} "
                             f"{linha['caixa (px)']} x {classe} {score:.3f} {x2 - x1}x{y2 - y1})")


def recorte(painel_png, k, caixa, contorno=False):
    """Recorte do painel k (1 a 5) em volta da caixa, com margem, ajustado à célula."""
    x1, y1, x2, y2 = caixa
    margem = max(0.35 * max(x2 - x1, y2 - y1), 8)
    a, b = max(0, x1 - margem), max(0, y1 - margem)
    c, d = min(256, x2 + margem), min(256, y2 + margem)
    dx = LADO_PAINEL * (k - 1)
    img = painel_png.crop((int(dx + a * ESCALA), int(TOPO + b * ESCALA), int(dx + c * ESCALA), int(TOPO + d * ESCALA)))
    if contorno:
        ImageDraw.Draw(img).rectangle(((x1 - a) * ESCALA, (y1 - b) * ESCALA, (x2 - a) * ESCALA - 1, (y2 - b) * ESCALA - 1),
                                      outline=(255, 230, 0), width=2)
    fator = CELULA / max(img.size)
    filtro = Image.NEAREST if fator > 1 else Image.LANCZOS
    img = img.resize((max(1, round(img.width * fator)), max(1, round(img.height * fator))), filtro)
    celula = Image.new("RGB", (CELULA, CELULA), (40, 40, 40))
    celula.paste(img, ((CELULA - img.width) // 2, (CELULA - img.height) // 2))
    return celula


def celula_com_legenda(img, texto, cor=(255, 255, 255)):
    saida = Image.new("RGB", (CELULA, CELULA + LEGENDA), (0, 0, 0))
    saida.paste(img, (0, 0))
    desenho = ImageDraw.Draw(saida)
    palavras, linhas, atual = texto.split(" "), [], ""
    for palavra in palavras:  # quebra em até duas linhas
        if desenho.textlength(atual + " " + palavra, font=FONTE) > CELULA - 4 and atual:
            linhas.append(atual)
            atual = palavra
        else:
            atual = (atual + " " + palavra).strip()
    linhas.append(atual)
    for j, linha in enumerate(linhas[:2]):
        desenho.text((2, CELULA + 1 + 14 * j), sem_acento(linha), fill=cor, font=FONTE)
    return saida


def cor_do_resultado(resultado):
    if resultado == "nó-objeto":
        return (120, 230, 120)
    if resultado.startswith("nó-objeto"):
        return (255, 200, 80)
    return (240, 110, 110)


def ficha(nome, classe, pngs, linhas_por_rodada, caixas, destino_base):
    """Gera as figuras de uma imagem. Devolve os caminhos."""
    n = len(caixas)
    resultados = {i: [next(l for l in linhas_por_rodada[r] if int(l["#"]) == i + 1)["resultado"] for r, _ in RODADAS]
                  for i in range(n)}
    variaveis = [i for i in range(n) if not (len(set(resultados[i])) == 1 and resultados[i][0] in FIXOS)]
    fixas = [i for i in range(n) if i not in variaveis]
    saidas = []
    largura = CELULA * (len(RODADAS) + 1)
    cabecalho_rodadas = Image.new("RGB", (largura, 22), (0, 0, 0))
    d = ImageDraw.Draw(cabecalho_rodadas)
    d.text((4, 4), "original / detector", fill=(255, 255, 255), font=FONTE)
    for j, (_, rotulo) in enumerate(RODADAS, 1):
        d.text((CELULA * j + 4, 4), sem_acento(rotulo), fill=(255, 255, 0), font=FONTE)

    # Caixas que mudam com a rodada: duas linhas por caixa, até 5 caixas por figura.
    for parte, inicio in enumerate(range(0, len(variaveis), 5)):
        blocos = [cabecalho_rodadas]
        for i in variaveis[inicio:inicio + 5]:
            x1, y1, x2, y2, cls, score = caixas[i]
            titulo = Image.new("RGB", (largura, 20), (25, 25, 60))
            ImageDraw.Draw(titulo).text((4, 3), f"#{i + 1} {cls} {score:.2f}  caixa {x2 - x1}x{y2 - y1} px", fill=(255, 255, 255), font=FONTE)
            linha1 = Image.new("RGB", (largura, CELULA + LEGENDA))
            linha2 = Image.new("RGB", (largura, CELULA + LEGENDA))
            primeiro = next(iter(pngs.values()))
            linha1.paste(celula_com_legenda(recorte(primeiro, 1, (x1, y1, x2, y2), contorno=True), "original"), (0, 0))
            linha2.paste(celula_com_legenda(recorte(primeiro, 3, (x1, y1, x2, y2)), "detector"), (0, 0))
            for j, (rodada, _) in enumerate(RODADAS, 1):
                res = resultados[i][j - 1]
                linha1.paste(celula_com_legenda(recorte(pngs[rodada], 4, (x1, y1, x2, y2)), "U2-Net"), (CELULA * j, 0))
                linha2.paste(celula_com_legenda(recorte(pngs[rodada], 5, (x1, y1, x2, y2)), curto(res), cor_do_resultado(res)),
                             (CELULA * j, 0))
            blocos += [titulo, linha1, linha2]
        figura = Image.new("RGB", (largura, sum(b.height for b in blocos)))
        y = 0
        for b in blocos:
            figura.paste(b, (0, y))
            y += b.height
        caminho = f"{destino_base}__{parte + 1:02d}.png"
        figura.save(caminho)
        saidas.append(caminho)

    # Caixas com o mesmo resultado antes do U2-Net em todas as rodadas: só o original, numa grade.
    if fixas:
        por_linha = 6
        celulas = []
        for i in fixas:
            x1, y1, x2, y2, cls, score = caixas[i]
            primeiro = next(iter(pngs.values()))
            celulas.append(celula_com_legenda(recorte(primeiro, 1, (x1, y1, x2, y2), contorno=True),
                                              f"#{i + 1} {cls} {score:.2f} | {curto(resultados[i][0])}",
                                              cor_do_resultado(resultados[i][0])))
        linhas_grade = (len(celulas) + por_linha - 1) // por_linha
        grade = Image.new("RGB", (CELULA * por_linha, 22 + linhas_grade * (CELULA + LEGENDA)), (0, 0, 0))
        ImageDraw.Draw(grade).text((4, 4), "caixas com o mesmo resultado em todas as rodadas (original)", fill=(255, 255, 255), font=FONTE)
        for k, c in enumerate(celulas):
            grade.paste(c, ((k % por_linha) * CELULA, 22 + (k // por_linha) * (CELULA + LEGENDA)))
        caminho = f"{destino_base}__fixas.png"
        grade.save(caminho)
        saidas.append(caminho)

    # Visão geral: original e detector (painéis 1 e 3) em tamanho real.
    primeiro = next(iter(pngs.values()))
    geral = Image.new("RGB", (2 * LADO_PAINEL, LADO_PAINEL))
    geral.paste(primeiro.crop((0, TOPO, LADO_PAINEL, TOPO + LADO_PAINEL)), (0, 0))
    geral.paste(primeiro.crop((2 * LADO_PAINEL, TOPO, 3 * LADO_PAINEL, TOPO + LADO_PAINEL)), (LADO_PAINEL, 0))
    caminho = f"{destino_base}__geral.png"
    geral.save(caminho)
    return [caminho] + saidas


def main():
    parser = argparse.ArgumentParser(description="Fichas ampliadas da inspeção visual")
    parser.add_argument("etapa", choices=["passo3", "passo3_controle", "passo4"])
    parser.add_argument("--imagens", nargs="*", help="Só estas imagens (ex.: airplane_163); padrão: todas com caixas")
    parser.add_argument("--subset", type=int, default=500)
    args = parser.parse_args()

    por_imagem = ler_csvs(args.etapa)
    nomes = sorted(args.imagens or por_imagem)
    caminhos = {nome: c for nomes_cl in imagens_por_classe(args.subset).values() for nome, c in nomes_cl.items()}
    modelos = Modelos()
    detector, classes = modelos.detector("dior", PARAMS_ERAG["detector_min_size"])
    destino = os.path.join(RODADAS_DIR, "fichas", args.etapa)
    os.makedirs(destino, exist_ok=True)
    for nome in nomes:
        linhas_por_rodada = por_imagem.get(nome)
        if not linhas_por_rodada:
            print(f"{nome}: sem caixas, sem ficha")
            continue
        classe = next(iter(linhas_por_rodada.values()))[0]["classe_cena"]
        id_imagem = nome[len(classe) + 1:]
        pngs = {}
        for rodada, _ in RODADAS:
            png = os.path.join(RODADAS_DIR, args.etapa, classe, f"{classe}__{id_imagem}__{rodada}.png")
            pngs[rodada] = Image.open(png).convert("RGB")
        caixas = caixas_do_detector(caminhos[nome], detector, classes, modelos.device)
        for rodada, _ in RODADAS:
            casar(linhas_por_rodada[rodada], caixas, f"{nome} {rodada}")
        saidas = ficha(nome, classe, pngs, linhas_por_rodada, caixas, os.path.join(destino, f"{classe}__{id_imagem}"))
        print(f"{nome}: {len(caixas)} caixas -> {len(saidas)} figuras", flush=True)


if __name__ == "__main__":
    main()
