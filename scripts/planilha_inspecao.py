"""
Planilha de contagem da inspeção visual (Proximos_passos.md, passos 3 e 4), a partir dos painéis
de shell/inspecao_rodadas.sh.

    python scripts/planilha_inspecao.py                     # anotação da planilha (a do usuário)
    python scripts/planilha_inspecao.py --anotacao claude   # análise do Claude (anotacao_claude.csv), em analise_claude.xlsx

Lê data/inspecao/rodadas/{passo3,passo3_controle,passo4}/ (os PNGs e os deteccoes__<rodada>.csv) e grava
data/inspecao/rodadas/contagem_inspecao.xlsx. O que sai dos CSVs (caixas, nós-objeto, rejeições) vem preenchido;
as colunas amarelas são as que se preenchem olhando os painéis. Os resumos calculam as regras com fórmulas.

Entram também, se existirem na mesma pasta:
  sorteio_imagens.csv   o lote de cada imagem (scripts/sortear_imagens_inspecao.py);
  fichas/               o link para a ficha ampliada (scripts/fichas_inspecao.py);
  anotacao_claude.csv   a anotação do segundo avaliador, só nas linhas que o usuário já preencheu;
  erros_de_metodo.csv   erros de método que as fórmulas não pegam (por exemplo, duplicata contada errado).

Erro de método (a coluna recebeu algo que não é dela) fica em vermelho, com o motivo num comentário da célula.
Diferença de julgamento em relação ao segundo avaliador fica em laranja, na coluna dele.

Se a planilha já existe, o que foi preenchido nela é copiado para a nova (casando classe, imagem e rodada) e a
versão anterior fica em contagem_inspecao_<data_hora>.xlsx.
"""
import argparse
import csv
import glob
import math
import os
import re
import shutil
from pathlib import PureWindowsPath
from collections import defaultdict
from datetime import datetime

from openpyxl import Workbook, load_workbook
from openpyxl.comments import Comment
from openpyxl.formatting.rule import FormulaRule
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RODADAS_DIR = os.path.join(PROJECT_ROOT, "data", "inspecao", "rodadas")
DESTINO = os.path.join(RODADAS_DIR, "contagem_inspecao.xlsx")
SORTEIO = os.path.join(RODADAS_DIR, "sorteio_imagens.csv")
CLAUDE_CSV = os.path.join(RODADAS_DIR, "anotacao_claude.csv")    # segundo avaliador (Proximos_passos.md, passo 3)
ERROS_CSV = os.path.join(RODADAS_DIR, "erros_de_metodo.csv")
# Caminho dos PNGs visto do Windows, para os links da planilha abrirem com um clique.
WINDOWS_ROOT = r"\\wsl.localhost\Ubuntu" + PROJECT_ROOT.replace("/", "\\")

PREENCHER = PatternFill("solid", fgColor="FFF2CC")    # amarelo: o usuário preenche
AUTOMATICO = PatternFill("solid", fgColor="EDEDED")   # cinza: vem de outra aba, não se preenche
CABECALHO = PatternFill("solid", fgColor="D9D9D9")
AZUL = PatternFill("solid", fgColor="DDEBF7")         # colunas do Claude
LARANJA = PatternFill("solid", fgColor="F8CBAD")      # o Claude difere do usuário
ERRO = PatternFill("solid", fgColor="FFC7CE")         # erro de método
FONTE_ERRO = Font(color="9C0006", bold=True)
VERMELHO = Font(color="C00000")
CINZA = Font(color="595959", italic=True)
PADRAO_PNG = re.compile(r"^(?P<classe>.+?)__(?P<id>[^_]+)__margem-(?P<margem>[\d.]+)__proporcao-(?P<proporcao>sim|nao)"
                        r"__quadrado-(?P<quadrado>sim|nao)\.png$")
REPRESENTACOES = ("máscara", "caixa", "nenhum nó")

C_COL = "C (caixas certas)"
B_COL = "B (máscaras boas)"
CAIXAS_RUINS = "caixas inteiras ruins (das de máscara rejeitada)"
MELHOR = "melhor representação (máscara / caixa / nenhum nó)"
REGIAO_C = "caixas de classe de região (fora de C)"
C_IMG = "C da imagem (automático)"
NOS_MASC, NOS_CX = "nós por máscara", "nós caixa (máscara rejeitada)"
CONFERENCIA = "conferência"
# Colunas preenchidas à mão, por aba. São as que passam de uma versão da planilha para a outra.
PREENCHIDAS = {
    "P3 caixas certas": [C_COL, "observação"],
    "P3 mascaras": [B_COL, CAIXAS_RUINS, "duplicatas", "observação"],
    "Controles": ["nós-objeto errados", "observação"],
    "P4 regioes": [MELHOR, "duplicatas", "observação"],
}


# ==========================================
# LEITURA
# ==========================================
def lotes_sorteados():
    """{nome da imagem: lote} das imagens aceitas pelo scripts/sortear_imagens_inspecao.py."""
    if not os.path.exists(SORTEIO):
        return {}
    with open(SORTEIO, newline="", encoding="utf-8") as f:
        return {l["imagem"]: int(l["lote"]) for l in csv.DictReader(f) if l["resultado"] == "aceita"}


def ficha(etapa, classe, id_imagem):
    """Primeira figura da ficha ampliada da imagem (scripts/fichas_inspecao.py), ou None se não houver."""
    for sufixo in ("01", "geral"):
        caminho = os.path.join(RODADAS_DIR, "fichas", etapa, f"{classe}__{id_imagem}__{sufixo}.png")
        if os.path.exists(caminho):
            return caminho
    return None


def ler_etapa(etapa, lotes):
    """Uma linha por (imagem, rodada), com as contagens tiradas do deteccoes__<rodada>.csv."""
    pasta = os.path.join(RODADAS_DIR, etapa)
    caixas = defaultdict(list)
    for caminho in glob.glob(os.path.join(pasta, "deteccoes__*.csv")):
        with open(caminho, encoding="utf-8") as f:
            for linha in csv.DictReader(f):
                caixas[(linha["imagem"], linha["rodada"])].append(linha)
    # Classes de região: as que viraram caixa inteira sem passar pelo U2-Net nesta etapa (as classes_caixa_inteira
    # de quando os painéis foram gerados). No passo 3 não entram em C: são a pergunta do passo 4.
    regioes = {d["classe"] for dets in caixas.values() for d in dets if d["resultado"] == "nó-objeto (caixa inteira)"}
    linhas = []
    for png in sorted(glob.glob(os.path.join(pasta, "*", "*.png"))):
        m = PADRAO_PNG.match(os.path.basename(png))
        if not m:
            continue
        nome = f"{m['classe']}_{m['id']}"
        rodada = f"margem-{m['margem']}__proporcao-{m['proporcao']}__quadrado-{m['quadrado']}"
        dets = caixas[(nome, rodada)]
        resultados = [d["resultado"] for d in dets]
        linhas.append({
            "classe": m["classe"], "imagem": m["id"], "lote": lotes.get(nome, 1), "rodada": rodada,
            "margem": float(m["margem"]), "proporcao": m["proporcao"], "quadrado": m["quadrado"],
            "caixas": len(dets),
            "caixas_regiao": sum(d["classe"] in regioes for d in dets),
            "nos_mascara": sum(r == "nó-objeto" for r in resultados),
            # Duas origens da caixa inteira: a máscara foi rejeitada (u2net_rejeicao = caixa_se_score)
            # ou a classe do detector é de região (classes_caixa_inteira).
            "nos_caixa_rejeitada": sum(r.startswith("nó-objeto (caixa inteira; máscara rejeitada") for r in resultados),
            "nos_caixa_regiao": sum(r.startswith("nó-objeto (caixa inteira") and "máscara rejeitada" not in r
                                    for r in resultados),
            "rejeitadas": sum(not r.startswith("nó-objeto") for r in resultados),
            "deteccoes": "; ".join(f"{d['classe']} {float(d['score']):.2f}" for d in dets),
            "png": png,
            "ficha": ficha(etapa, m["classe"], m["id"]),
        })
    return linhas


def ler_preenchido(caminho):
    """{(aba, classe, imagem, rodada, coluna): valor} do que já foi preenchido numa planilha anterior."""
    valores = {}
    if not os.path.exists(caminho):
        return valores
    wb = load_workbook(caminho)
    for aba, colunas in PREENCHIDAS.items():
        if aba not in wb.sheetnames:
            continue
        ws = wb[aba]
        cab = [c.value for c in ws[1]]
        for linha in ws.iter_rows(min_row=2, values_only=True):
            if not linha or linha[0] is None:
                continue
            reg = dict(zip(cab, linha))
            chave = (aba, reg.get("classe"), str(reg.get("imagem")), reg.get("rodada"))
            for coluna in colunas:
                if reg.get(coluna) not in (None, ""):
                    valores[chave + (coluna,)] = reg[coluna]
    return valores


def ler_claude():
    """{(aba, classe, imagem, rodada): linha} do anotacao_claude.csv (rodada None na aba de caixas certas)."""
    if not os.path.exists(CLAUDE_CSV):
        return {}
    with open(CLAUDE_CSV, newline="", encoding="utf-8") as f:
        return {(l["aba"], l["classe"], l["imagem"], l["rodada"] or None): l for l in csv.DictReader(f)}


CAMPOS_CLAUDE = {   # coluna amarela -> campo do anotacao_claude.csv, por aba
    "P3 caixas certas": {C_COL: "C", "observação": "observacao"},
    "P3 mascaras": {B_COL: "B", CAIXAS_RUINS: "caixas_ruins", "duplicatas": "duplicatas", "observação": "observacao"},
    "Controles": {"nós-objeto errados": "nos_objeto_errados", "observação": "observacao"},
    "P4 regioes": {MELHOR: "melhor_representacao", "duplicatas": "duplicatas", "observação": "observacao"},
}


def anteriores_do_claude(claude):
    """O anotacao_claude.csv no formato do ler_preenchido, para ir direto às colunas amarelas."""
    valores = {}
    for (aba, classe, imagem, rodada), reg in claude.items():
        for coluna, campo in CAMPOS_CLAUDE.get(aba, {}).items():
            v = reg.get(campo, "")
            if v != "":
                valores[(aba, classe, imagem, rodada, coluna)] = int(v) if v.isdigit() else v
    return valores


def ler_erros_de_metodo():
    """[(aba, classe, imagem, rodada ou None = todas, coluna, valor errado, motivo)] do erros_de_metodo.csv."""
    if not os.path.exists(ERROS_CSV):
        return []
    with open(ERROS_CSV, newline="", encoding="utf-8") as f:
        return [(l["aba"], l["classe"], l["imagem"], l["rodada"] or None, l["coluna"], float(l["valor"]), l["motivo"])
                for l in csv.DictReader(f)]


# ==========================================
# ANOTAÇÃO DO CLAUDE E ERROS DE MÉTODO
# ==========================================
def anexar_claude(titulo, linhas, claude, anteriores):
    """
    A anotação do Claude só aparece na linha que o usuário já preencheu (algum campo amarelo): nas que faltam, a
    anotação do usuário continua sem influência. Cada nova montagem da planilha mostra as linhas preenchidas desde a última.
    """
    for linha in linhas:
        chave = (titulo, linha["classe"], linha["imagem"], linha.get("rodada"))
        preenchida = any(chave + (coluna,) in anteriores for coluna in PREENCHIDAS[titulo])
        linha["claude"] = claude.get(chave) if preenchida else None


def numero(v):
    return float(v) if isinstance(v, (int, float)) else None


def anexar_erros(titulo, linhas, anteriores, manuais):
    """
    linha["erros"] = {coluna: motivo} para o que já está preenchido com erro de método, para o comentário da célula.
    As fórmulas da formatação condicional fazem o vermelho; aqui só se escreve o porquê. Os erros que as fórmulas não
    pegam (erros_de_metodo.csv) vão também para linha["marcas"] = {coluna: valor errado}.
    """
    for linha in linhas:
        chave = (titulo, linha["classe"], linha["imagem"], linha.get("rodada"))
        valor = lambda coluna: numero(anteriores.get(chave + (coluna,)))
        erros, marcas = {}, {}
        if titulo == "P3 caixas certas":
            c, maximo = valor(C_COL), linha["caixas"] - linha["caixas_regiao"]
            if c is not None and c > maximo:
                erros[C_COL] = (f"C conta só caixas de objeto. Esta imagem tem {linha['caixas_regiao']} caixa(s) de classe de região "
                                f"(groundtrackfield, harbor, stadium), que ficam fora de C: aqui C vai no máximo a {maximo}.")
        if titulo == "P3 mascaras":
            b, ruins = valor(B_COL), valor(CAIXAS_RUINS)
            c = numero(anteriores.get(("P3 caixas certas", linha["classe"], linha["imagem"], None, C_COL)))
            if b is not None and b > linha["nos_mascara"]:
                erros[B_COL] = (f"B conta só máscaras boas. Esta rodada tem {linha['nos_mascara']} nó(s) por máscara, então B vai de "
                                f"0 a {linha['nos_mascara']}. Caixa inteira boa entra como 0 em 'caixas inteiras ruins'; caixa de "
                                "classe de região não entra no passo 3.")
            elif b is not None and c is not None and b > c:
                erros[B_COL] = f"B não pode passar de C ({c:.0f}): B conta só as caixas certas que ganharam máscara boa."
            if ruins is not None and ruins > linha["nos_caixa_rejeitada"]:
                erros[CAIXAS_RUINS] = (f"Caixas ruins só entre as 'nós caixa (máscara rejeitada)' desta linha "
                                       f"({linha['nos_caixa_rejeitada']}). Caixa rejeitada não virou nó; caixa de classe de região "
                                       "é a pergunta do passo 4.")
        for aba, classe, imagem, rodada, coluna, errado, motivo in manuais:
            if (aba, classe, imagem) == (titulo, linha["classe"], linha["imagem"]) and rodada in (None, linha.get("rodada")) \
                    and valor(coluna) == errado:
                erros[coluna], marcas[coluna] = motivo, errado
        linha["erros"], linha["marcas"] = erros, marcas


# ==========================================
# ESCRITA DAS ABAS
# ==========================================
def link(celula, png):
    # Link de verdade, não a fórmula HYPERLINK: fórmula gravada pelo openpyxl não tem valor calculado,
    # e no Modo de Exibição Protegido o Excel não calcula, então a célula aparecia vazia.
    caminho = WINDOWS_ROOT + png[len(PROJECT_ROOT):].replace("/", "\\")
    celula.value = "abrir"
    celula.hyperlink = PureWindowsPath(caminho).as_uri()
    celula.font = Font(color="0563C1", underline="single")


def letras(cabecalhos_aba):
    """{cabeçalho: letra da coluna}, para escrever fórmulas antes de a aba existir."""
    return {cab: get_column_letter(j) for j, cab in enumerate(cabecalhos_aba, 1)}


def comentario(texto):
    c = Comment(texto, "conferência")
    c.width, c.height = 320, 130
    return c


def aba(wb, titulo, colunas, linhas, anteriores):
    """
    colunas: [(cabeçalho, chave, largura)]; a chave é o campo da linha, "claude:<campo>", "png"/"ficha" (link),
    uma função do número da linha que devolve uma fórmula, ou None para preencher. Devolve a aba e quantos valores
    vieram da versão anterior.
    """
    ws = wb.create_sheet(titulo)
    for j, (cab, chave, largura) in enumerate(colunas, 1):
        c = ws.cell(1, j, cab)
        c.font, c.alignment = Font(bold=True), Alignment(wrap_text=True, vertical="top")
        c.fill = PREENCHER if cab in PREENCHIDAS.get(titulo, []) else AZUL if str(chave).startswith("claude:") else CABECALHO
        ws.column_dimensions[c.column_letter].width = largura
    copiados = 0
    for i, linha in enumerate(linhas, 2):
        for j, (cab, chave, _) in enumerate(colunas, 1):
            celula = ws.cell(i, j)
            if chave in ("png", "ficha"):
                if linha.get(chave):
                    link(celula, linha[chave])
            elif callable(chave):
                celula.value = chave(i)
            elif isinstance(chave, str) and chave.startswith("claude:"):
                valor = (linha.get("claude") or {}).get(chave[len("claude:"):], "")
                celula.value = int(valor) if valor.isdigit() else (valor or None)
                celula.fill = AZUL
            elif chave is not None:
                celula.value = linha[chave]
            if cab == CONFERENCIA:
                celula.font = VERMELHO
            if cab == "dúvida" and celula.value == "sim":
                celula.fill = DUVIDA
            if cab == C_IMG:
                celula.fill, celula.font = AUTOMATICO, CINZA
            if cab in PREENCHIDAS.get(titulo, []):
                celula.fill = PREENCHER
                antigo = anteriores.get((titulo, linha["classe"], linha["imagem"], linha.get("rodada"), cab))
                if antigo is not None:
                    celula.value = antigo
                    copiados += 1
                if cab in linha.get("erros", {}):
                    celula.comment = comentario(linha["erros"][cab])
                if cab in linha.get("marcas", {}):
                    ref = f"{celula.column_letter}{i}"
                    ws.conditional_formatting.add(ref, FormulaRule(formula=[f"${celula.column_letter}${i}={linha['marcas'][cab]:g}"],
                                                                   fill=ERRO, font=FONTE_ERRO))
    ws.freeze_panes = "C2"
    ws.auto_filter.ref = ws.dimensions
    return ws, copiados


def coluna(ws, cabecalho):
    for c in ws[1]:
        if c.value == cabecalho:
            return c.column_letter
    raise KeyError(cabecalho)


def regra(ws, cabecalho, formula, fill, font=None):
    """Formatação condicional na coluna inteira; a fórmula é escrita para a linha 2."""
    c = coluna(ws, cabecalho)
    ws.conditional_formatting.add(f"{c}2:{c}{ws.max_row}", FormulaRule(formula=[formula], fill=fill, font=font))


def destacar_diferenca(ws, voce, claude, texto=False):
    """Pinta de laranja a célula do Claude quando ela difere da sua (vazio conta como 0 nos números)."""
    u, c = coluna(ws, voce), coluna(ws, claude)
    if texto:
        regra(ws, claude, f'AND(${u}2<>"",${c}2<>"",${u}2<>${c}2)', LARANJA)
    else:
        regra(ws, claude, f'AND(ISNUMBER(${c}2),OR(ISNUMBER(${u}2),${u}2=""),N(${u}2)<>N(${c}2))', LARANJA)


def cabecalhos(ws, linha, textos, largura=None):
    for j, texto in enumerate(textos, 1):
        c = ws.cell(linha, j, texto)
        c.font, c.fill, c.alignment = Font(bold=True), CABECALHO, Alignment(wrap_text=True, vertical="top")
        if largura:
            ws.column_dimensions[c.column_letter].width = largura if j > 1 else 44


# ==========================================
# INSTRUÇÕES
# ==========================================
CORES = [
    (PREENCHER, "amarelo", "Você preenche."),
    (AUTOMATICO, "cinza", "Automático, vem de outra aba: não precisa preencher (por exemplo, 'C da imagem' na P3 mascaras)."),
    (AZUL, "azul", "Anotação do Claude (segundo avaliador). Só aparece nas linhas que você já preencheu."),
    (LARANJA, "laranja", "O Claude discorda do seu valor. É diferença de julgamento, não erro: a gente discute depois."),
    (ERRO, "vermelho", "Erro de método: entrou na coluna algo que não é dela. Passe o mouse na célula para ver o motivo."),
]
ORDEM = [
    ("1. P3 caixas certas", "Uma linha por imagem. Conte C uma vez: o detector é o mesmo nas 5 rodadas."),
    ("2. P3 mascaras", "Uma linha por imagem e rodada: B, caixas inteiras ruins e duplicatas."),
    ("3. Controles", "Nós-objeto errados (falsos positivos que viraram nó)."),
    ("4. P4 regioes", "A melhor representação do objeto de região."),
    ("Links", "'painel': a imagem inteira da rodada (os 5 painéis). 'ficha': cada caixa recortada e ampliada, com as 5 rodadas "
              "lado a lado (U2-Net em cima, E-RAG embaixo); as setas do visualizador passam para as outras figuras da imagem."),
    ("Vazio", "Linha ainda não vista. Se viu e não há nada para contar, escreva 0: as fórmulas não leem 'igual acima'."),
]
COLUNAS_EXPLICADAS = [
    ("C  (P3 caixas certas)",
     "Caixas do detector que estão certas: classe certa e cobrindo ~metade do objeto ou mais. Uma por objeto. Não importa "
     "o que aconteceu depois (máscara, caixa inteira ou rejeitada).",
     "Caixas de classe de região (groundtrackfield, harbor, stadium). Segunda caixa no mesmo objeto. Caixa em algo que "
     "não é o objeto.",
     "storage_tank 519: os 8 tanques têm caixa certa → C = 8."),
    ("B  (P3 mascaras)",
     "Das caixas do C, quantas ganharam MÁSCARA boa nesta rodada (painéis 4 e 5).",
     "Caixa inteira, mesmo boa. Caixa rejeitada. Caixa de classe de região.",
     "storage_tank 519, margem 0,50: 6 máscaras boas e 2 caixas inteiras → B = 6."),
    ("Caixas inteiras ruins  (P3 mascaras)",
     "Das 'nós caixa (máscara rejeitada)' da linha, quantas trazem mais ruído (fundo, outro objeto) que objeto. Se todas "
     "estão boas, 0.",
     "Caixa rejeitada (não virou nó). Caixa de classe de região.",
     "storage_tank 519, margem 0,50: 2 caixas inteiras justas nos tanques → 0."),
    ("Duplicatas  (P3 mascaras e P4)",
     "Objetos que viraram DOIS nós-objeto (por exemplo, a mesma caixa com duas classes, as duas aceitas).",
     "Caixa descartada por estar dentro de outra (não virou nó). Caixa que junta vários objetos, ou objeto dentro de "
     "outro: vão na observação.",
     "bridge 215: a segunda caixa da ponte foi descartada → 0."),
    ("Nós-objeto errados  (Controles)",
     "Falsos positivos que viraram nó.",
     "Caixas rejeitadas.",
     "dense_residential_area 1089: 5 caixas, todas rejeitadas → 0."),
    ("Melhor representação  (P4 regioes)",
     "Para o objeto de região: 'máscara' (a do painel 4), 'caixa' (o retângulo) ou 'nenhum nó' (deixar os superpixels).",
     "Os outros objetos da imagem.",
     "ground_track_field 969: a máscara cobre pista e campo → máscara."),
]
AUTOMATICAS = [
    ("caixas, nós por máscara, nós caixa (...), rejeitadas",
     "O que o pipeline fez com as caixas desta imagem nesta rodada (do deteccoes__<rodada>.csv)."),
    ("C da imagem (automático)", "O C que você escreveu na aba P3 caixas certas, repetido em cada rodada para a conta B/C."),
    ("caixas de classe de região (fora de C)", "Quantas caixas da imagem são de classe de região: C vai no máximo a "
                                               "'caixas detectadas' menos esse número."),
    ("lote", "1 = sorteio original. 2 = imagens acrescentadas em 4/11, sorteadas entre as que têm caixa que chega ao U2-Net."),
    ("conferência", "Fórmula: aponta o que não fecha com os nós da linha (B maior que os nós por máscara ou que C, caixas "
                    "ruins maior que as caixas inteiras) ou o que falta preencher. Some quando a linha fecha."),
]
REGRAS = [
    ("Recorte do U2-Net", "Vence a rodada com maior B/C. Empate de até 2 caixas → a de menor margem e sem manter a "
                          "proporção. Abaixo de 50%: registrar que o U2-Net cru não segmenta bem estes objetos."),
    ("Política de rejeição", "Se, na rodada vencedora, mais da metade das caixas inteiras de máscara rejeitada for ruim, "
                             "o objeto passa a ser descartado (a área fica com os superpixels) em vez de virar caixa inteira."),
    ("Áreas mínima e máxima", "Só mudam se 3 máscaras boas ou mais forem rejeitadas pela mesma regra."),
    ("Classes de região (P4)", "Por classe, vence a representação escolhida em 2 das 3 imagens, na rodada vencedora do "
                               "passo 3: caixa → classes_caixa_inteira; nenhum nó → a classe não gera nó; máscara → como as demais."),
    ("NMS entre classes", "Ligar se o mesmo objeto virou dois nós em 3 imagens ou mais (soma das duplicatas)."),
    ("Onde ver", "P3 resumo: B/C por rodada, por classe e a comparação com o Claude. P4 resumo: contagem por representação."),
]


DUVIDA = PatternFill("solid", fgColor="E4DFEC")      # lilás: caso de fronteira na análise do Claude
CORES_CLAUDE = [
    (PREENCHER, "amarelo", "Análise do Claude: C, B, caixas inteiras ruins, duplicatas, nós-objeto errados e melhor "
                           "representação. É o que entra nas regras dos resumos."),
    (DUVIDA, "dúvida = sim", "Caso de fronteira (por exemplo, máscara que cobre uns 2/3 do objeto). O valor escolhido está na "
                             "coluna amarela e o porquê na observação; o relatório diz se a decisão muda quando eles viram."),
    (AUTOMATICO, "cinza", "Automático, vem de outra aba (por exemplo, 'C da imagem' na P3 mascaras)."),
    (ERRO, "vermelho", "Erro de método (a coluna recebeu algo que não é dela). A conferência não achou nenhum."),
]
ORDEM_CLAUDE = [
    ("P3 caixas certas", "Uma linha por imagem: C (caixas certas do detector), a mesma nas 5 rodadas."),
    ("P3 mascaras", "Uma linha por imagem e rodada: B, caixas inteiras ruins e duplicatas, com a observação de cada caixa."),
    ("P3 resumo", "As regras aplicadas: B/C por rodada, a fração de caixas inteiras ruins e B/C por classe."),
    ("Controles", "Nós-objeto errados nas cenas sem objeto (chaparral, meadow, dense_residential_area)."),
    ("P4 regioes / P4 resumo", "A melhor representação do objeto de região, por imagem e rodada, e a contagem por classe."),
    ("Links", "'painel': a imagem inteira da rodada (os 5 painéis). 'ficha': cada caixa recortada e ampliada, com as 5 rodadas "
              "lado a lado (U2-Net em cima, E-RAG embaixo), que foi o que o Claude olhou para julgar."),
    ("lote", "1 = sorteio original. 2 = as 10 imagens acrescentadas em 4/11 (classes inconclusivas e wind_turbine)."),
]
CRITERIOS_CLAUDE = [
    ("Máscara boa", "Cobre a maior parte do objeto (uns 2/3 ou mais) e quase nada fora dele. Máscara que junta dois objetos é ruim."),
    ("Caixa inteira ruim", "O objeto ocupa menos da metade da caixa (objeto na diagonal, fino ou pequeno) ou a caixa pega outro "
                           "objeto. Caixa justa num objeto alinhado com ela (tanque, carro paralelo à caixa, quadra) não é ruim."),
    ("Classe errada", "C exige a classe certa: 'ship' em cima de um carro não entra. Na parking_lot 2396 (8 caixas assim) a "
                      "observação traz também a conta sem exigir a classe."),
    ("Classes de região", "groundtrackfield, harbor e stadium ficam fora de C no passo 3: viram caixa inteira por regra e são a "
                          "pergunta do passo 4."),
    ("Duplicatas", "Só o mesmo objeto em dois nós-objeto. Não houve nenhuma: os pares de caixas no mesmo objeto (ship e vehicle "
                   "no mesmo carro) tiveram a segunda caixa rejeitada."),
    ("Passo 4", "Para o objeto de região da cena, por rodada: 'máscara' se a do painel 4 cobre o objeto, 'caixa' se a máscara "
                "falha e o retângulo é quase só o objeto, 'nenhum nó' se as duas trazem mais ruído que informação."),
]


def instrucoes(ws, modo="planilha"):
    larguras = {"A": 34, "B": 62, "C": 48, "D": 44}
    for letra, largura in larguras.items():
        ws.column_dimensions[letra].width = largura
    borda = Border(*(Side(style="thin", color="BFBFBF"),) * 4)
    linha = [1]

    def altura(textos_e_larguras):
        linhas = max(sum(math.ceil(max(len(p), 1) / (largura * 1.05)) for p in str(texto).split("\n"))
                     for texto, largura in textos_e_larguras)
        return max(1, linhas) * 15 + 4

    def escrever(valores, juntar_ate=None, fonte=None, preenchimento=None):
        """Uma linha da aba; valores em A, B, ...; juntar_ate mescla da última coluna escrita até essa letra."""
        r = linha[0]
        colunas = list(larguras)
        pares = []
        for k, v in enumerate(valores):
            c = ws.cell(r, k + 1, v)
            c.alignment = Alignment(wrap_text=True, vertical="top")
            c.border = borda
            if fonte:
                c.font = fonte
            if preenchimento:
                c.fill = preenchimento
            largura = larguras[colunas[k]]
            if juntar_ate and k == len(valores) - 1:
                fim = colunas.index(juntar_ate)
                ws.merge_cells(f"{colunas[k]}{r}:{juntar_ate}{r}")
                largura = sum(larguras[x] for x in colunas[k:fim + 1])
            pares.append((v, largura))
        ws.row_dimensions[r].height = altura(pares)
        linha[0] += 1
        return r

    def secao(titulo):
        linha[0] += 1
        r = escrever([titulo], juntar_ate="D", fonte=Font(bold=True, color="FFFFFF", size=12),
                     preenchimento=PatternFill("solid", fgColor="1F4E78"))
        ws.row_dimensions[r].height = 20

    claude = modo == "claude"
    titulo = "Inspeção visual: análise do Claude (como ler)" if claude else "Inspeção visual: como preencher esta planilha"
    r = escrever([titulo], juntar_ate="D", fonte=Font(bold=True, size=16, color="1F4E78"))
    ws.row_dimensions[r].height = 26
    if claude:
        escrever(["Passos 3 e 4 do Proximos_passos.md. As colunas amarelas trazem a análise feita pelo Claude em 4/11/2026, "
                  "olhando o painel e a ficha ampliada de cada imagem, nas 5 rodadas. A anotação parcial do usuário está guardada "
                  "em data/inspecao/rodadas/registro/."], juntar_ate="D", fonte=Font(italic=True, color="595959"))
    else:
        escrever(["Passos 3 e 4 do Proximos_passos.md. Preencha só as células amarelas; o resto é automático."], juntar_ate="D",
                 fonte=Font(italic=True, color="595959"))

    secao("Cores")
    for preenchimento, nome, texto in (CORES_CLAUDE if claude else CORES):
        r = escrever([nome, texto], juntar_ate="D")
        ws.cell(r, 1).fill = preenchimento
        ws.cell(r, 1).font = FONTE_ERRO if preenchimento is ERRO else Font(bold=True)

    secao("Como ler cada aba" if claude else "Ordem de trabalho")
    for nome, texto in (ORDEM_CLAUDE if claude else ORDEM):
        r = escrever([nome, texto], juntar_ate="D")
        ws.cell(r, 1).font = Font(bold=True)

    if claude:
        secao("Critérios que o Claude usou nos casos de dúvida")
        for nome, texto in CRITERIOS_CLAUDE:
            r = escrever([nome, texto], juntar_ate="D")
            ws.cell(r, 1).font = Font(bold=True)

    secao("O que significa cada coluna amarela" if claude else "O que vai em cada coluna amarela")
    r = escrever(["coluna", "conta", "não conta", "exemplo"], fonte=Font(bold=True), preenchimento=CABECALHO)
    for valores in COLUNAS_EXPLICADAS:
        r = escrever(list(valores))
        ws.cell(r, 1).font = Font(bold=True)
        ws.cell(r, 1).fill = PREENCHER

    secao("Colunas automáticas (não precisa preencher)")
    for nome, texto in AUTOMATICAS:
        r = escrever([nome, texto], juntar_ate="D")
        ws.cell(r, 1).fill = AUTOMATICO

    secao("Regras de decisão (escritas antes de contar)")
    for nome, texto in REGRAS:
        r = escrever([nome, texto], juntar_ate="D")
        ws.cell(r, 1).font = Font(bold=True)
    ws.sheet_view.showGridLines = False


# ==========================================
# MONTAGEM
# ==========================================
def main():
    parser = argparse.ArgumentParser(description="Planilha de contagem da inspeção visual")
    parser.add_argument("--anotacao", choices=["planilha", "claude"], default="planilha",
                        help="De onde vêm as colunas amarelas: da planilha atual (o usuário) ou do anotacao_claude.csv")
    parser.add_argument("--saida", default=None, help="Arquivo de saída (padrão: contagem_inspecao.xlsx ou analise_claude.xlsx)")
    args = parser.parse_args()
    modo = args.anotacao
    destino = args.saida or (DESTINO if modo == "planilha" else os.path.join(RODADAS_DIR, "analise_claude.xlsx"))
    manuais = ler_erros_de_metodo()
    if modo == "claude":
        # A análise do Claude vai direto às colunas amarelas; não há colunas "(Claude)" nem comparação.
        do_claude = ler_claude()
        anteriores, claude = anteriores_do_claude(do_claude), {}
    else:
        anteriores, claude, do_claude = ler_preenchido(DESTINO), ler_claude(), {}

    def marcar_duvida(aba, linhas):
        """linha["duvida"] = "sim" nas linhas que o Claude marcou como caso de fronteira (só no modo claude)."""
        for l in linhas:
            l["duvida"] = "sim" if (do_claude.get((aba, l["classe"], l["imagem"], l.get("rodada"))) or {}).get("duvida") else None
    com_claude = modo == "planilha"
    lotes = lotes_sorteados()
    p3, controle, p4 = (ler_etapa(etapa, lotes) for etapa in ("passo3", "passo3_controle", "passo4"))
    rodadas = sorted({l["rodada"] for l in p3})

    # O detector é o mesmo em todas as rodadas: o número de caixas de uma imagem não pode mudar.
    por_imagem = defaultdict(set)
    for l in p3:
        por_imagem[(l["classe"], l["imagem"])].add((l["caixas"], l["deteccoes"]))
    divergentes = [k for k, v in por_imagem.items() if len(v) > 1]
    if divergentes:
        print(f"[ATENÇÃO] caixas diferentes entre rodadas em {divergentes}")

    wb = Workbook()
    ws = wb.active
    ws.title = "Instruções"
    instrucoes(ws, modo)
    copiados = 0

    # --- P3 caixas certas: uma linha por imagem ---
    imagens = sorted({(l["classe"], l["imagem"]): {**l, "rodada": None} for l in p3}.values(),
                     key=lambda l: (l["classe"], l["imagem"]))
    anexar_claude("P3 caixas certas", imagens, claude, anteriores)
    marcar_duvida("P3 caixas certas", imagens)
    anexar_erros("P3 caixas certas", imagens, anteriores, manuais)
    cab_c = ["classe", "imagem", "lote", "caixas detectadas", REGIAO_C, "detecções (classe score)", C_COL, "observação",
             "painel", "ficha", CONFERENCIA] + (["C (Claude)", "dúvida (Claude)", "observação (Claude)"] if com_claude else ["dúvida"])
    Lc = letras(cab_c)
    conferencia_c = lambda i: (f'=IF(AND(ISNUMBER({Lc[C_COL]}{i}),{Lc[C_COL]}{i}>{Lc["caixas detectadas"]}{i}-{Lc[REGIAO_C]}{i}),'
                               f'"C passa das caixas de objeto (as de classe de região não entram em C)","")')
    chaves_c = [("classe", 20), ("imagem", 9), ("lote", 6), ("caixas", 10), ("caixas_regiao", 12), ("deteccoes", 50), (None, 12),
                (None, 50), ("png", 8), ("ficha", 8), (conferencia_c, 36)] + \
        ([("claude:C", 10), ("claude:duvida", 8), ("claude:observacao", 50)] if com_claude else [("duvida", 8)])
    ws_c, n = aba(wb, "P3 caixas certas", [(cab, chave, larg) for cab, (chave, larg) in zip(cab_c, chaves_c)], imagens, anteriores)
    copiados += n
    regra(ws_c, C_COL, f"AND(ISNUMBER(${Lc[C_COL]}2),${Lc[C_COL]}2>${Lc['caixas detectadas']}2-${Lc[REGIAO_C]}2)", ERRO, FONTE_ERRO)
    if com_claude:
        destacar_diferenca(ws_c, C_COL, "C (Claude)")

    # --- P3 mascaras: uma linha por imagem e rodada ---
    colunas_rodada = [("classe", "classe", 20), ("imagem", "imagem", 9), ("lote", "lote", 6), ("rodada", "rodada", 40),
                      ("margem", "margem", 8), ("manter proporção", "proporcao", 10), ("recorte quadrado", "quadrado", 10),
                      ("caixas", "caixas", 8), (NOS_MASC, "nos_mascara", 9), (NOS_CX, "nos_caixa_rejeitada", 11),
                      ("nós caixa (classe de região)", "nos_caixa_regiao", 11), ("rejeitadas", "rejeitadas", 10)]
    claude_b = [("B (Claude)", "claude:B", 9), ("caixas ruins (Claude)", "claude:caixas_ruins", 11),
                ("duplicatas (Claude)", "claude:duplicatas", 11), ("dúvida (Claude)", "claude:duvida", 8),
                ("observação (Claude)", "claude:observacao", 50)] if com_claude else [("dúvida", "duvida", 8)]
    cab_b = [c for c, _, _ in colunas_rodada] + [C_IMG, B_COL, CAIXAS_RUINS, "duplicatas", "observação", "painel", "ficha",
                                                   CONFERENCIA] + [c for c, _, _ in claude_b]
    Lb = letras(cab_b)
    c_da_imagem = lambda i: (f"=SUMIFS('P3 caixas certas'!${Lc[C_COL]}:${Lc[C_COL]},'P3 caixas certas'!$A:$A,$A{i},"
                             f"'P3 caixas certas'!$B:$B,$B{i})")

    def conferencia_b(i):
        b, c, nm, cx, ruins = (f"{Lb[k]}{i}" for k in (B_COL, C_IMG, NOS_MASC, NOS_CX, CAIXAS_RUINS))
        return "=" + "&".join([
            f'IF(AND(ISNUMBER({b}),{b}>{nm}),"B conta só máscaras (caixa inteira boa: 0 em caixas ruins); ","")',
            f'IF(AND(ISNUMBER({b}),{b}>{c}),"B maior que C; ","")',
            f'IF(AND(ISNUMBER({ruins}),{ruins}>{cx}),"caixas ruins só entre as de máscara rejeitada; ","")',
            f'IF(AND(ISNUMBER({b}),{cx}>0,NOT(ISNUMBER({ruins}))),"falta caixas ruins (0 se boas); ","")',
            f'IF(AND({c}>0,NOT(ISNUMBER({b}))),"falta B (0 se nenhuma máscara boa); ","")',
        ])

    anexar_claude("P3 mascaras", p3, claude, anteriores)
    marcar_duvida("P3 mascaras", p3)
    anexar_erros("P3 mascaras", p3, anteriores, manuais)
    ws_b, n = aba(wb, "P3 mascaras", colunas_rodada + [(C_IMG, c_da_imagem, 10), (B_COL, None, 10), (CAIXAS_RUINS, None, 14),
                                                       ("duplicatas", None, 10), ("observação", None, 40), ("painel", "png", 8),
                                                       ("ficha", "ficha", 8), (CONFERENCIA, conferencia_b, 40)] + claude_b,
                  sorted(p3, key=lambda l: (l["classe"], l["imagem"], l["rodada"])), anteriores)
    copiados += n
    b, c, nm, cx, ruins = (Lb[k] for k in (B_COL, C_IMG, NOS_MASC, NOS_CX, CAIXAS_RUINS))
    regra(ws_b, B_COL, f"AND(ISNUMBER(${b}2),OR(${b}2>${nm}2,AND(ISNUMBER(${c}2),${b}2>${c}2)))", ERRO, FONTE_ERRO)
    regra(ws_b, CAIXAS_RUINS, f"AND(ISNUMBER(${ruins}2),${ruins}2>${cx}2)", ERRO, FONTE_ERRO)
    for voce, dele in [(B_COL, "B (Claude)"), (CAIXAS_RUINS, "caixas ruins (Claude)"), ("duplicatas", "duplicatas (Claude)")]:
        if com_claude:
            destacar_diferenca(ws_b, voce, dele)

    # --- P3 resumo, por fórmulas: as contas acompanham o que for preenchido ---
    ws_r = wb.create_sheet("P3 resumo")
    cabecalhos(ws_r, 1, ["rodada", "imagens contadas (B preenchido)", "soma de B", "soma de C (dessas imagens)", "B/C",
                         "caixas inteiras (máscara rejeitada)", "caixas inteiras ruins", "fração ruim", "duplicatas"],
               largura=16)
    col = lambda cab: f"'P3 mascaras'!${Lb[cab]}:${Lb[cab]}"
    contadas = f'{col(B_COL)},"<>"'
    for i, rodada in enumerate(rodadas, 2):
        da_rodada = f"{col('rodada')},$A{i}"
        ws_r.cell(i, 1, rodada)
        ws_r.cell(i, 2, f"=COUNTIFS({da_rodada},{contadas})")
        ws_r.cell(i, 3, f"=SUMIFS({col(B_COL)},{da_rodada})")
        ws_r.cell(i, 4, f"=SUMIFS({col(C_IMG)},{da_rodada},{contadas})")
        ws_r.cell(i, 5, f'=IF(D{i}>0,C{i}/D{i},"")').number_format = "0.0%"
        ws_r.cell(i, 6, f"=SUMIFS({col(NOS_CX)},{da_rodada},{contadas})")
        ws_r.cell(i, 7, f"=SUMIFS({col(CAIXAS_RUINS)},{da_rodada})")
        ws_r.cell(i, 8, f'=IF(F{i}>0,G{i}/F{i},"")').number_format = "0.0%"
        ws_r.cell(i, 9, f"=SUMIFS({col('duplicatas')},{da_rodada})")

    # B/C por classe (colunas) e rodada (linhas), como texto "B/C", para ver de onde vem cada diferença.
    classes3 = sorted({l["classe"] for l in p3})
    topo = len(rodadas) + 4
    ws_r.cell(topo - 1, 1, "B/C por classe e rodada (só as imagens com B preenchido)").font = Font(bold=True)
    cabecalhos(ws_r, topo, ["rodada"] + classes3)
    for i, rodada in enumerate(rodadas, topo + 1):
        ws_r.cell(i, 1, rodada)
        for j in range(2, len(classes3) + 2):
            filtro = f"{col('classe')},{get_column_letter(j)}${topo},{col('rodada')},$A{i},{contadas}"
            soma_b, soma_c = f"SUMIFS({col(B_COL)},{filtro})", f"SUMIFS({col(C_IMG)},{filtro})"
            ws_r.cell(i, j, f'=IF({soma_c}=0,"",{soma_b}&"/"&{soma_c})').alignment = Alignment(horizontal="center")
    for j in range(2, len(classes3) + 2):
        ws_r.column_dimensions[get_column_letter(j)].width = 17

    # Comparação com o segundo avaliador, só nas linhas em que os dois preencheram B.
    if com_claude:
        topo2 = topo + len(rodadas) + 3
        ws_r.cell(topo2 - 1, 1, "Comparação com o Claude (só as linhas em que os dois preencheram B)").font = Font(bold=True)
        cabecalhos(ws_r, topo2, ["rodada", "linhas", "B (você)", "B (Claude)", "C dessas linhas", "B/C (você)", "B/C (Claude)",
                                 "caixas inteiras (máscara rejeitada)", "ruins (você)", "ruins (Claude)"])
        os_dois = f'{col(B_COL)},"<>",{col("B (Claude)")},"<>"'
        for i, rodada in enumerate(rodadas, topo2 + 1):
            filtro = f"{col('rodada')},$A{i},{os_dois}"
            ws_r.cell(i, 1, rodada)
            ws_r.cell(i, 2, f"=COUNTIFS({filtro})")
            for j, cab in [(3, B_COL), (4, "B (Claude)"), (5, C_IMG), (8, NOS_CX), (9, CAIXAS_RUINS), (10, "caixas ruins (Claude)")]:
                ws_r.cell(i, j, f"=SUMIFS({col(cab)},{filtro})")
            ws_r.cell(i, 6, f'=IF(E{i}>0,C{i}/E{i},"")').number_format = "0.0%"
            ws_r.cell(i, 7, f'=IF(E{i}>0,D{i}/E{i},"")').number_format = "0.0%"

    # --- Controles e passo 4 ---
    anexar_claude("Controles", controle, claude, anteriores)
    marcar_duvida("Controles", controle)
    anexar_erros("Controles", controle, anteriores, manuais)
    ws_ct, n = aba(wb, "Controles", colunas_rodada + [("detecções (classe score)", "deteccoes", 50), ("nós-objeto errados", None, 10),
                                                      ("observação", None, 40), ("painel", "png", 8), ("ficha", "ficha", 8)] +
                   ([("nós-objeto errados (Claude)", "claude:nos_objeto_errados", 10), ("observação (Claude)", "claude:observacao", 50)]
                    if com_claude else []),
                   sorted(controle, key=lambda l: (l["classe"], l["imagem"], l["rodada"])), anteriores)
    copiados += n
    if com_claude:
        destacar_diferenca(ws_ct, "nós-objeto errados", "nós-objeto errados (Claude)")

    anexar_claude("P4 regioes", p4, claude, anteriores)
    marcar_duvida("P4 regioes", p4)
    anexar_erros("P4 regioes", p4, anteriores, manuais)
    ws_4, n = aba(wb, "P4 regioes", colunas_rodada + [("detecções (classe score)", "deteccoes", 50), (MELHOR, None, 16),
                                                      ("duplicatas", None, 10), ("observação", None, 40), ("painel", "png", 8),
                                                      ("ficha", "ficha", 8)] +
                  ([("melhor representação (Claude)", "claude:melhor_representacao", 16), ("dúvida (Claude)", "claude:duvida", 8),
                    ("observação (Claude)", "claude:observacao", 50)] if com_claude else [("dúvida", "duvida", 8)]),
                  sorted(p4, key=lambda l: (l["classe"], l["imagem"], l["rodada"])), anteriores)
    copiados += n
    if com_claude:
        destacar_diferenca(ws_4, MELHOR, "melhor representação (Claude)", texto=True)
    col_melhor = coluna(ws_4, MELHOR)
    validacao = DataValidation(type="list", formula1='"' + ",".join(REPRESENTACOES) + '"', allow_blank=True)
    ws_4.add_data_validation(validacao)
    validacao.add(f"{col_melhor}2:{col_melhor}{ws_4.max_row}")

    # Resumo do passo 4: um quadro por representação, com as classes nas linhas e as rodadas nas colunas.
    ws_r4 = wb.create_sheet("P4 resumo")
    classes4 = sorted({l["classe"] for l in p4})
    col_cl4, col_rod4 = coluna(ws_4, "classe"), coluna(ws_4, "rodada")
    linha = 1
    for representacao in REPRESENTACOES:
        ws_r4.cell(linha, 1, f"imagens (de 3) em que a melhor representação é: {representacao}").font = Font(bold=True)
        cabecalhos(ws_r4, linha + 1, ["classe"] + rodadas, largura=42)
        for k, classe in enumerate(classes4):
            i = linha + 2 + k
            ws_r4.cell(i, 1, classe)
            for j in range(2, len(rodadas) + 2):
                letra = ws_r4.cell(linha + 1, j).column_letter
                ws_r4.cell(i, j, f"=COUNTIFS('P4 regioes'!{col_cl4}:{col_cl4},$A{i},'P4 regioes'!{col_rod4}:{col_rod4},"
                                 f"{letra}${linha + 1},'P4 regioes'!{col_melhor}:{col_melhor},\"{representacao}\")")
        linha += len(classes4) + 3

    wb.calculation.fullCalcOnLoad = True   # as fórmulas dos resumos são calculadas ao abrir
    if os.path.exists(destino):
        copia = destino.replace(".xlsx", f"_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx")
        shutil.copy2(destino, copia)
        print(f"Versão anterior guardada em {copia}")
    wb.save(destino)
    n_erros = sum(len(l.get("erros", {})) for l in imagens + p3 + controle + p4)
    print(f"{destino}\n  passo 3: {len(imagens)} imagens x {len(rodadas)} rodadas | controles: {len(controle)} painéis | "
          f"passo 4: {len(p4)} painéis | valores preenchidos copiados da versão anterior: {copiados} de {len(anteriores)} | "
          f"células com erro de método: {n_erros}")
    if copiados != len(anteriores):
        print("[ATENÇÃO] nem todo valor preenchido achou a linha correspondente; confira a cópia de segurança.")


if __name__ == "__main__":
    main()
