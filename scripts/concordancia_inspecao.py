"""
Concordância entre as duas anotações da inspeção visual (Proximos_passos.md, passos 3 e 4): a do usuário, na planilha
contagem_inspecao.xlsx, e a do segundo avaliador (Claude), em anotacao_claude.csv (as duas em data/inspecao/rodadas/).

    python scripts/concordancia_inspecao.py [--classes storage_tank tennis_court]

Compara, linha a linha, o que os dois preencheram: C, B, caixas inteiras ruins, duplicatas, nós-objeto errados e a
melhor representação do passo 4. Depois aplica as regras do passo 3 com cada anotação, nas mesmas imagens (B/C por
rodada, empate de até 2 caixas, fração de caixas inteiras ruins), para ver se a decisão muda conforme quem anotou.
As divergências vão para data/inspecao/rodadas/concordancia_<data_hora>.csv.

Vazio em caixas ruins ou duplicatas, numa linha com B preenchido, conta como 0 (é como as duas anotações deixam).
"""
import argparse
import csv
import os
from collections import defaultdict
from datetime import datetime

from openpyxl import load_workbook

from planilha_inspecao import B_COL, C_COL, CAIXAS_RUINS, DESTINO, MELHOR, RODADAS_DIR, ler_etapa

CLAUDE = os.path.join(RODADAS_DIR, "anotacao_claude.csv")
# coluna da planilha -> campo do anotacao_claude.csv, por aba
CAMPOS = {
    "P3 caixas certas": {C_COL: "C"},
    "P3 mascaras": {B_COL: "B", CAIXAS_RUINS: "caixas_ruins", "duplicatas": "duplicatas"},
    "Controles": {"nós-objeto errados": "nos_objeto_errados"},
    "P4 regioes": {MELHOR: "melhor_representacao"},
}
CURTO = {"margem-0.25__proporcao-nao__quadrado-nao": "m0.25", "margem-0.25__proporcao-nao__quadrado-sim": "m0.25 quadrado",
         "margem-0.25__proporcao-sim__quadrado-nao": "m0.25 proporção", "margem-0.50__proporcao-nao__quadrado-nao": "m0.50",
         "margem-0.50__proporcao-sim__quadrado-nao": "m0.50 proporção"}


def valor(v):
    """Número, texto sem espaços nas pontas, ou None se vazio."""
    if v is None or (isinstance(v, str) and v.strip() == ""):
        return None
    if isinstance(v, (int, float)):
        return float(v)
    texto = str(v).strip()
    try:
        return float(texto.replace(",", "."))
    except ValueError:
        return texto


def ler_usuario():
    wb = load_workbook(DESTINO)
    dados = {}
    for aba, campos in CAMPOS.items():
        ws = wb[aba]
        cab = [c.value for c in ws[1]]
        for linha in ws.iter_rows(min_row=2, values_only=True):
            if not linha or linha[0] is None:
                continue
            reg = dict(zip(cab, linha))
            chave = (aba, reg["classe"], str(reg["imagem"]), reg.get("rodada") or "")
            dados[chave] = {campo: valor(reg.get(coluna)) for coluna, campo in campos.items()}
    return dados


def ler_claude():
    dados = {}
    with open(CLAUDE, newline="", encoding="utf-8") as f:
        for reg in csv.DictReader(f):
            chave = (reg["aba"], reg["classe"], reg["imagem"], reg["rodada"])
            dados[chave] = {campo: valor(reg[campo]) for campos in CAMPOS.values() for campo in campos.values()
                            if campo in reg} | {"observacao": reg["observacao"], "duvida": reg["duvida"]}
    return dados


def completar(reg):
    """Numa linha vista (B preenchido), caixas ruins e duplicatas vazias valem 0."""
    if reg.get("B") is not None:
        for campo in ("caixas_ruins", "duplicatas"):
            if reg.get(campo) is None:
                reg[campo] = 0.0
    return reg


def decisao(anot, cx, chaves):
    """Regras do passo 3 com uma anotação, só nas imagens de `chaves` (classe, imagem). Devolve um texto."""
    soma = defaultdict(lambda: [0.0, 0.0, 0.0, 0.0])   # rodada -> [B, C, caixas inteiras, ruins]
    for (aba, classe, imagem, rodada), reg in anot.items():
        if aba != "P3 mascaras" or (classe, imagem) not in chaves or reg.get("B") is None:
            continue
        c = anot.get(("P3 caixas certas", classe, imagem, ""), {}).get("C") or 0.0
        s = soma[rodada]
        s[0] += reg["B"]
        s[1] += c
        s[2] += cx.get((classe, imagem, rodada), 0)
        s[3] += reg.get("caixas_ruins") or 0.0
    if not soma:
        return "sem linhas"
    melhor_b = max(s[0] for s in soma.values())
    linhas = []
    for rodada in sorted(soma):
        b, c, n_cx, ruins = soma[rodada]
        empate = " (empata com a melhor)" if melhor_b - b <= 2 else ""
        fracao = f"{ruins:.0f}/{n_cx:.0f} ruins" if n_cx else "sem caixa inteira"
        linhas.append(f"    {CURTO.get(rodada, rodada):16s} B/C = {b:.0f}/{c:.0f} = {b / c if c else 0:.1%} | caixas inteiras: {fracao}{empate}")
    return "\n".join(linhas)


def main():
    parser = argparse.ArgumentParser(description="Concordância entre as anotações da inspeção visual")
    parser.add_argument("--classes", nargs="*", help="Só estas classes de cena (padrão: todas)")
    args = parser.parse_args()

    usuario = {k: completar(v) for k, v in ler_usuario().items()}
    claude = {k: completar(v) for k, v in ler_claude().items()}
    cx = {(l["classe"], l["imagem"], l["rodada"]): l["nos_caixa_rejeitada"] for l in ler_etapa("passo3", {})}
    filtro = (lambda classe: classe in args.classes) if args.classes else (lambda classe: True)

    divergencias, resumo = [], defaultdict(lambda: [0, 0, 0])   # campo -> [comparadas, iguais, só um preencheu]
    for chave in sorted(set(usuario) | set(claude)):
        aba, classe, imagem, rodada = chave
        if not filtro(classe):
            continue
        u, c = usuario.get(chave, {}), claude.get(chave, {})
        for campo in CAMPOS[aba].values():
            vu, vc = u.get(campo), c.get(campo)
            if vu is None and vc is None:
                continue
            r = resumo[f"{aba}: {campo}"]
            if vu is None or vc is None:
                r[2] += 1
                continue
            r[0] += 1
            if vu == vc:
                r[1] += 1
            else:
                divergencias.append([aba, classe, imagem, CURTO.get(rodada, rodada), campo, vu, vc,
                                     c.get("duvida", ""), c.get("observacao", "")])

    print("== Concordância linha a linha" + (f" ({', '.join(args.classes)})" if args.classes else ""))
    for campo, (n, iguais, so_um) in sorted(resumo.items()):
        taxa = f"{iguais}/{n} iguais ({iguais / n:.0%})" if n else "nenhuma linha com os dois"
        print(f"  {campo:40s} {taxa}" + (f" | {so_um} linhas só com um dos dois" if so_um else ""))

    # Regras do passo 3 nas imagens que os dois anotaram (B preenchido nas duas anotações)
    def imagens_com_b(anot):
        return {(cl, im) for (aba, cl, im, _), reg in anot.items() if aba == "P3 mascaras" and reg.get("B") is not None and filtro(cl)}
    comuns = imagens_com_b(usuario) & imagens_com_b(claude)
    print(f"\n== Regras do passo 3 nas {len(comuns)} imagens anotadas pelos dois")
    print("  usuário:\n" + decisao(usuario, cx, comuns))
    print("  Claude:\n" + decisao(claude, cx, comuns))

    destino = os.path.join(RODADAS_DIR, f"concordancia_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv")
    with open(destino, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["aba", "classe", "imagem", "rodada", "campo", "usuário", "Claude", "dúvida do Claude", "observação do Claude"])
        w.writerows(divergencias)
    print(f"\n{len(divergencias)} divergências em {destino}")


if __name__ == "__main__":
    main()
