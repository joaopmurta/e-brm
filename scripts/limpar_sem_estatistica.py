"""Apaga os grafos (.pt e máscara) de uma pasta que não têm linha no estatisticas.csv.

Acontece quando a geração é encerrada à força: o worker grava o .pt, mas o resultado não chega
ao processo principal, que é quem escreve a linha. Como a geração é determinística, apagar e
gerar de novo devolve o mesmo grafo, agora com a linha. Também apaga os .tmp e a trava (.lock):
um processo encerrado por sinal não chega ao `finally` que a removeria, e no Kaggle a trava
órfã é de outra máquina, então a geração seguinte se recusaria a rodar.

    python scripts/limpar_sem_estatistica.py data/processed/b/N_50 ERAG
"""
import csv, glob, os, sys

pasta, prefixo = sys.argv[1], sys.argv[2]
caminho_stats = os.path.join(pasta, "estatisticas.csv")
com_linha = set()
if os.path.exists(caminho_stats):
    com_linha = {(r["split"], r["imagem"]) for r in csv.DictReader(open(caminho_stats, encoding="utf-8"))}
sem = []
for p in glob.glob(os.path.join(pasta, f"{prefixo}_*.pt")):
    _, sp, _, nome = os.path.basename(p)[:-3].split("_", 3)
    if (sp, nome) not in com_linha:
        sem.append(p)
for p in sem:
    os.remove(p)
    m = os.path.join(pasta, "masks", os.path.basename(p)[:-3] + ".npz")
    if os.path.exists(m):
        os.remove(m)
for t in glob.glob(os.path.join(pasta, "**", "*.tmp*"), recursive=True) + glob.glob(os.path.join(pasta, ".lock")):
    os.remove(t)
print(f"{len(sem)} grafos sem linha apagados; {len(com_linha)} linhas no estatisticas.csv")
