import argparse
import ast
import csv
import os
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image

# Verificações complementares à auditoria (rodar depois de scripts/etapa1/audit_mlrsnet.py):
#   1. rótulos dentro de cada grupo de duplicatas exatas
#   2. distribuição por classe das imagens 600x600 e das cópias excedentes
#   3. quase-duplicatas por hash perceptual (pHash)
#   4. contagem final do dataset filtrado

THUMB = 32
BANDS = [(0, 13), (13, 26), (26, 39), (39, 52), (52, 64)]  # 5 bandas => garante achar Hamming <= 4


def dct_matrix(n):
    k = np.arange(n)[:, None]
    x = np.arange(n)[None, :]
    return np.cos(np.pi * (2 * x + 1) * k / (2 * n))


DCT = dct_matrix(THUMB)


def phash(path):
    """pHash de 64 bits (DCT 32x32 -> 8x8, limiar na mediana) + miniatura em tons de cinza."""
    with Image.open(path) as img:
        thumb = np.asarray(img.convert("L").resize((THUMB, THUMB), Image.LANCZOS), dtype=np.float64)
    low = (DCT @ thumb @ DCT.T)[:8, :8].ravel()
    bits = low > np.median(low)
    return int("".join("1" if b else "0" for b in bits), 2), thumb.astype(np.uint8)


def read_labels(labels_dir):
    labels = {}
    for name in sorted(os.listdir(labels_dir)):
        with open(os.path.join(labels_dir, name), newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                labels[row["image_id"]] = frozenset(ast.literal_eval(row["labels"]))
    return labels


def write_csv(path, rows, fieldnames):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


class UnionFind:
    def __init__(self, n):
        self.parent = list(range(n))

    def find(self, i):
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def union(self, a, b):
        self.parent[self.find(a)] = self.find(b)


def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(os.path.dirname(script_dir))   # scripts/etapa1/ -> raiz do projeto

    parser = argparse.ArgumentParser(description="Verificações de duplicatas do MLRSNet")
    parser.add_argument("--root", default=os.path.join(project_root, "data", "raw", "MLRSNet"), help="Pasta raiz do MLRSNet")
    parser.add_argument("--out", default=os.path.join(project_root, "outputs", "audit_mlrsnet"), help="Pasta com os CSVs da auditoria")
    parser.add_argument("--size", type=int, nargs=2, default=[256, 256], metavar=("W", "H"), help="Dimensão esperada")
    parser.add_argument("--max_hamming", type=int, default=4, help="Distância de Hamming máxima do pHash (até 4)")
    parser.add_argument("--max_mae", type=float, default=5.0, help="Erro médio absoluto máximo (0-255) na miniatura para confirmar o par")
    parser.add_argument("--workers", type=int, default=os.cpu_count(), help="Processos em paralelo")
    args = parser.parse_args()
    expected = (str(args.size[0]), str(args.size[1]))

    with open(os.path.join(args.out, "por_imagem.csv"), newline="", encoding="utf-8") as f:
        images = [r for r in csv.DictReader(f) if r["grupo"] == "images"]
    for r in images:
        r["id"] = os.path.splitext(os.path.basename(r["path"]))[0]
        r["classe"] = r["path"].split("/")[1]
    labels = read_labels(os.path.join(args.root, "labels"))

    # ---------- 1. Rótulos dentro dos grupos de duplicatas exatas ----------
    by_hash = defaultdict(list)
    for r in images:
        by_hash[r["md5_pixels"]].append(r)
    dup_groups = [g for _, g in sorted(by_hash.items()) if len(g) > 1]

    group_rows = []
    for gid, g in enumerate(dup_groups, 1):
        scenes = sorted({r["classe"] for r in g})
        label_sets = {labels[r["id"]] for r in g}
        union = frozenset().union(*label_sets)
        inter = frozenset.intersection(*label_sets)
        if len(scenes) > 1:
            status = "classe_de_cena_diverge"
        elif len(label_sets) > 1:
            status = "rotulos_de_objeto_divergem"
        else:
            status = "rotulos_identicos"
        group_rows.append({
            "grupo": gid, "tamanho": len(g), "situacao": status, "classes_de_cena": "; ".join(scenes),
            "imagens": "; ".join(r["id"] for r in g),
            "rotulos_em_comum": "; ".join(sorted(inter)),
            "rotulos_divergentes": "; ".join(sorted(union - inter)),
            "n_rotulos_divergentes": len(union - inter),
        })
    write_csv(os.path.join(args.out, "duplicatas_grupos.csv"), group_rows,
              ["grupo", "tamanho", "situacao", "classes_de_cena", "imagens", "rotulos_em_comum", "rotulos_divergentes", "n_rotulos_divergentes"])

    status_count = Counter(r["situacao"] for r in group_rows)
    status_excess = Counter()
    for r in group_rows:
        status_excess[r["situacao"]] += r["tamanho"] - 1
    print("1. Rótulos nos grupos de duplicatas exatas")
    for s in ["rotulos_identicos", "rotulos_de_objeto_divergem", "classe_de_cena_diverge"]:
        print(f"   {s}: {status_count[s]} grupos ({status_excess[s]} cópias excedentes)")
    div = Counter(l for r in group_rows if r["situacao"] == "rotulos_de_objeto_divergem" for l in r["rotulos_divergentes"].split("; "))
    print("   rótulos que mais divergem:", div.most_common(8))

    # ---------- 2 e 4. Distribuição por classe e contagem final ----------
    cross_scene = {r["id"] for g, row in zip(dup_groups, group_rows) if row["situacao"] == "classe_de_cena_diverge" for r in g}
    excess = {r["id"] for g in dup_groups for r in g[1:]}
    wrong_size = {r["id"] for r in images if (r["width"], r["height"]) != expected}
    removed = wrong_size | excess | cross_scene

    class_rows = []
    for cls in sorted({r["classe"] for r in images}):
        ids = {r["id"] for r in images if r["classe"] == cls}
        rem = ids & removed
        class_rows.append({
            "classe": cls, "total": len(ids),
            "dimensao_diferente": len(ids & wrong_size),
            "copias_excedentes": len(ids & excess),
            "em_grupo_com_cena_divergente": len(ids & cross_scene),
            "removidas": len(rem), "restantes": len(ids) - len(rem),
            "pct_removido": round(100 * len(rem) / len(ids), 2),
        })
    write_csv(os.path.join(args.out, "remocao_por_classe.csv"), class_rows, list(class_rows[0].keys()))

    print("\n2. Classes mais afetadas (removidas / total)")
    for r in sorted(class_rows, key=lambda r: -r["pct_removido"])[:10]:
        print(f'   {r["classe"]:28s} {r["removidas"]:5d} / {r["total"]:5d}  ({r["pct_removido"]:5.2f}%)  '
              f'[dim: {r["dimensao_diferente"]}, cópias: {r["copias_excedentes"]}]')
    print(f'   classes sem nenhuma remoção: {sum(r["removidas"] == 0 for r in class_rows)} de {len(class_rows)}')

    total = len(images)
    print("\n4. Contagem final")
    print(f"   imagens com dimensão diferente: {len(wrong_size)}")
    print(f"   cópias excedentes: {len(excess)}")
    print(f"   sobreposição (dimensão diferente E cópia excedente): {len(wrong_size & excess)}")
    only = wrong_size | excess
    print(f"   removidas (dimensão + cópias): {len(only)} ({100 * len(only) / total:.2f}%) -> restam {total - len(only)}")
    print(f"   removendo também os grupos com cena divergente inteiros: {len(removed)} ({100 * len(removed) / total:.2f}%) -> restam {total - len(removed)}")

    # ---------- 3. Quase-duplicatas por hash perceptual ----------
    reps = [g[0] for _, g in sorted(by_hash.items())]  # um representante por conteúdo distinto
    paths = [os.path.join(args.root, r["path"]) for r in reps]
    print(f"\n3. Calculando pHash de {len(reps)} imagens distintas...")
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(phash, paths, chunksize=256))
    hashes = [h for h, _ in results]
    thumbs = np.stack([t for _, t in results]).astype(np.int16)

    candidates = set()
    for lo, hi in BANDS:
        buckets = defaultdict(list)
        mask = (1 << (hi - lo)) - 1
        for i, h in enumerate(hashes):
            buckets[(h >> (64 - hi)) & mask].append(i)
        for idx in buckets.values():
            for a in range(len(idx)):
                ha = hashes[idx[a]]
                for b in range(a + 1, len(idx)):
                    if bin(ha ^ hashes[idx[b]]).count("1") <= args.max_hamming:
                        candidates.add((idx[a], idx[b]))

    pair_rows = []
    for a, b in sorted(candidates):
        mae = float(np.abs(thumbs[a] - thumbs[b]).mean())
        pair_rows.append({
            "imagem_a": reps[a]["id"], "imagem_b": reps[b]["id"],
            "hamming": bin(hashes[a] ^ hashes[b]).count("1"), "mae_miniatura": round(mae, 2),
            "confirmado": mae <= args.max_mae,
            "mesma_classe_de_cena": reps[a]["classe"] == reps[b]["classe"],
            "mesmos_rotulos": labels[reps[a]["id"]] == labels[reps[b]["id"]],
            "mesma_dimensao": (reps[a]["width"], reps[a]["height"]) == (reps[b]["width"], reps[b]["height"]),
            "_a": a, "_b": b,
        })
    write_csv(os.path.join(args.out, "quase_duplicatas.csv"), pair_rows,
              ["imagem_a", "imagem_b", "hamming", "mae_miniatura", "confirmado", "mesma_classe_de_cena", "mesmos_rotulos", "mesma_dimensao"])

    print(f"   pares candidatos (Hamming <= {args.max_hamming}): {len(pair_rows)}")
    for d in range(args.max_hamming + 1):
        sub = [p for p in pair_rows if p["hamming"] == d]
        print(f"   Hamming = {d}: {len(sub)} pares, {sum(p['confirmado'] for p in sub)} confirmados (MAE <= {args.max_mae})")

    confirmed = [p for p in pair_rows if p["confirmado"]]
    uf = UnionFind(len(reps))
    for p in confirmed:
        uf.union(p["_a"], p["_b"])
    comps = defaultdict(set)
    for p in confirmed:
        comps[uf.find(p["_a"])].update((p["_a"], p["_b"]))
    print(f"   pares confirmados: {len(confirmed)}")
    print(f"   grupos de quase-duplicatas: {len(comps)} | imagens envolvidas: {sum(len(c) for c in comps.values())} | "
          f"excedentes: {sum(len(c) - 1 for c in comps.values())}")
    print(f"   confirmados com classe de cena diferente: {sum(not p['mesma_classe_de_cena'] for p in confirmed)}")
    print(f"   confirmados com rótulos diferentes: {sum(not p['mesmos_rotulos'] for p in confirmed)}")
    print(f"   confirmados com dimensão diferente: {sum(not p['mesma_dimensao'] for p in confirmed)}")
    by_cls = Counter(reps[i]["classe"] for c in comps.values() for i in sorted(c)[1:])
    print("   excedentes por classe:", by_cls.most_common(10))

    print(f"\nCSVs salvos em {args.out}")


if __name__ == "__main__":
    main()
