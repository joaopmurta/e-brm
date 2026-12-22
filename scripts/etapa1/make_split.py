import argparse
import ast
import csv
import hashlib
import json
import os
import random
from collections import Counter, defaultdict

# Gera data/exclusoes.csv e data/split.json a partir do MLRSNet filtrado (item 1.1-A / 1.2).
# Nenhuma imagem é apagada: o split só contém o que não está na lista de exclusão.
# Depende dos CSVs gerados por scripts/etapa1/audit_mlrsnet.py e scripts/etapa1/audit_mlrsnet_duplicates.py.

MOTIVOS = ["dimensao_diferente", "rotulo_vazio", "copia_exata", "cena_ambigua", "quase_duplicata", "quase_duplicata_cena_ambigua"]
SPLITS = ["train", "validation", "test"]


def read_csv(path):
    if not os.path.isfile(path):
        raise SystemExit(f"Arquivo não encontrado: {path}\nRode antes scripts/etapa1/audit_mlrsnet.py e scripts/etapa1/audit_mlrsnet_duplicates.py.")
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def read_labels(labels_dir):
    labels = {}
    for name in sorted(os.listdir(labels_dir)):
        for row in read_csv(os.path.join(labels_dir, name)):
            labels[row["image_id"]] = ast.literal_eval(row["labels"])
    return labels


def components(pairs):
    """Componentes conexos de uma lista de pares (union-find)."""
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in pairs:
        parent[find(a)] = find(b)
    groups = defaultdict(list)
    for x in parent:
        groups[find(x)].append(x)
    return [sorted(g) for g in groups.values()]


def build_exclusions(images, labels, near_pairs, expected):
    """Aplica as regras na ordem do plano. Devolve (ids mantidos, linhas de exclusão)."""
    cls_of = {r["id"]: r["classe"] for r in images}
    kept = {r["id"] for r in images}
    exclusions = []

    def exclude(img, motivo, grupo="", mantida=""):
        kept.discard(img)
        exclusions.append({"imagem": img, "classe": cls_of[img], "motivo": motivo, "grupo": grupo, "imagem_mantida": mantida})

    def dedup(groups, prefix, motivo, motivo_ambiguo):
        # Mantém o primeiro nome em ordem alfabética; se a classe de cena divergir, o grupo inteiro sai
        for gid, group in enumerate(sorted(groups), 1):
            if len({cls_of[i] for i in group}) > 1:
                for i in group:
                    exclude(i, motivo_ambiguo, f"{prefix}{gid}")
            else:
                for i in group[1:]:
                    exclude(i, motivo, f"{prefix}{gid}", group[0])

    # 1. Dimensão diferente da esperada
    for r in images:
        if (r["width"], r["height"]) != expected:
            exclude(r["id"], "dimensao_diferente")

    # 2. Rótulos vazios
    for r in images:
        if r["id"] in kept and not labels.get(r["id"]):
            exclude(r["id"], "rotulo_vazio")

    # 3. Cópias exatas (mesmo conteúdo de pixels) sobre o que restou
    by_hash = defaultdict(list)
    for r in images:
        if r["id"] in kept:
            by_hash[r["md5_pixels"]].append(r["id"])
    dedup([sorted(g) for g in by_hash.values() if len(g) > 1], "exata_", "copia_exata", "cena_ambigua")

    # 4. Quase-duplicatas confirmadas sobre o que restou
    pairs = [(a, b) for a, b in near_pairs if a in kept and b in kept]
    dedup(components(pairs), "quase_", "quase_duplicata", "quase_duplicata_cena_ambigua")

    return kept, exclusions


def stratified_split(kept, images, ratios, seed):
    """Split por classe com seed fixa. Devolve {split: {classe: [ids em ordem sorteada]}}."""
    by_class = defaultdict(list)
    for r in images:
        if r["id"] in kept:
            by_class[r["classe"]].append(r["id"])

    rng = random.Random(seed)
    splits = {s: {} for s in SPLITS}
    for cls in sorted(by_class):
        ids = sorted(by_class[cls])
        rng.shuffle(ids)
        n_val = round(len(ids) * ratios[1])
        n_test = round(len(ids) * ratios[2])
        n_train = len(ids) - n_val - n_test
        splits["train"][cls] = ids[:n_train]
        splits["validation"][cls] = ids[n_train:n_train + n_val]
        splits["test"][cls] = ids[n_train + n_val:]
    return splits


def make_subset(splits, n, ratios):
    """N imagens por classe, na mesma proporção do split. Pega prefixos, então subsets menores ficam aninhados."""
    n_val = round(n * ratios[1])
    n_test = round(n * ratios[2])
    take = {"train": n - n_val - n_test, "validation": n_val, "test": n_test}
    subset = {}
    for cls in splits["train"]:
        subset[cls] = [i for s in SPLITS for i in splits[s][cls][:take[s]]]
        if len(subset[cls]) < n:
            print(f"AVISO: classe {cls} só tem {len(subset[cls])} imagens para o subset de {n}")
    return subset


def verify(splits, subsets, by_id, labels, near_pairs, expected):
    """Critério de aceite: refaz as checagens do inventário sobre a lista filtrada."""
    split_ids = {s: [i for ids in splits[s].values() for i in ids] for s in SPLITS}
    all_ids = [i for s in SPLITS for i in split_ids[s]]
    all_set = set(all_ids)
    hashes = {s: {by_id[i]["md5_pixels"] for i in split_ids[s]} for s in SPLITS}
    checks = {
        "imagens repetidas entre ou dentro dos splits": len(all_ids) - len(all_set),
        "duplicatas exatas de conteudo": len(all_ids) - len({by_id[i]["md5_pixels"] for i in all_ids}),
        "vazamento de conteudo train x validation": len(hashes["train"] & hashes["validation"]),
        "vazamento de conteudo train x test": len(hashes["train"] & hashes["test"]),
        "vazamento de conteudo validation x test": len(hashes["validation"] & hashes["test"]),
        "quase-duplicatas confirmadas restantes": sum(a in all_set and b in all_set for a, b in near_pairs),
        "imagens com dimensao diferente": sum((by_id[i]["width"], by_id[i]["height"]) != expected for i in all_ids),
        "imagens com rotulo vazio": sum(not labels.get(i) for i in all_ids),
        "imagens corrompidas": sum(bool(by_id[i]["error"]) for i in all_ids),
        "imagens de subset fora do split": sum(i not in all_set for sub in subsets.values() for ids in sub.values() for i in ids),
    }
    sizes = sorted(subsets, key=int)
    for small, big in zip(sizes, sizes[1:]):
        checks[f"imagens do subset {small} fora do subset {big}"] = sum(
            i not in set(subsets[big][cls]) for cls, ids in subsets[small].items() for i in ids)

    print("\nVerificação (tudo deve ser 0):")
    for name, value in checks.items():
        print(f"   {name}: {value}")
    if any(checks.values()):
        raise SystemExit("ERRO: o split gerado não passou na verificação.")


def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(os.path.dirname(script_dir))   # scripts/etapa1/ -> raiz do projeto

    parser = argparse.ArgumentParser(description="Gera a lista de exclusão e o split.json do MLRSNet filtrado")
    parser.add_argument("--root", default=os.path.join(project_root, "data", "raw", "MLRSNet"), help="Pasta raiz do MLRSNet")
    parser.add_argument("--audit", default=os.path.join(project_root, "outputs", "audit_mlrsnet"), help="Pasta com os CSVs da auditoria")
    parser.add_argument("--out", default=os.path.join(project_root, "data"), help="Pasta de saída do split.json e do exclusoes.csv")
    parser.add_argument("--size", type=int, nargs=2, default=[256, 256], metavar=("W", "H"), help="Dimensão esperada")
    parser.add_argument("--ratios", type=float, nargs=3, default=[0.6, 0.2, 0.2], metavar=("TRAIN", "VAL", "TEST"), help="Proporções do split")
    parser.add_argument("--subsets", type=int, nargs="*", default=[500, 110], help="Tamanhos dos subsets por classe (aninhados)")
    parser.add_argument("--seed", type=int, default=42, help="Seed do sorteio")
    args = parser.parse_args()
    expected = (str(args.size[0]), str(args.size[1]))

    images = [r for r in read_csv(os.path.join(args.audit, "por_imagem.csv")) if r["grupo"] == "images"]
    for r in images:
        r["id"] = os.path.splitext(os.path.basename(r["path"]))[0]
        r["classe"] = r["path"].split("/")[1]
    images.sort(key=lambda r: r["id"])
    by_id = {r["id"]: r for r in images}
    labels = read_labels(os.path.join(args.root, "labels"))
    near_pairs = [(r["imagem_a"], r["imagem_b"]) for r in read_csv(os.path.join(args.audit, "quase_duplicatas.csv"))
                  if r["confirmado"] == "True"]

    kept, exclusions = build_exclusions(images, labels, near_pairs, expected)
    splits = stratified_split(kept, images, args.ratios, args.seed)
    subsets = {str(n): make_subset(splits, n, args.ratios) for n in sorted(args.subsets, reverse=True)}
    verify(splits, subsets, by_id, labels, near_pairs, expected)

    # ---------- exclusoes.csv ----------
    os.makedirs(args.out, exist_ok=True)
    excl_path = os.path.join(args.out, "exclusoes.csv")
    with open(excl_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["imagem", "classe", "motivo", "grupo", "imagem_mantida"])
        writer.writeheader()
        writer.writerows(exclusions)
    with open(excl_path, "rb") as f:
        excl_hash = hashlib.sha256(f.read()).hexdigest()

    # ---------- split.json ----------
    jpg = lambda ids: sorted(f"{i}.jpg" for i in ids)
    motivo_count = Counter(e["motivo"] for e in exclusions)
    split_data = {
        "meta": {
            "dataset": "MLRSNet filtrado (item 1.1-A)",
            "seed": args.seed,
            "proporcoes": dict(zip(SPLITS, args.ratios)),
            "dimensao": list(args.size),
            "n_original": len(images),
            "n_excluidas": len(exclusions),
            "n_final": len(kept),
            "excluidas_por_motivo": {m: motivo_count[m] for m in MOTIVOS},
            "n_por_split": {s: sum(len(v) for v in splits[s].values()) for s in SPLITS},
            "exclusoes_sha256": excl_hash,
        },
        "classes": sorted(splits["train"]),
        "splits": {s: {cls: jpg(ids) for cls, ids in splits[s].items()} for s in SPLITS},
        **{n: {cls: jpg(ids) for cls, ids in sub.items()} for n, sub in subsets.items()},
    }
    split_path = os.path.join(args.out, "split.json")
    with open(split_path, "w", encoding="utf-8") as f:
        json.dump(split_data, f, indent=1)

    # ---------- split_<N>.json (um arquivo por subset, mesmo formato do split total) ----------
    subset_paths = []
    for n, sub in subsets.items():
        sub_splits = {s: {cls: jpg(i for i in ids if i in set(sub[cls])) for cls, ids in splits[s].items()} for s in SPLITS}
        sub_data = {
            "meta": {
                "dataset": f"MLRSNet filtrado (item 1.1-A), subset de {n} imagens por classe",
                "origem": "sorteado a partir de split.json; cada imagem mantém o conjunto do split total",
                "seed": args.seed,
                "imagens_por_classe": int(n),
                "n_final": sum(len(v) for v in sub.values()),
                "n_por_split": {s: sum(len(v) for v in sub_splits[s].values()) for s in SPLITS},
                "exclusoes_sha256": excl_hash,
            },
            "classes": split_data["classes"],
            "splits": sub_splits,
        }
        subset_paths.append(os.path.join(args.out, f"split_{n}.json"))
        with open(subset_paths[-1], "w", encoding="utf-8") as f:
            json.dump(sub_data, f, indent=1)

    # ---------- tabela por classe ----------
    excl_by_class = defaultdict(Counter)
    for e in exclusions:
        excl_by_class[e["classe"]][e["motivo"]] += 1
    original = Counter(r["classe"] for r in images)
    table = []
    for cls in sorted(original):
        row = {"classe": cls, "n_original": original[cls]}
        row.update({m: excl_by_class[cls][m] for m in MOTIVOS})
        row["n_removidas"] = sum(excl_by_class[cls].values())
        row["n_final"] = original[cls] - row["n_removidas"]
        row.update({s: len(splits[s].get(cls, [])) for s in SPLITS})
        table.append(row)
    total = {"classe": "TOTAL", **{k: sum(r[k] for r in table) for k in table[0] if k != "classe"}}
    table_path = os.path.join(args.audit, "filtragem_por_classe.csv")
    with open(table_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0].keys()))
        writer.writeheader()
        writer.writerows(table + [total])

    print(f"\nImagens originais: {len(images)}")
    for m in MOTIVOS:
        print(f"   {m}: {motivo_count[m]}")
    print(f"Excluídas: {len(exclusions)} ({100 * len(exclusions) / len(images):.2f}%)")
    print(f"Dataset filtrado: {len(kept)}")
    for s in SPLITS:
        print(f"   {s}: {split_data['meta']['n_por_split'][s]}")
    for n, sub in subsets.items():
        print(f"   subset {n}: {sum(len(v) for v in sub.values())} imagens")
    smallest = min(table, key=lambda r: r["n_final"])
    print(f"Menor classe: {smallest['classe']} ({smallest['n_final']} imagens)")
    print(f"\nSalvos:\n   {split_path}\n" + "".join(f"   {p}\n" for p in subset_paths) + f"   {excl_path} (sha256 {excl_hash[:16]}...)\n   {table_path}")


if __name__ == "__main__":
    main()
