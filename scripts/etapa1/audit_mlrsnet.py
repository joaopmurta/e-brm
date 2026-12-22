import argparse
import ast
import csv
import hashlib
import os
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image

IMG_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}
EXPECTED_FORMAT = {".jpg": "JPEG", ".jpeg": "JPEG", ".png": "PNG", ".tif": "TIFF", ".tiff": "TIFF", ".bmp": "BMP"}


def inspect_image(path):
    """Roda em um processo filho: decodifica a imagem inteira e devolve os metadados."""
    info = {"path": path, "bytes": 0, "width": "", "height": "", "mode": "", "format": "",
            "md5_file": "", "md5_pixels": "", "pixel_std": "", "error": ""}
    try:
        info["bytes"] = os.path.getsize(path)
        if info["bytes"] == 0:
            info["error"] = "arquivo vazio (0 bytes)"
            return info

        with open(path, "rb") as f:
            info["md5_file"] = hashlib.md5(f.read()).hexdigest()

        # verify() pega cabeçalhos inválidos; load() pega arquivos truncados
        with Image.open(path) as img:
            img.verify()
        with Image.open(path) as img:
            info["format"] = img.format or ""
            info["mode"] = img.mode
            info["width"], info["height"] = img.size
            img.load()
            arr = np.asarray(img)

        info["md5_pixels"] = hashlib.md5(arr.tobytes()).hexdigest()
        info["pixel_std"] = round(float(arr.std()), 4)
    except Exception as e:
        info["error"] = f"{type(e).__name__}: {e}"
    return info


def list_files(folder):
    files = []
    for root, _, names in os.walk(folder):
        for name in names:
            files.append(os.path.join(root, name))
    return sorted(files)


def read_label_csv(csv_path):
    """Devolve lista de (image_id, labels) de um CSV de rótulos."""
    rows = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            try:
                labels = ast.literal_eval(row["labels"])
            except (ValueError, SyntaxError):
                labels = None
            rows.append((row["image_id"], labels))
    return rows


def duplicate_groups(records, key):
    groups = defaultdict(list)
    for r in records:
        if r[key]:
            groups[r[key]].append(r)
    return {k: v for k, v in groups.items() if len(v) > 1}


def audit_group(name, records, other_files, label_rows, expected_size):
    """Calcula as métricas de um grupo (images, splits/train, ...). Devolve (resumo, problemas)."""
    problems = []

    def flag(rec_path, kind, detail=""):
        problems.append({"grupo": name, "problema": kind, "arquivo": rec_path, "detalhe": detail})

    ok = [r for r in records if not r["error"]]
    corrupted = [r for r in records if r["error"]]
    for r in corrupted:
        flag(r["path"], "corrompida", r["error"])

    wrong_size = [r for r in ok if (r["width"], r["height"]) != expected_size]
    for r in wrong_size:
        flag(r["path"], "dimensao_inesperada", f'{r["width"]}x{r["height"]}')

    not_rgb = [r for r in ok if r["mode"] != "RGB"]
    for r in not_rgb:
        flag(r["path"], "modo_nao_rgb", r["mode"])

    wrong_format = [r for r in ok if EXPECTED_FORMAT.get(os.path.splitext(r["path"])[1].lower()) != r["format"]]
    for r in wrong_format:
        flag(r["path"], "extensao_diverge_do_formato", r["format"])

    constant = [r for r in ok if r["pixel_std"] == 0]
    for r in constant:
        flag(r["path"], "imagem_constante", "todos os pixels iguais")

    for p in other_files:
        flag(p, "arquivo_nao_imagem")

    # Nome duplicado = mesmo nome (sem extensão, ignorando maiúsculas) em qualquer subpasta do grupo
    for r in records:
        r["stem"] = os.path.splitext(os.path.basename(r["path"]))[0]
        r["stem_lower"] = r["stem"].lower()
    dup_names = duplicate_groups(records, "stem_lower")
    for stem, recs in dup_names.items():
        for r in recs:
            flag(r["path"], "nome_duplicado", stem)

    dup_file = duplicate_groups(ok, "md5_file")
    dup_pixels = duplicate_groups(ok, "md5_pixels")
    for gid, (h, recs) in enumerate(sorted(dup_pixels.items()), 1):
        for r in recs:
            flag(r["path"], "conteudo_duplicado", f"grupo_{gid} ({len(recs)} arquivos)")

    # Consistência com os CSVs de rótulos
    csv_ids = [i for i, _ in label_rows]
    csv_id_set = set(csv_ids)
    img_id_set = {r["stem"] for r in records}
    dup_csv_ids = [i for i, c in Counter(csv_ids).items() if c > 1]
    missing_image = sorted(csv_id_set - img_id_set)
    missing_label = sorted(img_id_set - csv_id_set)
    bad_labels = [i for i, labels in label_rows if not labels]
    for i in missing_image:
        flag(i, "rotulo_sem_imagem")
    for i in missing_label:
        flag(i, "imagem_sem_rotulo")
    for i in dup_csv_ids:
        flag(i, "id_duplicado_no_csv")
    for i in bad_labels:
        flag(i, "rotulo_vazio_ou_invalido")

    w, h = expected_size
    summary = {
        "grupo": name,
        "total_arquivos_imagem": len(records),
        f"dimensao_{w}x{h}": len(ok) - len(wrong_size),
        "dimensao_diferente": len(wrong_size),
        "corrompidas": len(corrupted),
        "modo_nao_rgb": len(not_rgb),
        "extensao_diverge_do_formato": len(wrong_format),
        "imagens_constantes": len(constant),
        "arquivos_nao_imagem": len(other_files),
        "nomes_duplicados_grupos": len(dup_names),
        "nomes_duplicados_arquivos": sum(len(v) for v in dup_names.values()),
        "conteudo_duplicado_bytes_grupos": len(dup_file),
        "conteudo_duplicado_bytes_excedentes": sum(len(v) - 1 for v in dup_file.values()),
        "conteudo_duplicado_pixels_grupos": len(dup_pixels),
        "conteudo_duplicado_pixels_excedentes": sum(len(v) - 1 for v in dup_pixels.values()),
        "linhas_csv_rotulos": len(label_rows),
        "ids_duplicados_no_csv": len(dup_csv_ids),
        "rotulos_sem_imagem": len(missing_image),
        "imagens_sem_rotulo": len(missing_label),
        "rotulos_vazios_ou_invalidos": len(bad_labels),
        "tamanho_total_mb": round(sum(r["bytes"] for r in records) / 1024 ** 2, 2),
    }
    return summary, problems


def write_csv(path, rows, fieldnames=None):
    fieldnames = fieldnames or (list(rows[0].keys()) if rows else [])
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(os.path.dirname(script_dir))   # scripts/etapa1/ -> raiz do projeto

    parser = argparse.ArgumentParser(description="Auditoria de integridade das imagens do MLRSNet")
    parser.add_argument("--root", default=os.path.join(project_root, "data", "raw", "MLRSNet"), help="Pasta raiz do MLRSNet")
    parser.add_argument("--out", default=os.path.join(project_root, "outputs", "audit_mlrsnet"), help="Pasta de saída dos CSVs")
    parser.add_argument("--size", type=int, nargs=2, default=[256, 256], metavar=("W", "H"), help="Dimensão esperada")
    parser.add_argument("--workers", type=int, default=os.cpu_count(), help="Processos em paralelo")
    args = parser.parse_args()

    expected_size = tuple(args.size)
    os.makedirs(args.out, exist_ok=True)

    # Cada grupo: (nome, pasta das imagens, CSVs de rótulos)
    labels_dir = os.path.join(args.root, "labels")
    groups = [("images", os.path.join(args.root, "images"),
               [os.path.join(labels_dir, f) for f in sorted(os.listdir(labels_dir))] if os.path.isdir(labels_dir) else [])]
    splits_dir = os.path.join(args.root, "splits")
    if os.path.isdir(splits_dir):
        for split in sorted(os.listdir(splits_dir)):
            groups.append((f"splits/{split}", os.path.join(splits_dir, split, "images"),
                           [os.path.join(splits_dir, split, f"{split}_labels.csv")]))

    group_files, group_other = {}, {}
    for name, folder, _ in groups:
        files = list_files(folder)
        group_files[name] = [p for p in files if os.path.splitext(p)[1].lower() in IMG_EXTS]
        group_other[name] = [p for p in files if os.path.splitext(p)[1].lower() not in IMG_EXTS]

    all_paths = [p for name, _, _ in groups for p in group_files[name]]
    print(f"Inspecionando {len(all_paths)} imagens com {args.workers} processos...")
    by_path = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, info in enumerate(pool.map(inspect_image, all_paths, chunksize=256), 1):
            by_path[info["path"]] = info
            if i % 20000 == 0:
                print(f"  {i}/{len(all_paths)}")

    summaries, problems, per_image, dims, per_class = [], [], [], [], []
    for name, folder, label_csvs in groups:
        records = [by_path[p] for p in group_files[name]]
        label_rows = [row for c in label_csvs if os.path.isfile(c) for row in read_label_csv(c)]
        summary, probs = audit_group(name, records, group_other[name], label_rows, expected_size)
        summaries.append(summary)
        problems.extend(probs)

        for (w, h), n in sorted(Counter((r["width"], r["height"]) for r in records if not r["error"]).items()):
            dims.append({"grupo": name, "largura": w, "altura": h, "quantidade": n})

        for r in records:
            per_image.append({**r, "grupo": name, "path": os.path.relpath(r["path"], args.root)})

        if name == "images":
            by_class = defaultdict(list)
            for r in records:
                by_class[os.path.basename(os.path.dirname(r["path"]))].append(r)
            for cls, recs in sorted(by_class.items()):
                good = [r for r in recs if not r["error"]]
                per_class.append({
                    "classe": cls,
                    "total": len(recs),
                    f"dimensao_{expected_size[0]}x{expected_size[1]}": sum((r["width"], r["height"]) == expected_size for r in good),
                    "dimensao_diferente": sum((r["width"], r["height"]) != expected_size for r in good),
                    "corrompidas": len(recs) - len(good),
                })

    for p in problems:
        if os.path.isabs(p["arquivo"]):
            p["arquivo"] = os.path.relpath(p["arquivo"], args.root)

    # Checagens entre grupos: vazamento entre splits e cobertura splits x images (por conteúdo dos pixels)
    hashes = {name: {by_path[p]["md5_pixels"] for p in group_files[name]} - {""} for name, _, _ in groups}
    split_names = [n for n in hashes if n.startswith("splits/")]
    cross = []
    for i, a in enumerate(split_names):
        for b in split_names[i + 1:]:
            cross.append({"checagem": f"conteudo em comum entre {a} e {b} (vazamento)", "quantidade": len(hashes[a] & hashes[b])})
    if split_names:
        union = set().union(*(hashes[n] for n in split_names))
        cross.append({"checagem": "imagens distintas em images/", "quantidade": len(hashes["images"])})
        cross.append({"checagem": "imagens distintas na uniao dos splits", "quantidade": len(union)})
        cross.append({"checagem": "conteudo de images/ ausente dos splits", "quantidade": len(hashes["images"] - union)})
        cross.append({"checagem": "conteudo dos splits ausente de images/", "quantidade": len(union - hashes["images"])})

    # Resumo transposto (uma métrica por linha, um grupo por coluna) já no formato de tabela
    metrics = [k for k in summaries[0] if k != "grupo"]
    summary_table = [{"metrica": m, **{s["grupo"]: s[m] for s in summaries}} for m in metrics]

    write_csv(os.path.join(args.out, "resumo.csv"), summary_table)
    write_csv(os.path.join(args.out, "dimensoes.csv"), dims, ["grupo", "largura", "altura", "quantidade"])
    write_csv(os.path.join(args.out, "por_classe.csv"), per_class)
    write_csv(os.path.join(args.out, "checagens_cruzadas.csv"), cross, ["checagem", "quantidade"])
    write_csv(os.path.join(args.out, "problemas.csv"), problems, ["grupo", "problema", "arquivo", "detalhe"])
    write_csv(os.path.join(args.out, "por_imagem.csv"), per_image,
              ["grupo", "path", "bytes", "width", "height", "mode", "format", "md5_file", "md5_pixels", "pixel_std", "error"])

    col = max(len(m) for m in metrics) + 2
    print("\n" + "metrica".ljust(col) + "".join(s["grupo"].rjust(20) for s in summaries))
    for row in summary_table:
        print(row["metrica"].ljust(col) + "".join(str(row[s["grupo"]]).rjust(20) for s in summaries))
    print()
    for c in cross:
        print(f'{c["checagem"]}: {c["quantidade"]}')
    print(f"\nCSVs salvos em {args.out}")


if __name__ == "__main__":
    main()
