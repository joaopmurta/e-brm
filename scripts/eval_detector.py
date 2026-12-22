"""
Avaliação do detector (Detector.md, seção 7).

    python scripts/eval_detector.py --detector dior --dior          # (a) mAP@0,5 no DIOR-test
    python scripts/eval_detector.py --detector dior --mlrsnet       # (b), (c), (d) no MLRSNet
    python scripts/eval_detector.py --detector coco --mlrsnet       # o mesmo com o COCO cru, para comparar

(a) --dior: mAP@0,5 no conjunto de teste do DIOR, geral, por classe e por tamanho do objeto.
(b)-(d) --mlrsnet: em imagens de TREINO ou VALIDAÇÃO do split.json (nunca do teste), para
    cada min_size e cada conf:
      - por classe de cena: % de imagens com pelo menos uma detecção e detecções por imagem
        (nas cenas de paisagem, isso é a taxa de falsos positivos);
      - histograma das classes detectadas;
      - concordância de presença com as tags do MLRSNet (precisão, revocação e F1 por classe
        do detector), SE existir data/tabelas/tabela_1_5.csv com as colunas
        tag_MLRSNet, equivalente_COCO, equivalente_DIOR (a tabela do item 1.5).

Grava em data/validacao/detector_{nome}/.
"""
import os
import sys
import csv
import json
import argparse
from collections import Counter, defaultdict

import torch
from tqdm import tqdm
from torch.utils.data import DataLoader

# Os workers do DataLoader passam os tensores por memória compartilhada. Na estratégia padrão,
# cada tensor em trânsito ocupa um descritor de arquivo, e o limite do servidor (ulimit -n,
# 1.024 no Ubuntu 16.04) estourou na validação. "file_system" não usa descritores.
torch.multiprocessing.set_sharing_strategy("file_system")
import torchvision.transforms as T

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(PROJECT_ROOT)
sys.path.append(os.path.join(PROJECT_ROOT, "src", "graph_builder"))
import dataset_parallel as dp
from src.utils.detection_eval import mean_average_precision, prever, FAIXAS
from src.utils.clip_eval import amostras_do_split
from src.utils.tabelas import mapa_de_tags, TABELA_TAGS

CONFS = (0.15, 0.3, 0.5)
MIN_SIZES = (256, 512, 800)


def gravar_csv(caminho, linhas):
    with open(caminho, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(linhas[0]) if linhas else [])
        writer.writeheader()
        writer.writerows(linhas)

def avaliar_no_dior(detector, classes, device, saida, max_imagens):
    from src.utils.dior import DIORDataset, collate_fn
    teste = DIORDataset("test", max_imagens=max_imagens)
    loader = DataLoader(teste, batch_size=4, shuffle=False, num_workers=4, collate_fn=collate_fn)
    detector.transform.min_size = (800,)
    predicoes, gabaritos = prever(detector, loader, device, descricao="DIOR-test")

    mAP, por_classe = mean_average_precision(predicoes, gabaritos, len(classes))
    resultado = {"n_imagens": len(teste), "mAP50": mAP}
    for nome, faixa in FAIXAS.items():
        resultado[f"mAP50_{nome}"] = mean_average_precision(predicoes, gabaritos, len(classes), faixa=faixa)[0]
    gravar_csv(os.path.join(saida, "dior_por_classe.csv"),
               [{"classe": classes[c], "AP50": round(ap, 4), "n_objetos": n} for c, (ap, n) in sorted(por_classe.items())])
    with open(os.path.join(saida, "dior_test.json"), "w", encoding="utf-8") as f:
        json.dump(resultado, f, indent=2)
    print(json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in resultado.items()}, indent=2))

@torch.no_grad()
def avaliar_no_mlrsnet(detector, classes, nome_detector, device, saida, split, max_por_classe, confs=CONFS, min_sizes=MIN_SIZES):
    amostras, _ = amostras_do_split(split, max_por_classe)
    mapa = mapa_de_tags(nome_detector)
    if mapa is None:
        print(f"[!] {TABELA_TAGS} não existe: a concordância de presença (b) não será calculada.")
    detector.roi_heads.score_thresh = min(confs)

    cenas, sensibilidade, presenca, histograma = [], [], [], []
    for min_size in min_sizes:
        detector.transform.min_size = (min_size,)
        deteccoes = []                                    # por imagem: lista de (classe, score)
        for caminho, _, _ in tqdm(amostras, desc=f"MLRSNet, min_size {min_size}"):
            saida_modelo = detector(T.ToTensor()(dp.ler_imagem(caminho)).unsqueeze(0).to(device))[0]
            deteccoes.append(list(zip(saida_modelo["labels"].tolist(), saida_modelo["scores"].tolist())))

        for conf in confs:
            acima = [[classes[c] for c, s in dets if s >= conf] for dets in deteccoes]
            # (c) Por classe de cena.
            por_cena = defaultdict(list)
            for (_, cena, _), dets in zip(amostras, acima):
                por_cena[cena].append(len(dets))
            for cena, contagens in sorted(por_cena.items()):
                cenas.append({"min_size": min_size, "conf": conf, "classe_cena": cena, "n_imagens": len(contagens),
                              "pct_com_deteccao": round(100 * sum(c > 0 for c in contagens) / len(contagens), 1),
                              "deteccoes_por_imagem": round(sum(contagens) / len(contagens), 2)})
            for classe, n in Counter(c for dets in acima for c in dets).most_common():
                histograma.append({"min_size": min_size, "conf": conf, "classe_detector": classe, "deteccoes": n})

            linha = {"min_size": min_size, "conf": conf,
                     "pct_imagens_com_deteccao": round(100 * sum(len(d) > 0 for d in acima) / len(acima), 1),
                     "deteccoes_por_imagem": round(sum(len(d) for d in acima) / len(acima), 2)}
            # (b) Presença: a classe foi detectada na imagem? x a imagem tem uma tag equivalente?
            if mapa:
                f1s = []
                for classe, tags in sorted(mapa.items()):
                    tem = [bool(tags & set(t)) for _, _, t in amostras]
                    detectou = [classe in dets for dets in acima]
                    vp = sum(a and b for a, b in zip(tem, detectou))
                    precisao = vp / sum(detectou) if sum(detectou) else 0.0
                    revocacao = vp / sum(tem) if sum(tem) else 0.0
                    f1 = 2 * precisao * revocacao / (precisao + revocacao) if precisao + revocacao else 0.0
                    if sum(tem):
                        f1s.append(f1)
                    presenca.append({"min_size": min_size, "conf": conf, "classe_detector": classe, "n_imagens_com_a_tag": sum(tem),
                                     "precisao": round(precisao, 4), "revocacao": round(revocacao, 4), "f1": round(f1, 4)})
                linha["f1_presenca_medio"] = round(sum(f1s) / len(f1s), 4) if f1s else ""
            sensibilidade.append(linha)

    gravar_csv(os.path.join(saida, "mlrsnet_sensibilidade.csv"), sensibilidade)
    gravar_csv(os.path.join(saida, "mlrsnet_por_cena.csv"), cenas)
    gravar_csv(os.path.join(saida, "mlrsnet_histograma.csv"), histograma)
    if presenca:
        gravar_csv(os.path.join(saida, "mlrsnet_presenca.csv"), presenca)
    print(f"\n{len(amostras)} imagens de '{split}'. Resumo por min_size e conf:")
    for linha in sensibilidade:
        print("  ", linha)

def main():
    parser = argparse.ArgumentParser(description="Avaliação do detector no DIOR-test e no MLRSNet")
    parser.add_argument("--detector", required=True, choices=sorted(dp.DETECTORES))
    parser.add_argument("--dior", action="store_true", help="(a) mAP@0,5 no DIOR-test")
    parser.add_argument("--mlrsnet", action="store_true", help="(b)-(d) presença e falsos positivos no MLRSNet")
    parser.add_argument("--split", default="validation", choices=["train", "validation"], help="Conjunto do MLRSNet (nunca o teste)")
    parser.add_argument("--max_por_classe", type=int, default=50, help="Imagens do MLRSNet por classe de cena")
    parser.add_argument("--max_imagens", type=int, default=None, help="Limita o DIOR-test (execução de teste)")
    parser.add_argument("--confs", type=float, nargs="+", default=list(CONFS), help="Limiares de confiança do MLRSNet")
    parser.add_argument("--min_sizes", type=int, nargs="+", default=list(MIN_SIZES), help="min_size do detector no MLRSNet")
    parser.add_argument("--saida", default=None, help="Pasta dos relatórios (padrão: data/validacao/detector_<detector>)")
    args = parser.parse_args()
    if not (args.dior or args.mlrsnet):
        parser.error("escolha --dior e/ou --mlrsnet")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    detector, classes = dp.carregar_detector(args.detector, device)
    saida = args.saida or os.path.join(PROJECT_ROOT, "data", "validacao", f"detector_{args.detector}")
    os.makedirs(saida, exist_ok=True)

    if args.dior:
        if args.detector != "dior":
            parser.error("--dior só faz sentido com --detector dior (as classes do COCO não são as do DIOR)")
        avaliar_no_dior(detector, classes, device, saida, args.max_imagens)
    if args.mlrsnet:
        avaliar_no_mlrsnet(detector, classes, args.detector, device, saida, args.split, args.max_por_classe,
                           tuple(args.confs), tuple(args.min_sizes))
    print(f"\nRelatórios em {saida}")

if __name__ == "__main__":
    main()
