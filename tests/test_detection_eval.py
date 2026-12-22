"""
Testes do mAP (src/utils/detection_eval.py) e das transformações de caixas do DIOR.

    python tests/test_detection_eval.py
"""
import os
import sys
import torch

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.utils.detection_eval import average_precision, mean_average_precision, FAIXAS
from src.utils.dior import DIORDataset

def caixas(*lista):
    return torch.tensor(lista, dtype=torch.float32).reshape(-1, 4)

def gab(boxes, labels):
    return {"boxes": caixas(*boxes), "labels": torch.tensor(labels)}

def pred(boxes, labels, scores):
    return {"boxes": caixas(*boxes), "labels": torch.tensor(labels), "scores": torch.tensor(scores)}

def test_deteccao_perfeita():
    g = [gab([[0, 0, 10, 10], [20, 20, 40, 40]], [1, 2])]
    p = [pred([[0, 0, 10, 10], [20, 20, 40, 40]], [1, 2], [0.9, 0.8])]
    mAP, por_classe = mean_average_precision(p, g, n_classes=3)
    assert abs(mAP - 1.0) < 1e-6 and por_classe[1] == (1.0, 1)

def test_sem_deteccao_e_classe_ausente():
    g = [gab([[0, 0, 10, 10]], [1])]
    p = [pred([], [], [])]
    assert average_precision(p, g, classe=1) == (0.0, 1)
    assert average_precision(p, g, classe=2) == (None, 0)        # classe sem objetos não entra na média

def test_falso_positivo_antes_do_acerto():
    # Um erro com score maior que o acerto: precisão 1/2 quando a revocação chega a 1 -> AP = 0,5.
    g = [gab([[0, 0, 10, 10]], [1])]
    p = [pred([[50, 50, 60, 60], [0, 0, 10, 10]], [1, 1], [0.9, 0.8])]
    ap, _ = average_precision(p, g, classe=1)
    assert abs(ap - 0.5) < 1e-6

def test_duplicata_conta_como_erro_e_iou_baixo_tambem():
    g = [gab([[0, 0, 10, 10]], [1])]
    p = [pred([[0, 0, 10, 10], [0, 0, 10, 10], [0, 0, 4, 4]], [1, 1, 1], [0.9, 0.8, 0.7])]
    ap, _ = average_precision(p, g, classe=1)
    assert abs(ap - 1.0) < 1e-6                                   # o acerto vem primeiro; os erros vêm depois da revocação 1

def test_faixa_de_tamanho():
    # Um objeto pequeno (10x10) detectado e um grande (200x200) perdido.
    g = [gab([[0, 0, 10, 10], [100, 100, 300, 300]], [1, 1])]
    p = [pred([[0, 0, 10, 10]], [1], [0.9])]
    assert average_precision(p, g, 1, faixa=FAIXAS["pequeno"]) == (1.0, 1)
    assert average_precision(p, g, 1, faixa=FAIXAS["grande"]) == (0.0, 1)
    assert abs(average_precision(p, g, 1)[0] - 0.5) < 1e-6

def test_augmentation_mantem_a_caixa_sobre_o_objeto():
    # Imagem preta com um retângulo branco; depois das transformações, a caixa tem de continuar em cima dele.
    ds = DIORDataset.__new__(DIORDataset)
    import random
    from torchvision.transforms import ColorJitter
    ds.cor = ColorJitter(0, 0, 0)
    for seed in range(20):
        ds.sorteio = random.Random(seed)
        img = torch.zeros(3, 80, 120)
        img[:, 10:30, 20:70] = 1.0
        nova, boxes = ds.aumentar(img, caixas([20, 10, 70, 30]))
        x1, y1, x2, y2 = (int(round(float(v))) for v in boxes[0])
        assert nova[:, y1:y2, x1:x2].mean() > 0.8, (seed, boxes)
        fora = nova.clone(); fora[:, y1:y2, x1:x2] = 0
        assert fora.mean() < 0.02, (seed, boxes)

if __name__ == "__main__":
    testes = [f for nome, f in sorted(globals().items()) if nome.startswith("test_")]
    for teste in testes:
        teste()
        print(f"ok  {teste.__name__}")
    print(f"{len(testes)} testes passaram")
