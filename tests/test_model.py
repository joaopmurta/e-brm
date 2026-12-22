"""
Testes de aceite do modelo (doc/Model_Validation.md, tabela "Testes de aceite", 1 a 8).
Rodam com grafos sintéticos, sem dataset e sem GPU. Valem para o BRM e para a GCN.

    python tests/test_model.py
"""
import os
import sys
import pytest
import torch
from torch_geometric.data import Data, Batch

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
BRMv2 = pytest.importorskip("models.brm").BRMv2
from models.gcn import GCN

N_CENAS, N_OBJETOS = 46, 60
MODELOS = {"brm": BRMv2, "gcn": GCN}


def grafo(n_nos=50, n_objetos=3, seed=0):
    """Grafo aleatório com o contrato de dados do gerador: x bruto em 0-255, clip de norma 1 nos nós-objeto."""
    g = torch.Generator().manual_seed(seed)
    x = torch.rand(n_nos, 8, generator=g) * 255
    pares = torch.randint(0, n_nos, (2, 3 * n_nos), generator=g)
    pares = pares[:, pares[0] != pares[1]]
    edge_index = torch.cat([pares, pares.flip(0)], dim=1) if n_nos > 1 else torch.empty((2, 0), dtype=torch.long)
    edge_attr = torch.rand(edge_index.shape[1], 1, generator=g)
    is_object = torch.zeros(n_nos, 1)
    is_object[n_nos - n_objetos:] = 1 if n_objetos else 0
    clip = torch.randn(n_nos, 512, generator=g)
    clip = clip / clip.norm(dim=1, keepdim=True) * is_object
    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr, is_object=is_object, clip=clip,
                y=torch.randint(0, N_CENAS, (1,), generator=g))

def criar(nome, use_clip=True, use_is_object=True, seed=0):
    torch.manual_seed(seed)
    return MODELOS[nome](8, N_CENAS, N_OBJETOS, use_clip=use_clip, use_is_object=use_is_object)

def rodar(model, dados):
    lote = dados if hasattr(dados, "batch") and dados.batch is not None else Batch.from_data_list([dados])
    return model(lote.x, lote.edge_index, lote.edge_attr, lote.batch, clip=lote.clip, is_object=lote.is_object)

def aquecer(model):
    """Alguns passos em modo de treino, para as estatísticas das BatchNorm saírem do valor inicial."""
    model.train()
    for seed in range(5):
        rodar(model, Batch.from_data_list([grafo(seed=100 * seed + i) for i in range(8)]))
    return model.eval()

def test_1_invariancia_ao_lote():
    for nome in MODELOS:
        model = aquecer(criar(nome))
        alvo = grafo(seed=1)
        sozinho, _ = rodar(model, alvo)
        no_lote, _ = rodar(model, Batch.from_data_list([alvo] + [grafo(n_nos=30 + 5 * i, seed=10 + i) for i in range(7)]))
        assert (sozinho[0] - no_lote[0]).abs().max() < 1e-4, nome   # antes da correção do P2, a diferença era grande

def test_2_invariancia_a_permutacao():
    for nome in MODELOS:
        model = aquecer(criar(nome))
        g = grafo(seed=2)
        ordem = torch.randperm(g.x.shape[0], generator=torch.Generator().manual_seed(0))
        posicao = torch.empty_like(ordem); posicao[ordem] = torch.arange(len(ordem))
        ordem_arestas = torch.randperm(g.edge_index.shape[1], generator=torch.Generator().manual_seed(1))
        permutado = Data(x=g.x[ordem], is_object=g.is_object[ordem], clip=g.clip[ordem],
                         edge_index=posicao[g.edge_index][:, ordem_arestas], edge_attr=g.edge_attr[ordem_arestas])
        assert (rodar(model, g)[0] - rodar(model, permutado)[0]).abs().max() < 1e-4, nome

def test_3_gradiente_em_todos_os_parametros():
    for nome in MODELOS:
        model = criar(nome).train()
        cena, objetos = rodar(model, Batch.from_data_list([grafo(seed=i) for i in range(8)]))
        (cena.sum() + objetos.sum()).backward()
        sem_gradiente = [n for n, p in model.named_parameters() if p.grad is None or p.grad.abs().sum() == 0]
        # Exceção conhecida (P5): o Grapher descarta a aresta atualizada pela convolução, então
        # a normalização dessa saída (bn_edge_e) fica sem gradiente. Se um dia a aresta passar
        # a ser propagada entre os blocos, esta exceção tem de sair.
        sem_gradiente = [n for n in sem_gradiente if ".conv.bn_edge_e." not in n]
        assert not sem_gradiente, (nome, sem_gradiente)             # pegava o antigo edge_emb2

def test_4_grafos_degenerados():
    for nome in MODELOS:
        model = aquecer(criar(nome))
        sem_arestas = grafo(n_nos=10, seed=3)
        sem_arestas.edge_index, sem_arestas.edge_attr = torch.empty((2, 0), dtype=torch.long), torch.empty((0, 1))
        um_no = grafo(n_nos=1, n_objetos=1, seed=4)
        for g in (sem_arestas, um_no, Batch.from_data_list([sem_arestas, um_no, grafo(seed=5)])):
            cena, objetos = rodar(model, g)
            assert torch.isfinite(cena).all() and torch.isfinite(objetos).all(), nome

def test_5_clip_zerado_igual_a_sem_clip():
    # Base do controle j: com o mesmo estado, use_clip com vetor zero dá exatamente a saída de use_clip=False.
    for nome in MODELOS:
        com = criar(nome, use_clip=True, use_is_object=False)
        sem = criar(nome, use_clip=False, use_is_object=False)
        sem.load_state_dict({k: v for k, v in com.state_dict().items() if not k.startswith("node_encoder.clip")})
        com, sem = com.eval(), sem.eval()
        g = grafo(seed=6)
        g.clip = torch.zeros_like(g.clip)
        assert torch.equal(rodar(com, g)[0], rodar(sem, g)[0]), nome

def test_6_clip_chega_ao_logit():
    for nome in MODELOS:
        model = aquecer(criar(nome))
        g = grafo(seed=7)
        antes, _ = rodar(model, g)
        g2 = g.clone()
        novo = torch.randn(512, generator=torch.Generator().manual_seed(9))
        g2.clip[-1] = novo / novo.norm()
        assert (rodar(model, g2)[0] - antes).abs().max() > 1e-6, nome
        # ...e o CLIP de um nó de FUNDO não pode chegar (máscara is_object).
        g3 = g.clone(); g3.clip[0] = novo / novo.norm()
        assert torch.equal(rodar(model, g3)[0], antes), nome

def test_7_escala_dos_ramos():
    # A parcela do CLIP na entrada tem de ser da mesma ordem de grandeza da visual (P1).
    torch.manual_seed(0)
    model = criar("brm").train()
    lote = Batch.from_data_list([grafo(seed=i) for i in range(16)])
    enc = model.node_encoder
    visual = enc.vis(enc.bn_vis(lote.x))
    parcela_clip = enc.clip(lote.clip * enc.clip_scale)[lote.is_object[:, 0] > 0]
    razao = float(parcela_clip.norm(dim=1).mean() / visual.norm(dim=1).mean())
    assert razao > 0.1, razao
    saida = enc(lote.x, lote.clip, lote.is_object)
    assert 0.5 < float(saida.std()) < 2.0                              # sem a escala bruta de 0-255

def test_8_sobreajuste():
    # 64 grafos com rótulos aleatórios: o modelo tem de conseguir decorá-los.
    for nome in MODELOS:
        model = criar(nome).train()
        lote = Batch.from_data_list([grafo(seed=i) for i in range(64)])
        otimizador = torch.optim.Adam(model.parameters(), lr=1e-3)
        for _ in range(200):
            otimizador.zero_grad()
            cena, _ = rodar(model, lote)
            torch.nn.functional.cross_entropy(cena, lote.y).backward()
            otimizador.step()
        model.eval()
        acuracia = float((rodar(model, lote)[0].argmax(1) == lote.y).float().mean())
        assert acuracia > 0.95, (nome, acuracia)

if __name__ == "__main__":
    # Em CPU, o número padrão de threads (todos os núcleos lógicos) deixa o teste 8 muito lento.
    torch.set_num_threads(min(4, torch.get_num_threads()))
    testes = [f for nome, f in sorted(globals().items()) if nome.startswith("test_")]
    for teste in testes:
        teste()
        print(f"ok  {teste.__name__}")
    print(f"{len(testes)} testes passaram")
