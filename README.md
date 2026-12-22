# E-RAG: grafos de superpixels enriquecidos com objetos detectados

> **EN:** Code for my undergraduate thesis (PUC Minas, 2026). Graph neural networks over superpixel region adjacency graphs (RAGs) classify remote sensing scenes, but their nodes only describe what regions *look like*. E-RAG adds a node, with its class, for each object confidently found by a detector. On MLRSNet, with an adapted BRMv2, E-RAG improved accuracy over the RAG by **0.82 percentage points (95% CI [0.62, 1.03])**, in all five seeds. Ablations suggest the gain comes from correctly knowing *which* objects are present, not from object position or shape.
>
> This repository showcases the work and is not set up to run; the third-party BRMv2 model code is not included. To request the full code, email joaopedrodemelomurta@gmail.com.

> **Nota:** este repositório é para exibição do trabalho e não está preparado para ser executado. O código do modelo BRMv2 (de terceiros) não está incluído. Para solicitar acesso ao código completo, escreva para joaopedrodemelomurta@gmail.com.

Código do meu Trabalho de Conclusão de Curso em Ciência da Computação na PUC Minas, desenvolvido no Laboratory of Image and Multimedia Data Science (IMScience).

**E-RAG: Grafos de Adjacência de Regiões Enriquecidos com Objetos Detectados para a Classificação de Cenas de Sensoriamento Remoto**
João Pedro de Melo Murta, João Pedro O. Batisteli, Silvio Jamil F. Guimarães, Zenilton K. G. Patrocínio Jr. (orientador)

![Construção do E-RAG](doc/img/pipeline.png)

*Construção do E-RAG para uma imagem da classe `storage_tank`: superpixels (DISF), objetos detectados (Faster R-CNN), regiões dos nós-objeto pela caixa (acima) ou pela máscara do U²-Net (abaixo) e o grafo final, com os nós-objeto em laranja.*

## A ideia

Uma segmentação em superpixels divide a imagem em regiões topológicas e as liga em um grafo de adjacência (RAG). O grafo sabe como cada região é (cor, textura, forma), mas não o que ela é: um tanque de armazenamento vira só um conjunto de regiões claras e arredondadas.

O E-RAG enriquece semanticamente essa segmentação:

1. **Superpixels:** a imagem é particionada com o DISF e vira um RAG.
2. **Detecção:** um Faster R-CNN ajustado ao conjunto aéreo DIOR localiza os objetos; só os de alta confiança entram.
3. **Nó-objeto:** a região de cada objeto (pela caixa ou pela máscara do U²-Net) sai dos superpixels e vira um nó, marcado como objeto.
4. **Classe:** a classe detectada é codificada pelo vetor textual do CLIP.
5. **Classificação:** o grafo é processado pelo BRMv2, adaptado para receber em ramos distintos os atributos visuais, o vetor da classe e a marca de nó-objeto.

Imagens sem detecção ficam com o RAG intacto, então o método não depende de o detector encontrar todos os objetos.

## Resultados (MLRSNet, 46 cenas)

- O E-RAG superou o RAG em **0,82 ponto percentual** de acurácia (IC 95%: [0,62; 1,03]), nas **cinco sementes**.
- Uma variante exploratória que só informa ao RAG as classes detectadas, **sem nós-objeto**, teve desempenho equivalente.
- A posição e a forma do objeto, o significado do vetor de linguagem e detecções de menor confiança não produziram ganho mensurável.
- No piloto, o ganho se manteve com outra arquitetura de grafos (GCN).

A conclusão é que o ganho vem de **conhecer corretamente os objetos presentes**, e não de inseri-los como nós.

## Estrutura

| Pasta | O que tem |
|---|---|
| `src/graph_builder/` | Geração paralela dos grafos (RAG e E-RAG) |
| `src/utils/` | Dataset de grafos, tabela e injeção do CLIP, avaliação do detector, métricas e controle das execuções |
| `models/` | GCN e U²-Net (o BRMv2 adaptado não está incluído) |
| `scripts/` | Treino, teste, ajuste do detector e do CLIP, auditoria do MLRSNet, análises e inspeção visual |
| `shell/` | Rodadas completas: `generate.sh`, `train.sh`, `test.sh` |
| `configs.yaml` | Matriz de ablação: cada letra é uma configuração (detector, nó-objeto, CLIP) |
| `data/` | Divisões treino/validação/teste e tabelas da auditoria do conjunto |
| `tests/` | Testes do pipeline de grafos, do modelo e da avaliação de detecção |
| `doc/` | Registro de decisões, validações e síntese dos resultados |
| `DISF/` | Submódulo com a implementação do DISF |

## Como foi executado

Referência de como as rodadas foram feitas; sem o BRMv2, o treino não roda a partir deste repositório.

```bash
git clone --recurse-submodules https://github.com/joaopmurta/e-brm.git
cd e-brm
pip install -r requirements.txt      # instale o torch conforme a versão de CUDA
# DISF: instale a partir de DISF/ (ver DISF/README)

python downloaders/download_mlrs.py  # MLRSNet
python downloaders/download_dior.py  # DIOR, para ajustar o detector
python downloaders/download_clip.py

bash shell/generate.sh               # grafos de cada configuração
bash shell/train.sh                  # todas as configurações x sementes
bash shell/test.sh                   # métricas e tabelas em resultados/
```

As rodadas são retomáveis: o que já terminou é pulado e as falhas ficam em `falhas.txt`. Variáveis como `CONFIGS`, `SUBSET` e `EXTRA` escolhem o que rodar (exemplos no topo de cada script).

## Stack

Python · PyTorch · PyTorch Geometric · torchvision (Faster R-CNN) · Hugging Face Transformers (CLIP) · scikit-image · OpenCV · pandas

## Créditos

- **BRMv2:** Batisteli et al., 2025, adaptado neste trabalho (código não incluído).
- **DISF:** Belém et al., 2020.
- **U²-Net:** Qin et al., 2020.
- **Conjuntos de dados:** MLRSNet (Qi et al., 2020) e DIOR (Li et al., 2020).
