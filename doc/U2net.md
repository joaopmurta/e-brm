# Auditoria do U²-Net: modelo, carga, uso nos grafos, alternativas e fine-tuning

Arquivos analisados: `u2net.py`, `graph_utils.py` e `dataset_parallel.py` (enviados antes).

## Veredito

1. **O modelo está correto.** `u2net.py` reproduz a arquitetura do U²-Net original (RSU-7 a RSU-4F, seis saídas laterais e a saída fundida). Os pesos oficiais carregam sem adaptação.
2. **O uso no `graph_utils.py` é funcional, mas tem falhas de método**: normalização min-max por recorte, caixa sem margem de contexto, recorte deformado para 320×320 e uma máscara usada só como voto por superpixel.
3. **O U²-Net provavelmente não é o modelo mais adequado ao que você quer.** Ele é um detector de *saliência* de objetos, treinado em fotos comuns (DUTS), sem saber qual é o objeto da caixa. Para "dada esta caixa, devolva o contorno do objeto dentro dela" existem modelos feitos para isso (a família SAM com caixa como prompt) e uma adaptação própria do U²-Net que recebe a caixa como entrada.
4. **Não sabemos se a máscara precisa ser tão boa.** Os nós do grafo têm só cor média, desvio de cor e centroide. Antes de investir em fine-tuning, meça quanto a máscara melhora o resultado sobre a caixa retangular (configuração i da matriz).

---

## 1. Como o U²-Net entra no pipeline hoje

| Etapa | Arquivo | O que acontece |
| --- | --- | --- |
| Instanciação | `dataset_parallel.py` (`init_worker_vision`) | `U2NET(3, 1)`; se `saved_models/u2net/u2net.pth` existir, `load_state_dict(torch.load(...))`; depois `.to(device)` e `.eval()` |
| Import | `dataset_parallel.py` | `try: from u2net import U2NET; except ImportError: pass` |
| Entrada | `graph_utils.py` | Recorte da caixa do detector, `Resize((320, 320))`, `ToTensor`, normalização ImageNet |
| Saída | `graph_utils.py` | `d0, _, _, _, _, _, _ = u2net(crop)`; `d0[:, 0]`, normalização min-max, interpolação para o tamanho do recorte, limiar 0,5 |
| Uso | `graph_utils.py` | Os superpixels cobertos em mais de 50% pela máscara votam a favor da caixa; a máscara em si é descartada |

---

## 2. O modelo (`u2net.py`)

**Correto.** Conferi contra a implementação original: `REBNCONV` (conv + BN + ReLU), `RSU7`/`RSU6`/`RSU5`/`RSU4`/`RSU4F` com os mesmos canais e dilatações, `U2NET` com estágios `(3→64)`, `(64→128)`, `(128→256)`, `(256→512)`, `(512→512)`, `(512→512)` e decodificador simétrico, seis convoluções laterais e `outconv` de fusão. O `forward` devolve **sete** tensores já com sigmoide: `d0` (fusão) e `d1` a `d6` (laterais). O seu desempacotamento `d0, _, _, _, _, _, _` está certo.

**Observações (sem necessidade de correção):**
- `F.upsample` e `F.sigmoid` são chamadas obsoletas e geram avisos. `F.interpolate(..., mode='bilinear', align_corners=False)` e `torch.sigmoid` são equivalentes; só troque se for testar que a saída fica idêntica.
- O `U2NETP` (versão pequena, ~4,7 MB, contra ~176 MB do `U2NET`) está incluído e é um candidato para acelerar a geração.
- Os pesos oficiais (`u2net.pth`) foram treinados no DUTS-TR, um conjunto de detecção de objetos salientes em **fotos**.

---

## 3. Instanciação e carga do `.pth`

**Certo:**
- `.eval()` depois da carga, essencial por causa do BatchNorm (o modelo roda com um recorte por vez).
- `load_state_dict` estrito (o padrão): falha se as chaves não baterem.
- `map_location=device`, que evita erro ao carregar em GPU.

**Errado ou arriscado:**

| # | Problema | Efeito | Correção |
| --- | --- | --- | --- |
| U1 | `if os.path.exists(path): load_state_dict(...)`, e sem o arquivo o código segue | O U²-Net roda com **pesos aleatórios**, sem erro. As máscaras são lixo e o E-RAG "funciona" | Levantar exceção se o arquivo não existir |
| U2 | `try/except ImportError: pass` no import | Sem o módulo, o initializer do Pool quebra com `NameError` e os workers reiniciam em loop | Deixar o `ImportError` estourar |
| U3 | Nada garante que o `.pth` é o oficial | Um arquivo corrompido ou de outra variante carrega mal ou não carrega | Registrar o hash SHA-256 do arquivo no manifesto |
| U4 | `saved_models/u2net/` enquanto CLIP e detector ficam em `models/` | Confusão de caminhos | Um único diretório de modelos, definido em constantes |
| U5 | Cada worker de GPU carrega o modelo inteiro (~176 MB) | Memória duplicada | Aceitável com 2 workers; medir |

**Teste de sanidade da carga (rodar uma vez):** passe uma foto com um objeto óbvio no centro. Com pesos corretos, `d0` tem contraste (desvio padrão sobre os pixels acima de ~0,2 e valores próximos de 0 e de 1). Com pesos aleatórios, `d0` fica quase uniforme em torno de 0,5.

---

## 4. Uso no `graph_utils.py`: o que está certo e o que está errado

### Certo

- Recorte a partir da caixa do detector, já limitada às bordas da imagem.
- Pré-processamento no padrão do modelo: RGB, redimensionamento para 320, média e desvio do ImageNet.
- Uso da saída **fundida** `d0`, que é a saída final do modelo.
- `torch.no_grad()` e interpolação bilinear de volta ao tamanho do recorte.
- Descarte quando a máscara não intersecta nenhum superpixel.
- Uma chamada por caixa (não sobre a imagem inteira), o que evita objetos que o detector não viu.

### Errado ou arriscado

| # | Onde | Problema | Correção |
| --- | --- | --- | --- |
| G1 | Min-max por recorte | `(m - min) / (max - min)` estica **qualquer** saída para [0, 1]. Em textura pura ou em falso positivo do detector, o U²-Net "encontra" um objeto do mesmo jeito. Perde-se a confiança absoluta. (O repositório original faz esse esticamento só para visualizar, não para decidir.) | Usar o `d0` bruto (já é sigmoide). Rejeitar quando `max(d0) < ~0,5`, ou a área da máscara for muito pequena ou muito grande |
| G2 | Sem margem de contexto | A caixa justa deixa o objeto tocando as bordas do recorte. Detectores de saliência foram treinados com objetos rodeados de fundo, e a máscara tende a preencher o recorte | Ampliar a caixa em 10 a 30% por lado antes de recortar |
| G3 | `Resize((320, 320))` | Deforma a proporção do recorte. Recortes pequenos (por exemplo 20×20 px) são ampliados 16×, ficando borrados; recortes grandes são reduzidos | Manter a proporção (com preenchimento) ou impor um tamanho mínimo de recorte com contexto |
| G4 | Pré-processamento | O original divide a imagem pelo **maior valor do recorte** antes de normalizar; o código divide por 255. Pequena diferença de brilho | Testar as duas formas e ver se muda a máscara |
| G5 | Máscara só como voto | A precisão do U²-Net nunca chega ao grafo (item 3.2 do documento do pipeline) | Construir o nó a partir dos pixels da máscara (item 2.8) |
| G6 | Sem limpeza | Sem maior componente conexo nem preenchimento de buracos | Aplicar depois de binarizar |
| G7 | Sem NMS | Caixas duplicadas repetem a chamada do U²-Net e geram máscaras que se sobrepõem | NMS antes do U²-Net e política de `claimed` |
| G8 | Um recorte por chamada | A GPU fica subutilizada | Agrupar os recortes de uma imagem em um lote (o `.eval()` torna isso seguro) |
| G9 | Sem estatísticas | Não se sabe quantas máscaras foram rejeitadas nem a fração de área | Logar `max(d0)`, área da máscara sobre a caixa e a regra de rejeição no CSV por imagem |
| G10 | Classes de região | Para `airport`, `stadium`, `dam`, `golffield`, `harbor` o "objeto" é uma região grande ou um conjunto de coisas. A saliência não é bem definida ali | Tratar essas classes à parte (usar a caixa inteira como máscara, ou uma política própria) |

### Estado das correções (outubro de 2026)

| Item | Estado no código atual |
| --- | --- |
| G1 (min-max), G5 (máscara como nó), G6 (limpeza), G9 (estatísticas) | Implementados (itens 2.7, 2.8 e 2.12 do documento do pipeline) |
| G7 (NMS) | Implementado como opção, desligado por padrão (`nms_iou` em `PARAMS_ERAG`) |
| G2 (margem de contexto) | Existe como parâmetro, `u2net_margem`. **Valor final 0,25, com manter a proporção** (inspeção, 5/11/2026). Ver a seção 4.1 |
| G3 (proporção) | Existe como parâmetro, `u2net_manter_proporcao`, **desligado por padrão** |
| G10 (classes de região) | Parâmetro `classes_caixa_inteira`. **Valor final: só `stadium`** (regra do passo 4, 5/11/2026); a inspeção usou `groundtrackfield`, `harbor` e `stadium`. Ver a seção 4.3 |
| G4 (divisão pelo máximo), G8 (lote) | Não implementados |

### 4.1 Medido: o U²-Net cru ignora caixas justas, em que só aparece o objeto

> **Conferido em 4 de outubro de 2026.** A primeira medição desta seção foi feita em CPU com várias threads, condição em que o U²-Net pode devolver valores errados (seção 4.2). O experimento foi refeito com a correção, com cada caixa medida duas vezes (50 de 50 repetíveis). Os números abaixo são os da repetição; a conclusão não mudou.

**O que foi observado.** Com o min-max removido (G1), a saída bruta do U²-Net passou a decidir se a caixa vira nó-objeto. Na inspeção visual apareceu o caso abaixo, que é o problema G2 acontecendo de fato:

- `airplane_989`, detector COCO: a caixa correta (`airplane`, score 0,59, justa em volta do avião) teve **máximo do `d0` igual a 0,00** e foi rejeitada como "sem objeto". Com 25% de margem em volta da mesma caixa, o máximo sobe para 0,997 e ela é aceita.
- Na mesma imagem, duas caixas erradas (`keyboard`, scores 0,38 e 0,30), que cobriam quase a imagem inteira, tiveram máximo 0,999. A máscara de uma delas contornou o avião corretamente, e o nó do avião entrou no grafo com o rótulo `keyboard`.

Ou seja: o U²-Net enxerga o avião quando há fundo em volta e **não o enxerga quando o recorte é só o avião**. Faz sentido para um detector de saliência: saliente é o que se destaca do entorno, e um recorte justo não tem entorno. O efeito é pior aqui porque o recorte é esticado para 320×320 (G3), então o objeto ocupa o quadro todo.

**Por que isso importa para o método.** Quanto melhor o detector, mais justa é a caixa. O detector finetunado no DIOR deve produzir caixas justas, então este problema tende a **aumentar** com o detector bom, e pode fazer a configuração e (DIOR + U²-Net) perder justamente os objetos bem detectados.

**Experimento.** 14 imagens do treino (2 de cada: `airplane`, `storage_tank`, `harbor_port`, `baseball_diamond`, `tennis_court`, `bridge`, `forest`), detector COCO com `conf` 0,2, U²-Net cru, limiar 0,5. Entrou também a `airplane_989`, do caso acima. Cada caixa com pelo menos 10 px (50 no total) foi recortada com três margens de contexto: 0, 25% e 50% do lado da caixa, de cada lado. A máscara e as regras continuam restritas à caixa original.

| Margem | Aceitas | Rejeitadas: sem objeto (máximo < 0,5) | Rejeitadas: máscara pequena |
| --- | --- | --- | --- |
| 0 (atual) | 13 | 32 | 5 |
| 25% | 20 | 23 | 7 |
| 50% | 21 | 24 | 5 |

Separando pelo tamanho da caixa (quantas passam na regra do máximo):

| Caixa | Total | Margem 0 | Margem 25% | Margem 50% |
| --- | --- | --- | --- | --- |
| Menor que 25% da imagem | 35 | 6 | 14 | 14 |
| 25% da imagem ou mais | 15 | 12 | 13 | 12 |

**Leitura.**

- **O efeito é real e está nas caixas pequenas.** Sem margem, só 6 de 35 caixas pequenas passam; com margem, 14. Nas caixas grandes a margem não muda nada, porque elas já trazem o próprio contexto (e a margem é cortada na borda da imagem).
- **A saída é quase binária.** O máximo do `d0` fica perto de 0 ou perto de 1, raramente no meio. Mexer no limiar de 0,5 não resolve: o modelo ou vê um objeto ou não vê nada.
- **A margem não é um ajuste estável.** Em `airplane_52`, a caixa `airplane` (score 0,95) teve máximo 0,09 sem margem, 0,03 com 25% e 0,93 com 50%. Em `baseball_diamond_291`, uma caixa teve 0,92, depois 1,00, depois 0,30. Nenhuma margem única acerta todos os casos.
- **Limite do experimento.** São 50 caixas, e a maioria das detecções do COCO está errada (`horse`, `toilet`, `keyboard`). "Aceita" aqui significa só "o U²-Net achou algo saliente", não "a máscara está certa". O experimento mostra que o problema existe e que a margem ajuda em parte; não serve para escolher o valor da margem.

**O que foi feito.** O recorte do U²-Net aceita uma margem de contexto (`u2net_margem` em `PARAMS_ERAG`, registrada no manifesto), e a inspeção visual (`scripts/inspect_graphs.py`) tem um controle para ela. O padrão continua 0, para não mudar o método sem uma decisão. *(Decidido em 5 de novembro de 2026: margem 0,25 com manter a proporção, pela regra do passo 3 do `Proximos_passos.md`; `Inspecao_resultado.md`, A3.)*

**O que falta decidir, com o detector DIOR revisado em mãos:**

1. Repetir a medição com caixas do DIOR (corretas e justas) e escolher a margem pela inspeção visual, nunca pelo teste.
2. Testar G3 junto: manter a proporção do recorte, com preenchimento, em vez de esticar para 320×320.
3. Se nenhuma margem for estável, isso é evidência a favor de trocar o segmentador por um que recebe a caixa como entrada (SAM com caixa, ou o U²-Net com canal de caixa da seção 7.3), ou de usar a caixa inteira (configuração i).
4. Uma política intermediária possível: quando o U²-Net não acha nada em uma caixa de **score alto**, usar a caixa inteira em vez de descartar o objeto (`u2net_rejeicao: caixa` já existe; faltaria condicioná-la ao score).

### 4.2 Defeito encontrado: saída não repetível do U²-Net em CPU com várias threads

**O que acontece.** No PyTorch 2.4.1 em CPU, com o backend MKL-DNN ligado e mais de uma thread, as convoluções dilatadas do U²-Net (os blocos RSU-4F) devolvem valores errados, diferentes a cada chamada. Medido com o mesmo recorte, quatro chamadas seguidas:

| Condição | Máximo do `d0` nas quatro chamadas |
| --- | --- |
| 1 thread | 1,00 / 1,00 / 1,00 / 1,00 |
| 3 threads, MKL-DNN ligado | 0,67 / 0,57 / 0,64 / 0,00 |
| 4 threads, MKL-DNN desligado | igual à de 1 thread (diferença de 0,00003) |

Uma única convolução dilatada isolada já reproduz o erro. O Faster R-CNN não é afetado (não usa convolução dilatada).

**O que isso atingiu.**

- **Não atingiu** a geração dos grafos: os workers da Fase 2 rodam com uma thread.
- **Atingiu** tudo que rodou o U²-Net em CPU fora do gerador: a inspeção visual e o experimento da seção 4.1.

**Correção.** A chamada do U²-Net em `detectar_objetos` desliga o MKL-DNN só durante a chamada (`torch.backends.mkldnn.flags(enabled=False)`). Vale para o gerador e para a inspeção; na GPU não tem efeito.

**Cuidado para o servidor.** Antes de confiar em qualquer número, rodar o mesmo recorte duas vezes e conferir que a saída é idêntica. O U²-Net em lote (um lote por imagem) só é válido porque, em `eval()`, a saída de um recorte não depende dos outros do lote; a conferência é a mesma.

### 4.3 Correções depois da inspeção com o detector DIOR (outubro de 2026)

A inspeção de cerca de 20 imagens, com margem 0, 0,25 e 0,5 e com e sem manter a proporção, mostrou problemas que não dependem do recorte. Cada um virou uma regra em `graph_utils.py`, com parâmetro em `PARAMS_ERAG` (registrado no manifesto) e controle na inspeção visual. Os valores são pontos de partida, **ainda não conferidos em imagens reais**: só os testes sintéticos (`tests/test_graph_utils.py`) rodaram.

| O que se viu | Causa | Regra nova | Parâmetro (padrão) |
| --- | --- | --- | --- |
| "Máscara grande" em quadras bem delineadas | A área máxima era medida sobre a caixa; um objeto retangular alinhado à caixa a preenche inteira | A área máxima é medida sobre o recorte com margem: só rejeita quando o U²-Net marca o recorte todo | `u2net_area_max` (0,95; com margem 0 a regra é a antiga) |
| Nó-objeto em uma mancha vizinha ou em uma rebarba | Ficava o maior componente da máscara, mesmo sendo o vizinho | Fica o componente com mais pixels dentro da caixa, e o retângulo envolvente da máscara precisa ter IoU mínimo com a caixa (`rej_desalinhada`) | `u2net_iou_min` (0,5; 0 desliga) |
| Rebarba com o rótulo de um objeto cuja máscara foi tomada por outro | Qualquer sobra de 30 px virava nó | O objeto só vira nó se sobrar uma fração mínima da máscara; do que sobra, fica o maior pedaço | `min_fracao_restante` (0,5; 0 desliga) |
| Superpixel retangular quando a mancha passa da caixa; objeto cortado quando a caixa não o contém todo | A máscara era cortada na caixa | A máscara pode ir até o recorte com margem | `u2net_mascara_na_margem` (ligado) |
| Duas caixas da mesma classe, uma dentro da outra (navio "dentro" do navio) | O NMS não pega caixas aninhadas, de IoU baixo | Caixa da mesma classe com a maior parte dentro de outra de maior score é descartada (`rej_contida`) | `contencao_mesma_classe` (0,8; `None` desliga) |
| Objeto bem detectado some porque o U²-Net não o vê (avião de lado, pontes) | Máscara rejeitada = objeto descartado | Com score alto, o nó-objeto é a caixa inteira (item 4 da seção 4.1) | `u2net_rejeicao: caixa_se_score`, `u2net_rejeicao_score_min` (0,8) |
| Manter a proporção cria uma faixa de preenchimento dentro do quadro | Preenchimento com a cor média | Opção de recorte quadrado com pixels da própria imagem | `u2net_recorte_quadrado` (**desligado**: é uma hipótese a testar na inspeção) |

**Classes de região.** `classes_caixa_inteira` passou a `groundtrackfield`, `harbor` e `stadium`, as três em que a inspeção mostrou máscara pior que a caixa. `airport`, `dam`, `golffield`, `trainstation` e `Expressway-Service-area` ainda não foram vistas pela regra do `Proximos_passos.md` (3 imagens de cada).

**Leitura da inspeção.** Nenhuma combinação de margem e proporção serviu a todas as classes (aviões: proporção e 0,5; quadras: sem proporção; ponte: só proporção e 0,25), e a margem 0 foi a pior em todas. A comparação entre com e sem proporção estava contaminada pela regra da área máxima, então precisa ser refeita com as regras acima. Se continuar sem configuração estável, vale o item 3 da seção 4.1: testar um segmentador que recebe a caixa (SAM com caixa).

**Contagens novas** no `estatisticas.csv`: `rej_contida`, `rej_desalinhada` e `n_caixa_inteira` (objetos cujo nó é a caixa inteira, por classe de região, por `u2net: nenhum` ou por máscara rejeitada).

---

## 5. O U²-Net é o modelo certo para isso?

**O que ele faz:** encontra a região mais saliente do recorte. **O que você precisa:** o contorno *do objeto da caixa*. As duas coisas coincidem quando o recorte tem um único objeto contrastante no centro, e divergem em:

- **Recortes com mais de um objeto ou com fundo chamativo** (um navio ao lado de um cais claro): o modelo pode escolher o outro.
- **Objetos aninhados** (avião dentro de aeroporto): nada diz ao modelo qual dos dois é o alvo.
- **Domínio:** treinado em fotos com objetos de tamanho médio no centro. Imagens aéreas têm visão superior, contraste baixo e objetos pequenos.
- **Objetos pequenos:** um recorte de poucas dezenas de pixels ampliado para 320 não tem informação para o modelo.

**Onde a precisão da máscara importa:** as features do nó são cor média, desvio de cor e centroide. Uma máscara imperfeita muda pouco esses números; o que ela muda é a contaminação da cor média pelo fundo e, no plano 2.8, o tamanho e a posição do nó. A pergunta central do TCC ("a máscara ajuda?") deve ser respondida cedo, comparando a configuração **i** (caixa retangular) com **e** (U²-Net), e não com uma discussão sobre qual modelo de segmentação é o melhor.

---

## 6. Alternativas

| Opção | O que é | A favor | Contra |
| --- | --- | --- | --- |
| **Caixa retangular** (configuração i) | Nó = caixa | Sem modelo extra; é o controle | Contamina o nó com fundo |
| **GrabCut** (OpenCV) inicializado com a caixa | Segmentação clássica, por cor | Sem pesos e barato; um baseline honesto para "vale a pena uma rede?" | Falha com objetos de cor parecida com o fundo |
| **U²-Net cru** (atual) | Saliência, treinado em DUTS | Já integrado | Não usa a caixa; domínio diferente |
| **U²-NetP** | Versão pequena (~4,7 MB) | Mais rápido | Menos preciso; mesmo problema de domínio |
| **IS-Net / DIS, BiRefNet** | Segmentação dicotômica de alta resolução (família do mesmo grupo, e sucessores) | Contornos mais finos | Continuam sendo detectores de objeto principal, sem a caixa como prompt. Confira versões e licenças atuais |
| **SAM / SAM 2 com caixa como prompt** | Modelo de segmentação "de qualquer coisa"; a caixa é o prompt | É feito exatamente para *caixa → máscara*; o codificador roda **uma vez por imagem** e cada caixa custa só um decodificador leve, então pode custar menos que N chamadas do U²-Net; variantes leves (MobileSAM, EfficientSAM) | Modelo grande na versão completa; em imagens aéreas o desempenho zero-shot é bom em objetos compactos e mais fraco em regiões amorfas ou de baixo contraste; a entrada de 256 px é ampliada |
| **SAM 3** | Segmentação por *conceitos*: um substantivo ou exemplo devolve máscaras de **todas** as instâncias; lançado em novembro de 2025, código e pesos abertos | Poderia unir detector e segmentador; avaliações em sensoriamento remoto (2026) apontam boa localização espacial e uma lacuna semântica de domínio | Vocabulário aéreo ainda é o gargalo; troca o desenho do pipeline. Trate como exploratório e confira licença e requisitos |
| **Mask R-CNN** (torchvision `maskrcnn_resnet50_fpn_v2`) | Uma rede devolve caixa, classe e máscara | Elimina o passo do U²-Net e a divergência entre "objeto detectado" e "objeto segmentado"; máscara ciente da classe | Precisa ser treinado com máscaras; as máscaras saem de 28×28 por região (bordas grosseiras); vocabulário restrito aos dados de treino |
| **U²-Net com canal de caixa** (versão própria, ver seção 7) | U²-Net que recebe RGB + máscara binária da caixa | Resolve a ambiguidade de "qual objeto"; reaproveita os pesos pré-treinados; leve | Precisa de fine-tuning e de máscaras de referência |

**Escada de comparação sugerida:** caixa → GrabCut → U²-Net cru → U²-Net finetunado (com canal de caixa) → SAM com caixa (teto de qualidade da máscara). Cada degrau responde uma pergunta:

- Se GrabCut ≈ U²-Net, a rede não se paga.
- Se SAM ≫ U²-Net em IoU de máscara mas a acurácia do E-RAG é igual, **a qualidade da máscara não é o gargalo**, e não vale gastar tempo com fine-tuning de segmentador.
- Se SAM melhora a acurácia, a máscara importa e o U²-Net atual está limitando o método.

Dado o seu prazo, sugiro rodar no piloto só **caixa (i)**, **U²-Net cru (e)** e **um** modelo de teto (SAM leve com caixa). GrabCut é opcional e barato.

---

## 7. Fine-tuning do U²-Net

### 7.1 Dados de referência

O DIOR só tem caixas, então as máscaras vêm de outro lugar:

| Fonte | O que é | Observação |
| --- | --- | --- |
| **iSAID** | Máscaras de instância sobre imagens do DOTA, 15 classes (avião, navio, tanque, quadras, campo de atletismo, porto, ponte, veículos, helicóptero, rotatória, piscina…), com cerca de 2,8 mil imagens e mais de 650 mil instâncias (confira números e licença) | Máscaras reais; sobreposição parcial com as classes do DIOR |
| **NWPU VHR-10** | Cerca de 800 imagens, 10 classes, com máscaras de instância | Pequeno, bom para avaliação |
| **Máscaras pseudo-rotuladas por SAM sobre as caixas do DIOR** | SAM com caixa como prompt gera a máscara de cada instância (~190 mil instâncias, 20 classes) | Cobre o vocabulário do DIOR; qualidade não é perfeita. Existem conjuntos públicos construídos assim (por exemplo o SAMRS), a verificar. Meça o IoU contra o iSAID na interseção das classes |

Use só as partições de treino e reserve validação. Confira a licença de cada conjunto.

### 7.2 Como montar os exemplos

- **Simule o detector.** Para cada instância, sorteie uma caixa perturbada (lados ×0,8 a ×1,2, deslocamento de até ±10% do tamanho) e some uma margem de 10 a 30%. O modelo passa a ver caixas imperfeitas, como as do detector.
- Recorte, redimensione (com preenchimento para manter a proporção) e monte o alvo: a máscara **da instância da caixa**.
- Outros objetos dentro do recorte contam como fundo. Isso só é aprendível se o modelo souber qual é o alvo, daí o canal de caixa (7.3).
- Augmentation: flips, rotações de 90°, escala, variação de cor e um desfoque por redução e ampliação (imita imagens ampliadas do MLRSNet).

### 7.3 Versão própria: U²-Net com canal de caixa

A entrada passa a ter 4 canais: RGB mais uma máscara binária (ou gaussiana) da caixa, na posição em que ela aparece no recorte. Inicialização a partir dos pesos oficiais:

```python
import torch
from u2net import U2NET

def build_u2net_box(pretrained_path, device):
    model = U2NET(in_ch=4, out_ch=1)
    state = torch.load(pretrained_path, map_location="cpu")
    key = "stage1.rebnconvin.conv_s1.weight"          # forma [64, 3, 3, 3] no original
    w3 = state[key]
    w4 = torch.zeros(w3.shape[0], 4, *w3.shape[2:])
    w4[:, :3] = w3                                     # canal de caixa começa com peso zero
    state[key] = w4
    model.load_state_dict(state)                       # estrito: só essa chave mudou de forma
    return model.to(device)
```

Com peso zero no canal novo, o modelo começa idêntico ao original e aprende a usar a caixa durante o fine-tuning. Uma variante posterior pode receber também a classe do detector (por exemplo, um vetor somado às features), mas comece sem ela.

### 7.4 Perda e treino

Pontos de partida, a ajustar na validação:

- **Perda:** a do original (BCE somada sobre `d0` a `d6`), mais um termo de Dice ou IoU sobre `d0`, porque objetos pequenos são dominados pelo fundo na BCE.
- **Otimizador:** Adam com `lr≈1e-4` (o treino original usa 1e-3 a partir do zero), lote de 8 a 16, cosseno, 20 a 50 mil iterações amostrando instâncias.
- **BatchNorm:** com lote pequeno (< 8), congele as estatísticas (modo `eval` nas BN); com lote maior, deixe em `train`.
- **Precisão mista** é aceitável; **semente**, manifesto e um único checkpoint "melhor" pela validação.
- Nunca use imagens de validação ou teste do MLRSNet para treinar o segmentador.

### 7.5 Como avaliar (independente do MLRSNet)

Em iSAID/NWPU (validação), com caixas perturbadas:

- **IoU e Dice** por classe e por tamanho de objeto (pequeno, médio, grande);
- **F-medida de borda** (opcional);
- robustez à perturbação da caixa;
- **referência obrigatória:** o IoU da própria **caixa retangular** como máscara. Se o U²-Net não supera claramente a caixa nos objetos pequenos, ele não está agregando.

Depois, o efeito **no E-RAG**: a acurácia da configuração com o segmentador comparado à caixa (i) e ao U²-Net cru (e), com intervalo de confiança pareado (documento de treino e teste).

---

## 8. O que falta

1. Correção dos itens U1 a U3 e G1 a G3.
2. Teste de sanidade da carga (seção 3) e hash do `.pth` no manifesto.
3. Benchmark de máscaras independente (iSAID ou NWPU VHR-10) com caixa, GrabCut, U²-Net cru e SAM.
4. Estatísticas por imagem das máscaras (item G9) no CSV de geração.
5. Política para classes de região e objetos aninhados (documento do detector, item D5).
6. Decisão baseada em evidência sobre manter o U²-Net, trocar por SAM com caixa ou treinar a versão com canal de caixa.

---

## 9. Ordem sugerida

1. Corrigir U1 a U3 e G1 a G3 (sigmoide bruto, margem, proporção, falha sem pesos) e rodar o teste de sanidade.
2. Montar o benchmark de máscaras e medir caixa, U²-Net cru (com min-max e com sigmoide bruto) e SAM com caixa.
3. Rodar no piloto as configurações **i** (caixa) e **e** (U²-Net), e, se o benchmark mostrar diferença grande, uma configuração com SAM.
4. **Decidir:**
   - U²-Net ≈ caixa na acurácia do E-RAG → o U²-Net não se paga; simplifique o método e relate o resultado.
   - SAM melhora a acurácia → a máscara importa; considere SAM com caixa como segmentador padrão.
   - U²-Net melhora a acurácia e o SAM não acrescenta → fine-tune do U²-Net com canal de caixa é o passo seguinte.
5. Congelar o segmentador (pesos, hash, limiar, margem, regras de rejeição) e registrá-lo no manifesto da geração.

**Critério de aceite:** IoU por classe e por tamanho reportado para caixa, U²-Net e a alternativa escolhida; pesos verificados na inicialização; estatísticas de máscara por imagem no CSV; decisão registrada com os números.