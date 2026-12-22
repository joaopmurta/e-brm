# Kaggle

Atualizado em 5 de novembro de 2026. Sem o servidor, o que precisa de GPU roda no Kaggle; o resto continua no notebook local.

| Onde | O quê |
| --- | --- |
| Kaggle, notebook 01 (`kaggle/01_finetune_detector.ipynb`) | Fine-tuning do detector DIOR e a avaliação dele |
| Local | Decisão do `conf`, inspeção visual e `PARAMS_ERAG` (passos 3 a 5 do `Proximos_passos.md`) |
| Kaggle, notebook 02 (`kaggle/02_gerar_grafos.ipynb`) | Geração de a, b, e, i, todas no mesmo ambiente |
| Kaggle, notebook 03 (`kaggle/03_treinar.ipynb`) | Ajuste dos hiperparâmetros e treinos e testes do piloto (desde 7/11/2026: na CPU daqui, a b levou de 70 a 302 s por época) |
| Local | Tabelas do CLIP, conferência dos grafos e análise dos resultados |

Por que assim: na CPU do notebook, a configuração b levou 14,6 s por imagem (cerca de 93 h para o piloto); o treino da GNN leva cerca de 30 s por época e cabe aqui. Gerar todas as configurações de E-RAG no Kaggle também deixa a tabela de custo (`custo.csv`) comparável: os tempos vêm da mesma máquina.

**Limites do Kaggle**: cerca de 30 h de GPU por semana; uma sessão dura no máximo 12 h, e uma versão que passa disso **perde a saída**. Os notebooks se protegem: cada etapa recebe um prazo e para a tempo de salvar. O que fica em `/kaggle/working` (até 20 GB) vira a saída da versão.

---

## 1. Conta (uma vez)

1. Entre em kaggle.com com a conta `joopedrodemelomurta`.
2. **Verifique o telefone**: *Settings → Phone verification*. Sem isso, o notebook não tem GPU nem internet.

## 2. Token do GitHub (uma vez)

O repositório é privado; o notebook o clona com um token **só de leitura**.

1. GitHub → *Settings → Developer settings → Personal access tokens → Fine-grained tokens → Generate new token*.
2. *Repository access*: **Only select repositories** → `e-brm`. *Permissions → Repository permissions → Contents*: **Read-only**. Validade: 90 dias.
3. Copie o token (ele só aparece uma vez).

O token vai para os *Secrets* de cada notebook do Kaggle (seção 4, passo 4). Ele nunca aparece no código, e o notebook o apaga da configuração do git depois de clonar.

## 3. Pesos do U²-Net (uma vez, só para o notebook 02)

O `u2net.pth` (169 MB) não está no git. Crie um dataset **privado** chamado `ebrm-pesos` com ele:

- **Pelo site**: *Datasets → New Dataset* → arraste `saved_models/u2net/u2net.pth` → título `ebrm-pesos` → *Private* → *Create*.
- **Pelo terminal** (WSL, com o `KAGGLE_API_TOKEN` já configurado):

  ```bash
  mkdir -p ~/ebrm_kaggle_pesos && cp saved_models/u2net/u2net.pth ~/ebrm_kaggle_pesos/
  cat > ~/ebrm_kaggle_pesos/dataset-metadata.json <<'EOF'
  {"title": "ebrm-pesos", "id": "joopedrodemelomurta/ebrm-pesos", "licenses": [{"name": "unknown"}]}
  EOF
  kaggle datasets create -p ~/ebrm_kaggle_pesos      # privado por padrão
  ```

O `kaggle/setup.sh` confere o sha256 do arquivo contra o do notebook local.

**Feito em 5 de novembro de 2026**, pelo terminal: `joopedrodemelomurta/ebrm-pesos`, privado, com o `u2net.pth` de sha256 `10025a17…` (o mesmo que o `setup.sh` confere).

## 4. Notebook 01: fine-tuning do detector

1. *Code → New Notebook*; no menu *File → Import Notebook*, escolha `kaggle/01_finetune_detector.ipynb`.
2. *Add Input* (painel à direita): procure e adicione **`larbisck/dior-dataset`** e **`vigneshwar472/mlrs-net`**.
3. *Settings*: *Accelerator* **GPU T4 x2** (a P100 também serve); *Internet* **On**.
4. *Add-ons → Secrets → Add secret*: rótulo `GITHUB_TOKEN`, valor = o token; marque a caixa para ligá-lo a este notebook.
5. **Teste rápido**: deixe `TESTE_RAPIDO = True` e rode tudo (*Run All*), cerca de 10 min. Confira na saída do `setup.sh`: GPU encontrada, versões (Python 3.11, torch 2.4.1, numpy 1.26.4; o `setup.sh` cria um ambiente isolado com elas, porque o Python do Kaggle é mais novo), "árvore limpa", MLRSNet e DIOR encontrados; e que o treino de 1 época e a avaliação terminam sem erro.
6. **Treino de verdade**: mude para `TESTE_RAPIDO = False`, *Save Version* → **Save & Run All (Commit)** → *Save*. Pode fechar o navegador: a versão roda no servidor do Kaggle.
7. Acompanhe em *Your Work → (o notebook) → Versions*: o log aparece enquanto roda.

**Se o treino não terminar numa sessão** (a última célula diz "Treino INCOMPLETO"): abra o notebook, *Add Input → Your Work → Notebooks* → este mesmo notebook (a saída da última versão) e faça *Save & Run All* de novo. Ele encontra o `checkpoint.pth` e continua com `--retomar`. A continuação dá os mesmos pesos de um treino sem interrupção (testado: diferença 0,0). O mesmo vale se a sessão cair.

## 5. Trazer a saída para o notebook local

Pelo site: *Versions → (a versão) → Output → Download*. Ou pelo terminal (o nome do notebook é o fim da URL dele):

```bash
kaggle kernels output joopedrodemelomurta/<nome-do-notebook> -p ~/ebrm_kaggle/01
```

Do notebook 01, o que vai para o projeto:

```bash
mkdir -p saved_models/dior data/validacao
cp ~/ebrm_kaggle/01/dior/{best.pth,classes.json,manifest.json} saved_models/dior/
cp -r ~/ebrm_kaggle/01/validacao/detector_dior data/validacao/
```

## 6. Entre o 01 e o 02 (aqui no notebook)

1. **`conf` do DIOR**: a última célula do 01 mostra o F1 de presença por `min_size` e `conf`. Aplique a regra do `Detector.md` (maior F1; empate até 0,02 → menos detecções em paisagem) e registre a decisão lá, com os números. *(Depois da inspeção, a regra passou a ser a da precisão: `conf` 0,6, em 5 de novembro de 2026, `Proximos_passos.md` passo 3.)*
2. **Inspeção visual e `PARAMS_ERAG`**: passos 3 a 5 do `Proximos_passos.md`, com o `best.pth` novo. Na CPU daqui, use o lote pequeno do U²-Net:

   ```bash
   U2NET_LOTE=2 python scripts/inspect_graphs.py --subset 500
   ```

3. Fixe os valores em `PARAMS_ERAG` (`src/utils/graph_utils.py`), rode os testes, faça o **commit e o push**. O notebook 02 clona o `main`: o que não estiver no GitHub não entra na geração. *(Feito em 5 de novembro de 2026, commit `951f6ff`.)*

## 7. Notebook 02: geração dos grafos

Igual ao 01 (importar, *Settings*, *Secret*), com estes *inputs*:

- `vigneshwar472/mlrs-net`;
- `ebrm-pesos` (seção 3);
- a saída do notebook 01 (*Add Input → Your Work → Notebooks*), que traz o `dior/best.pth`.

Deixe `CONF_DIOR = None`: o padrão do código já é o `conf` final (0,6), e o manifesto de cada pasta o registra. Na saída da célula 4, confira o `PARAMS_ERAG` impresso: `u2net_margem` 0.25, `u2net_manter_proporcao` true, `classes_caixa_inteira` ["stadium"], `u2net_rejeicao` "caixa_se_score". Teste rápido com `TESTE_RAPIDO = True` (só o `--dry_run` de cada configuração, poucos minutos); depois `False` e *Save & Run All*.

A ordem é a, b, e, i. Se o prazo acabar no meio, o notebook encerra a geração, apaga os grafos que ficaram sem linha de estatística e empacota o resto. Para continuar, adicione a saída desta versão como *input* e rode outra: os `.tar` voltam para `data/processed`, e a geração só faz o que falta.

A saída tem um `grafos_<config>_N50.tar` por configuração, `validacao/` (os relatórios do `validate_graphs.py`), `logs/`, `requirements.lock.txt` (o ambiente exato) e `resumo.json`.

## 8. Trazer os grafos

```bash
kaggle kernels output joopedrodemelomurta/<nome-do-notebook-02> -p ~/ebrm_kaggle/02
mv data/processed/RAG data/processed/RAG_local      # o RAG gerado aqui, para comparar com o do Kaggle
for t in ~/ebrm_kaggle/02/grafos_*.tar; do tar -xf "$t" -C data/processed; done
cp -r ~/ebrm_kaggle/02/validacao/* data/validacao/
```

*(Feito em 7 de novembro de 2026: saída em `~/ebrm_kaggle/02`; resumo, ambiente e logs copiados para `data/validacao/geracao_kaggle/`; o RAG do Kaggle é idêntico ao local, 23.000 de 23.000 grafos, por `python scripts/conferir_geracao.py comparar data/processed/RAG_local/N_50 data/processed/RAG/N_50`.)*

Antes de treinar, comparar `RAG_local` com o `RAG` do Kaggle. Se forem iguais, o controle de vazamento e a reprodutibilidade (feitos com o RAG local) valem para o RAG do Kaggle; se não, refazê-los com o do Kaggle. Todos os treinos usam os grafos do Kaggle.

## 9. Notebook 03: treino do piloto

O que roda e por quê: passo 8 do `Proximos_passos.md` (aprovado em 7/11/2026). Uma versão do notebook por modo, sempre com o mesmo *Settings* do 02 (GPU **T4 x2**, Internet, *Secret* `GITHUB_TOKEN`) e estes *inputs*:

- a saída do notebook 02 (*Your Work → Notebooks → 02_gerar_grafos*), com os `grafos_*_N50.tar`;
- o dataset `ebrm-pesos`, na versão 2 ou mais nova (tem as tabelas do CLIP; o notebook confere o sha256);
- `vigneshwar472/mlrs-net` (as tags dos objetos, alvo da cabeça de objetos).

Na primeira célula, `MODO` e `REF` (o commit indicado no passo 8). Os modos, em ordem:

1. **`teste`** (minutos): a, j, b, e, h, i com 2 épocas, mais o teste. Confere o ambiente e mostra o tempo por época na GPU, que diz quanto o resto leva.
2. **`ajuste`**: os 6 treinos de ajuste na b. A célula de resumo aplica a regra do passo 8 e imprime o que entra no `src/hparams.py`.
3. **`combinacao`**: só se o resumo pedir; `COMBINACAO` = a lista que ele imprimiu.
4. Congelar os valores no `src/hparams.py` (aqui, com commit e push) e só então **`piloto`**, com o `REF` do commit novo.

**Piloto em versões curtas** (desde 10/11/2026, depois de duas versões canceladas por instabilidade do Kaggle, que não guarda a saída de uma versão cancelada): `SEMENTES = [1]`, depois `[16]` e `[58]`, uma versão por semente, cada uma com a saída da anterior como *input*. O código de treino é o mesmo do `d588f8c`; só a pasta `kaggle/` mudou.

**Modo à parte, `clip`** (fine-tuning do CLIP, para a configuração g): inputs `ebrm-clip-base` (o CLIP base, privado; cole `https://www.kaggle.com/datasets/joopedrodemelomurta/ebrm-clip-base` na busca) e `vigneshwar472/mlrs-net`; os grafos não são precisos. A saída `clip_finetunado.tar` traz o modelo (`models/clip_specialized`, com o manifesto das métricas antes e depois) e a tabela `clip_table_dior_finetunado.pt`.

Os dois treinos de cada momento rodam um em cada GPU. Se o prazo da sessão acabar, os treinos concluídos vão para o `runs_<MODO>.tar` e os interrompidos recomeçam do zero: adicione a saída da versão como *input* e rode outra com o mesmo `MODO` e `REF`. Trazer para cá: `kaggle kernels output joopedrodemelomurta/<nome-do-notebook-03> -p ~/ebrm_kaggle/03_<modo>` e `tar -xf runs_<modo>.tar` na raiz do projeto.

**O piloto rodou em 10/11/2026** numa sessão interativa (as versões salvas eram canceladas pelo incidente do Kaggle). Numa sessão interativa a saída não vira *input* de outro notebook: o `runs_piloto.tar` foi baixado à mão do painel *Output*.

## 10. Depois do piloto: CLIP finetunado, teste i3 e piloto da g

Decisões no passo 9 do `Proximos_passos.md` (10/11/2026). São três versões, todas com `REF` no commit que trouxe a i3 e o parâmetro `CONFIGS`:

1. **Notebook 03, `MODO = "clip"`** (as entradas estão no parágrafo do modo `clip`, acima). A célula de resumo mostra o R@5 de validação antes e depois do fine-tuning.
   - Se o R@5 não melhorar, nada é salvo e a g sai dos finais.
   - Se melhorar, anote o sha256 da tabela `clip_table_dior_finetunado.pt` (aqui: `sha256sum` depois de baixar; ou rode o piloto da g com `SHA_CLIP_FINETUNADO = None`, que imprime o sha256, e registre).
2. **Notebook 02, `CONFIGS_ERAG = ["i3"]`**, com a saída da versão anterior do próprio 02 como *input* (além dos inputs de sempre).
   - O RAG é reaproveitado e só a i3 é gerada (23.000 imagens, só o detector; menos de 1 h).
   - Os `.tar` de b, e e i passam para a saída nova, para a saída mais recente do 02 ter todos os grafos.
3. **Notebook 03, `MODO = "piloto"`, `CONFIGS = ["i3", "g"]`** (ou `["i3"]` se a g saiu), sementes 1, 16 e 58.
   - Inputs: a saída nova do 02, `ebrm-pesos`, `vigneshwar472/mlrs-net` e, para a g, a saída da versão `clip` deste notebook.
   - São 6 treinos, cerca de 45 min na T4 x2.

**Feito em 10 e 11/11/2026:** CLIP (versão 5), i3 (02), i3 e g (versão 6) e k e l (versão 7). Resultados no passo 9 do `Proximos_passos.md`.

## 11. Testes finais: dataset completo

Configurações a, i, g e e (passo 9, decisão de 10/11/2026), com o gerador e o treino com `--subset 0`. São três versões:

1. **Notebook 02, só o RAG, em sessão de CPU** (*Settings → Accelerator: None*, que não gasta a cota de GPU).
   - Primeira célula: `SUBSET = 0`, `CONFIGS_ERAG = []`.
   - Inputs: os de sempre, mais a saída anterior do próprio 02 (com o RAG do piloto).
   - Gera as 83.586 imagens que faltam no RAG, cerca de 4 a 5 h com 4 processos. O RAG é quase todo CPU.
2. **Notebook 02, i e e, em GPU T4.**
   - Primeira célula: `SUBSET = 0`, `CONFIGS_ERAG = ["i", "e"]`.
   - Inputs: a saída da versão 1.
   - Cerca de 2,7 h para a i e 3,7 h para a e. Se a sessão acabar antes, o que estiver pronto é empacotado; outra versão, com esta saída como input, continua de onde parou.
3. **Notebook 03, `MODO = "final"`, em GPU T4 x2.**
   - Inputs: a saída nova do 02, `ebrm-pesos`, `vigneshwar472/mlrs-net` e `ebrm-clip-finetunado` (dataset privado com a tabela do CLIP finetunado, sha256 `102d5aa0…`, criado pelo terminal em 11/11/2026).
   - São 12 treinos, na ordem a, i, g, e, com as sementes 1, 16 e 58. Cada um leva cerca de 1 h, dois de cada vez.
   - A e fica por último: se a sessão acabar, `CONFIGS = ["e"]` numa versão seguinte, com a saída desta como input.

**Feito:** versão 1, o RAG completo (11/11/2026, 5,35 h, 0 falhas). As versões 2 e 3 esperam a cota renovar, depois do notebook 04 (seção 12).

## 12. Notebook 04: estudos do piloto (varredura de nós, GCN e λ = 0)

Decisão de 11/11/2026 (`Proximos_passos.md`, plano, K0). O 04 é um notebook **novo** no Kaggle (*Create → New Notebook*, depois *File → Import Notebook* → `04_estudos_piloto.ipynb`). Fica à parte para não mudar a saída do 02, que é a entrada dos testes finais.

1. **`ETAPA = "gerar"`, `GERAR = ["a"]`**, *Accelerator: None*.
   - Inputs: `vigneshwar472/mlrs-net`, `ebrm-pesos`, a saída do 01.
   - Gera o RAG do piloto com 150 e 250 nós, em CPU e sem cota de GPU.
2. **`ETAPA = "gerar"`, `GERAR = ["i"]`**, GPU T4.
   - Inputs: os mesmos, mais a saída da versão 1.
   - Gera a i com 150 e 250 nós, cerca de 45 min para cada número de nós.
3. **`ETAPA = "treinar"`**, GPU T4 x2.
   - Inputs: a saída da versão 2 (grafos com 150 e 250 nós), a saída do **02** (grafos com 50 nós), `ebrm-pesos` e `mlrs-net`.
   - São 24 treinos: GCN e λ = 0 em a e i com 50 nós, e a varredura com 150 e 250 nós. Cerca de 6,5 h.

Em todas: `GIT_TOKEN` ligado e Internet ligada. Saídas: `grafos_{RAG,i}_N{150,250}.tar` (geração) e `runs_estudos.tar` (treino, com `runs/` e `runs_gcn/`).

Se as versões salvas continuarem sendo canceladas, rode como sessão interativa. Mas aí a saída precisa ser baixada à mão, e para virar *input* de outro notebook ela tem de subir como dataset (`kaggle datasets create`/`version`, pelo terminal daqui).

## 13. Versões dos inputs (conferido em 14/11/2026)

O usuário nem sempre atualizou o input de saída de notebook ao lançar uma versão nova, achando que o Kaggle pegava sempre a última. A conferência, feita pelos logs e pelos manifestos, mostra que **todas as versões leram a versão mais nova que existia no lançamento**, e que nenhum resultado foi afetado:

- **Cadeia do 02:** a i3 leu a versão do *piloto* (6/11); o RAG completo leu a versão com a i3; a i completa leu a versão com o RAG completo ("106586 já existem, 0 a gerar"). A saída de 13/11 tem o RAG e a i completos.
- **Treinos com 50 nós** (*piloto*, i3/g, k/l, GCN e λ = 0): o hash do manifesto gravado em cada treino é igual ao das pastas locais (`scripts/procedencia.py`, sem divergências).
- **Notebook 04:** leu o RAG com 106.586 grafos (a versão mais nova do 02 em 12/11). Os grafos com 150 e 250 nós existem numa única versão do 04.
- **Tabelas do CLIP:** as cruas são conferidas por sha256 em todo treino; a do CLIP ajustado usada pela g é a `102d5aa0…`, a mesma do dataset `ebrm-clip-finetunado`.
- **03 da c no completo (15/11):** o vetor das classes veio da i completa (manifesto `550d6f13dce5`, o mesmo das 5 execuções da i), e os runs de a, e, g e i que voltaram no `runs_final.tar` são idênticos, byte a byte, aos locais; só a pasta da c foi extraída.

As travas que pegariam uma versão errada: a contagem de grafos de cada pasta (`N_ESPERADO`), o sha256 das tabelas do CLIP e do U²-Net, e a falta da pasta de uma configuração. A retomada do 02 mantém o manifesto da criação da pasta (commit do *piloto*) e aborta se um parâmetro de geração mudar; o commit que completou a pasta fica no log (entre `9a4ac1b` e `f8faf8d`, só mudou a leitura do `conf`, sem efeito na i e na e).

**Regra daqui em diante:** antes de lançar, conferir no painel *Input* a versão de cada saída de notebook (e atualizar, se o Kaggle avisar que há outra mais nova).

---

## Problemas comuns

| Mensagem | Causa |
| --- | --- |
| `Falha no git clone` | Token expirado, sem acesso ao `e-brm`, ou o *Secret* não está ligado a este notebook |
| `GPU: NENHUMA` | *Accelerator* desligado, ou a cota semanal acabou |
| `pip` falha logo no começo | *Internet* desligada, ou o telefone não foi verificado |
| `U2-Net: sha256 DIFERENTE` | O `u2net.pth` do dataset `ebrm-pesos` não é o do projeto |
| `No module named 'torch_scatter'` (notebook 03) | `REF` anterior ao commit que pôs o `torch_scatter` no `setup.sh` (7/11/2026) |
| `Sem o MLRSNet` / `MLRSNet: NÃO ENCONTRADO` | Falta o input `vigneshwar472/mlrs-net`; o do DIOR (`larbisck/dior-dataset`) não serve no lugar |
| `ATENÇÃO: árvore com mudanças` | Algo no repositório clonado mudou; o manifesto vai registrar `git_sujo: true` |
| `--retomar com hiperparâmetros diferentes` | A célula de treino mudou entre as versões; volte aos valores do checkpoint |
| A versão terminou com erro de tempo | Passou de 12 h sem salvar; não deveria acontecer com os prazos, mas a última versão salva continua valendo como *input* |
