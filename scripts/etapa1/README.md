# Scripts da Etapa 1 (análise do dataset)

Não fazem parte do fluxo de geração, treino e teste. Já foram executados, e as saídas deles
estão versionadas em `data/` (`split.json`, `split_500.json`, `split_110.json`, `exclusoes.csv`,
`tabelas/`). Ficam aqui para a Etapa 1 ser reproduzível (Data_Pipeline_Validation.md, itens 1.1 a 1.5 e 2.9).

Os três primeiros formam uma cadeia, nesta ordem, e nenhum é redundante com outro:

| Script | O que faz | Saída |
| --- | --- | --- |
| `audit_mlrsnet.py` | Integridade de cada imagem: dimensão, corrupção, modo, hash do arquivo e dos pixels, cópias exatas, vazamento entre os splits originais, rótulos vazios | `outputs/audit_mlrsnet/` (`por_imagem.csv`, `resumo.csv`...) |
| `audit_mlrsnet_duplicates.py` | Sobre o resultado anterior: rótulos dentro dos grupos de cópias, distribuição por classe e quase-duplicatas por hash perceptual | `outputs/audit_mlrsnet/quase_duplicatas.csv`... |
| `make_split.py` | Aplica as exclusões e gera o split estratificado e os subsets aninhados | `data/exclusoes.csv`, `data/split*.json` |
| `build_tables.py` | Recalcula as tabelas dos itens 1.3 a 1.5 sobre o dataset filtrado | `data/tabelas/` |
| `feature_study.py` | Estudo que escolheu as 18 features de nó (item 2.9) | `data/validacao/features/` |

Só é preciso rodar algum deles de novo se o dataset, as regras de exclusão ou o mapeamento de
tags mudarem. Rodar `make_split.py` de novo com outra seed muda o split e invalida todos os grafos.
