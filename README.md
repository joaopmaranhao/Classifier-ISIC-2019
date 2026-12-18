# Classifier ISIC-2019

Processamento digital de imagens aplicado à classificação de lesões de pele (maligno × benigno) em imagens de
dermatoscopia do [ISIC-2019](https://challenge.isic-archive.com/landing/2019/). Trabalho final da disciplina de
Processamento Digital de Imagens, avaliado com nota 10.

A pergunta do projeto: **limpar as imagens ajuda uma rede neural a reconhecer câncer de pele?** Partimos do
classificador do [Villeneve](https://github.com/Villeneve), testamos filtros clássicos, descobrimos por que eles
pioravam o resultado e medimos com bootstrap o que de fato funcionou.

![AUC de cada modelo e do ensemble no teste](docs/img/ensemble_auc.png)

## Resultados

| Experimento | Resultado no teste | Leitura |
|---|---|---|
| 4 filtros juntos (vinheta, lesão, pelos, cor) | AUC macro 0,922 → 0,913 | piorou: os filtros apagavam pistas do diagnóstico |
| Vinheta + pelos, versão corrigida | AUC macro 0,922 → 0,921 | empate: a rede já aprende a ignorar pelos |
| **Ensemble de 7 redes** (maligno × benigno) | **AUC 0,923**, contra 0,911 da referência | separa melhor as classes |
| Softmax + MixUp + label smoothing (efficientnet_b3) | F1 macro 0,452 → 0,547; AUC macro 0,921 → 0,871 | menos alarmes falsos, mas pior separação e menor sensibilidade |

As duas primeiras linhas são médias dos mesmos 7 modelos nas 8 classes.

**Limites desses números**

- No ponto de corte escolhido na validação, o ensemble **empata** com a referência em acurácia balanceada (0,831
  contra 0,832). O ganho está na AUC.
- A referência é o melhor entre 28 modelos individuais. Não comparamos com um ensemble dos modelos originais, e o
  bootstrap compara o ensemble com as nossas redes, não com ela.
- Na última linha, a função de perda e a regularização mudaram juntas; o efeito de cada uma não foi isolado.
- Cada configuração foi treinada com uma única semente.

É um projeto acadêmico, sem validação clínica: não serve para diagnóstico.

## O que o projeto mostra

### 1. Por que limpar as imagens piorou o modelo

A primeira máscara de pelos (black-hat + limiar, no estilo DullRazor) também marcava a rede pigmentar e os
glóbulos, estruturas que ajudam a reconhecer um melanoma. Um mosaico com 192 imagens, antes e depois, mostrou o
problema.

![Máscara de pelos: primeira versão e versão corrigida](docs/img/pelos_v1_v2.png)

A correção parte de uma observação simples: pelo é longo e reto, a rede pigmentar é feita de trechos curtos. A v2 só
aceita o que sobrevive a aberturas morfológicas com segmentos de reta em 36 direções, e não apaga nada se a máscara
cobrir mais de 15% da imagem. As imagens com mais de 10% da área marcada caíram de 72 para 7, em 192.

### 2. A FDA original não serve para dermatoscopia

A [FDA](https://arxiv.org/abs/2004.05498) (Yang e Soatto, 2020) troca as baixas frequências entre imagens, supondo
que elas carregam só o "estilo". Uma lesão é grande e suave, então também está nas baixas frequências, e a troca a
destrói. Limitar o ganho de cada frequência entre 0,8 e 1,25 preserva a lesão. Essa versão foi implementada e
conferida visualmente, mas não chegou a ser treinada.

### 3. Medir antes de acreditar

O avaliador converte as 8 classes em um escore binário, escolhe o limiar na validação e calcula intervalos de
confiança por bootstrap pareado. Tudo roda em CPU, a partir das probabilidades salvas.

## Como rodar

Requer o [uv](https://docs.astral.sh/uv/), que instala o Python e as dependências.

```bash
git clone https://github.com/joaopmaranhao/Classifier-ISIC-2019.git
cd Classifier-ISIC-2019
uv sync
uv run pytest
```

As previsões dos 7 modelos estão em `results/`, então o resultado principal pode ser reproduzido sem GPU e sem
baixar o dataset:

```bash
uv run python -m projeto_pdi.evaluate results/* --score logratio --ensemble --bootstrap 2000 --test
uv run python scripts/figuras.py    # refaz o gráfico acima
```

Para ver os filtros nas imagens do ISIC-2019:

```bash
uv run python -m projeto_pdi.mosaico --data-root /caminho/ISIC-2019 --out mosaico
```

O treino usa o repositório do Villeneve e não está incluído aqui.

## Estrutura

| Caminho | Conteúdo |
|---|---|
| `src/projeto_pdi/filter.py` | filtros de vinheta, pelos (morfologia e log-Gabor), cor e recorte da lesão |
| `src/projeto_pdi/freq.py` | FDA com ganho limitado |
| `src/projeto_pdi/evaluate.py` | métricas, ensemble e bootstrap |
| `src/projeto_pdi/mosaico.py` | painéis de antes e depois |
| `results/` | previsões e métricas dos 7 modelos |
| `scripts/` | geração do gráfico |
| `tests/` | testes com imagens sintéticas |
| `docs/` | documentação e apresentação |

Para se aprofundar: [conceitos](docs/conceitos.md), [métricas](docs/metricas.md),
[diário do projeto](docs/progresso.md), [plano](docs/plano.md) e [slides](docs/apresentacao/slides.pptx).

## Créditos

- **[Villeneve](https://github.com/Villeneve)**: autor do classificador de partida
  ([binário](https://github.com/Villeneve/classifier-ISIC2019) e
  [multilabel](https://github.com/Villeneve/classifier-ISIC2019-multilabel)), com o pipeline de treino, as métricas e
  o visualizador. Ele também integrou os nossos filtros ao repositório dele, e foi esse código que gerou os treinos
  com filtros mostrados aqui, incluindo o de softmax + MixUp + label smoothing.
- **[João Pedro](https://github.com/joaopmaranhao)** e **Gabriel**: trabalho da disciplina e apresentação.
- **Lorenzo**: execução dos treinos em GPU.
- **Dataset**: ISIC 2019, formado por [HAM10000](https://doi.org/10.1038/sdata.2018.161) (Tschandl et al., 2018),
  [BCN20000](https://arxiv.org/abs/1908.02288) (Combalia et al., 2019) e
  [MSK](https://arxiv.org/abs/1710.05006) (Codella et al., 2017), sob licença
  [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). As imagens de lesões neste repositório seguem essa
  licença.
