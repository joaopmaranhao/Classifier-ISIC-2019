# Plano: classificação binária do ISIC-2019 com PDI

## Ponto de partida

Os dois repositórios do Villeneve:

| Repositório | O que faz | Melhor resultado no teste |
|---|---|---|
| `classifier-ISIC2019` | Binário: maligno (MEL, BCC, SCC) × benigno (NV, BKL, DF, VASC); AK e UNK descartados | acurácia balanceada 0,832 / AUC 0,911 |
| `classifier-ISIC2019-multilabel` | 8 classes, uma sigmoide por classe | acurácia balanceada multiclasse ~0,60 |

O que já está bem feito nos dois:
- validação separada por lesão (`lesion_id`), sem vazamento;
- limiar de Youden escolhido na validação e aplicado no teste;
- teste oficial do ISIC-2019.

O que falta, e é onde está a margem:
- **Pré-processamento:** nenhum (sem constância de cor, remoção de pelos ou tratamento da vinheta).
- **Resolução:** quase tudo em 224 px.
- **Previsões por imagem:** não são salvas; só as métricas agregadas.
- **Treino:** uma semente; sem TTA, combinação de modelos, MixUp ou CutMix.
- **Multiclasse:** sigmoide por classe, embora cada imagem tenha uma classe só.

### As "arquiteturas" dele

Não são redes próprias. `models/factory.py` carrega os modelos prontos do torchvision com pesos do ImageNet e troca
só a última camada linear (1 saída no binário, 8 no multiclasse). Com `--embedd`, a idade entra por um MLP pequeno
concatenado às features. Ou seja, reaproveitar as arquiteturas é usar o `factory.py`; o que tem valor de verdade são
os **pesos treinados (`best.pt`)**, que ficam fora do git (`*.pt` e `outputs/` estão no `.gitignore`).

## Meta

- Com a curva ROC dos resultados atuais, acurácia balanceada 0,83 corresponde a AUC 0,911.
- **0,90 de acurácia balanceada exige AUC por volta de 0,965.** É um salto grande no teste oficial.
- Meta realista: **0,86–0,87**. Meta ambiciosa: 0,90.
- Toda comparação binária usa o mesmo teste: as 5.817 imagens sem AK e sem UNK.
- Diferenças menores que cerca de 1 ponto podem ser ruído.

## Prioridades (revisadas em 16/12/2026)

O treino multilabel de 16/12 com `vinheta pelos` empatou com a base sem filtro (bAcc macro 0,839 contra 0,841, AUC
0,921 contra 0,922, média de 7 modelos, snapshot `docs/html/isic2019_snapshot_2026-12-16_1434.html`). Pré-processamento sozinho não leva a 0,90:
remove coisas que a rede pré-treinada já aprende a ignorar. A etapa 3 deve render de 0 a 1 ponto. Para um salto de
AUC 0,911 → ~0,965 é preciso somar alavancas de 1 a 3 pontos cada. Ordem, do mais barato ao mais caro:

| # | O que | Ganho esperado* | Custo | Onde |
|---|---|---|---|---|
| 1 | Binário a partir das 8 classes (P(MEL)+P(BCC)+P(SCC)), a partir dos `preds.npz` já salvos | 1–2 pontos | zero de GPU | `evaluate.py` |
| 2 | Medir o ruído: mesma configuração com 2–3 sementes + bootstrap pareado | — (é o que diz se 1 ponto é real) | 2–3 treinos | `--seed`, `evaluate.py --bootstrap` |
| 3 | TTA + combinação de 3–5 modelos diferentes, escolhida na validação | 1–2 pontos | só inferência | `--tta`, `evaluate.py --greedy` |
| 4 | `--loss softmax` nas 8 classes (cada imagem tem uma classe só) | 0,5–1 ponto | 1 bateria | já existe |
| 5 | MixUp/CutMix, label smoothing, EMA dos pesos | 0,5–1 ponto | código + 1 bateria | etapa 4 |
| 6 | Pesos ImageNet-22k (`timm`: ConvNeXt, EfficientNetV2) | 1–2 pontos | código + 1 bateria | `factory.py` |
| 7 | Etapa 3 (FDA, `pelos_freq`, canais de frequência) | 0–1 ponto | 1 bateria por técnica | pronta |
| — | Resolução 384–448 px | 1–3 pontos | treino ~3× mais lento | **adiada** (decisão de 16/12) |
| — | Metadados (idade, sexo, local) | 1–3 pontos | fora do escopo de PDI | etapa 6, à parte |

\* Estimativas pela literatura do ISIC, não medidas nossas. Meta realista com 1–6: 0,86–0,88.

Código de 1 a 7 pronto e testado em 16/12 ([progresso.md](progresso.md), seção 6). Ordem dos treinos e comandos:
[instrucoes_treino.md](instrucoes_treino.md).

## Hardware e divisão do trabalho

| Máquina | Recursos | Uso |
|---|---|---|
| Desk de JP | sem GPU, 8 núcleos, 15 GB de RAM, ~18 GB livres em disco | código, testes, filtros em amostras, análise das previsões salvas |
| Notebook de Lorenzo | RTX 5060 Ti 16 GB, Ryzen 7 | cache, treino e inferência |

Regras para gastar pouco tempo de GPU:
1. **Pré-processamento fixo vai no cache**, feito uma vez. A pipeline dele já decodifica cada JPEG uma vez e grava
   um cache `uint8` de 450 px; o filtro entra ali e o treino não fica mais lento. Cada variante gera um cache novo
   (~20 GB), então é preciso apagar os que não forem mais usados.
2. **Augmentation aleatória roda na GPU**, em `data/augment.py`, junto com a que já existe.
3. **Toda execução salva as probabilidades por imagem** (validação e teste). Daí em diante, combinação de modelos,
   escolha de limiar, binário a partir do multiclasse e gráficos são feitos na nossa máquina, sem GPU.
4. **Triagem com 1 semente, confirmação com 3.** Só as técnicas que passarem na triagem ganham mais sementes.
5. O código chega ao notebook pronto e testado; lá, só se roda comando.

### O que pedir ao amigo agora

- [ ] Os `best.pt` e `metrics.json` dos melhores modelos (binário e multiclasse), se ainda existirem.
- [ ] Tempo por época do modelo escolhido para a bateria, para orçar as execuções.
- [ ] Decidir como o código vai: fork do `classifier-ISIC2019-multilabel` com uma branch nossa, importando os
      filtros de `projeto_pdi` (sugestão), ou cópia dos filtros para dentro do repositório dele.

## Etapas

### Etapa 0: preparação (nossa máquina, sem dados)

- [x] Filtros em `src/projeto_pdi/`, em numpy/OpenCV, com testes em imagens sintéticas.
- [x] Alterações no repositório dele:
  - salvar as probabilidades por imagem (`.npy`) e os ids;
  - opção de softmax no multiclasse e escore binário = P(MEL) + P(BCC) + P(SCC);
  - opção de pré-processamento no cache (com o nome do filtro no nome do arquivo de cache);
  - TTA (rotações e flips) na inferência.
- [x] Script na nossa máquina que lê as probabilidades e calcula as métricas binárias e as combinações.

### Etapa 1: nova base (GPU)

Modelo da bateria: **efficientnet_b3** ou **convnext_tiny** (médios e rápidos).

- [ ] Binário direto, como está hoje (reprodução): `--binary`.
- [ ] Multiclasse → escore binário. Primeiro sem GPU, com os `preds.npz` das execuções de 12/12 e 16/12
      (`evaluate.py`, soma e máximo das malignas). Se a execução de 12/12 for anterior à nossa branch e não tiver
      `preds.npz`, gerar com `--eval-only` a partir do `best.pt` (só inferência). Depois, `--loss softmax`.
- [ ] (Opcional) duas cabeças, 8 classes + binária, treinadas juntas.

A melhor das três vira a base das etapas seguintes. Cada uma com 2 sementes, comparadas com
`evaluate.py --bootstrap`.

### Etapa 2: pré-processamento (PDI)

Uma técnica por vez contra a base.

| Técnica | O que faz | Por que pode ajudar | Onde entra |
|---|---|---|---|
| Shades of Gray | Normaliza o iluminante de cada imagem | Imagens de vários hospitais e câmeras; o vencedor do ISIC-2019 usou | ~~cache~~ → augmentation (`--aug-cor 0.5`) |
| Corte da vinheta | Detecta o círculo preto do dermatoscópio e recorta | Evita o atalho "borda preta = hospital X" | cache |
| Remoção de pelos (DullRazor) | Black-hat morfológico + inpainting | Pelos encobrem a textura da lesão | cache (máscara refeita, v2) |
| Recorte da lesão | Segmenta, centraliza e amplia | Lesões pequenas perdem detalhe em 224 px | fora por enquanto |

Resultados e mudanças até aqui: ver [progresso.md](progresso.md). Em 16/12, `vinheta pelos` (v2) empatou com a base
no multilabel: a técnica fica, mas não é ela que traz o ganho.

### Etapa 3: domínio da frequência

| Técnica | O que faz | Onde entra |
|---|---|---|
| FDA / mistura de amplitude | Troca as baixas frequências da amplitude da FFT entre imagens de fontes diferentes | augmentation (GPU), `--aug-fda 0.01` (versão limitada, ver progresso) |
| Pelos por filtragem em frequência | Remove estruturas finas e orientadas; comparar com o DullRazor | cache, `--prep pelos_freq` |
| Wavelet ou FFT como canais extras | Entrada com bandas de frequência além do RGB | modelo, `--freq-channels` (ganho incerto) |

Código das três pronto e testado em 16/12/2026; falta treinar (ver [progresso.md](progresso.md)).

A FDA ataca a diferença de estilo entre treino e teste, mas a versão que preserva a lesão é fraca (ganho ≤ ×1,25)
e fica perto de um aumento de cor. Expectativa revisada em 16/12: 0 a 1 ponto. Entra como parte de PDI do trabalho,
testada depois das prioridades 1–4, no modo binário.

### Etapa 4: treino

- [x] TTA na inferência (`--tta`, pronto na etapa 0).
- [x] CutMix/MixUp, label smoothing, EMA dos pesos, apagamento aleatório (`--mixup`, `--cutmix`, `--label-smoothing`,
      `--ema`, `--erase`); falta treinar.
- [x] Pesos ImageNet-22k via `timm` (`convnext_tiny_22k`, `swin_t_22k`, `convnext_small_22k`,
      `efficientnet_v2_s_21k`); falta treinar.
- [ ] Resolução 384–448 px: **adiada** por decisão de 16/12 (custo de GPU). O cache de 450 px já permitiria.

### Etapa 5: combinação

- [ ] Média das probabilidades de 3 a 5 modelos diferentes (ex.: efficientnet, convnext, swin), com TTA.
- [x] Feita na nossa máquina, a partir das probabilidades salvas: `evaluate.py --ensemble`, `--greedy` (seleção
      gulosa na validação) e `--rank` (média dos postos, para misturar execuções binárias e de 8 classes).

### Etapa 6 (separada): metadados

Idade, sexo e local da lesão. Ajuda, mas sai do escopo de PDI e deixa a comparação injusta com modelos que só veem a
imagem. Fica como experimento à parte.

## Regras de avaliação

- Toda decisão é tomada pela validação.
- O teste é rodado **uma vez**, no fim, com a configuração final.
- Toda técnica é comparada com a base no mesmo modelo, resolução e sementes.
- Diferença só conta se o bootstrap pareado (`evaluate.py --bootstrap 2000`) der P(melhor) ≥ 0,95 e se repetir
  com outra semente.
- Uma técnica que não ajuda também entra no relatório.
