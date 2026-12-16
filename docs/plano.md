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

## Hardware e divisão do trabalho

| Máquina | Recursos | Uso |
|---|---|---|
| Desk de JP | sem GPU, 8 núcleos, 15 GB de RAM, ~18 GB livres em disco | código, testes, filtros em amostras, análise das previsões salvas |
| Notebook de Lorenzo | RTX 3050 Ti 16 GB, Ryzen 7 | cache, treino e inferência |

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

- [ ] Binário direto, como está hoje (reprodução).
- [ ] Multiclasse com softmax → escore binário.
- [ ] (Opcional) duas cabeças, 8 classes + binária, treinadas juntas.

A melhor das três vira a base das etapas seguintes.

### Etapa 2: pré-processamento (PDI)

Uma técnica por vez contra a base.

| Técnica | O que faz | Por que pode ajudar | Onde entra |
|---|---|---|---|
| Shades of Gray | Normaliza o iluminante de cada imagem | Imagens de vários hospitais e câmeras; o vencedor do ISIC-2019 usou | ~~cache~~ → augmentation (`--aug-cor 0.5`) |
| Corte da vinheta | Detecta o círculo preto do dermatoscópio e recorta | Evita o atalho "borda preta = hospital X" | cache |
| Remoção de pelos (DullRazor) | Black-hat morfológico + inpainting | Pelos encobrem a textura da lesão | cache (máscara refeita, v2) |
| Recorte da lesão | Segmenta, centraliza e amplia | Lesões pequenas perdem detalhe em 224 px | fora por enquanto |

Resultados e mudanças até aqui: ver [progresso.md](progresso.md).

### Etapa 3: domínio da frequência

| Técnica | O que faz | Onde entra |
|---|---|---|
| FDA / mistura de amplitude | Troca as baixas frequências da amplitude da FFT entre imagens de fontes diferentes | augmentation (GPU), `--aug-fda 0.01` (versão limitada, ver progresso) |
| Pelos por filtragem em frequência | Remove estruturas finas e orientadas; comparar com o DullRazor | cache, `--prep pelos_freq` |
| Wavelet ou FFT como canais extras | Entrada com bandas de frequência além do RGB | modelo, `--freq-channels` (ganho incerto) |

Código das três pronto e testado em 16/12/2026; falta treinar (ver [progresso.md](progresso.md)).

A FDA é a principal aposta: ataca a diferença de estilo entre treino e teste, que é o problema central do ISIC-2019.

### Etapa 4: treino

- [ ] Resolução 384–448 px (cache maior).
- [ ] CutMix/MixUp, label smoothing, EMA dos pesos.
- [ ] TTA na inferência.

### Etapa 5: combinação

- [ ] Média das probabilidades de 3 a 5 modelos diferentes (ex.: efficientnet, convnext, swin), com TTA.
- [ ] Feita na nossa máquina, a partir das probabilidades salvas.

### Etapa 6 (separada): metadados

Idade, sexo e local da lesão. Ajuda, mas sai do escopo de PDI e deixa a comparação injusta com modelos que só veem a
imagem. Fica como experimento à parte.

## Regras de avaliação

- Toda decisão é tomada pela validação.
- O teste é rodado **uma vez**, no fim, com a configuração final.
- Toda técnica é comparada com a base no mesmo modelo, resolução e sementes.
- Uma técnica que não ajuda também entra no relatório.
