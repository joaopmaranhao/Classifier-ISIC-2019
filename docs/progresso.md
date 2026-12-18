# Progresso do trabalho

Última atualização: 16/12/2026 (tarde).

Objetivo (ver [plano.md](plano.md)): superar os modelos de Villeneve no ISIC-2019. A meta principal é a
classificação binária maligno (MEL, BCC, SCC) × benigno com **acurácia balanceada ≥ 0,90**; o melhor
resultado atual é ~0,83. Nossa parte é o tratamento das imagens (PDI), augmentation, domínio da frequência e
ajustes no modelo. As métricas estão definidas em [metricas.md](metricas.md).

## 1. O que foi feito

### 1.1 Análise de partida

- Revisão dos dois repositórios de Villeneve (`classifier-ISIC2019`, binário, e
  `classifier-ISIC2019-multilabel`) e do relatório com 28 modelos (`isic2019_snapshot_2026-12-12_1220.html`).
- Conta de referência (modelo binormal): bAcc 0,83 corresponde a AUC ≈ 0,91; **bAcc 0,90 exige AUC ≈ 0,965**.
  O salto é grande e não deve vir de um truque só.
- O "0,85" que aparece nos relatórios multiclasse é a média one-vs-rest das 8 classes, **não** o binário.
- Plano em etapas: [plano.md](plano.md).

### 1.2 Etapa 0: código (sem dados, sem GPU)

No `projeto_pdi`:

| Arquivo | O que é |
|---|---|
| `src/projeto_pdi/filter.py` | filtros em numpy/OpenCV: vinheta, pelos, cor (Shades of Gray), recorte da lesão |
| `src/projeto_pdi/evaluate.py` | métricas binárias a partir das probabilidades salvas (limiar de Youden na validação, ensembles, TTA) |
| `src/projeto_pdi/mosaico.py` | folhas de antes/depois dos filtros, para inspeção visual |
| `tests/` | testes em imagens sintéticas (27 passando) |

No `classifier-ISIC2019-multilabel`, branch `pdi` (ainda sem commit):

- `--binary`, `--loss softmax` (multiclasse com softmax → escore binário P(MEL)+P(BCC)+P(SCC)), `--tta`,
  `--eval-only`, `--split-seed`.
- `--prep`: filtros aplicados na montagem do cache, em vários processos de CPU (`--prep-workers`), com
  decodificação e redimensionamento na GPU. Montar o cache passou de mais de 2 h para minutos.
- Toda execução salva `preds.npz` (ids, rótulos e probabilidades de validação e teste), lido pelo `evaluate.py`.
- Binário e multiclasse usam o mesmo split de validação (agrupado por lesão).

Como rodar: [como_rodar.md](como_rodar.md).

### 1.3 Primeiro teste com filtros: piorou

`isic2019_snapshot_2026-12-15_1736.html`: os 7 modelos treinados com **os 4 filtros juntos**
(`_tmp_vinheta_lesao_pelos_cor`), comparados com os mesmos modelos sem filtro, mesmo split e mesmas configurações.

| | Sem filtro → com os 4 filtros |
|---|---|
| AUC macro (teste) | caiu nos 7 modelos, em média −0,009 (ex.: efficientnet_b3 0,927 → 0,921) |
| AUC macro (validação) | caiu nos 7 |
| bAcc multiclasse | em média −0,02 (efficientnet_b3 0,645 → 0,611) |
| Recall MEL / BCC | 0,69 → 0,63 / 0,73 → 0,68 |
| Recall NV | 0,74 → 0,78 |

Queda média de AUC por classe: MEL −0,012, NV −0,005, BCC −0,008, **AK −0,026**, BKL −0,003, DF −0,008,
VASC −0,006, SCC −0,001.

O modelo passou a "ver" mais NV e menos MEL/BCC: os filtros apagaram justamente as pistas de malignidade.

### 1.4 Mosaico: por que piorou

Rodamos `projeto_pdi.mosaico` em 24 imagens por classe do treino (192 imagens; resultados em `data/mosaicos/`,
fora do git).

| classe | vinheta agiu | lesão achada | lado do recorte (mediana) | pelos marcados (mediana) | imagens com > 3% de "pelo" |
|---|---:|---:|---:|---:|---:|
| MEL | 46% | 100% | 1,00 | **16,1%** | 83% |
| NV | 12% | 96% | 0,83 | 7,8% | 67% |
| BCC | 54% | 100% | 0,86 | 4,9% | 71% |
| AK | 58% | 96% | 0,95 | 5,9% | 75% |
| BKL | 38% | 100% | 1,00 | 7,8% | 83% |
| DF | 25% | 100% | 0,98 | 6,7% | 75% |
| VASC | 21% | 100% | 0,78 | 3,3% | 58% |
| SCC | 33% | 100% | 1,00 | 6,7% | 67% |

Leitura, filtro por filtro:

- **Pelos: principal culpado.** A máscara marcava rede pigmentar, glóbulos, pontos e bordas escuras da lesão
  (72 de 192 imagens com mais de 10% da imagem marcada; 44 com mais de 20%). O inpainting trocava isso por
  manchas lisas (ex.: ISIC_0068763 com 61% marcado, ISIC_0064563 com 51%, ISIC_0033705 perde o padrão em
  morango). São exatamente as estruturas que separam MEL de NV. A regra de seleção aceitava qualquer componente
  grande, mesmo que não fosse alongado.
- **Cor: estraga AK e VASC.** O ganho do vermelho chegava a 0,72 e o do azul a 1,51; a pele rosada ficava cinza
  ou azulada. O eritema é a principal pista de AK, que foi a classe que mais perdeu.
- **Recorte da lesão: escala e caixa errada.** 23 de 190 recortes tinham menos da metade do lado da imagem:
  lesões pequenas viravam gigantes e a rede perdia a noção de tamanho. Em várias imagens a caixa pegava outra coisa
  (faixa escura na borda, pele vazia, só um pedaço da lesão). O "achou 100%" conta caixas encontradas, não caixas
  certas.
- **Vinheta: ok.** Recorte limpo, nenhuma lesão perdida nas folhas.

Também apareceu e foi corrigido, antes do mosaico real, um defeito em que pelos escuros que encostavam na
borda preta eram tratados como borda e não eram removidos (o filtro mexia *menos*, então não explica a piora).

## 2. Decisões e mudanças (15/12/2026)

| Filtro | Decisão | O que mudou |
|---|---|---|
| Vinheta | **no pipeline**, como está | nada |
| Pelos | **no pipeline**, com máscara nova | ver abaixo |
| Cor | **sai do cache, vira augmentation** | `shades_of_gray(..., strength)`; `--aug-cor F` no treino |
| Recorte da lesão | **fora do pipeline** por enquanto; código mantido e ajustado | margem 0,3, lado mínimo 0,7, evita faixas na borda |

### 2.1 Máscara de pelos (v2)

O black-hat continua encontrando tudo o que é escuro e fino. O que mudou é a seleção:

1. **Aberturas com segmentos de reta** de ~60 px (3,5 × o kernel do black-hat) em 36 direções. Só sobrevive o
   que tem um trecho reto longo em alguma direção. Pelo é assim; a malha da rede pigmentar e os glóbulos são
   feitos de trechos curtos.
2. Componentes com menos de 3,5 kernels de extensão são descartados.
3. **Limite de cobertura:** se a máscara passar de 15% da imagem, nada é removido (é mais provável ser estrutura
   da lesão do que pelo).

Teste aproximado nas miniaturas do mosaico (176 px ampliadas para 450, então só indicativo):

| | máscara antiga | máscara nova |
|---|---:|---:|
| fração mediana marcada | 2,1% | 0,1% |
| imagens com > 5% marcado | 66 de 192 | 17 de 192 |
| imagens com > 10% marcado | 35 de 192 | 6 de 192 |

Visualmente: os pelos de verdade continuam saindo (ISIC_0014913, ISIC_0065169, ISIC_0055922), a rede e os
glóbulos ficam (ISIC_0068763, ISIC_0029904, ISIC_0034110). Limites conhecidos: pelos muito finos ou muito
curvos escapam, e texturas muito densas podem deixar passar alguns tracinhos retos. Custo: ~70 ms por imagem
(antes 28 ms), ~5 min para o dataset com 6 processos.

Tentativas descartadas, para registro: critério de alongamento por componente (perdia pelos que cruzam a lesão
ou outros pelos, porque viram um componente só); máscara engrossada antes das aberturas (juntava a rede em
trechos retos).

### 2.2 Cor como augmentation

`--aug-cor F` aplica no treino, na GPU, a mesma conta do `shades_of_gray` com força aleatória `U(0, F)` por imagem
(conferido: idêntico ao numpy). Com F = 0,5 a correção vai no máximo até metade do caminho. Validação e teste não
mudam. A ideia: o modelo vê variações de iluminante sem que a pista de vermelhidão seja apagada de todas as imagens.

### 2.3 Caches versionados

`filter.VERSION = 2` entra no nome do cache (`train_450_vinheta-pelos_v2.npy`). Um cache feito com código antigo
não é mais reaproveitado por engano. Os caches antigos (`_vinheta_lesao_pelos_cor` etc.) podem ser apagados.

## 3. Etapa 3: domínio da frequência (16/12/2026)

Código pronto e testado (sem dados reais nem GPU); falta treinar. Três técnicas, cada uma uma opção independente.

| Técnica | Onde | Opção | Arquivos |
|---|---|---|---|
| Pelos por filtragem em frequência | cache | `--prep pelos_freq` (no lugar de `pelos`) | `filter.py` (`hair_mask_freq`) |
| FDA limitada (troca de estilo) | augmentation, GPU | `--aug-fda 0.01` | `freq.py` (referência numpy), `data/augment.py` |
| Canais de frequência (Haar) | modelo | `--freq-channels` | `models/factory.py` (`FreqChannels`) |

### 3.1 Pelos no domínio da frequência

Banco de **filtros log-Gabor orientados** (12 direções, 2 escalas: período de 8 e 16 px a 450 px) aplicados na
FFT. Cada filtro é de um lado só do espectro, então a resposta inversa é complexa: a parte real é a resposta **par**
(detector de linha) e a imaginária a **ímpar** (detector de borda). A gaussiana angular estreita (7,5°) torna o
filtro comprido no espaço, então só estruturas longas e retas respondem forte. Um pixel é pelo quando:

1. a resposta par indica linha escura com contraste > 10 níveis de cinza (calibrada numa linha ideal);
2. a resposta par domina a ímpar (fase perto de π: centro de linha, não lateral de borda);
3. os dois lados, na normal da linha, são mais claros que o centro (na borda de uma lesão, um lado continua escuro).

Depois, como na v2: fora da vinheta, só componentes longos, limite de 15% de cobertura e inpainting Telea.

Comparação nas 192 miniaturas do mosaico (indicativo, imagens ampliadas):

| | DullRazor v2 (`pelos`) | frequência (`pelos_freq`) |
|---|---:|---:|
| fração mediana marcada | 0,1% | 0,0% |
| imagens com > 5% marcado | 17 | 8 |
| imagens sem nada marcado | 95 | 138 |

Visualmente a versão por frequência é **mais conservadora**: quase não marca rede pigmentar (a v2 ainda deixa
alguns tracinhos retos), pega os pelos finos e grossos, mas perde parte dos pelos curtos ou muito curvos. Custo:
~160 ms por imagem nesta máquina (v2: ~40 ms); outra medição deu ~300 ms, então conte com 10 a 20 min para o
dataset com 6 processos.

### 3.2 FDA: a versão do artigo não serve para dermatoscopia

A FDA (Yang & Soatto, CVPR 2020) troca a amplitude das baixas frequências da FFT pela de outra imagem e mantém a
fase, supondo que essa amplitude é o "estilo" e a fase a estrutura. **Em dermatoscopia isso não vale**: a lesão e
a vinheta também ocupam as baixas frequências. O que o mosaico mostrou:

| Variante | Resultado |
|---|---|
| FDA original, beta 0,05 (valor do artigo) | lesão destruída, vinheta do alvo impressa |
| FDA original, beta 0,007-0,01 (quadrado 5x5 a 7x7 em imagens de 300 px), troca completa | manchas de cor fortes, lesão preta |
| Mistura parcial (λ ≤ 0,3) | ainda escurece a lesão; com alvo de vinheta, a lesão vai a preto |
| Amplitude em escala log, ganho ≤ 2 | idem |
| FDA na crominância (RGB menos cinza) | não funciona: a FDA troca só a amplitude e a média da crominância pode ser negativa, o tom vai na direção errada |
| FDA em RGB, devolvendo a luminância da origem | forma preservada, mas surgem **lesões azul-esverdeadas falsas** (azul é pista de melanoma) |
| **FDA limitada: ganho por frequência entre 0,8 e 1,25** | variações plausíveis de tom e iluminação, lesão intacta |

Ficou a **FDA limitada**: beta 0,01, em metade das imagens do batch, alvo = outra imagem do mesmo batch, mistura
`λ ~ U(0, 1)`, amplitude de cada frequência limitada a [1/1,25, 1,25] vezes a original. A FDA original continua
disponível (`--aug-fda-gain 0`) para comparação. A implementação em torch dá o mesmo resultado da numpy (±1 nível).

Esse achado vale para o relatório: a hipótese "amplitude de baixa frequência = estilo" não se sustenta quando o
objeto de interesse é grande e suave, como uma lesão de pele.

### 3.3 Canais de frequência no modelo

`FreqChannels` envolve qualquer modelo: calcula do cinza as bandas de detalhe de uma **wavelet de Haar sem
decimação** (horizontal, vertical, diagonal) em 2 escalas (a 2ª escala sai da aproximação passa-baixa da 1ª,
corrigido em 16/12, ver 5.1), toma o **módulo** (energia local de alta frequência; um
filtro linear a rede aprenderia sozinha, o módulo não) e soma ao RGB por uma convolução 1x1 **iniciada em zero**.
O modelo começa idêntico ao pré-treinado (testado: mesma saída) e o treino decide quanto usar. Não mexe na
primeira camada de cada arquitetura. O ganho esperado é incerto.

### 3.4 Testes

- `projeto_pdi`: 48 testes (FDA: identidade com λ = 0, cor média do alvo, estrutura da origem mantida, amplitude
  alta preservada, ganho limitado, contraste da lesão mantido; pelos por frequência: linha fina e grossa, ignora
  borda de lesão, pontos e rede, imagem sem candidatos, muitos candidatos, tamanhos não quadrados).
- `classifier-ISIC2019-multilabel/tests`: 25 testes em CPU (máscara e FDA iguais às do numpy, FDA por amostra,
  augmentation completa; FreqChannels começa idêntico, recebe gradiente, congelamento mantém só a cabeça, funciona
  com idade, salva e carrega).
- Smoke test de ponta a ponta (ISIC falso): `--prep pelos_freq`, `--aug-fda` (limitada e original),
  `--freq-channels` com `--tta` e `--eval-only` (reproduz as mesmas métricas), todas juntas.

Os testes expuseram dois defeitos, já corrigidos: `fftfreq(n) * n` dá 3,0000000000000004 e a máscara de baixas
frequências perdia uma linha (agora com arredondamento); e o `cv.remap` falhava sem candidatos a pelo e com mais
de 32767 (trocado por interpolação em numpy).

## 4. Mosaico v2: filtros novos em imagens reais (16/12/2026)

Mesmas 192 imagens do mosaico v1, agora em 450 px reais, com a máscara de pelos v2 (`data/mosaicos/v2/`).

| | máscara v1 | máscara v2 |
|---|---:|---:|
| fração mediana marcada | 6,0% | 0,2% |
| imagens com > 10% marcado | 72 | 7 |
| imagens sem nada marcado | 5 | 85 |

- Os pelos de verdade continuam saindo bem.
- Sobram falsos positivos em **texturas densas**: feixes de segmentos retos cruzados ("estrelas") sobre pontos,
  crostas e escamas. Ex.: ISIC_0027238 (MEL, pontos e mancha escura borrados), ISIC_0061243 (SCC, crosta
  borrada), ISIC_0067075 (SCC, área de escamas vira mancha branca). No SCC, 33% das imagens têm mais de 3%
  marcado.
- Dois critérios extras foram testados para separar estrela de pelo (número de direções, densidade do
  componente) e nenhum separou bem.
- O `pelos_freq` trata esses casos corretamente. **Recomendação: usar `pelos_freq` no lugar de `pelos`.**
- Recorte da lesão (fora do pipeline): nenhum recorte abaixo de 0,7 do lado. Cor suave: ganhos entre 0,86 e 1,26.

## 5. Validação da etapa 3 e treino de 16/12

### 5.1 Revisão independente da etapa 3

Um subagente revisou o código contra os docs, rodou os testes e escreveu verificações próprias. Nenhum bug grave.
Conferidos e corretos: simetria da máscara de baixas frequências (a FFT inversa sai real), numpy e torch iguais
(±1 nível), a FDA nunca usa a própria imagem como alvo, `--aug-fda-gain 0` vira a FDA original de ponta a ponta,
orientação e sinal do log-Gabor, `FreqChannels` começa idêntico e congela certo.

Corrigido depois da revisão:

| Problema | Correção |
|---|---|
| `FreqChannels`: o nível 2 aplicava o Haar dilatado direto no cinza (não era à trous; cego a período 2, igual para 4 e 8) | cascata passa-baixa de verdade; teste com listras de período 2 e 8 |
| `--aug-fda-gain` entre 0 e 1 virava um escurecimento fixo, sem erro | `main.py` recusa; `fda`/`amplitude_mix` dão erro com ganho < 1 |
| `--prep pelos pelos_freq` rodava os dois em sequência | `main.py` e `filter.apply` recusam |
| mosaico calculava a máscara por frequência duas vezes | `filter.inpaint(img, mascara)` reaproveita a máscara |
| docs: custo do `pelos_freq`, tamanho do quadrado da FDA, calibração em 2 escalas | textos ajustados |

### 5.2 Treino de 16/12 (`_tmp_vinheta_pelos`): empate com a base

`isic2019_snapshot_2026-12-16_1434.html`, multilabel (8 classes), mesmos 7 modelos e mesmas configurações de
treino das bases. Média dos 7 modelos no teste:

| | Sem filtro (12/12) | 4 filtros (15/12) | vinheta + pelos (16/12) |
|---|---:|---:|---:|
| bAcc macro, limiar de Youden | 0,841 | 0,832 | 0,839 |
| bAcc macro, limiar 0,5 | 0,833 | 0,818 | 0,824 |
| AUC macro | 0,922 | 0,913 | 0,921 |
| mAP | 0,613 | 0,594 | 0,618 |
| bAcc multiclasse (argmax) | 0,607 | 0,588 | 0,608 |

- Melhorou em relação aos 4 filtros, mas **empatou com a base**. A queda que aparece no convnext_tiny (bAcc
  0,849 → 0,837) vem do limiar: a AUC dele subiu (0,926 → 0,933).
- Os modelos se movem em direções opostas (bAcc multiclasse: convnext_tiny −0,035, vit_b_16 +0,020) e nenhuma
  classe piora em mais de 5 dos 7. É o tamanho do ruído de um treino só (erro do teste ±0,004; entre treinos,
  ±0,01 é comum).
- Indício fraco do problema das "estrelas": AUC de AK −0,008 na média (−0,03 em dois modelos), não consistente.
- **Os modelos memorizam cedo**: perda de treino final 0,03-0,17, perda de validação mínima nas épocas 5-7, melhor
  checkpoint entre as épocas 10 e 18. Sinal de que regularização (MixUp, EMA) pode ajudar.
- **Atenção: as execuções de 15/12 e 16/12 não usaram a branch `pdi`.** O `run` delas não tem as chaves que o
  nosso `main.py` grava (`binary`, `prep`, `tta`, `split_seed`) e o nome `_tmp_...` não é gerado pelo nosso código.
  Não dá para saber qual versão da máscara de pelos foi usada, e provavelmente não há `preds.npz`. Daqui em diante
  os treinos seguem [instrucoes_treino.md](instrucoes_treino.md).

Conclusão: pré-processamento remove coisas que a rede pré-treinada já aprende a ignorar; no melhor caso é neutro.
O [plano](plano.md) foi reordenado (seção "Prioridades") para as alavancas que podem render pontos de verdade.

## 6. Prioridades 1-7 do plano: código (16/12/2026)

| # | Prioridade | O que foi feito | Opção |
|---|---|---|---|
| 1 | Binário a partir das 8 classes | `evaluate.py`: soma (padrão) ou máximo das malignas | `--score sum/max` |
| 2 | Medir o ruído | bootstrap pareado (IC 95% e P(melhor) contra a 1ª execução); `--seed` já existia | `--bootstrap 2000` |
| 3 | TTA + ensemble | seleção gulosa na validação; média por postos para misturar binário e 8 classes | `--greedy --rank` |
| 4 | Softmax | já existia | `--loss softmax` |
| 5 | Regularização | MixUp, CutMix, label smoothing, apagamento aleatório, EMA dos pesos | `--mixup 0.2 --cutmix 1 --label-smoothing 0.1 --erase 0.25 --ema 0.999` |
| 6 | Pesos ImageNet-22k | 4 modelos do `timm` | `--models convnext_tiny_22k swin_t_22k convnext_small_22k efficientnet_v2_s_21k` |
| 7 | Etapa 3 | correções da revisão (5.1) | (já existiam) |

Detalhes que importam:

- **MixUp/CutMix** misturam a imagem, os rótulos (multi-hot ou one-hot viram suaves) e a idade (`--embedd`) com o
  mesmo `lam ~ Beta(α, α)`; no CutMix, `lam` é corrigido para a área de fato colada. Com os dois ligados, cada batch
  sorteia um. `--mix-prob` controla a fração de batches misturados.
- **Softmax com rótulos suaves**: a perda ficou `Σ v_i CE_i / Σ v_i`, com `v_i` o peso da classe verdadeira. Com
  rótulos one-hot é exatamente a `cross_entropy(weight=...)` de antes (testado).
- **Label smoothing** só no treino: BCE com alvo `y(1-ε) + ε/2`, softmax com `y(1-ε) + ε/C`. A perda de validação
  não muda, então continua comparável. A perda de **treino** com MixUp/smoothing fica mais alta: não compare com a
  de execuções antigas.
- **EMA**: média móvel de pesos e buffers do BatchNorm, com aquecimento `d = min(decay, (1+n)/(10+n))`. Validação,
  checkpoint e avaliação final usam a média. `--eval-only` reproduz as métricas (testado).
- **Apagamento aleatório**: um retângulo de 2-20% da área vira 0 (a média, depois da normalização), com
  probabilidade P por imagem.
- **Modelos 22k**: `timm` (só para esses modelos; `pip install timm`), pesos baixados do Hugging Face na 1ª vez.
  O `efficientnet_v2_s_21k` usa normalização 0,5/0,5: um módulo `Renorm` converte a entrada. Resolução: 224 px, e
  300 px no `efficientnet_v2_s_21k` (a de treino dos pesos; igual à do `efficientnet_b3`). Funcionam com
  `--embedd`, `--freq-channels`, congelamento e TTA.
- A resolução maior (384-448 px) ficou de fora por decisão de 16/12.

Testes: `projeto_pdi` 57, `classifier-ISIC2019-multilabel` 43 (18 novos em `tests/test_treino.py`). Smoke test de
ponta a ponta no ISIC falso (CPU): todas as opções novas juntas, com `--tta`; `--eval-only` reproduz as métricas
com EMA; softmax + MixUp; binário + idade + CutMix; `convnext_tiny_22k` binário; `efficientnet_v2_s_21k` com
`--prep vinheta pelos_freq --aug-fda 0.01 --freq-channels`; o `evaluate.py` lê e combina as saídas binárias e de
8 classes. Sem GPU nem imagens reais aqui, então ganho de verdade só no notebook.

## 7. Próximos passos

Os comandos, na ordem, estão em [instrucoes_treino.md](instrucoes_treino.md) (cada fase numa pasta própria). Resumo:

1. Sem GPU: `preds.npz` das execuções de 12/12 (ou `--eval-only` delas) → binário a partir das 8 classes.
2. Base binária com 2 sementes: `--binary` contra 8 classes binarizadas, `--loss softmax`.
3. Regularização (`--mixup`, `--ema`, ...) e pesos 22k, uma mudança por vez contra a base.
4. Etapa 3 (`pelos_freq`, FDA, canais de frequência) sobre a melhor configuração.
5. Ensemble guloso dos melhores, com TTA; teste uma vez só, no fim.
