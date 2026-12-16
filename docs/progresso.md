# Progresso do trabalho

Última atualização: 15/12/2026.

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

## 3. Próximos passos

1. Rodar o mosaico de novo com o código novo, no notebook com as imagens, e conferir a coluna de pelos em
   imagens reais de 450 px (o teste acima foi em miniaturas).
2. Etapa 1 (base): `efficientnet_b3 --binary --tta` e `--loss softmax --tta`.
3. Etapa 2, uma mudança por vez contra a base, decidindo pela validação:
   `--prep vinheta`, `--prep pelos`, `--aug-cor 0.5`. Depois, as que ajudarem, juntas.
4. Recorte da lesão: só volta se a segmentação melhorar (o mosaico mostra a caixa na 2ª coluna).
5. Etapas 3 em diante do [plano](plano.md): frequência, resolução maior, ensembles.
