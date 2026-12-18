# Instruções de treino (para o Villeneve)

Última atualização: 16/12/2026.

Este documento diz **exatamente** o que rodar, em que ordem e o que mandar de volta. Os detalhes de instalação estão
em [como_rodar.md](como_rodar.md); o porquê de cada etapa está no [plano](plano.md) (seção "Prioridades").

## Por que este documento existe

As execuções de 15/12 e 16/12 (`_tmp_vinheta_...`) **não usaram a branch `pdi`**. Dá para ver no `metrics.json`: o
campo `run` delas não tem `binary`, `prep`, `tta`, `split_seed`, e o nosso código não gera nomes com `_tmp_`.
Com isso:

- não sabemos qual versão dos filtros foi usada (a máscara de pelos mudou duas vezes);
- não há `preds.npz`, então não dá para calcular o binário nem combinar modelos aqui;
- comparações com a base podem estar misturando versões de código.

A partir de agora, **todo treino sai da branch `pdi`, sem alterações locais**, com os comandos abaixo.

## 1. Preparar (uma vez)

```
pasta/
├── classifier-ISIC2019-multilabel/   (branch pdi, atualizada)
└── projeto_pdi/                      (branch pdi, atualizada)
```

```bash
cd pasta/projeto_pdi && git fetch && git checkout pdi && git pull
cd ../classifier-ISIC2019-multilabel && git fetch && git checkout pdi && git pull
git status                                    # tem que estar limpo: nada modificado
pip install -r requirements.txt               # agora inclui timm (modelos *_22k)
python -c "import torch, timm; print(torch.cuda.is_available(), torch.__version__, timm.__version__)"
nvidia-smi                                    # índice da RTX 5060 Ti
PYTHONPATH=.:../projeto_pdi/src python -m pytest -q tests   # 43 testes passando
```

Defina as opções comuns (iguais às da base de 12/12; **não mude entre execuções**):

```bash
GPU=0                                         # o índice da 5060 Ti no nvidia-smi
COMUM="--gpu $GPU --patience 10 --freeze-epochs 3"
```

Com zsh, use `${=COMUM}` no lugar de `$COMUM` nos comandos (o zsh não separa a variável em palavras).

**Cada fase grava numa pasta própria** (`--out-dir outputs/fase1`, `outputs/fase2`, ...). Assim nenhuma execução
sobrescreve outra com o mesmo nome (ex.: o `efficientnet_b3` de 8 classes da fase 1 e o da base antiga).

Pode apagar os caches antigos em `cache/` (os `_tmp_`, os `_vinheta_lesao_pelos_cor` e os sem `_v2`). Cada cache
com filtros ocupa ~20 GB.

### Conferir que está rodando do jeito certo

Depois da primeira execução de cada fase:

1. A pasta tem o nome gerado pelo código, ex.: `outputs/efficientnet_b3_binario_s1`. Não renomeie pastas.
2. `outputs/<execução>/preds.npz` existe.
3. `outputs/<execução>/metrics.json` → `run` tem `binary`, `prep`, `tta`, `mixup`, `ema` etc. com os valores pedidos.
4. A primeira linha do log é `device: cuda:...`, não `cpu`.
5. Com `--prep`, o cache se chama `..._vinheta-pelos_freq_v2.npy` (com `_v2`).

Se algo disso falhar, pare e avise; não ajuste o código localmente.

## 2. Fase 0: reaproveitar a base de 12/12 (só inferência)

Os `best.pt` da bateria sem filtro de 12/12 servem para testar a prioridade 1 (binário a partir das 8 classes) sem
treinar. Na pasta onde eles estão (cada modelo em `<pasta>/<modelo>/best.pt`):

```bash
python main.py $COMUM --out-dir <pasta-da-12-12> --eval-only --tta \
    --models resnet50 densenet121 efficientnet_b0 efficientnet_b3 mobilenet_v3_large convnext_tiny vit_b_16
```

Isso não treina: carrega cada `best.pt`, gera o `preds.npz` (com e sem TTA) e refaz as métricas. Antes, guarde uma
cópia do `split.json` antigo e depois compare: `cmp split_antigo.json <pasta-da-12-12>/split.json` (tem que ser
igual; se não for, avise).

## 3. Fase 1: nova base binária (12 treinos)

Dois modelos, três formulações, duas sementes. **Mande os resultados antes de seguir** (eu escolho a base pela
validação).

```bash
for M in efficientnet_b3 convnext_tiny; do
  for S in 42 1; do
    python main.py $COMUM --out-dir outputs/fase1 --models $M --seed $S --tta --binary        # binário direto
    python main.py $COMUM --out-dir outputs/fase1 --models $M --seed $S --tta                 # 8 classes (BCE)
    python main.py $COMUM --out-dir outputs/fase1 --models $M --seed $S --tta --loss softmax  # 8 classes (softmax)
  done
done
```

Anote o tempo por época de cada modelo (aparece na barra de progresso): serve para orçar as próximas fases.

## 4. Fase 2: regularização (sobre a base escolhida)

`$BASE` = as opções da formulação vencedora da fase 1 (ex.: `--binary`, ou nada, ou `--loss softmax`), que eu
informo. Primeiro uma semente; o que ganhar repete com `--seed 1`.

```bash
M=efficientnet_b3          # e depois convnext_tiny
O="--out-dir outputs/fase2"
python main.py $COMUM $O --models $M --tta $BASE --mixup 0.2
python main.py $COMUM $O --models $M --tta $BASE --ema 0.999
python main.py $COMUM $O --models $M --tta $BASE --mixup 0.2 --label-smoothing 0.1 --ema 0.999
python main.py $COMUM $O --models $M --tta $BASE --cutmix 1.0
python main.py $COMUM $O --models $M --tta $BASE --erase 0.25
```

A perda de **treino** com MixUp/CutMix/label smoothing fica mais alta: é esperado, não compare com execuções antigas.
A de validação continua comparável.

## 5. Fase 3: pesos ImageNet-22k

Com a melhor regularização da fase 2 (`$REG`):

```bash
python main.py $COMUM --out-dir outputs/fase3 --models convnext_tiny_22k swin_t_22k efficientnet_v2_s_21k \
    --tta $BASE $REG
```

Na primeira vez os pesos são baixados do Hugging Face (precisa de internet). Se faltar VRAM, `--batch-size 32`
(ou menor) e avise o valor usado.

## 6. Fase 4: PDI e domínio da frequência (uma mudança por vez)

Sobre a melhor configuração até aqui (`$MELHOR` = modelo + `$BASE` + `$REG`):

```bash
python main.py $COMUM --out-dir outputs/fase4 $MELHOR --tta --prep vinheta pelos_freq     # cache novo: demora na 1ª vez
python main.py $COMUM --out-dir outputs/fase4 $MELHOR --tta --prep vinheta pelos          # para comparar com a máscara antiga
python main.py $COMUM --out-dir outputs/fase4 $MELHOR --tta --aug-fda 0.01
python main.py $COMUM --out-dir outputs/fase4 $MELHOR --tta --aug-cor 0.5
python main.py $COMUM --out-dir outputs/fase4 $MELHOR --tta --freq-channels
```

Use só **um** removedor de pelos (`pelos` ou `pelos_freq`); o código recusa os dois juntos.

## 7. Fase 5: modelos para o ensemble

3 a 5 arquiteturas diferentes com a configuração final, `--tta`, e as duas sementes. A combinação é feita na
máquina sem GPU, a partir dos `preds.npz`.

## 8. O que mandar de volta (depois de cada fase)

Sem os pesos (`best.pt` é grande e não precisa vir):

```bash
F=outputs/fase1               # a pasta da fase
tar czf resultados_$(basename $F)_$(date +%m%d_%H%M).tgz $F/split.json $F/summary.json \
    $F/*/preds.npz $F/*/metrics.json $F/*/history.json
```

e o snapshot HTML do visualizador, como antes. Guarde os `best.pt`: a fase 5 e o `--eval-only` precisam deles.

## 9. Regras

- **Não** use `--clear`: ele apaga resultados que ainda vão entrar no ensemble.
- **Não** mude `--patience`, `--freeze-epochs`, `--epochs`, `--lr`, `--split-seed` nem a resolução (`--img-size`).
  A resolução maior está adiada.
- **Não** escolha nada olhando o teste: o `main.py` mostra o teste em toda execução, mas a decisão é pela
  validação, aqui, com `projeto_pdi.evaluate --bootstrap`.
- Uma mudança por vez contra a base. Diferença só conta com P(melhor) ≥ 0,95 no bootstrap e repetida com outra
  semente.
- Se uma execução cair no meio, rode o mesmo comando de novo (ela recomeça do zero, na mesma pasta).

## 10. Problemas comuns

| Sintoma | O que fazer |
|---|---|
| `device: cpu` no log | PyTorch sem CUDA: `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128` |
| `--gpu 1 inválida` | use o índice do `nvidia-smi` (`GPU=0` numa GPU só) |
| `CUDA out of memory` | `--batch-size 32` (ou 24, 16) e avise |
| `ModuleNotFoundError: timm` | `pip install timm` |
| `projeto_pdi não encontrado` com `--prep` | os dois repositórios lado a lado, ou `export PDI_SRC=/caminho/projeto_pdi/src` |
| `--eval-only: não há pesos em ...` | `--out-dir` e as opções têm que ser as mesmas do treino (elas definem o nome da pasta) |
