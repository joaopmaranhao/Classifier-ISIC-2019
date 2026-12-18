# Como rodar os experimentos

A ordem dos treinos, fase a fase, está em [instrucoes_treino.md](instrucoes_treino.md). Aqui ficam a instalação e
os comandos avulsos.

## No notebook com GPU

Precisa dos dois repositórios lado a lado (ou de `PDI_SRC=/caminho/projeto_pdi/src`):

```
pasta/
├── classifier-ISIC2019-multilabel/   (branch pdi)
└── projeto_pdi/
```

```bash
cd classifier-ISIC2019-multilabel
pip install -r requirements.txt          # além do PyTorch com CUDA
nvidia-smi                               # conferir o índice e a VRAM da GPU
```

Confirme que o PyTorch enxerga a GPU; se imprimir `False`, o treino inteiro vai rodar na CPU
(o `main.py` também mostra `device: cuda:0 (...)` na primeira linha):

```bash
python -c "import torch; print(torch.cuda.is_available(), torch.__version__)"
# False ou versão terminando em +cpu: reinstale com CUDA, ex.:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
```

O padrão do código é `--gpu 1`. Em uma máquina com uma GPU só, use sempre `--gpu 0`.
Se faltar VRAM, reduza com `--batch-size`.

```bash
# smoke test
python main.py --gpu 0 --models efficientnet_b3 --epochs 1 --subset 200 --out-dir outputs/smoke

# Etapa 1: nova base
python main.py --gpu 0 --models efficientnet_b3 --binary --tta
python main.py --gpu 0 --models efficientnet_b3 --loss softmax --tta

# Etapa 2: um filtro por vez (opções: vinheta pelos), sobre a base escolhida
python main.py --gpu 0 --models efficientnet_b3 --binary --prep vinheta
python main.py --gpu 0 --models efficientnet_b3 --binary --prep pelos

# cor: não é mais filtro do cache, é augmentation no treino (força aleatória até 0.5)
python main.py --gpu 0 --models efficientnet_b3 --binary --aug-cor 0.5

# Etapa 3: domínio da frequência
python main.py --gpu 0 --models efficientnet_b3 --binary --prep pelos_freq      # pelos via FFT (alternativa a pelos)
python main.py --gpu 0 --models efficientnet_b3 --binary --aug-fda 0.01         # FDA limitada (augmentation)
python main.py --gpu 0 --models efficientnet_b3 --binary --freq-channels        # canais de Haar na entrada

# Etapa 4: regularização e pesos ImageNet-22k (pip install timm)
python main.py --gpu 0 --models efficientnet_b3 --binary --mixup 0.2 --label-smoothing 0.1 --ema 0.999
python main.py --gpu 0 --models efficientnet_b3 --binary --cutmix 1.0 --erase 0.25
python main.py --gpu 0 --models convnext_tiny_22k swin_t_22k efficientnet_v2_s_21k --binary

# confirmação com outra semente (o split treino/validação não muda)
python main.py --gpu 0 --models efficientnet_b3 --binary --prep vinheta --seed 1

# reavaliar um best.pt já salvo, sem treinar
python main.py --gpu 0 --models efficientnet_b3 --binary --eval-only --tta
```

- Montar o cache **com filtros** é o passo lento: os filtros são código de CPU (numpy/OpenCV, sem versão para
  GPU), então rodam em vários processos (`--prep-workers`, padrão: núcleos − 2); a decodificação e o
  redimensionamento continuam na GPU. É feito uma vez por combinação de filtros. O cache sem filtros não muda.
- Cada variante vai para a própria pasta (ex.: `outputs/efficientnet_b3_binario_vinheta_s1`).
- Cada combinação de filtros gera um cache novo de ~20 GB. Apague os que não for usar.
- O nome do cache leva a versão dos filtros (`filter.VERSION`, ex.: `train_450_vinheta_v2.npy`): quando o código
  de um filtro muda, a versão sobe e o cache é refeito sozinho. Os caches antigos (sem `_v2`) podem ser apagados.
- `--eval-only` só dá validação limpa para pesos treinados com este mesmo split. Pesos do
  `classifier-ISIC2019` (binário) usaram outra separação: neles, só o teste vale.

## Na máquina sem GPU

Copie de volta as pastas de `outputs/` (basta o `preds.npz` de cada uma) e rode:

```bash
uv run python -m projeto_pdi.evaluate outputs/a outputs/b              # só validação
uv run python -m projeto_pdi.evaluate outputs/a outputs/b --ensemble   # mais a média das execuções
uv run python -m projeto_pdi.evaluate outputs/a --tta                  # previsões com TTA
uv run python -m projeto_pdi.evaluate outputs/a --test                 # só na configuração final
uv run python -m projeto_pdi.evaluate outputs/a --score max            # 8 classes: máximo das malignas (padrão: soma)
uv run python -m projeto_pdi.evaluate outputs/* --greedy --rank        # ensemble escolhido na validação, por postos
uv run python -m projeto_pdi.evaluate outputs/base outputs/x --bootstrap 2000   # IC 95% e diferença pareada
```

- Execuções binárias (`--binary`) e de 8 classes podem ser comparadas e combinadas: as imagens AK saem das de 8
  classes, então as duas têm as mesmas imagens. Para combiná-las, use `--rank`, porque as probabilidades das duas
  não estão na mesma escala.
- No `--bootstrap`, a primeira execução é a referência. `dAUC`/`dbAcc` são intervalos de 95% da diferença para ela,
  e `P(melhor)` é a fração de reamostragens em que a bAcc ficou acima da referência. Só considere ganho real com
  P(melhor) ≥ 0,95, repetido com outra semente.
- As execuções multilabel antigas também servem: o `preds.npz` delas dá o escore binário sem treinar. Se uma
  execução não tiver `preds.npz` (anterior à branch `pdi`), rode `main.py --eval-only` com o mesmo modelo e as mesmas
  opções: ele carrega o `best.pt` e salva as previsões.

Atenção: o `main.py` continua calculando e mostrando as métricas de teste em toda execução. As decisões devem ser
tomadas pela validação.

## Inspeção visual dos filtros (mosaico)

Roda em CPU e precisa só de numpy e OpenCV. Sorteia imagens de cada classe e mostra, por linha:
original, caixa da lesão, máscara de pelos (em vermelho), cada filtro sozinho e todos juntos.

```bash
# com o projeto_pdi instalado (uv)
uv run python -m projeto_pdi.mosaico --data-root /caminho/ISIC-2019 --out mosaico

# em outra máquina, sem instalar nada além de numpy e opencv
PYTHONPATH=/caminho/projeto_pdi/src python -m projeto_pdi.mosaico --data-root /caminho/ISIC-2019 --out mosaico

# opções: --per-class 24 (imagens por classe)  --rows 12 (por folha)  --split test  --images pasta_de_jpgs
```

Saídas em `mosaico/`: `mosaico_<CLASSE>_<n>.png`, `estatisticas.csv` (uma linha por imagem) e `resumo.txt`
(por classe: em quantas imagens a vinheta agiu, em quantas a lesão foi achada, tamanho do recorte, % de pixels
marcados como pelo e o ganho de cor).
