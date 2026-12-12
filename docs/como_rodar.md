# Como rodar os experimentos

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

O padrão do código é `--gpu 1`. Em uma máquina com uma GPU só, use sempre `--gpu 0`.
Se faltar VRAM, reduza com `--batch-size`.

```bash
# smoke test
python main.py --gpu 0 --models efficientnet_b3 --epochs 1 --subset 200 --out-dir outputs/smoke

# Etapa 1: nova base
python main.py --gpu 0 --models efficientnet_b3 --binary --tta
python main.py --gpu 0 --models efficientnet_b3 --loss softmax --tta

# Etapa 2: um filtro por vez (opções: vinheta lesao pelos cor), sobre a base escolhida
python main.py --gpu 0 --models efficientnet_b3 --binary --prep cor

# confirmação com outra semente (o split treino/validação não muda)
python main.py --gpu 0 --models efficientnet_b3 --binary --prep cor --seed 1

# reavaliar um best.pt já salvo, sem treinar
python main.py --gpu 0 --models efficientnet_b3 --binary --eval-only --tta
```

- Cada variante vai para a própria pasta (ex.: `outputs/efficientnet_b3_binario_cor_s1`).
- Cada combinação de filtros gera um cache novo de ~20 GB. Apague os que não for usar.
- Se o código de um filtro mudar, use `--rebuild-cache`.
- `--eval-only` só dá validação limpa para pesos treinados com este mesmo split. Pesos do
  `classifier-ISIC2019` (binário) usaram outra separação: neles, só o teste vale.

## Na máquina sem GPU

Copie de volta as pastas de `outputs/` (basta o `preds.npz` de cada uma) e rode:

```bash
uv run python -m projeto_pdi.evaluate outputs/a outputs/b              # só validação
uv run python -m projeto_pdi.evaluate outputs/a outputs/b --ensemble   # mais a média das execuções
uv run python -m projeto_pdi.evaluate outputs/a --tta                  # previsões com TTA
uv run python -m projeto_pdi.evaluate outputs/a --test                 # só na configuração final
```

Atenção: o `main.py` continua calculando e mostrando as métricas de teste em toda execução. As decisões devem ser
tomadas pela validação.
