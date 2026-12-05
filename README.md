# Dependências

Inicialmente, utilizamos apenas o gerenciador de pacotes do Python:
- [uv](https://docs.astral.sh/uv/)

O resto das dependências é resolvido por ele (definidas no `pyproject.toml` e travadas no `uv.lock`):

| Uso | Pacotes |
|---|---|
| Projeto | numpy, matplotlib, pandas, scikit-learn, opencv-python, torch |
| Desenvolvimento | pytest, ruff |

# Setup do projeto

### Opção 1: script automático

```bash
chmod +x setup.sh
./setup.sh
```

O script instala o `uv` (caso não exista), o Python exigido pelo projeto e todas as dependências.

### Opção 2: manual

```bash
# 1. Instalar o uv (se ainda não tiver)
curl -LsSf https://astral.sh/uv/install.sh | sh

# 2. Instalar o Python e as dependências
uv python install
uv sync
```

O `uv sync` cria o ambiente virtual em `.venv/` com exatamente as versões do `uv.lock`.

# Uso

Rode comandos dentro do ambiente com `uv run` (não precisa ativar o venv):

```bash
uv run python src/projeto_pdi/arquivo.py   # executar um script
uv run pytest                              # rodar os testes
uv run ruff check .                        # lint
uv run ruff format .                       # formatar o código
```

Ou ative o ambiente manualmente: `source .venv/bin/activate`.

### Adicionando novas dependências

```bash
uv add nome-do-pacote          # dependência do projeto
uv add --dev nome-do-pacote    # dependência de desenvolvimento
```

Sempre faça commit do `pyproject.toml` e do `uv.lock` juntos.
