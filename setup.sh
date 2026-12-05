#!/usr/bin/env bash
set -euo pipefail

# Instala o uv se não estiver disponível
if ! command -v uv >/dev/null 2>&1; then
    echo "uv não encontrado, instalando..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
fi

# Instala o Python da versão exigida e cria o .venv com todas as dependências (incluindo dev)
uv python install
uv sync

echo "Setup concluído! Ative o ambiente com: source .venv/bin/activate"
