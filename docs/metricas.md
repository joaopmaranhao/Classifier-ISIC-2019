# Métricas de avaliação (ISIC-2019, benigno × maligno)

A classe **positiva é maligno**.

|                  | Previsto benigno         | Previsto maligno         |
|------------------|--------------------------|--------------------------|
| **Real benigno** | VN (benigno liberado)    | FP (alarme falso)        |
| **Real maligno** | FN (maligno que passou)  | VP (maligno detectado)   |

| Métrica | O que responde | Fórmula |
|---|---|---|
| Sensibilidade | Dos malignos, quantos o modelo pegou? | VP / (VP + FN) |
| Especificidade | Dos benignos, quantos liberou corretamente? | VN / (VN + FP) |
| Precisão | Quando disse "maligno", quantas vezes acertou? | VP / (VP + FP) |
| Acurácia | Quantas imagens acertou no total? | (VP + VN) / total |
| Acurácia balanceada | Média de sensibilidade e especificidade | (Sens + Espec) / 2 |
| F1 | Equilíbrio entre precisão e sensibilidade (média harmônica) | 2 · Prec · Sens / (Prec + Sens) |
| AUC | Chance de um maligno receber escore maior que um benigno, considerando todos os limiares | área sob a curva ROC |

- **AUC:** 0,5 equivale a chute e 1,0 é perfeito. Não depende do limiar.
- **Limiar:** escore a partir do qual a imagem é chamada de maligna. As demais métricas mudam com ele.
- **Limiar de Youden:** o que maximiza sensibilidade + especificidade − 1.
- **Parâmetros:** medem o tamanho do modelo, não o desempenho.
