# Conceitos do projeto: guia para a apresentação

Cada conceito traz uma explicação curta e, quando ajuda, uma frase pronta para dizer em voz alta (💬). As fórmulas
das métricas binárias estão em `docs/metricas.md`. Aqui ficam o significado delas e o papel de cada uma no projeto.

---

## 1. O problema

**ISIC-2019.** Base pública de cerca de 25 mil imagens de dermatoscopia, rotuladas em 8 classes.
- Malignas: MEL (melanoma), BCC (carcinoma basocelular), SCC (carcinoma espinocelular).
- Benignas: NV (nevo, a pinta comum), BKL (queratose benigna), DF (dermatofibroma), VASC (lesão vascular).
- AK (queratose actínica) é pré-maligna. Ela fica fora da avaliação binária, por isso o teste binário tem 5.817
  imagens.

**Dermatoscopia.** Foto da pele tirada com uma lente de aumento e luz controlada. Mostra estruturas que o olho não vê:
rede pigmentar, glóbulos, vasos.
💬 "É a imagem que o dermatologista olha com a lupa."

**Classificação binária × multiclasse.** O objetivo é a binária (maligno × benigno). Os modelos de 8 classes servem de
base: as 8 probabilidades são convertidas num escore binário (ver log-razão, seção 6).

**Desbalanceamento.** Nevos são a maioria das imagens. Isso explica a escolha de métrica e o uso de pesos por classe
no treino.

---

## 2. Métricas

**Acurácia.** Fração de acertos. Engana em base desbalanceada: dizer sempre "benigno" já acerta muito.

**Sensibilidade (revocação).** Dos malignos, quantos o modelo pegou. É a métrica mais crítica em câncer: um maligno
que passa é o pior erro.

**Especificidade.** Dos benignos, quantos o modelo liberou corretamente. Ela mede os alarmes falsos.

**Precisão.** Quando o modelo diz "maligno", quantas vezes acerta.

**Acurácia balanceada (bAcc).** Média da sensibilidade e da especificidade (no caso multiclasse, média da
sensibilidade de cada classe). É a métrica principal do projeto: dá o mesmo peso às duas classes, qualquer que seja
o tamanho delas.
💬 "Um modelo que diz sempre benigno tem bAcc 0,5: é um chute."

**bAcc multiclasse.** A mesma ideia nas 8 classes, usando a classe de maior probabilidade (argmax). Não depende de
limiar.

**F1.** Média harmônica de precisão e sensibilidade. Só é alto se as duas forem. No projeto, é a média entre as 8
classes (F1 macro).

**AUC (área sob a curva ROC).** Probabilidade de um maligno ao acaso receber escore maior que um benigno ao acaso.
0,5 é chute e 1,0 é perfeito. **Não depende de limiar**: mede a capacidade de separar as classes.
💬 "A AUC diz se o modelo sabe ordenar; o limiar decide onde cortar."

**mAP (mean Average Precision).** Para cada classe, a área sob a curva precisão × revocação, em média entre as
classes. É o equivalente do F1 sem limiar.

**Exact match e hamming loss.** Métricas multirrótulo. Exact match é a fração de imagens com todas as 8 saídas
certas; hamming loss é a fração de saídas erradas.

**Limiar (threshold).** Escore a partir do qual a imagem é chamada de maligna. Subir o limiar aumenta a precisão e a
especificidade e diminui a sensibilidade.

**Limiar de Youden.** O limiar que maximiza sensibilidade + especificidade − 1. É escolhido **na validação** e
aplicado no teste.

**Transferência do limiar.** O teste tem 42% de malignas e a validação 34%. O limiar ótimo da validação não é o ótimo
do teste. Por isso o ensemble ganhou em AUC e empatou em bAcc.

**Métrica dependente × independente de limiar.** Esta distinção foi a chave para ler o resultado do F1:
- Dependem do limiar: F1, precisão, sensibilidade, acurácia.
- Não dependem: AUC, mAP.

Se as primeiras sobem e as segundas caem, o modelo não ficou melhor em separar as classes: mudou o ponto de operação.

---

## 3. Validação e rigor estatístico

**Treino, validação e teste.**
- O treino ajusta os pesos.
- A validação escolhe a época, o limiar e os hiperparâmetros.
- O teste só é usado no fim, para não "colar".

**Ruído entre execuções.** O mesmo treino, rodado duas vezes com a mesma semente, mudou até 0,006 na bAcc, por causa
do não determinismo da GPU. Diferenças menores que isso não significam nada.

**Semente (seed).** Número que fixa o sorteio (divisão dos dados, inicialização, augmentation). Repetir um
experimento com outra semente testa se o ganho se mantém.

**Bootstrap.** Reamostra o conjunto de teste com reposição milhares de vezes e recalcula a métrica em cada amostra.
Isso dá um intervalo de confiança.

**Bootstrap pareado e estratificado.**
- Pareado: as mesmas imagens sorteadas para todos os modelos, para comparar de forma justa.
- Estratificado: cada amostra mantém o número de malignos e benignos.

**P(melhor).** Fração das reamostragens em que o modelo A supera o B. Regra adotada: o ganho só conta com P(melhor)
≥ 0,95, repetido com outra semente.
💬 "Em 100% das 2.000 reamostragens, o ensemble ganhou da referência."

**Overfitting (memorização).** O modelo decora o treino e piora na validação. Ele aparece quando a perda de
validação para de cair cedo (no projeto, por volta da época 5 a 7) enquanto a de treino continua caindo.

**Early stopping e paciência.** Interrompe o treino quando a métrica de validação não melhora por N épocas
(paciência) e guarda a melhor época (checkpoint).

---

## 4. PDI no domínio espacial

**Vinheta.** Borda escura e circular deixada pelo dermatoscópio.
- Detecção: só age se pelo menos 3 cantos forem escuros; as regiões escuras ligadas à borda formam a vinheta.
- Correção: recorta a caixa da área iluminada, mantendo 85% dela.

**Morfologia matemática.** Operações com um "elemento estruturante" (uma forma pequena):
- erosão: encolhe as regiões claras;
- dilatação: expande as regiões claras;
- abertura (erosão seguida de dilatação): remove o que é menor que o elemento;
- fechamento (dilatação seguida de erosão): preenche buracos menores que o elemento.

**Black-hat.** Fechamento menos a imagem. Realça estruturas **escuras e finas** em fundo claro, como pelos. Também
realça a rede pigmentar e os glóbulos, e esse foi o problema da primeira versão.

**Inpainting.** Preenche a região da máscara com informação da vizinhança (OpenCV, método de Telea). É assim que o pelo
"some".

**Abertura com segmentos de reta (pelos v2).** Abertura com um elemento em forma de reta de cerca de 60 px, em 36
direções, guardando o máximo entre elas. Só sobrevive o que contém um trecho reto longo.
💬 "Pelo é longo e reto; a rede pigmentar é feita de trechos curtos."

**Shades of Gray.** Constância de cor: estima a cor da luz pela média de Minkowski (potência 6) de cada canal e
divide por ela. A cor da lesão fica independente da câmera e da iluminação. No projeto, virou augmentation suave
porque apagava o eritema (a vermelhidão).

**Mosaico de diagnóstico.** Grade de antes e depois com 192 imagens (24 por classe), uma coluna por filtro. Foi a
ferramenta que revelou por que os filtros pioravam o resultado.
💬 "Em vez de confiar no número, fomos olhar as imagens."

---

## 5. PDI no domínio da frequência

**Transformada de Fourier (FFT).** Decompõe a imagem em senoides de várias frequências e orientações.
- Baixas frequências: variações lentas (iluminação, formato da lesão).
- Altas frequências: detalhes e bordas (pelos, textura).

**Amplitude e fase.**
- A amplitude diz *quanto* de cada frequência existe.
- A fase diz *onde* as estruturas estão.

Um experimento clássico: trocar as fases de duas imagens troca o conteúdo delas. A fase carrega a estrutura.

**Espectro.** Imagem do log da amplitude da FFT. Estruturas orientadas, como os pelos, aparecem como raios
perpendiculares a elas.

**Filtro log-Gabor.** Filtro passa-banda definido direto na frequência: gaussiana no *logaritmo* da frequência
radial vezes uma gaussiana na orientação. Não tem componente DC (ignora o brilho médio) e é estreito em ângulo, o que
corresponde a um filtro comprido no espaço: responde a linhas longas.

**Filtro de um lado só e resposta complexa.** Cobrindo só metade do espectro, a resposta do filtro sai complexa:
- parte **par** (real): detecta linha;
- parte **ímpar** (imaginária): detecta borda.

Elas formam um par em quadratura.

**Regra dos dois lados.** O pixel é pelo se a resposta par indicar linha escura, a par for maior que a ímpar (fase de
linha, não de borda) e os dois lados forem mais claros. Na borda de uma lesão, só um lado é claro.

**FDA (Fourier Domain Adaptation; Yang e Soatto, 2020).** Troca a amplitude das baixas frequências de uma imagem pela
de outra e mantém a fase. A ideia é mudar o "estilo" (câmera, luz) sem mudar o conteúdo.

**Por que a FDA falha em dermatoscopia.** A lesão e a vinheta também estão nas baixas frequências. Trocar a amplitude
delas escurece a lesão, cria halos e manchas de cor e pode gerar falsos tons azulados (e azul é pista de melanoma).

**FDA limitada (nossa contribuição).** Cada frequência só pode mudar entre 0,8× e 1,25× da amplitude original
(`np.clip` na razão entre as amplitudes). O resultado é uma variação plausível de tom, útil como augmentation.
💬 "Achado negativo também é resultado: mostramos onde a técnica quebra e como consertar."

**Wavelet de Haar à trous.** Decomposição em bandas de detalhe (horizontal, vertical, diagonal) em várias escalas,
sem reduzir a resolução. A energia dessas bandas entra como canais extras no modelo, somados à entrada por uma
convolução 1×1 **iniciada em zero**: o modelo começa idêntico ao pré-treinado e o treino decide quanto usar.

---

## 6. Redes neurais e treino

**CNN (rede convolucional).** Rede que aprende filtros espaciais em camadas: bordas, depois texturas, depois partes.
Exemplos usados: EfficientNet, DenseNet, VGG, ResNet.

**Transformer de visão (ViT, Swin, MaxViT).** Usa atenção: cada parte da imagem "olha" para as outras. O MaxViT
combina convolução e atenção.

**Transfer learning.** Começar de pesos pré-treinados no ImageNet (milhões de fotos comuns) e ajustar para lesões. Com
25 mil imagens, é indispensável.

**Congelamento do backbone (freeze).** Nas primeiras épocas, só a última camada treina; depois a rede inteira é
liberada com uma taxa de aprendizado menor. Isso evita estragar os pesos pré-treinados no começo.

**Função de perda.**
- **BCE com sigmoide:** cada classe é uma pergunta sim/não independente.
- **Entropia cruzada com softmax:** as classes competem e as probabilidades somam 1.
- **Pesos por classe:** erros nas classes raras pesam mais (DF ×13, NV ×0,25).

**Softmax × sigmoide.** No softmax, classes parecidas disputam a mesma probabilidade (SCC com BCC e AK). Essa é uma
hipótese para a queda da AUC das classes raras no teste do Villeneve.

**Data augmentation.** Variações aleatórias no treino (giros, espelhamentos, cor, FDA limitada) para o modelo não
decorar.

**MixUp.** Mistura duas imagens e os rótulos delas na mesma proporção (por exemplo, 70% de uma e 30% de outra). O
modelo aprende fronteiras mais suaves.

**CutMix.** Cola um recorte de uma imagem na outra; o rótulo é misturado pela área.

**Label smoothing.** Em vez de rótulo 100%, usa algo como 90% para a classe certa e divide o resto entre as outras.
Reduz a confiança excessiva.

**Regularização.** Nome geral para técnicas que reduzem o overfitting (MixUp, label smoothing, weight decay,
augmentation).

**EMA (média móvel dos pesos).** Mantém uma média suave dos pesos ao longo do treino e avalia com ela. Costuma
generalizar melhor.

**TTA (test-time augmentation).** Na avaliação, prevê a mesma imagem em 8 versões giradas e espelhadas e tira a
média. Usado só em validação e teste, nunca no treino.

**Pesos ImageNet-22k.** Pré-treino numa versão do ImageNet com 22 mil classes (10 vezes mais dados). Costuma
transferir melhor. Já implementado, falta treinar.

---

## 7. Combinação de modelos

**Ensemble.** Média das previsões de vários modelos. Os erros de modelos diferentes se cancelam em parte.
💬 "Sozinhos, cada modelo perde para a referência; juntos, ganham."

**Conversão de 8 classes para binário (log-razão).** Escore = log(soma das probabilidades malignas) − log(soma das
benignas). Foi a melhor conversão na validação, entre soma, máximo e noisy-OR.

**Média por postos (rank averaging).** Em vez de tirar a média dos escores, tira a média da posição de cada imagem
no ranking de cada modelo. Protege contra modelos com escalas diferentes.

**Seleção gulosa (Caruana).** Vai adicionando ao ensemble o modelo que mais melhora a métrica na validação. No
projeto, a média simples dos 7 modelos já bastou.

---

## 8. Engenharia

**Cache de imagens pré-processadas.** Os filtros são caros; aplicar uma vez e guardar acelera todas as épocas. O
cache paralelo usa todos os núcleos da CPU.

**preds.npz.** Arquivo com a previsão de cada imagem. Permite calcular ensembles e novas métricas sem treinar de
novo.

**Testes automatizados.** Cerca de 100 testes que conferem cada filtro e cada métrica, para mudar o código sem
quebrar o que já funcionava.

---

## Os números para ter na ponta da língua

| O quê | Valor |
|---|---|
| Referência binária (Villeneve) | bAcc 0,832 · AUC 0,911 |
| Meta | bAcc 0,90 (exige AUC ≈ 0,965) |
| Ruído entre execuções iguais | até 0,006 de bAcc |
| Filtros corrigidos × base (média de 7 modelos) | bAcc 0,839 × 0,841 (empate) |
| Ensemble de 7 modelos (teste binário) | **AUC 0,923**, P(melhor) = 1,00 |
| F1 com MixUp + label smoothing | 0,452 → 0,547 (efficientnet_b3, **+21%**) |
| Precisão, efficientnet_b3 | 0,349 → 0,443 (+27%) |
| Pelos v2: imagens com mais de 10% marcado | 72 → 7 |
| FDA limitada | ganho por frequência entre 0,8 e 1,25 |
