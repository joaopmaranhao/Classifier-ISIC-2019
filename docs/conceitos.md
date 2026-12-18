# Conceitos do projeto: guia para a apresentação

Só o que entrou na **versão final** do projeto, em três partes: pré-processamento, treino e avaliação. O que foi
testado e ficou de fora está listado no fim, para o caso de perguntarem.

Cada conceito traz:
- uma explicação curta;
- 🗣️ como dizer em palavras simples (é a linguagem do `docs/apresentacao/roteiro.md`);
- às vezes, 💬 uma frase pronta para a apresentação.

As fórmulas das métricas binárias estão em `docs/metricas.md`.

---

## 1. O problema

**ISIC-2019.** Base pública de cerca de 25 mil imagens de dermatoscopia, rotuladas em 8 classes.
- Malignas: MEL (melanoma), BCC (carcinoma basocelular), SCC (carcinoma espinocelular).
- Benignas: NV (nevo, a pinta comum), BKL (queratose benigna), DF (dermatofibroma), VASC (lesão vascular).
- AK (queratose actínica) é pré-maligna.

🗣️ "Um banco público com 25 mil fotos de lesões de pele, de 8 tipos."

**Dermatoscopia.** Foto da pele tirada com lente de aumento e luz controlada. Mostra estruturas que o olho não vê:
rede pigmentar, glóbulos, vasos.
🗣️ "A foto que o dermatologista tira com a lente de aumento."

**Classificação binária × multiclasse.** O objetivo final é binário (maligno × benigno). As redes aprendem as 8
classes, e as 8 probabilidades são convertidas num escore binário (ver log-razão, seção 5).
🗣️ "No fim, a pergunta é só uma: é câncer ou não é?"

**Desbalanceamento.** Metade do treino é NV (10.941 imagens); DF tem só 207. Isso explica a escolha da métrica e os
pesos por classe no treino.
🗣️ "A maioria das fotos é de pintas comuns; alguns tipos têm só duzentas fotos."

---

## 2. Métricas

**Acurácia.** Fração de acertos. Engana em base desbalanceada: dizer sempre "benigno" já acerta muito.
🗣️ "Acerto geral."

**Sensibilidade (revocação).** Dos casos de uma classe, quantos o modelo encontrou. É a métrica mais crítica em
câncer: um maligno que passa é o pior erro.
🗣️ "Quantos casos ele encontra."

**Especificidade.** Dos casos das outras classes, quantos o modelo descartou corretamente. Mede os alarmes falsos.
🗣️ "Quantos casos de outros tipos ele descarta certo."

**Precisão.** Quando o modelo aponta uma classe, quantas vezes acerta.
🗣️ "Quando ele aponta, acerta?"

**Acurácia balanceada (bAcc).** Média das sensibilidades de cada classe (no binário, média de sensibilidade e
especificidade). É a métrica principal: dá o mesmo peso a todas as classes, qualquer que seja o tamanho delas.
🗣️ "A nota que dá o mesmo peso para os tipos comuns e os raros."
💬 "Um modelo que diz sempre benigno tem bAcc 0,5: é um chute."

**bAcc multiclasse.** A mesma ideia nas 8 classes, usando a classe de maior probabilidade. Não depende de limiar. É a
métrica usada para escolher a melhor época do treino.

**F1.** Média harmônica de precisão e sensibilidade: só é alto se as duas forem. No projeto, é a média entre as 8
classes (F1 macro).
🗣️ "A nota que equilibra acertos e alarmes falsos."

**AUC (área sob a curva ROC).** Probabilidade de um caso positivo ao acaso receber escore maior que um negativo ao
acaso. 0,5 é chute e 1,0 é perfeito. **Não depende de limiar**: mede a capacidade de separar as classes.
🗣️ "A capacidade de separar câncer de não câncer."
💬 "A AUC diz se o modelo sabe ordenar; o limiar decide onde cortar."

**mAP.** Para cada classe, a área sob a curva precisão × revocação, em média entre as classes. É um "F1 sem limiar".

**Exact match.** Fração de imagens com todas as 8 saídas certas.

**Atenção ao ler os resultados.** Os números de F1, precisão, sensibilidade, especificidade e acurácia da rodada
com MixUp são **médias entre as 8 classes**, não maligno × benigno. Só a AUC do ensemble (0,923) é maligno × benigno.

**Limiar (threshold).** Escore a partir do qual o modelo diz "é esta classe". Subir o limiar aumenta a precisão e a
especificidade e diminui a sensibilidade.
🗣️ "O ponto em que ele decide dizer 'é câncer'."

**Limiar de Youden.** O limiar que maximiza sensibilidade + especificidade − 1. É escolhido **na validação** e
aplicado no teste sem mexer.

**Transferência do limiar.** O teste tem 42% de malignas e a validação, 34%. O limiar ótimo da validação não é o
ótimo do teste. Por isso o ensemble ganhou em AUC, mas empatou em bAcc.

**Métrica dependente × independente de limiar.** Foi a chave para ler o resultado do F1:
- Dependem do limiar: F1, precisão, sensibilidade, especificidade, acurácia.
- Não dependem: AUC, mAP.

Se as primeiras sobem e as segundas caem, o modelo não ficou melhor em separar as classes: mudou o ponto em que
decide.
🗣️ "Ele não ficou mais esperto; ficou mais cauteloso."

---

## 3. Parte 1: pré-processamento (vinheta + pelos v2)

Os dois filtros são aplicados **uma única vez**, quando o cache de imagens é montado (corte central quadrado de
450×450 px).

**Vinheta.** Borda escura e circular deixada pelo dermatoscópio.
- Detecção: só age se pelo menos 3 cantos forem escuros; as regiões escuras ligadas à borda formam a vinheta.
- Correção: recorta a caixa da área iluminada, mantendo 85% dela.

🗣️ "A borda preta redonda que a lente deixa na foto."

**Morfologia matemática.** Operações com um "elemento estruturante" (uma forma pequena):
- erosão: encolhe as regiões claras;
- dilatação: expande as regiões claras;
- abertura (erosão seguida de dilatação): remove o que é menor que o elemento;
- fechamento (dilatação seguida de erosão): preenche buracos menores que o elemento.

**Black-hat.** Fechamento menos a imagem. Realça estruturas **escuras e finas** em fundo claro, como pelos. Também
realça a rede pigmentar e os glóbulos, e esse foi o problema da primeira versão.
🗣️ "Procura linhas escuras e finas."

**Inpainting (Telea).** Preenche a região da máscara com informação da vizinhança. É assim que o pelo "some".
🗣️ "Pinta por cima com a cor da pele em volta."

**DullRazor.** O método clássico de remover pelos: black-hat + limiar + inpainting. Foi a nossa primeira versão, que
apagava a rede pigmentar.

**Pelos v2: abertura com segmentos de reta.** Sobre o resultado do black-hat, uma abertura com elemento em forma de
reta (~60 px), em 36 direções, guardando o máximo. Só sobrevive o que contém um trecho reto longo. Depois:
- componentes curtos são descartados;
- se a máscara cobrir mais de 15% da imagem, ela é descartada inteira (provavelmente é a lesão).

🗣️ "Só aceita linhas longas e retas, e não apaga nada se for querer apagar demais."
💬 "Pelo é longo e reto; a rede pigmentar é feita de trechos curtos."

**Mosaico de diagnóstico.** Grade de antes e depois com 192 imagens (24 por classe), uma coluna por filtro. Foi o
que revelou por que os filtros pioravam: a máscara antiga marcava a rede pigmentar. Com a v2, as imagens com mais de
10% marcado caíram de 72 para 7.
🗣️ "Um painel com 192 fotos, antes e depois, para olhar uma por uma."
💬 "Em vez de confiar no número, fomos olhar as imagens."

**Resultado.** Vinheta + pelos v2 × sem filtro: bAcc 0,839 × 0,841, um empate dentro do ruído. A rede pré-treinada já
aprende a ignorar pelos.

---

## 4. Parte 2: treino

**Divisão dos dados.**
- Treino: 21.631 imagens. Validação: 3.700 (15% do treino). Teste: 6.191 (conjunto de teste do ISIC-2019, sem UNK).
- A validação é separada **por lesão**: fotos da mesma lesão ficam todas do mesmo lado. Senão, a rede reconheceria
  a lesão já vista, e a validação ficaria otimista demais.
- É estratificada por classe (mantém as proporções).
- O treino ajusta os pesos; a validação escolhe a época e o limiar; o teste só é usado no fim.

🗣️ "Fotos da mesma lesão nunca ficam uma no treino e outra na prova."

**CNN (rede convolucional).** Rede que aprende filtros espaciais em camadas: bordas, depois texturas, depois partes.

**Transformer de visão.** Usa atenção: cada pedaço da imagem "olha" para os outros. O MaxViT combina convolução e
atenção.

**As redes usadas.**
- Ensemble (7): resnet50, densenet121, efficientnet_b0, efficientnet_b3, mobilenet_v3_large, convnext_tiny,
  vit_b_16.
- Rodada com MixUp (3): maxvit_t, vgg13_bn, efficientnet_b3.
- Entrada de 224×224 px (efficientnet_b3: 300×300).

🗣️ "Vários programas, cada um com o seu jeito de olhar."

**Transfer learning.** Todas começam com pesos pré-treinados no ImageNet (milhões de fotos comuns); só a última
camada é trocada por uma de 8 saídas. Com 21 mil imagens, é indispensável.
🗣️ "Os programas já chegam treinados com milhões de fotos do dia a dia."

**Data augmentation (na GPU).** A cada época, cada imagem aparece diferente:
- rotação livre e espelho;
- zoom mantendo de 70% a 100% do campo;
- deslocamento de até 10%;
- brilho, contraste e saturação variando até 20%;
- bordas da rotação preenchidas por reflexão.

Só no treino; validação e teste não recebem augmentation.
🗣️ "As fotos aparecem giradas, espelhadas, aproximadas, mais claras ou mais escuras. Lesão não tem lado certo."

**Pesos por classe.** Peso = total / (8 × imagens da classe), então cada imagem pesa 1 em média. NV pesa 0,25 e DF
pesa 13,1: errar um DF custa 53 vezes mais que errar um NV.
🗣️ "Fotos de lesões raras valem mais; senão o programa aprenderia a dizer 'nevo' para tudo."

**Função de perda.**
- **BCE com sigmoide** (rodada do ensemble): cada classe é uma pergunta sim/não independente, com peso nos positivos.
- **Entropia cruzada com softmax** (rodada com MixUp): as classes competem e as probabilidades somam 1.

Nas duas, a ideia de pesar as classes raras é a mesma.

**Congelamento (freeze).** Nas 3 primeiras épocas, só a camada nova treina; depois a rede inteira é liberada. Isso
evita que os gradientes de uma camada ainda aleatória estraguem os pesos pré-treinados.

**Otimização.** AdamW (taxa 0,0001, weight decay 0,0001), taxa caindo em cosseno ao longo de até 30 épocas,
precisão bf16 para caber na GPU de 16 GB.

**Early stopping.** A cada época, mede na validação e guarda a época com maior bAcc multiclasse (a AUC desempata).
Para depois de 10 épocas sem melhora.
🗣️ "A cada rodada, conferimos numa prova e guardamos a melhor."

**Overfitting (memorização).** O modelo decora o treino: a perda de treino continua caindo, mas a de validação para
de cair cedo (no projeto, por volta da época 5 a 7).
🗣️ "Como um aluno que decora as respostas da lista em vez de entender a matéria."

**Regularização.** Técnicas que reduzem a memorização: MixUp, label smoothing, weight decay, augmentation.

**MixUp (α = 0,2).** Mistura duas imagens do mesmo lote e os rótulos na mesma proporção. A proporção vem de uma
Beta(0,2; 0,2), que quase sempre fica perto de 0 ou de 1 (misturas leves).
🗣️ "Misturar fotos: '70% melanoma e 30% pinta comum'."

**Label smoothing (0,1).** O alvo da classe certa passa de 1 para cerca de 0,91, e o resto é dividido entre as outras.
Reduz a confiança excessiva.
🗣️ "Nunca pedir certeza absoluta."

**Resultado.** Com MixUp + label smoothing, o F1 subiu nos 3 modelos (+9%, +20%, +21%). A precisão subiu 27% e
a acurácia foi de 0,84 para 0,89. Custo: sensibilidade de 0,86 para 0,77 e AUC menor.

---

## 5. Parte 3: avaliação

**preds.npz.** Todo treino salva a probabilidade de cada imagem. Toda a avaliação abaixo roda sem treinar de novo.

**Log-razão (8 classes → binário).** Escore maligno = log(soma das probabilidades de MEL, BCC e SCC) − log(soma das
benignas). Foi a melhor conversão na validação, entre soma, máximo e noisy-OR.
🗣️ "Uma nota só: quanto mais parece câncer do que não câncer."

**Ensemble.** Média dos escores binários dos 7 modelos. Os erros de modelos diferentes se cancelam em parte.
🗣️ "Pedir a opinião de vários médicos em vez de um só."
💬 "Sozinhos, cada modelo perde para a referência; juntos, ganham."

**Ruído entre execuções.** O mesmo treino, rodado duas vezes com a mesma semente, mudou até 0,006 na bAcc, por causa
do não determinismo da GPU. Diferenças menores que isso não significam nada.
🗣️ "Treinando duas vezes do mesmo jeito, a nota já muda um pouquinho por acaso."

**Bootstrap.** Reamostra o conjunto de teste com reposição milhares de vezes (2.000 no projeto) e recalcula a métrica
em cada amostra. Isso dá um intervalo de confiança.
- Pareado: as mesmas imagens sorteadas para todos os modelos, para comparar de forma justa.
- Estratificado: cada amostra mantém o número de casos de cada classe.

🗣️ "Repetir a comparação milhares de vezes, sorteando as fotos de teste."

**P(melhor).** Fração das reamostragens em que o modelo A supera o B. Regra adotada: o ganho só conta com P(melhor)
≥ 0,95.
💬 "Em 100% das 2.000 reamostragens, o ensemble ganhou do convnext_tiny (o modelo de comparação)."

---

## 6. Testado, mas fora da versão final

Para responder se perguntarem. Nada disto está nos resultados mostrados.

| O quê | Por que ficou de fora |
|---|---|
| Correção de cor (Shades of Gray) | apagava a vermelhidão da pele, pista de AK |
| Recorte da lesão | mudava a escala da lesão e às vezes pegava a região errada |
| Pelos por frequência (log-Gabor), FDA limitada, canais de Haar | implementados e validados visualmente, mas nunca treinados |
| TTA, EMA, CutMix, pesos ImageNet-22k | implementados, sem treino nos resultados finais |
| Média por postos e seleção gulosa de modelos | implementadas; a média simples dos 7 modelos já bastou |

---

## Os números para ter na ponta da língua

| O quê | Valor |
|---|---|
| Referência binária (Villeneve) | bAcc 0,832 · AUC 0,911 |
| Meta | bAcc 0,90 |
| Ruído entre execuções iguais | até 0,006 de bAcc |
| Pelos v2: imagens com mais de 10% marcado | 72 → 7 |
| Filtros corrigidos × sem filtro (média de 7 modelos) | bAcc 0,839 × 0,841 (empate) |
| Divisão dos dados | 21.631 treino · 3.700 validação · 6.191 teste |
| Peso por classe | NV 0,25 · DF 13,1 (53×) |
| Ensemble de 7 modelos (maligno × benigno) | **AUC 0,923** (melhor modelo sozinho: 0,897), P(melhor) = 1,00 contra o convnext_tiny |
| F1 com MixUp + label smoothing (média das 8 classes) | 0,452 → 0,547 (efficientnet_b3, **+21%**) |
| Precisão, efficientnet_b3 | 0,349 → 0,443 (+27%) |
| Sensibilidade, efficientnet_b3 (o custo) | 0,859 → 0,768 |
