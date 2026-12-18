# Roteiro da apresentação (máximo 10 minutos)

Segue a ordem de `docs/apresentacao/slides.pptx` (23 slides). Linguagem leve, com poucos termos técnicos.
Cerca de 1094 palavras faladas: ~7,3 minutos em ritmo normal de conversa e ~9,3 em ritmo calmo
(os tempos abaixo usam o ritmo calmo). Ensaiem cronometrando.

**Divisão**
- Gabriel: abertura, parte 1 (pré-processamento) e parte 3 (avaliação).
- João Pedro: parte 2 (treino) e os resultados do treino.
- Fechamento: os dois.

**[▶]** = passar para o próximo slide. Os tempos ao lado de cada slide são o momento em que ele deve começar.

---

## Slide 1: Capa (0:00) · GABRIEL

Bom dia, eu me chamo Gabriel. Eu e meu colega João Pedro vamos apresentar o nosso trabalho final da
disciplina de Processamento Digital de Imagens.

[▶]

## Slide 2: O problema (0:15) · GABRIEL

O objetivo foi melhorar um classificador de lesões de pele, feito pelo nosso colega Villeneve: um programa que olha
fotos tiradas com a lente de aumento dos dermatologistas e diz se a lesão é maligna ou benigna.

As fotos vêm de um banco público com 25 mil imagens e 8 tipos de lesão. A dificuldade é que metade delas é de pintas
comuns, e alguns tipos têm só duzentas fotos. Um programa preguiçoso, que dissesse sempre "benigno", acertaria quase
sempre e não serviria para nada. Por isso, a nota principal dá o mesmo peso para todos os tipos, comuns e raros.

Quando começamos, essa nota era 0,83, numa escala em que 1 é perfeito.

[▶]

## Slide 3: O trabalho em três partes (1:10) · GABRIEL

Mexemos em três momentos: nas próprias imagens, na forma de treinar o programa e na forma de transformar a resposta
dele numa decisão e medir se melhorou de verdade.

[▶]

## Slide 4: Parte 1, pré-processamento (1:25) · GABRIEL

A primeira ideia foi limpar as imagens: pelos, a borda preta que a lente deixa e diferenças de iluminação pareciam
distração. Sem isso, o programa olharia só para a lesão.

[▶]

## Slide 5: Três filtros (1:40) · GABRIEL

Fizemos três filtros: um que recorta a borda preta redonda; um que procura linhas escuras e finas, os pelos, e pinta
por cima com a cor da pele em volta; e um que deixa todas as fotos com a mesma iluminação.

[▶]

## Slide 6: Primeiro resultado, piorou (2:00) · GABRIEL

Aplicamos os filtros, treinamos de novo… e as notas pioraram.

Para entender por quê, montamos um painel com 192 fotos, antes e depois. Em vermelho está o que o filtro achou que
era pelo: ele também pegava os desenhos naturais da lesão, justamente o que o médico usa para dar o diagnóstico. E o
filtro de cor apagava a vermelhidão da pele, que é pista de alguns tipos de lesão.

[▶]

## Slide 7: Pelos v2 (2:35) · GABRIEL

A solução veio de uma observação simples: pelo é comprido e reto; os desenhos da lesão são pedacinhos curtos. Então o
filtro passou a só aceitar linhas longas e retas, testando 36 direções. À direita, a versão antiga e a nova: as fotos
em que ele apagava um pedaço grande caíram de 72 para 7.

O filtro de cor saiu. Na versão final ficaram dois: o da borda preta e o dos pelos.

[▶]

## Slide 8: Código, pelos v2 (3:10) · GABRIEL

No código: realçamos o que é escuro e fino, testamos as 36 direções e só fica o que é reto e comprido. E tem uma
trava: se for apagar mais de 15% da imagem, provavelmente é a lesão, e ele não apaga nada.

João, e o treino?

[▶]

## Slide 9: Parte 2, treino (3:35) · JOÃO PEDRO

A segunda parte é o treino. À esquerda, a mesma lesão como o programa a vê em momentos diferentes. Já explicamos por
quê.

[▶]

## Slide 10: Os dados (3:50) · JOÃO PEDRO

Dividimos as fotos em três: 21 mil para estudar, 3.700 para ir conferindo e 6.200 para a prova final, usada só no
fim. E fotos da mesma lesão ficam sempre do mesmo lado; senão o programa reconheceria a lesão, como um aluno que viu
a prova antes.

[▶]

## Slide 11: 7 redes pré-treinadas (4:15) · JOÃO PEDRO

Nenhum programa aprendeu do zero: todos já chegam treinados com milhões de fotos do dia a dia, e só a parte que dá a
resposta é trocada para os 8 tipos de lesão. E escolhemos famílias diferentes, cada uma com o seu "jeito de olhar".

[▶]

## Slide 12: Augmentation (4:35) · JOÃO PEDRO

A cada rodada de treino, as fotos aparecem diferentes: giradas, espelhadas, aproximadas, mais claras ou mais escuras.
Lesão não tem "lado certo", então o programa ganha exemplos novos de graça.

[▶]

## Slide 13: Classes raras pesam mais (4:50) · JOÃO PEDRO

São quase 11 mil pintas comuns e só 207 fotos do tipo mais raro. Por isso, errar uma lesão rara custa 53 vezes mais;
senão o programa aprenderia o atalho de dizer "pinta comum" para tudo.

[▶]

## Slide 14: Contra a memorização (5:10) · JOÃO PEDRO

Vimos que o programa estava decorando as fotos de estudo, como um aluno que decora as respostas da lista. Com fotos
novas, parava de melhorar lá pela quinta rodada.

Usamos duas ideias contra a decoreba. Misturar fotos: 70% de um melanoma e 30% de uma pinta comum, e dizemos isso ao
programa. E nunca pedir certeza absoluta: em vez de "100% melanoma", "quase com certeza melanoma". As duas ensinam o
programa a ser mais humilde.

[▶]

## Slide 15: Código, misturar fotos (5:50) · JOÃO PEDRO

No código, a certeza "quase absoluta" é só um ajuste na correção. E a cada grupo de fotos sorteamos a proporção e
misturamos as fotos e as respostas.

Gabriel, e como sabemos se funcionou?

[▶]

## Slide 16: Parte 3, avaliação (6:05) · GABRIEL

A terceira parte é a avaliação: como a resposta vira uma decisão, e como sabemos se melhorou de verdade.

[▶]

## Slide 17: Do modelo à decisão (6:15) · GABRIEL

Três passos. Primeiro, juntamos as chances dos 8 tipos numa nota só: quanto mais parece câncer do que não câncer.
Segundo, escolhemos a partir de que nota ele diz "é câncer", usando as fotos de conferência, nunca as da prova.
Terceiro, repetimos a comparação milhares de vezes, sorteando as fotos da prova.

[▶]

## Slide 18: Medição (6:45) · GABRIEL

Por que tanto cuidado? Treinando o mesmo programa duas vezes, do mesmo jeito, a nota já muda um pouquinho por acaso.
Melhora menor que isso não quer dizer nada.

E foi o que aconteceu com os filtros: limpando, 0,839; sem limpar, 0,841. Empate. Os programas já aprendem sozinhos
a ignorar os pelos. Limpar do jeito certo não atrapalha mais, mas também não ajuda.

[▶]

## Slide 19: Ensemble supera a referência (7:15) · GABRIEL

O que funcionou foi juntar vários programas, como ouvir vários médicos em vez de um só. Sozinho, cada um era um pouco
pior que o original, mas eles erram em fotos diferentes. Juntos, passaram o original na capacidade de separar câncer
de não câncer: de 0,911 para 0,923.

[▶]

## Slide 20: Código, ensemble (7:40) · GABRIEL

No código: a nota única de cada programa, a média dos sete e 2.000 comparações sorteadas. O grupo ganhou em todas.

João, e o treino sem decoreba?

[▶]

## Slide 21: F1 até 21% maior (7:55) · JOÃO PEDRO

Testamos o treino sem decoreba em três programas, e a nota que equilibra acertos e alarmes falsos subiu em todos:
9%, 20% e 21%.

[▶]

## Slide 22: Menos alarmes falsos (8:10) · JOÃO PEDRO

O programa passou a dar bem menos alarmes falsos: quando aponta um tipo de lesão, acerta 27% mais vezes, e o acerto
geral foi de 84% para 89%.

Mas há um custo: ele ficou mais cauteloso e deixa escapar alguns casos que antes encontrava. Ele não ficou mais
esperto; mudou o ponto em que decide. O próximo passo é ajustar esse ponto.

[▶]

## Slide 23: Obrigado pela atenção! (8:40) · GABRIEL e JOÃO PEDRO

**GABRIEL**
Para fechar: limpar as imagens só funcionou depois que entendemos o que o filtro estava apagando, e mesmo assim o
programa já sabia ignorar os pelos sozinho.

**JOÃO PEDRO**
A melhora de verdade veio de ensinar o programa a não decorar e de ouvir várias opiniões. E o Villeneve gostou e
passou a usar essas ideias no classificador dele.

**GABRIEL**
A lição que fica: entender antes de limpar, medir antes de acreditar.

**OS DOIS**
Obrigado pela atenção!

---

## Cola: o nome técnico de cada coisa (para perguntas)

| No roteiro | Nome técnico |
|---|---|
| nota que dá o mesmo peso a todos os tipos | acurácia balanceada (bAcc) |
| repetir a avaliação milhares de vezes, sorteando as fotos | bootstrap pareado |
| acaso entre dois treinos iguais | ruído da GPU (até 0,006 de bAcc) |
| método clássico para apagar pelos | DullRazor (black-hat morfológico + inpainting) |
| filtro que corrigia a cor da iluminação | Shades of Gray |
| só aceitar linhas longas e retas, em 36 direções | abertura morfológica com segmentos de reta |
| trava de 15% | limite de cobertura da máscara (`max_frac`) |
| borda preta redonda | vinheta do dermatoscópio |
| desenhos naturais da lesão | rede pigmentar e glóbulos |
| painel com 192 fotos | mosaico de diagnóstico (24 por classe) |
| programas que já chegam treinados | redes pré-treinadas no ImageNet (transfer learning) |
| rodada de treino | época |
| misturar fotos | MixUp |
| nunca pedir certeza absoluta | label smoothing |
| fotos raras valem mais | pesos por classe na perda (inverso da frequência) |
| fotos giradas, espelhadas, mais claras | data augmentation |
| equilíbrio entre acertos e alarmes falsos | F1 |
| quando aponta um tipo de lesão, acerta | precisão (média das 8 classes) |
| lesões de outros tipos corretamente descartadas | especificidade (média das 8 classes) |
| lesões de cada tipo encontradas | sensibilidade (média das 8 classes) |
| ponto em que decide dizer "é este tipo" | limiar de decisão |
| capacidade de separar câncer de não câncer | AUC |
| ponto em que decide dizer "é câncer" | limiar de decisão |
| "quanto mais parece câncer do que não câncer" | log-razão das probabilidades malignas × benignas |
| juntar a opinião de vários programas | ensemble (média dos escores de 7 redes) |
