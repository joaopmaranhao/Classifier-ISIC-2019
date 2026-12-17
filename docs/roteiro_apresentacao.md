# Teleprompter: apresentação do Projeto PDI

Acompanha `docs/apresentacao_pdi.pptx` (21 slides). A fala total é de cerca de 10 minutos, num ritmo calmo de
~130 palavras por minuto.

**Como ler**
- **JOÃO** e **LORENZO** marcam quem fala.
- **[▶]** = passar para o próximo slide.
- *(itálico)* = indicação de cena; não se lê em voz alta.
- Uma frase por linha: respire no fim de cada uma.
- O tempo ao lado de cada slide é o momento em que ele deve começar.

**Divisão**
- João: abertura e a ideia 2 (frequência).
- Lorenzo: a ideia 1 (limpar a imagem) e os resultados, já que os treinos rodaram no notebook dele.
- Conclusão: os dois.

---

## Slide 1: Capa (0:00) · JOÃO

Olá! Eu sou o João,

*(Lorenzo)* e eu sou o Lorenzo.

**JOÃO**
Este é o nosso projeto de Processamento Digital de Imagens:
tratamento de imagens para classificar lesões de pele
entre malignas e benignas.

A ideia que guia tudo o que vamos mostrar é simples:
tratar a imagem não basta.
É preciso entender o que a rede neural já sabe
e medir com honestidade.

[▶]

## Slide 2: O problema (0:30) · JOÃO

Usamos o ISIC 2019:
são 25 mil imagens de dermatoscopia, de 8 tipos de lesão.

O objetivo é separar câncer,
melanoma e os dois carcinomas,
das lesões benignas.

E medimos com a acurácia balanceada,
porque a maioria das imagens é de pintas benignas.
Um modelo que dissesse sempre "benigno"
acertaria muito
e não serviria para nada.

[▶]

## Slide 3: Ponto de partida e meta (1:05) · JOÃO

Partimos do classificador do nosso colega Villeneve:
acurácia balanceada de 0,83
e AUC de 0,91.

A nossa meta era chegar a 0,90.

Para atacar isso, testamos duas ideias de PDI.
O Lorenzo começa pela primeira.

[▶]

## Slide 4: Ideia 1, limpar a imagem (1:30) · LORENZO

A primeira hipótese parecia óbvia:
pelos, a borda escura do dermatoscópio e as diferenças de cor
são ruído.

Se a gente limpar isso,
a rede olha só para a lesão
e acerta mais.

[▶]

## Slide 5: Três filtros (1:50) · LORENZO

Implementamos três filtros no domínio espacial.

A **vinheta**:
detectamos o círculo escuro do dermatoscópio e recortamos.

Os **pelos**:
um black-hat morfológico encontra as linhas escuras e finas,
e o inpainting preenche o lugar delas.

E a **cor**:
o Shades of Gray estima a iluminação e normaliza.

[▶]

## Slide 6: Primeiro resultado, piorou (2:25) · LORENZO

E o resultado foi…
piorou.

Em vez de desistir, a gente foi olhar o porquê.
Montamos um mosaico de antes e depois com 192 imagens.

E ali estava:
a máscara de pelos, em vermelho,
marcava a rede pigmentar da lesão.
O filtro apagava justamente
o que o médico usa para diagnosticar.

[▶]

## Slide 7: Pelos v2 (3:00) · LORENZO

A correção veio de uma observação geométrica:
pelo é longo e reto;
a rede pigmentar é feita de trechos curtos.

Então só mantemos na máscara
o que sobrevive a uma abertura com um segmento de reta longo,
testado em 36 direções.

Do lado direito, a versão antiga e a nova nas mesmas imagens.
As imagens com mais de 10% marcado
caíram de 72 para 7.

[▶]

## Slide 8: Código, pelos v2 (3:35) · LORENZO

No código, é isso:
o black-hat realça o que é escuro e fino,
e este laço aplica a abertura em cada direção
e fica com o máximo.

E tem uma trava de segurança:
se a máscara cobrir mais de 15% da imagem,
provavelmente é lesão, não pelo,
e a gente descarta.

João, e a outra frente?

[▶]

## Slide 9: Ideia 2, frequência (3:55) · JOÃO

A segunda frente foi o domínio da frequência.

Embaixo da lesão está o espectro de Fourier dela.
Repare nos raios:
estruturas longas e orientadas, como os pelos,
aparecem como direções no espectro.

[▶]

## Slide 10: Pelos por log-Gabor (4:15) · JOÃO

Isso permitiu detectar os pelos de outro jeito:
com filtros log-Gabor orientados, aplicados direto na FFT.

O truque é que a resposta é complexa:
a parte par detecta linha,
a parte ímpar detecta borda.

E exigimos linha escura com os **dois** lados claros,
porque na borda de uma lesão só um lado é claro.

O resultado:
em cima, numa crosta, ele não marca nada.
Embaixo, continua achando os pelos.

[▶]

## Slide 11: Código, log-Gabor (4:55) · JOÃO

No código, o banco de filtros é construído direto no espectro:
um termo radial vezes um termo angular estreito.

Como o filtro cobre só um lado do espectro,
a inversa sai complexa,
e daí tiramos linha e borda.

[▶]

## Slide 12: FDA limitada (5:15) · JOÃO

Este é o nosso achado mais interessante.

A FDA é uma técnica publicada que troca a amplitude
das baixas frequências entre duas imagens.
A teoria diz que a amplitude é o "estilo"
e a fase é a estrutura.

Em dermatoscopia, essa hipótese falha.
A lesão também mora nas baixas frequências.
Olhem a coluna do meio:
a FDA original destrói a imagem.

A nossa versão limita o quanto cada frequência pode mudar:
no máximo 25%.
E o resultado, à direita,
é uma variação de cor plausível,
boa para aumentar os dados de treino.

[▶]

## Slide 13: Código, FDA (6:00) · JOÃO

No código, a mudança é uma linha só:
este `clip`.

Sem ele, é a FDA do artigo.
Com ele, é a FDA limitada.

Lorenzo, e os números?

[▶]

## Slide 14: Medir antes de acreditar (6:15) · LORENZO

Antes dos números, uma lição.

Rodamos exatamente o mesmo treino duas vezes,
com a mesma semente.
A acurácia mudou até 0,006,
só por causa do não determinismo da GPU.

Ou seja:
qualquer diferença menor que isso é ruído.

Por isso adotamos bootstrap pareado e duas sementes
antes de dizer que algo melhorou.

[▶]

## Slide 15: Resultados (6:50) · LORENZO

E com essa régua,
vamos ao que funcionou.

[▶]

## Slide 16: Ensemble supera a referência (6:55) · LORENZO

Os filtros, sozinhos, empataram com a base.
A rede pré-treinada já aprende a ignorar pelos e vinheta.

O ganho veio de combinar modelos.
Pegamos 7 modelos de 8 classes
e convertemos cada um para maligno contra benigno.

Sozinho, o melhor deles chega a 0,897.
Juntos, o ensemble chega a **0,923** de AUC,
acima dos 0,911 da referência.

[▶]

## Slide 17: Código, ensemble (7:30) · LORENZO

A conversão é a log-razão
entre a probabilidade das classes malignas e das benignas.
O ensemble é a média.

E o bootstrap confirma:
em 100% das reamostragens,
o ensemble ganhou da referência.

[▶]

## Slide 18: F1 até 21% maior (7:55) · LORENZO

Outra proposta do nosso plano foi regularizar o treino,
com MixUp e label smoothing.

O Villeneve aplicou isso em três modelos,
e o F1 subiu em todos:
mais 9%, mais 20%
e mais 21% no efficientnet.

[▶]

## Slide 19: Menos alarmes falsos (8:20) · LORENZO

O que mudou foi isto:
o modelo passou a dar menos alarmes falsos.

Precisão mais 27%,
acurácia de 0,84 para 0,89.

O custo é que ele ficou mais conservador:
a sensibilidade caiu.
O próximo passo é recuperá-la
escolhendo melhor o limiar de decisão.

[▶]

## Slide 20: Adotado pelo Villeneve (8:50) · LORENZO

E talvez o resultado de que mais nos orgulhamos:

o Villeneve gostou do trabalho
e incorporou ao classificador dele
os filtros, a FDA limitada,
a cor como augmentation
e o nosso avaliador com bootstrap e ensemble.

[▶]

## Slide 21: Conclusão (9:15) · JOÃO e LORENZO

**JOÃO**
Para fechar:
o PDI nos ajudou mais a **entender** os dados
do que a melhorar o número diretamente.
O mosaico, as máscaras e o espectro mostraram
o que a rede precisa ver.

Mostramos que a FDA, como publicada,
não serve para dermatoscopia,
e propusemos uma versão que serve.

**LORENZO**
O ganho nos números veio de combinar modelos
e de regularizar o treino.

E a lição que fica:
entender antes de limpar,
medir antes de acreditar.

**OS DOIS**
Obrigado!

---

## Se perguntarem

- **"Por que os filtros não melhoraram?"** A rede pré-treinada já aprende a ignorar pelos e vinheta; tirar isso não
  acrescenta informação. A diferença ficou dentro do ruído (0,006).
- **"O F1 subiu, mas a AUC caiu?"** Sim. O modelo ficou mais conservador: ganha em precisão e perde em
  sensibilidade. O próximo passo é ajustar o limiar e testar cada mudança separada (softmax, MixUp, label
  smoothing).
- **"Por que a acurácia balanceada do ensemble não subiu junto com a AUC?"** O limiar escolhido na validação não
  transfere para o teste, que tem 42% de malignas contra 34% na validação.
- **"Onde está o código?"** Repositório `projeto_pdi` (filtros, FDA, avaliação) e o repositório do Villeneve, que
  incorporou parte dele.
