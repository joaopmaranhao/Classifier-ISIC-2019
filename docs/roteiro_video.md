# Roteiro do vídeo (10 min)

Rascunho de 16/12/2026, atualizado à noite com a medição de ruído, o ensemble binário, o teste de softmax + MixUp e a
adoção pelo Villeneve. Fala em tom de apresentação: ~130 palavras por minuto. Os tempos somam 10:00; os blocos
marcados com ⟳ dependem dos treinos e são atualizados quando os resultados chegarem.

Fio condutor: **"tratar a imagem não basta; é preciso entender o que a rede já sabe e medir com honestidade"**.
O vídeo conta uma investigação, não só uma lista de técnicas.

## Resumo conceitual (o que fizemos, em uma página)

1. **Problema.** Classificar lesões de pele do ISIC-2019 em maligno (MEL, BCC, SCC) × benigno. Métrica: acurácia
   balanceada (bAcc), porque as classes são desbalanceadas. Ponto de partida: bAcc 0,83 / AUC 0,91 (binário do
   Villeneve). Meta: 0,90, que exige AUC ≈ 0,965.
2. **Hipótese inicial: limpar a imagem ajuda.** Pelos, vinheta do dermatoscópio e variação de cor seriam ruído; tirá-los
   faria a rede olhar para a lesão.
3. **PDI no domínio espacial.** Vinheta (detecção do círculo e recorte), pelos (black-hat morfológico + inpainting),
   cor (Shades of Gray), recorte da lesão. **Resultado: piorou.** O mosaico (antes/depois em 192 imagens) mostrou
   por quê: a máscara de pelos apagava rede pigmentar e glóbulos, e a cor apagava o eritema. Corrigimos a máscara
   com **aberturas morfológicas por segmentos de reta** (pelo é longo e reto; a rede é feita de trechos curtos).
4. **PDI no domínio da frequência.**
   - **Pelos por log-Gabor:** filtros orientados na FFT; a parte par detecta linha, a ímpar detecta borda; exige linha
     escura com os dois lados claros. Mais conservador, não marca crostas nem escamas.
   - **FDA (troca de amplitude de baixa frequência):** a hipótese "amplitude = estilo, fase = estrutura" **falha** em
     dermatoscopia, porque a lesão também está nas baixas frequências. Criamos a **FDA limitada** (ganho por frequência
     entre 0,8 e 1,25).
   - **Canais de wavelet de Haar** somados à entrada por uma convolução 1×1 iniciada em zero.
5. **Resultado do PDI: empate com a base.** A rede pré-treinada já aprende a ignorar pelos e vinheta; remover isso não
   acrescenta informação.
6. **Medir com honestidade.** Repetir o mesmo treino variou até 0,006 na bAcc por modelo (não determinismo da GPU):
   diferenças menores que isso são ruído. Adotamos bootstrap pareado e duas sementes.
7. **O que funcionou: combinar modelos.** O ensemble dos 7 modelos (8 classes convertidas em binário pela
   log-razão maligno/benigno) chegou a **AUC 0,923** no teste, acima do binário de referência (0,911), com 100% de
   confiança no bootstrap. A bAcc empatou (0,831) porque o limiar escolhido na validação não transfere bem para o
   teste, que tem outra distribuição.
8. **Softmax + MixUp + label smoothing** (testado pelo Villeneve em 3 modelos): o F1 subiu (ex.: 0,452 → 0,547), mas
   a AUC, o mAP e a sensibilidade caíram. O modelo passou a arriscar menos: menos falsos positivos, mais casos
   perdidos (SCC: sensibilidade 0,915 → 0,667). Lição: métrica dependente de limiar não mede se o modelo é melhor.
9. **Adoção.** O Villeneve incorporou ao repositório dele os filtros (vinheta, pelos v2, pelos por frequência), a FDA
   limitada, a cor como augmentation, o cache paralelo, o `preds.npz` e o avaliador com bootstrap e ensemble.
10. **Próximo:** pesos ImageNet-22k, EMA e TTA (prontos e testados, falta treinar), escolha de limiar mais estável e
    ensemble dos novos modelos.

| # | Bloco | Tempo | Duração |
|---|---|---|---|
| 1 | Problema e objetivo | 0:00–0:50 | 0:50 |
| 2 | Ponto de partida | 0:50–1:40 | 0:50 |
| 3 | Nossa abordagem | 1:40–2:30 | 0:50 |
| 4 | PDI no domínio espacial: filtros | 2:30–4:30 | 2:00 |
| 5 | PDI no domínio da frequência | 4:30–6:40 | 2:10 |
| 6 | Resultados ⟳ | 6:40–8:45 | 2:05 |
| 7 | Adoção e próximos passos ⟳ | 8:45–9:30 | 0:45 |
| 8 | Conclusão | 9:30–10:00 | 0:30 |

---

## 1. Problema e objetivo (0:00–0:50)

**Tela:** título; 4 imagens do ISIC (MEL, NV, BCC, BKL) lado a lado.

**Fala:**
- Câncer de pele: diagnóstico precoce muda o prognóstico; a dermatoscopia ajuda, mas depende de especialista.
- ISIC-2019: ~25 mil imagens de treino, 8 classes. Nosso foco: **maligno (MEL, BCC, SCC) × benigno**.
- Métrica: **acurácia balanceada** (média de sensibilidade e especificidade), porque as classes são desbalanceadas
  e errar um maligno custa mais.
- Objetivo: superar os modelos de referência usando **processamento digital de imagens**.

## 2. Ponto de partida (0:50–1:40)

**Tela:** visualizador do Villeneve (`isic2019_snapshot_2026-12-12_1220.html`), aba de comparação dos modelos.

**Fala:**
- Partimos dos classificadores do Villeneve: 28 arquiteturas do torchvision (ResNet, EfficientNet, ConvNeXt, ViT...),
  pré-treinadas no ImageNet.
- Melhor binário: bAcc **0,83**, AUC 0,91.
- Conta que guiou o projeto: chegar a 0,90 exige AUC ≈ 0,965. Não é um ajuste fino, é um salto.
- O que faltava: nenhum pré-processamento, previsões não salvas, uma semente só.

## 3. Nossa abordagem (1:40–2:30)

**Tela:** diagrama simples: imagem → cache 450 px (filtros, CPU) → augmentation (GPU) → modelo → `preds.npz` →
avaliação (máquina sem GPU). Depois, o índice do `docs/plano.md`.

**Fala:**
- Plano em etapas, uma técnica por vez, comparada com a base.
- Divisão de máquinas: treino no notebook com GPU; desenvolvimento, testes e análise numa máquina sem GPU.
- Decisões de engenharia que tornaram isso possível:
  - filtros fixos aplicados **uma vez** no cache (de mais de 2 h para minutos, em paralelo);
  - augmentation aleatória **na GPU**;
  - toda execução salva as probabilidades por imagem → ensembles e métricas sem retreinar.

## 4. PDI no domínio espacial (2:30–4:30)

### 4a. Os filtros (2:30–3:15)

**Tela:** `src/projeto_pdi/filter.py` (registro `GEOMETRIC`/`PIXEL` no fim do arquivo); uma linha do mosaico v1.

**Fala:**
- **Vinheta**: detecta o círculo preto do dermatoscópio e recorta (evita o atalho "borda preta = hospital X").
- **Pelos (DullRazor)**: black-hat morfológico encontra estruturas finas e escuras; inpainting de Telea preenche.
- **Cor (Shades of Gray)**: normaliza o iluminante.
- **Recorte da lesão**: segmenta e centraliza.

### 4b. Primeiro resultado: piorou (3:15–3:45)

**Tela:** tabela do `progresso.md` §1.3; depois `data/mosaicos/v1` (uma imagem com rede pigmentar "apagada").

**Fala:**
- Com os 4 filtros, a AUC caiu nos 7 modelos. A classe que mais perdeu foi AK.
- Para entender, criamos o **mosaico**: antes/depois de cada filtro em 192 imagens.
- O culpado: a máscara de pelos marcava **rede pigmentar, glóbulos e pontos**, exatamente as pistas de melanoma.
  A cor apagava o eritema, que é a pista de AK.

### 4c. Máscara de pelos v2 (3:45–4:30)

**Tela:** `hair_mask` em `filter.py` (as aberturas com segmentos de reta); `data/video/hair_cmp.jpg`.

**Fala:**
- Ideia: pelo é **longo e reto**; a rede pigmentar é feita de trechos curtos.
- Abertura morfológica com segmentos de reta de ~60 px em 36 direções: só sobrevive o que tem trecho reto longo.
- Imagens com mais de 10% marcado: 72 → 7. A cor virou augmentation suave; o recorte saiu do pipeline.
- Mas sobrou um problema em texturas densas (crostas, escamas): feixes de retas cruzadas. Isso motivou a etapa 3.

## 5. PDI no domínio da frequência (4:30–6:40)

### 5a. Pelos por filtros log-Gabor (4:30–5:20)

**Tela:** `_log_gabor_bank` e `hair_mask_freq` em `filter.py`; `data/video/vsfreq.jpg` (v2 × frequência).

**Fala:**
- Banco de filtros log-Gabor orientados (12 direções, 2 escalas) aplicados na FFT.
- Filtro de um lado do espectro → resposta complexa: parte **par** detecta linha, parte **ímpar** detecta borda.
- Pixel é pelo se: linha escura forte, fase de linha (par > ímpar) e **os dois lados** mais claros (na borda de uma
  lesão, só um lado é claro).
- Resultado: mais conservador, não marca rede nem crostas.

### 5b. FDA: um achado negativo (5:20–6:15)

**Tela:** `data/video/fda_betas.jpg` → `fda_var.jpg`; depois `src/projeto_pdi/freq.py` (função `fda`, o `clip` do
ganho).

**Fala:**
- FDA (Yang & Soatto, 2020): trocar a amplitude das baixas frequências da FFT entre imagens transfere o "estilo"
  (câmera, iluminação) e mantém a fase (a estrutura).
- Em dermatoscopia **a hipótese falha**: a lesão e a vinheta também estão nas baixas frequências. A FDA original
  deixa a lesão preta e cria manchas de cor.
- Testamos variantes (escala log, só crominância, manter luminância): todas falham; uma cria lesões azul-esverdeadas
  falsas, e azul é pista de melanoma.
- Solução: **FDA limitada**, ganho de cada frequência entre 0,8 e 1,25. Vira uma variação plausível de tom.

### 5c. Canais de frequência no modelo (6:15–6:40)

**Tela:** classe `FreqChannels` em `models/factory.py`.

**Fala:**
- Energia das bandas de detalhe de uma wavelet de Haar sem decimação, somada à entrada por uma convolução 1×1
  **iniciada em zero**: o modelo começa idêntico ao pré-treinado e o treino decide quanto usar.

## 6. Resultados (6:40–8:45) ⟳

**Tela:** as quatro tabelas abaixo (slides); curvas de treino de um modelo (`history.png` do HTML de 16/12); terminal
com a saída do `evaluate.py --bootstrap`.

### 6a. Filtros: empate (6:40–7:10)

| Média de 7 modelos, teste | Sem filtro | 4 filtros | Vinheta + pelos v2 |
|---|---:|---:|---:|
| bAcc macro | 0,841 | 0,832 | 0,839 |
| AUC macro | 0,922 | 0,913 | 0,921 |
| mAP | 0,613 | 0,594 | 0,618 |

**Fala:**
- Os filtros corrigidos recuperaram a perda, mas **empataram** com a base.
- Diferenças por modelo para cima e para baixo, do tamanho do ruído de um treino: não dá para afirmar ganho.
- Interpretação: a rede pré-treinada já aprende a ignorar pelos e vinheta; tirar isso da imagem não acrescenta
  informação.
- As curvas mostram outra coisa: **memorização cedo** (perda de validação mínima na época 5–7). O gargalo é
  generalização, não ruído na imagem.

### 6b. Quanto é ruído? (7:10–7:30)

| Mesmo treino, rodado duas vezes | Diferença por modelo |
|---|---|
| bAcc macro | até 0,006 |
| bAcc multiclasse | até 0,016 |

**Fala:**
- Repetimos o mesmo treino, mesma semente. As 3 primeiras épocas saem idênticas; depois o não determinismo da GPU
  amplifica diferenças de 1e-6.
- A "piora" de um modelo que tínhamos visto era só isso. Daí a regra: bootstrap pareado e duas sementes.

### 6c. Ensemble binário (7:30–8:10)

| Teste binário (5.817 imagens) | AUC | bAcc |
|---|---:|---:|
| Binário de referência (Villeneve) | 0,911 | 0,832 |
| Melhor modelo isolado (efficientnet_b0, 8 classes → binário) | 0,897 | 0,816 |
| **Ensemble dos 7 modelos** | **0,923** | **0,831** |

**Fala:**
- Cada modelo de 8 classes, sozinho, separa maligno de benigno pior que o binário dedicado. Combinados, passam dele:
  ganho de AUC confirmado em 100% das reamostragens do bootstrap, sem treinar nada a mais.
- A forma de converter importa: log(malignas) − log(benignas) foi a melhor na validação.
- A bAcc empatou porque o limiar da validação não transfere: o teste tem 42% de malignas contra 34%. Com o melhor
  limiar possível no teste seria 0,845, mas esse número não vale (usa o teste para escolher); serve só de diagnóstico.

### 6d. Softmax + MixUp + label smoothing: o F1 engana (8:10–8:45)

| Teste, 8 classes, limiar de Youden | F1 macro | Sensibilidade | AUC macro | mAP |
|---|---:|---:|---:|---:|
| efficientnet_b3, sigmoide (antes) | 0,452 | 0,859 | 0,921 | 0,635 |
| efficientnet_b3, softmax + MixUp + LS | **0,547** | 0,768 | 0,871 | 0,613 |

O mesmo padrão aparece no maxvit_t e no vgg13_bn.

**Fala:**
- O F1 subiu nos três modelos. Mas o F1 depende do limiar: o modelo novo marca menos positivos. Ganha em precisão e
  perde em sensibilidade.
- As métricas que não dependem de limiar (AUC e mAP) caíram. A capacidade de separar as classes piorou; o que mudou foi
  o ponto de operação.
- Em câncer, perder casos é o pior erro: a sensibilidade de SCC foi de 0,915 para 0,667.
- Hipótese: com softmax, as classes raras competem com as parecidas (SCC com BCC e AK) e perdem probabilidade.
  Próximo teste: separar o efeito de cada mudança.

⟳ **Quando chegarem os treinos novos:** acrescentar o efeito de pesos 22k, EMA e TTA, e o ensemble final.

## 7. Adoção e próximos passos (8:45–9:30) ⟳

**Tela:** o repositório do Villeneve no GitHub (pasta `tmp/` e o histórico de commits); depois a seção
"Prioridades" do `docs/plano.md`.

**Fala:**
- O Villeneve incorporou o nosso trabalho ao classificador dele: filtros, FDA limitada, cor como augmentation, cache
  paralelo, previsões salvas por imagem e o avaliador com bootstrap e ensemble. Ele também adotou MixUp e label
  smoothing.
- Próximos passos, pelo custo × ganho: pesos ImageNet-22k, EMA e TTA (já implementados e testados, 100 testes
  automatizados), limiar mais estável e ensemble dos novos modelos.
- Regra que adotamos: diferença só conta com 95% de confiança no bootstrap e repetida com outra semente.

## 8. Conclusão (9:30–10:00)

**Tela:** 3 bullets.

**Fala:**
- PDI ajudou a **entender** os dados (mosaico, máscaras) mais do que a melhorar o número.
- Achado principal: a FDA, como publicada, não serve para dermatoscopia; a versão limitada sim.
- O ganho real veio de combinar modelos (AUC 0,911 → 0,923), não de limpar a imagem.
- Lição: inspecionar visualmente e medir com rigor (métricas sem limiar, bootstrap, sementes) antes de acreditar
  num ganho.
- O trabalho foi adotado pelo dono do classificador de referência.

---

## Material a preparar

| Item | Onde está |
|---|---|
| Imagens de exemplo por classe | uma coluna "original" do mosaico (`data/mosaicos/v2/mosaico_*_1.png`) |
| Mosaico v1 (pelos estragando a rede) | `data/mosaicos/v1/` |
| Comparação de máscaras de pelos | `data/video/hair_cmp.jpg`, `data/video/vsfreq.jpg`, `data/video/zoom.jpg` |
| Variantes da FDA | `data/video/fda_betas.jpg`, `fda_var.jpg`, `fda_lam.jpg` |
| Tabelas de resultados | `docs/progresso.md` §1.3 e §5.2; ensemble: `evaluate.py` em `data/outputs_1855/outputs` com `--score logratio --ensemble --bootstrap 2000 --test` |
| Curvas de treino | `history.png` no visualizador (snapshot de 16/12) |
| Softmax + MixUp + LS | `docs/html/isic2019_snapshot_2026-12-16_2256.html` (comparar com `..._1855.html` e `..._1220.html`) |
| Adoção | `github.com/Villeneve/classifier-ISIC2019-multilabel`: pasta `tmp/` e commits de 15 e 16/12 |
| Código | `filter.py` (`hair_mask`, `hair_mask_freq`), `freq.py` (`fda`), `factory.py` (`FreqChannels`), `evaluate.py` |

## A decidir

- Quem fala cada bloco (e se aparece rosto ou só tela).
- Gravação: tela + voz por bloco, editados juntos, ou uma tomada só.
- Se os treinos não chegarem a tempo, o bloco 6 fica como está e o 7 ganha 20 s mostrando os testes rodando.
