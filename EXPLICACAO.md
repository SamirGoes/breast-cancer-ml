# Aula Completa — Tech Challenge de Machine Learning

---

## PARTE 1 — O PROBLEMA

### O que estamos resolvendo?

Você tem uma amostra de tecido retirada de um tumor de mama (biópsia FNA — Fine Needle Aspiration). Um laboratório fotografa as células e um software mede 30 características dos núcleos celulares.

A pergunta é: **esse tumor é maligno (canceroso) ou benigno (não canceroso)?**

Hoje isso é feito por um patologista olhando no microscópio. Nosso objetivo é **criar um modelo de IA que ajude** — não substitua — esse profissional.

---

## PARTE 2 — O DATASET

### O que são os dados?

O arquivo `data.csv` tem **569 linhas** (pacientes) e **32 colunas**.

```
id | diagnosis | radius_mean | texture_mean | ... (30 features)
```

- **`id`** — número da paciente. Inútil para o modelo, jogamos fora.
- **`diagnosis`** — o que queremos prever: `M` (Maligno) ou `B` (Benigno)
- **As 30 features** — medidas dos núcleos celulares

### De onde vêm as 30 features?

Para cada tumor, o software mediu **10 características** dos núcleos:

| Característica | O que mede |
|---|---|
| `radius` | Tamanho do núcleo |
| `texture` | Irregularidade da textura (desvio padrão dos tons de cinza) |
| `perimeter` | Perímetro do núcleo |
| `area` | Área do núcleo |
| `smoothness` | Suavidade da borda |
| `compactness` | Quão "compacto" é o núcleo (perímetro²/área) |
| `concavity` | Profundidade das concavidades nas bordas |
| `concave points` | Número de pontos côncavos nas bordas |
| `symmetry` | Simetria do núcleo |
| `fractal_dimension` | Complexidade da borda |

E para cada uma dessas 10 características, calculou **3 estatísticas**:
- **`_mean`** — média entre todos os núcleos da imagem
- **`_se`** — erro padrão (variação)
- **`_worst`** — pior valor (média dos 3 maiores valores)

10 × 3 = **30 features**.

### Classes desbalanceadas

```
Benigno (B):  357 amostras → 62.7%
Maligno (M):  212 amostras → 37.3%
```

Isso é chamado de **desbalanceamento de classes**. Se você simplesmente chutasse "benigno" para tudo, acertaria 62.7% das vezes — uma acurácia alta sem aprender nada. Por isso **acurácia sozinha não é uma boa métrica** aqui.

---

## PARTE 3 — EDA (Análise Exploratória de Dados)

EDA significa: **antes de criar qualquer modelo, entenda os seus dados**.

### Por que fazer EDA?

- Encontrar erros (valores impossíveis, nulos, duplicatas)
- Entender a distribuição das variáveis
- Descobrir quais features têm mais relação com o alvo
- Guiar a escolha de modelos e estratégias

### O que fizemos?

**1. Histogramas das features por diagnóstico**

Para cada feature, plotamos a distribuição dos benignos vs malignos. Se as duas curvas ficam **bem separadas**, essa feature é boa preditora. Se ficam sobrepostas, ela não ajuda muito.

Exemplo: `area_mean` — os malignos têm área maior, bem separado. `fractal_dimension_mean` — quase sobrepostos, pouco útil.

**2. Boxplots**

Mostram a mediana, quartis e outliers. Confirma visualmente a separação. Tumores malignos têm sistematicamente:
- **Maior tamanho** (radius, area, perimeter)
- **Bordas mais irregulares** (concavity, concave_points)

Isso faz sentido biologicamente: células cancerosas crescem desordenadamente, ficam maiores e com formas irregulares.

**3. Heatmap de correlação**

Correlação mede **o quanto duas variáveis variam juntas**. Vai de -1 a +1:
- `+1` → quando uma sobe, a outra sempre sobe
- `-1` → quando uma sobe, a outra sempre desce
- `0` → sem relação linear

Descobrimos **alta multicolinearidade**: `radius_mean`, `radius_se` e `radius_worst` são muito correlacionadas entre si — faz sentido, são a mesma medida em diferentes estatísticas. Isso importa porque para Regressão Logística pode causar instabilidade nos coeficientes.

**4. Correlação com o target**

As features mais correlacionadas com `diagnosis = 1 (Maligno)`:
- `concave_points_worst` (0.79)
- `perimeter_worst` (0.78)
- `concave_points_mean` (0.78)
- `radius_worst` (0.78)
- `area_worst` (0.77)

**5. Pairplot**

Gráfico de dispersão de cada feature contra as outras, colorido por classe. Revelou que as classes são **visualmente separáveis**, o que indica que um modelo linear já deve funcionar bem.

---

## PARTE 4 — PRÉ-PROCESSAMENTO

### Encode do target

O modelo não entende texto, só números. Convertemos:
```python
'M' → 1   # Maligno — a classe positiva, o que queremos detectar
'B' → 0   # Benigno
```

A convenção de `Maligno = 1` é importante: métricas como Precision, Recall e F1 são calculadas **em relação à classe positiva (1)**.

### Train/Test Split

Separamos os dados em dois conjuntos:

```
Treino (80%) → 455 amostras: o modelo aprende com esses
Teste  (20%) → 114 amostras: avaliamos com esses (o modelo nunca viu)
```

**Por que separar?** Para medir se o modelo **generaliza** — ou seja, se funciona em dados novos — e não apenas memorizou os dados de treino.

**`stratify=y`**: garante que a proporção de 37%/63% seja mantida em ambos os conjuntos. Sem isso, por acaso o teste poderia ter muito mais malignos que o treino.

### StandardScaler

Normaliza cada feature para **média 0 e desvio padrão 1**:

```
valor_normalizado = (valor - média) / desvio_padrão
```

**Por que isso é necessário?**

Imagine que `area_mean` varia de 100 a 2000, e `smoothness_mean` varia de 0.05 a 0.16. Se um algoritmo usa distância (KNN) ou gradiente (Regressão Logística), a `area_mean` vai **dominar** simplesmente por ter valores maiores — não porque é mais importante. O scaler coloca todos na mesma escala.

**Regra de ouro — Data Leakage:**

O scaler deve aprender a média e o desvio padrão **apenas do treino**:
```python
X_train_proc = scaler.fit_transform(X_train)  # aprende E aplica
X_test_proc  = scaler.transform(X_test)        # só aplica (não aprende)
```

Se você rodar `fit_transform` no conjunto completo, informação do teste "vaza" para o treino — seus resultados parecem melhores do que são na realidade. Em produção, você só terá os dados de treino para calcular a normalização.

### Pipeline

```python
Pipeline([('scaler', StandardScaler()), ('clf', modelo)])
```

Um Pipeline é um objeto que **encadeia etapas**. Vantagens:
- Evita data leakage automaticamente
- Permite usar cross-validation corretamente
- Pode ser salvo em arquivo (`joblib.dump`) e carregado em produção como uma unidade

---

## PARTE 5 — OS MODELOS

### O que é Machine Learning supervisionado?

Você tem pares **(entrada, resposta correta)**. O modelo aprende um mapeamento:

```
características do tumor → maligno ou benigno
```

O aprendizado é ajustar parâmetros internos para minimizar o erro nas respostas conhecidas.

---

### Modelo 1: Regressão Logística

**Intuição:** apesar do nome "regressão", é um **classificador**. Ele aprende uma linha (ou hiperplano em 30 dimensões) que separa as duas classes.

**Como funciona:**

1. Calcula uma combinação linear das features:
```
z = w₁×feature₁ + w₂×feature₂ + ... + w₃₀×feature₃₀ + b
```

2. Passa pela função **sigmoid** para converter para probabilidade:
```
P(Maligno) = 1 / (1 + e^(-z))
```
A sigmoid sempre retorna um valor entre 0 e 1.

3. Se `P(Maligno) > 0.5` → prediz Maligno. Senão → Benigno.

**Os pesos `w`** são aprendidos durante o treino para minimizar o erro.

**Por que usar:**
- Altamente interpretável (você pode ler os coeficientes)
- Rápido de treinar
- Funciona muito bem quando os dados são linearmente separáveis (o que vimos no pairplot)
- Amplamente usado e validado em contexto clínico

**Limitação:** assume separação linear. Se a relação entre features e diagnóstico for curvilínea, vai perder performance.

---

### Modelo 2: Random Forest

**Intuição:** um conjunto de muitas árvores de decisão, cada uma treinada em uma amostra diferente dos dados.

**Passo 1 — Árvore de Decisão**

Uma árvore faz perguntas binárias sequenciais:
```
concave_points_worst > 0.17?
  → SIM: area_worst > 800?
          → SIM: Maligno (95% de certeza)
          → NÃO: Maligno (72% de certeza)
  → NÃO: Benigno (90% de certeza)
```

Cada pergunta é escolhida para **maximizar a separação** entre as classes (critério Gini ou Entropia).

**Passo 2 — Floresta**

Random Forest treina **100 árvores** (n_estimators=100), cada uma com:
- Uma amostra aleatória dos dados (bootstrap)
- Um subconjunto aleatório das features em cada split

**Predição final:** votação majoritária das 100 árvores.

**Por que isso é melhor que uma árvore só?**

Uma árvore individual é instável — pequenas mudanças nos dados mudam muito a árvore (overfitting). Muitas árvores com variações aleatórias se **compensam** (bagging = bootstrap aggregating), produzindo uma predição mais estável e generalizada.

**Por que usar:**
- Melhor performance em dados tabulares
- Robusto a outliers e multicolinearidade
- Feature importances nativas (impureza de Gini)
- Não precisa de scaling (árvores são invariantes a escala)

---

### Modelo 3: KNN — K-Nearest Neighbors

**Intuição:** "me diga com quem você anda e eu te direi quem você és".

**Como funciona:**

Para classificar um novo paciente:
1. Calcula a distância euclidiana entre esse paciente e **todos** os pacientes do treino
2. Pega os **5 mais próximos** (k=5)
3. Olha qual diagnóstico predomina entre esses 5
4. Retorna esse diagnóstico

```
distância = √[(r₁-r₂)² + (t₁-t₂)² + ... + (f₁-f₂)²]
```

**Por que scaling é crítico aqui:** se `area` tem valores em centenas e `smoothness` em decimais, a distância será dominada por `area`. O StandardScaler resolve isso.

**Por que usar:**
- Completamente não-paramétrico (não assume nada sobre a distribuição dos dados)
- Simples de entender
- Bom contraste conceitual com os outros modelos

**Limitação:** lento em produção (precisa calcular distância para todos os pontos), não funciona bem com muitas features (maldição da dimensionalidade).

---

## PARTE 6 — MÉTRICAS DE AVALIAÇÃO

Esta é **a parte mais importante** em contexto médico. Não basta dizer "o modelo acerta X%".

### A Matriz de Confusão

```
                    PREDITO
                 Benigno  |  Maligno
         ------+----------+----------
REAL     Benigno|   TN    |   FP    |
         Maligno|   FN    |   TP    |
```

- **TP (True Positive):** era Maligno, disse Maligno ✅
- **TN (True Negative):** era Benigno, disse Benigno ✅
- **FP (False Positive):** era Benigno, disse Maligno ❌ (alarme falso)
- **FN (False Negative):** era Maligno, disse Benigno ❌ **PERIGOSO**

### As métricas

**Acurácia:**
```
Acurácia = (TP + TN) / Total
```
Problema: se 90% das amostras são benignas, um modelo que sempre diz "benigno" tem 90% de acurácia — e **falha em detectar qualquer câncer**. Inútil sozinha.

**Precision (Precisão):**
```
Precision = TP / (TP + FP)
```
"Dos que o modelo disse que eram malignos, quantos realmente eram?"
Alta precision → poucos alarmes falsos.

**Recall (Sensibilidade / Revocação):**
```
Recall = TP / (TP + FN)
```
"Dos que eram realmente malignos, quantos o modelo detectou?"
Alto recall → poucos malignos passam despercebidos.

**F1-Score:**
```
F1 = 2 × (Precision × Recall) / (Precision + Recall)
```
Média harmônica entre Precision e Recall. Útil quando você quer balancear os dois.

### Por que Recall é a métrica primária aqui?

Em diagnóstico de câncer:
- **FN (Falso Negativo):** você diz "benigno" para uma paciente com câncer → ela não recebe tratamento → **pode morrer**
- **FP (Falso Positivo):** você diz "maligno" para uma paciente saudável → ela faz mais exames, talvez uma biópsia → custo emocional e financeiro, mas **clinicamente manejável**

O custo de um FN é **incomparavelmente maior** que o de um FP. Logo, queremos **maximizar o Recall** mesmo que isso aumente um pouco os FP.

### Nossos resultados

| Modelo | Acurácia | Recall (M) | F1 (M) |
|--------|----------|-----------|--------|
| Logistic Regression | 96.49% | 92.86% | 95.12% |
| **Random Forest** | **97.37%** | **92.86%** | **96.30%** |
| KNN (k=5) | 95.61% | 90.48% | 93.83% |

Random Forest e Logistic Regression empatam no Recall (92.86%), mas o Random Forest ganha em F1 e Acurácia. **Random Forest é o modelo recomendado**.

### Curva Precision-Recall

Por padrão, o threshold de decisão é 0.5. Se você abaixar para 0.3:
- O modelo classifica como Maligno quando a probabilidade > 30%
- Recall aumenta (captura mais malignos)
- Precision cai (mais alarmes falsos)

Em contexto de triagem, você pode aceitar isso — é melhor enviar a paciente para mais exames do que perder um câncer.

---

## PARTE 7 — EXPLICABILIDADE

### Por que explicar o modelo?

Um médico não vai confiar num sistema que diz "é maligno" sem dar motivo. Explicabilidade é **essencial para adoção clínica**.

### Feature Importance (nativa do Random Forest)

O Random Forest mede a importância de cada feature calculando quanto ela **reduz a impureza (Gini)** ao longo de todas as 100 árvores. Features que aparecem no topo das árvores e que melhor separam as classes têm importância maior.

**Top features:** `concave_points_worst`, `area_worst`, `radius_worst`, `perimeter_worst`

### SHAP — SHapley Additive exPlanations

Feature importance nativa tem um problema: mostra importância **global** (em média para todo o dataset), mas não explica uma predição individual.

**SHAP resolve isso** com base na **teoria dos jogos de Shapley**: para cada predição, pergunta "qual seria a predição sem essa feature? E sem aquelas duas? E sem essas três?"  Ao combinar todas as combinações possíveis, calcula a contribuição **justa** de cada feature para cada predição específica.

**Summary plot (beeswarm):**
- Cada ponto é uma amostra
- Posição horizontal: SHAP positivo = empurra para Maligno; negativo = empurra para Benigno
- Cor: vermelho = valor alto da feature, azul = valor baixo

Padrão que vemos: quando `concave_points_worst` é alto (vermelho), o SHAP é positivo — a feature empurra para maligno. Faz sentido clínico.

**Waterfall plot (por paciente):**
```
Valor base (prior): 0.38  →  somando contribuições de cada feature  →  Predição: 0.89 (Maligno)
```
O médico pode ver: "o modelo classificou como maligno principalmente porque o `area_worst` estava em 2019 (muito acima do normal) e `concave_points_worst` estava em 0.265".

---

## PARTE 8 — DISCUSSÃO CRÍTICA

### O modelo pode ser usado na prática?

**Como ferramenta de triagem: sim. Como substituto do médico: não.**

O modelo pode:
- Sinalizar automaticamente casos suspeitos para revisão prioritária
- Priorizar a fila de biópsias
- Dar uma segunda opinião em casos fronteiriços

O modelo **não pode**:
- Dar diagnóstico definitivo
- Substituir o olhar clínico do patologista
- Ser implantado sem validação prospectiva em dados do mundo real

### Por que não pode ser usado diretamente?

1. **569 amostras é muito pequeno para produção.** Modelos clínicos precisam de validação em milhares de pacientes.

2. **As features vêm de um processo específico (FNA).** O modelo só funciona se o laboratório seguir exatamente o mesmo protocolo de coleta e medição.

3. **Sem variáveis contextuais.** Idade, histórico familiar, BRCA1/2, exames anteriores — tudo isso que o médico usa, o modelo ignora.

4. **Sem validação temporal.** Treinamos e testamos no mesmo banco histórico. Em produção, os dados chegam ao longo do tempo e o padrão pode mudar (conceito drift).

5. **Regulatório.** No Brasil, a ANVISA exige aprovação de Software como Dispositivo Médico (SaMD) pela RDC 657/2022 antes de qualquer uso clínico.

### O médico sempre tem a palavra final

O modelo retorna uma **probabilidade**, não um diagnóstico. O médico integra:
- O resultado do modelo
- O exame físico
- O histórico da paciente
- Os demais exames
- Os valores e preferências da paciente

O modelo é um instrumento — como um ECG ou um hemograma — que **enriquece** a decisão médica, não a substitui.

---

## RESUMO GERAL DO FLUXO

```
DADOS BRUTOS
    ↓
EDA (entender os dados, encontrar padrões)
    ↓
PRÉ-PROCESSAMENTO (limpar, normalizar, codificar)
    ↓
SPLIT TREINO/TESTE (evitar data leakage)
    ↓
TREINAR MODELOS (LR, RF, KNN)
    ↓
AVALIAR (recall é a métrica que importa)
    ↓
EXPLICAR (feature importance + SHAP)
    ↓
DISCUSSÃO CRÍTICA (pode usar? como? limitações?)
```
