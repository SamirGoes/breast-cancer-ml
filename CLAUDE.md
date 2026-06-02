# Tech Challenge — FIAP Pós-Graduação em IA

## Contexto do projeto

Classificação de tumores de mama como **Malignos (M=1)** ou **Benignos (B=0)** usando o dataset
Breast Cancer Wisconsin (UCI). Projeto da Fase 1 do Tech Challenge da pós em IA na FIAP.

**Objetivo:** criar um sistema de suporte ao diagnóstico para triagem precoce em rede hospitalar
especializada na saúde da mulher.

---

## Dataset

- Arquivo: `data.csv`
- 569 amostras, 30 features numéricas de núcleos celulares (FNA)
- Distribuição: 212 malignos (37.3%) / 357 benignos (62.7%) — levemente desbalanceado
- Features organizadas em tríades: `_mean`, `_se`, `_worst` para 10 medidas de núcleos
- **Sem valores ausentes**
- Coluna `id` deve ser removida (não informativa)
- Coluna trailing vazia (`Unnamed`) deve ser removida

---

## Arquivos do projeto

| Arquivo | Descrição |
|---------|-----------|
| `notebook.ipynb` | Notebook principal — EDA, pipeline, modelos, métricas, SHAP |
| `data.csv` | Dataset UCI Breast Cancer Wisconsin |
| `README.md` | Instruções de execução e tabela de resultados |
| `EXPLICACAO.md` | Explicação didática completa de todo o projeto |
| `requirements.txt` | Dependências Python |

---

## Modelos implementados e resultados

| Modelo | Acurácia | Recall (Maligno) | F1 (Maligno) |
|--------|----------|-----------------|--------------|
| Logistic Regression | 96.49% | 92.86% | 95.12% |
| **Random Forest** ⭐ | **97.37%** | **92.86%** | **96.30%** |
| KNN (k=5) | 95.61% | 90.48% | 93.83% |

**Métrica primária: Recall da classe maligna** — falso negativo em oncologia é mais perigoso que falso positivo.

**Modelo recomendado: Random Forest** (melhor F1 e acurácia).

**Top 5 features por SHAP:** `area_worst`, `concave_points_worst`, `radius_worst`, `concave_points_mean`, `perimeter_worst`

---

## Stack técnica

- Python 3.11
- scikit-learn (Pipeline, StandardScaler, LogisticRegression, RandomForestClassifier, KNeighborsClassifier)
- shap 0.52
- pandas, numpy, matplotlib, seaborn

---

## Gotchas e decisões importantes

### SHAP 0.52 — formato novo
A versão 0.52 do SHAP retorna um array 3D `(n_samples, n_features, n_classes)` em vez de lista.
Para acessar os valores da classe maligna (1):
```python
sv = explainer.shap_values(X_test_proc)
sv_maligno = sv[:, :, 1] if not isinstance(sv, list) else sv[1]
```

### Kernel Jupyter no ambiente sandboxed
`nbconvert --execute` falha com erro de ZMQ/timeout neste ambiente.
Para validar código, usar `python3 script.py` diretamente via Bash.

### Data Leakage
StandardScaler deve usar `fit_transform` **só no treino** e `transform` no teste.
Os pipelines sklearn encapsulam isso corretamente.

### Coluna trailing no CSV
O `data.csv` tem uma coluna vazia no final — remover com:
```python
df = df.loc[:, ~df.columns.str.startswith('Unnamed')]
```

---

## Estrutura do notebook (seções)

0. Setup e Imports
1. Carregamento e Inspeção Inicial
2. EDA (histogramas, boxplots, heatmap de correlação, pairplot)
3. Pré-processamento e Pipeline
4. Modelos e Justificativas
5. Treinamento e Avaliação
6. Explicabilidade (Feature Importance + SHAP)
7. Discussão Crítica
8. Conclusões

---

## Como executar

```bash
pip install -r requirements.txt
jupyter notebook notebook.ipynb
# Kernel → Restart & Run All
```
