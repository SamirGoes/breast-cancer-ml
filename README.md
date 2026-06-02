# Tech Challenge — Classificação de Câncer de Mama

Sistema de suporte ao diagnóstico baseado em Machine Learning para detecção de câncer de mama, desenvolvido como parte do Tech Challenge da Pós-Graduação em IA (FIAP).

## Problema

Classificar tumores de mama como **malignos (M)** ou **benignos (B)** com base em características de núcleos celulares extraídas de biópsias FNA (Fine Needle Aspiration), auxiliando profissionais de saúde na triagem precoce.

## Dataset

**Breast Cancer Wisconsin (UCI)** — 569 amostras, 30 features numéricas, variável alvo: `diagnosis`.

- Fonte: [UCI Machine Learning Repository](https://www.kaggle.com/datasets/uciml/breast-cancer-wisconsin-data/data)
- Arquivo local: `data.csv`
- Distribuição: 212 malignos (37.3%) / 357 benignos (62.7%)

## Estrutura do Repositório

```
tech_challenge/
├── notebook.ipynb      # Análise completa: EDA, modelos, SHAP
├── data.csv            # Dataset (UCI Breast Cancer Wisconsin)
├── requirements.txt    # Dependências Python
└── README.md           # Este arquivo
```

## Como Executar

### 1. Instalar dependências

```bash
pip install -r requirements.txt
```

### 2. Abrir o notebook

```bash
jupyter notebook notebook.ipynb
```

### 3. Executar todas as células

No Jupyter: `Kernel → Restart & Run All`

## Modelos Implementados

| Modelo | Accuracy | Recall (Maligno) | F1 (Maligno) |
|--------|----------|-----------------|--------------|
| Logistic Regression | 96.49% | 92.86% | 95.12% |
| Random Forest ⭐ | 97.37% | 92.86% | 96.30% |
| KNN (k=5) | 95.61% | 90.48% | 93.83% |

*⭐ Modelo recomendado — melhor F1-score e acurácia.*

**Métrica primária: Recall da classe maligna** — em oncologia, falsos negativos (câncer não detectado) são mais graves que falsos positivos.

## Principais Achados

- **Random Forest** obteve melhor performance geral
- Features mais preditivas (SHAP): `area_worst`, `concave_points_worst`, `radius_worst`, `concave_points_mean`, `perimeter_worst`
- Alta correlação entre features `_mean`, `_se` e `_worst` da mesma medida (multicolinearidade)
- Análise SHAP confirma clinicamente os fatores: **tamanho** e **irregularidade das bordas** dos núcleos

## Explicabilidade

O notebook inclui análise SHAP completa:
- Summary plot (importância global com direção de impacto)
- Waterfall plot (explicação por paciente individual)

## Disclaimer

> Este projeto tem **fins acadêmicos exclusivamente** e não constitui dispositivo médico. O diagnóstico clínico é sempre responsabilidade do profissional médico habilitado. Não utilizar para decisões clínicas reais sem validação prospectiva e aprovação regulatória (ANVISA RDC 657/2022).
