<h1 align="center">Global Mortality Statistical Analysis</h1>

<p align="center">
  <strong>Data preparation · Exploratory analysis · Distribution fitting · Statistical estimation</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/pandas-Data%20Analysis-150458?logo=pandas&logoColor=white" alt="pandas">
  <img src="https://img.shields.io/badge/NumPy-Numerical%20Computing-013243?logo=numpy&logoColor=white" alt="NumPy">
  <img src="https://img.shields.io/badge/SciPy-Statistics-8CAAE6?logo=scipy&logoColor=white" alt="SciPy">
  <img src="https://img.shields.io/badge/Matplotlib-Visualization-11557C" alt="Matplotlib">
</p>

Комплексный статистический анализ глобальных данных о причинах смерти по странам и годам. Проект объединяет подготовку данных, EDA, сравнение вероятностных распределений, оценивание параметров и визуальную диагностику качества моделей.

![Гистограмма и ядерная оценка плотности](docs/images/density-estimation.png)

## Project at a glance

| Характеристика | Значение |
|---|---|
| Домен | Data Analysis / Mathematical Statistics |
| Источник | Cause of Deaths around the World |
| Покрытие | 204 страны и территории, 30 лет наблюдений |
| Исходные признаки | страна, код, год и показатели по причинам смерти |
| Целевая переменная | `Total_Deaths`, тыс. человек |
| Итоговая выборка | 5408 наблюдений после IQR-фильтрации |
| Сравниваемые модели | Normal, Gamma, Exponential, Lognormal |
| Основной критерий выбора | Akaike Information Criterion (AIC) |

## Ключевые результаты

| 5408 | 4 модели | Gamma | 0.9588 |
|:---:|:---:|:---:|:---:|
| наблюдений | распределения сравнены | минимальный AIC | R² гамма-анаморфозы |

- распределение `Total_Deaths` имеет выраженную правостороннюю асимметрию и длинный хвост;
- гамма-распределение показало лучшее значение AIC среди рассмотренных параметрических моделей;
- визуальная диагностика подтверждает, что гамма-модель лучше передает форму данных, чем нормальная;
- коэффициент детерминации анаморфозы вырос с `0.8004` для нормальной модели до `0.9588` для гамма-модели.

## Аналитический процесс

```text
CSV dataset
    ↓
Проверка структуры, пропусков и уникальных значений
    ↓
Формирование Total_Deaths
    ↓
Удаление выбросов методом IQR
    ↓
Descriptive statistics + ECDF + KDE
    ↓
Оценивание параметров: MLE / Method of Moments / Bayesian
    ↓
Сравнение Normal / Gamma / Exponential / Lognormal по AIC
    ↓
Q-Q analysis и анаморфозы распределений
```

## Использованные методы

| Этап | Методы |
|---|---|
| Подготовка данных | проверка пропусков, типов и уникальных значений |
| Работа с выбросами | межквартильный размах, границы `Q1 − 1.5·IQR` и `Q3 + 1.5·IQR` |
| Описательная статистика | среднее, медиана, мода, дисперсия, СКО, коэффициент вариации |
| Распределение | вариационный ряд, правило Стерджесса, histogram, ECDF, KDE |
| Выбор модели | AIC для четырех параметрических распределений |
| Оценивание | maximum likelihood, method of moments, Bayesian estimate |
| Свойства оценок | bias, consistency, efficiency, asymptotic normality |
| Интервальное оценивание | доверительные интервалы для среднего и дисперсии |
| Диагностика модели | Q-Q plots, линейная регрессия и коэффициент `R²` |

## Визуальный анализ

### Эмпирическое распределение

<p align="center">
  <img src="docs/images/relative-frequency-histogram.png" width="48%" alt="Гистограмма относительных частот">
  <img src="docs/images/distribution-ecdf.png" width="48%" alt="Эмпирическая функция распределения">
</p>

### Сопоставление с гамма-моделью

<p align="center">
  <img src="docs/images/gamma-density-histogram.png" width="48%" alt="Гамма-плотность">
  <img src="docs/images/gamma-qq-plot.png" width="48%" alt="Q-Q plot гамма-распределения">
</p>

### Сравнение анаморфоз

<p align="center">
  <img src="docs/images/normal-anamorphosis.png" width="48%" alt="Анаморфоза нормального распределения">
  <img src="docs/images/gamma-anamorphosis.png" width="48%" alt="Анаморфоза гамма-распределения">
</p>

## Структура репозитория

```text
.
├── data/
│   └── README.md              # Источник и структура датасета
├── docs/images/               # Графики и результаты анализа
├── src/
│   └── analysis.py            # Полный сценарий анализа
├── .gitignore
└── requirements.txt
```

## Быстрый запуск

### 1. Установка зависимостей

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Подготовка данных

Скачайте [Cause of Deaths around the World](https://www.kaggle.com/datasets/iamsouravbanerjee/cause-of-deaths-around-the-world) и сохраните CSV в корне проекта:

```text
cause_of_deaths.csv
```

### 3. Запуск анализа

```bash
python src/analysis.py
```

## Демонстрируемые навыки

`Python` · `pandas` · `NumPy` · `SciPy` · `EDA` · `Data Cleaning` · `Statistical Estimation` · `AIC` · `Bootstrap` · `Confidence Intervals` · `Q-Q Analysis` · `Matplotlib`

