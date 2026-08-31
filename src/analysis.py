# Загрузка данных

import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from scipy import stats
from scipy.stats import gamma
from sklearn.linear_model import LinearRegression
df = pd.read_csv('cause_of_deaths.csv')
print(df.head())


# Проверка пропусков

print("\nКоличество пропусков в каждом столбце:")
print(df.isnull().sum())


# Анализ уникальных значений

print("Количество уникальных значений:")
print(df.nunique())


# Описательная статистика исходных признаков

print("Классические параметры предварительного анализа:")
print(df.describe())


# Формирование целевого показателя и удаление выбросов

df['Total_Deaths'] = round(df.iloc[:, 3:].sum(axis=1) / 1000, 3)

def remove_outliers_iqr(df, column):
    """Удаление выбросов методом IQR"""
    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)
    IQR = Q3 - Q1

    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR

    print(f"Границы выбросов: [{lower_bound:.3f}, {upper_bound:.3f}]")

    filtered_df = df[(df[column] >= lower_bound) & (df[column] <= upper_bound)]

    print(f"Удалено {len(df) - len(filtered_df)} выбросов")
    print(f"Осталось {len(filtered_df)} записей ({len(filtered_df)/len(df)*100:.1f}% данных)")

    return filtered_df

filtered_data = remove_outliers_iqr(df, 'Total_Deaths')
deaths_data = filtered_data['Total_Deaths']

n = len(deaths_data)


# Вариационный ряд

variational_series = np.sort(deaths_data)
print(f"Размер выборки: {n}")
print(f"Первые 10 элементов вариационного ряда: {variational_series[:10]}")
print(f"Последние 10 элементов вариационного ряда: {variational_series[-10:]}")


# Определение количества интервалов по формуле Стерджесса

def sturges_rule(n):
    return int(1 + 3.322 * np.log10(n))

k = sturges_rule(n)
print(f"Количество интервалов по формуле Стерджесса: {k}")


# Гистограмма относительных частот

hist_values, bin_edges, _ = plt.hist(deaths_data, bins=k, density=True, alpha=0.7, color='skyblue', edgecolor='black')
plt.title('Гистограмма относительных частот')
plt.xlabel('Количество погибших')
plt.ylabel('Относительная частота')
plt.grid(True, alpha=0.3)


# Эмпирическая функция распределения

x_sorted = np.sort(deaths_data)
y_ecdf = np.arange(1, n + 1) / n
plt.step(x_sorted, y_ecdf, where='post', linewidth=1.5)
plt.title('Эмпирическая функция распределения')
plt.xlabel('Количество погибших')
plt.ylabel('F(x)')
plt.grid(True, alpha=0.3)


# Основные статистические параметры

sample_mean = np.mean(deaths_data)
sample_variance = np.var(deaths_data, ddof=1)
sample_std = np.std(deaths_data, ddof=1)
coefficient_of_variation = sample_std / sample_mean
print(f"Выборочное среднее: {sample_mean:.4f}")
print(f"Выборочная дисперсия: {sample_variance:.4f}")
print(f"Выборочное СКО: {sample_std:.4f}")
print(f"Коэффициент вариации: {coefficient_of_variation:.4f}")


# Сравнение распределений по информационному критерию Акаике

from scipy import stats


def analyze_distribution(data, feature_name="deaths"):
    distributions = {
        'Нормальное': stats.norm,
        'Гамма': stats.gamma,
        'Экспоненциальное': stats.expon,
        'Логнормальное': stats.lognorm
    }
    best_fit = None
    best_aic = np.inf
    for name, dist in distributions.items():
        try:
            if name == 'Логнормальное':
                params = dist.fit(data, floc=0)
            else:
                params = dist.fit(data)
            log_likelihood = np.sum(dist.logpdf(data, *params))
            aic = 2 * len(params) - 2 * log_likelihood
            print(f"{name}: AIC = {aic:.2f}, параметры = {params}")
            if aic < best_aic:
                best_aic = aic
                best_fit = name
        except Exception as e:
            print(f"{name}: не удалось оценить - {e}")
    print(f"НАИЛУЧШЕЕ СООТВЕТСТВИЕ: {best_fit} (AIC = {best_aic:.2f})")
    return best_fit


best_distribution = analyze_distribution(deaths_data, "Количество погибших")


# Оценивание методом максимального правдоподобия

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize
import matplotlib.pyplot as plt

data = deaths_data
shape_mle, loc_mle, scale_mle = stats.gamma.fit(data, floc=0)
mean_mle = shape_mle * scale_mle
var_mle = shape_mle * scale_mle ** 2
print(f"Среднее (ММП): {mean_mle:.2f}")
print(f"Дисперсия (ММП): {var_mle:.2f}")


# Оценивание методом моментов

shape = (np.mean(data) / np.std(data)) ** 2
scale = np.var(data) / np.mean(data)
mle_mu = shape * scale
mle_sigma = np.sqrt(shape) * scale
mle_var = mle_sigma ** 2
print(f"Среднее (ММ): {mle_mu:.4f}")
print(f"Дисперсия (ММ): {mle_var:.4f}")


# Байесовская точечная оценка

import numpy as np

sample_mean = np.mean(deaths_data)
sample_var = np.var(deaths_data, ddof=1)
n = len(deaths_data)

prior_mu, prior_var = 1, 1
bayes_mu = (prior_mu/prior_var + n*sample_mean/sample_var) / (1/prior_var + n/sample_var)
bayes_var = (sample_var + prior_var) / 2

print(f"Выборочное среднее: {sample_mean:.2f}")
print(f"Выборочная дисперсия: {sample_var:.2f}")
print(f"Размер выборки: {n}")
print(f"Байесовская: μ={bayes_mu:.2f}, σ²={bayes_var:.2f}")


# Проверка несмещенности оценок

data = deaths_data.values
true_mu = np.mean(data)

estimators = {
    'ММП': lambda data: np.mean(data),
    'Метод моментов': lambda data: np.mean(data),
    'Байесовская': lambda data: bayes_mu
}
for name, estimator in estimators.items():
    estimates = []
    for _ in range(1000):
        sample = np.random.choice(data, 100, replace=True)
        estimates.append(estimator(sample))
    bias = np.mean(estimates) - true_mu

    print(f"{name}: смещение = {bias:.4f}")


# Проверка состоятельности оценок

sample_sizes = [50, 100, 200, 500, 1000]
for name, estimator in estimators.items():
    mse_values = []
    for n in sample_sizes:
        estimates = [estimator(np.random.choice(data, n, replace=True)) for _ in range(100)]
        mse = np.mean((np.array(estimates) - true_mu)**2)
        mse_values.append(mse)
    print(f"{name}: MSE уменьшается {mse_values[0]:.4f} -> {mse_values[-1]:.4f}")


# Сравнение эффективности оценок

variances = {}
biases = {}
mse_values = {}

for name, estimator in estimators.items():
    estimates = [estimator(np.random.choice(data, 100, replace=True)) for _ in range(1000)]
    estimates = np.array(estimates)

    variances[name] = np.var(estimates)
    biases[name] = np.mean(estimates) - true_mu
    mse_values[name] = variances[name] + biases[name]**2

min_mse = min(mse_values.values())
for name in estimators:
    efficiency = min_mse / mse_values[name]
    print(f"{name}: MSE = {mse_values[name]:.6f}, эффективность = {efficiency:.4f}")


# Проверка асимптотической нормальности

for name, estimator in estimators.items():
    estimates = [estimator(np.random.choice(data, 500, replace=True)) for _ in range(1000)]
    stat, p_value = stats.shapiro(estimates)
    print(f"{name}: p-value = {p_value:.4f}")


# Точечные и интервальные оценки

median = np.median(deaths_data)
mode_result = stats.mode(deaths_data)
mode = mode_result.mode if hasattr(mode_result, 'mode') else mode_result[0]
mean = np.mean(deaths_data)
variance = np.var(deaths_data, ddof=1)
std_dev = np.std(deaths_data, ddof=1)

print("ТОЧЕЧНЫЕ ОЦЕНКИ:")
print(f"Медиана: {median:.3f}")
print(f"Мода: {mode:.3f}")
print(f"Математическое ожидание: {mean:.3f}")
print(f"Дисперсия: {variance:.3f}")
print(f"Среднеквадратическое отклонение: {std_dev:.3f}")

confidence_level = 0.95
alpha = 1 - confidence_level
n = len(deaths_data)

t_value = stats.t.ppf(1 - alpha/2, n-1)
mean_ci_lower = mean - t_value * std_dev / np.sqrt(n)
mean_ci_upper = mean + t_value * std_dev / np.sqrt(n)

chi2_lower = stats.chi2.ppf(1 - alpha/2, n-1)
chi2_upper = stats.chi2.ppf(alpha/2, n-1)
var_ci_lower = (n-1) * variance / chi2_lower
var_ci_upper = (n-1) * variance / chi2_upper

print(f"\nДОВЕРИТЕЛЬНЫЕ ИНТЕРВАЛЫ (надежность {confidence_level}):")
print(f"ДИ для математического ожидания: [{mean_ci_lower:.3f}, {mean_ci_upper:.3f}]")
print(f"ДИ для дисперсии: [{var_ci_lower:.3f}, {var_ci_upper:.3f}]")


# Сопоставление эмпирического распределения с гамма-плотностью

mean = np.mean(data)
var_unbiased = np.var(data, ddof=1)
alpha_gamma = mean**2 / var_unbiased
theta_gamma = var_unbiased / mean
plt.figure(figsize=(10, 6))
count, bins, _ = plt.hist(data, bins=50, density=False, alpha=0.7, color='steelblue', edgecolor='black', label='Эмпирические данные')
x = np.linspace(data.min(), data.max(), 1000)
pdf_gamma = gamma.pdf(x, a=alpha_gamma, scale=theta_gamma)
bin_width = bins[1] - bins[0]
pdf_scaled = pdf_gamma * n * bin_width
plt.plot(x, pdf_scaled, 'r-', linewidth=2, label=f'Теоретическая плотность Gamma(α={alpha_gamma:.3f}, θ={theta_gamma:.1f})')
plt.ylim(0, 2000)
plt.title('Гистограмма распределения суммарной смертности с теоретической плотностью гамма-распределения')
plt.xlabel('Суммарная смертность')
plt.ylabel('Частота')
plt.legend()
plt.grid(True, linestyle='--', alpha=0.6)
plt.tight_layout()
plt.show()


# Анаморфоза нормального распределения

data = np.array(deaths_data)
n = len(data)
x_sorted = np.sort(data)
a = 0.5
emp_prob = (np.arange(1, n + 1) - a) / (n + 1 - 2 * a)
z_theoretical = stats.norm.ppf(emp_prob)
valid = np.isfinite(z_theoretical)
x_valid = x_sorted[valid]
z_valid = z_theoretical[valid]
X = x_valid.reshape(-1, 1)
model = LinearRegression().fit(X, z_valid)
z_pred = model.predict(X)
r2 = model.score(X, z_valid)
k = model.coef_[0]
b = model.intercept_
sigma_est = 1 / k
mu_est = -b * sigma_est
print(f"Анаморфоза нормального распределения:")
print(f"  R² = {r2:.6f}")
print(f"  Угловой коэффициент (k) = {k:.6f}")
print(f"  Свободный член (b) = {b:.6f}")
print(f"  Оценка μ из прямой = {mu_est:.3f}")
print(f"  Оценка σ из прямой = {sigma_est:.3f}")
print(f"  (Для сравнения: выборочное μ = {np.mean(data):.3f}, σ = {np.std(data, ddof=1):.3f})")
plt.figure(figsize=(8, 6))
plt.scatter(x_valid, z_valid, s=10, alpha=0.6, color='steelblue',
label='Данные')
plt.plot(x_valid, z_pred, color='red', linewidth=2, label=f'Линейный тренд (R² = {r2:.4f})')
plt.title('Анаморфоза нормального распределения (QQ-plot)')
plt.xlabel('Эмпирические значения (x)')
plt.ylabel('Теоретические квантили N(0,1)')
plt.legend()
plt.grid(True, linestyle='--', alpha=0.6)
plt.tight_layout()
plt.show()


# Анаморфоза гамма-распределения

data = np.array(deaths_data)
n = len(data)
x_sorted = np.sort(data)
emp_prob = (np.arange(1, n + 1) - 0.5) / n
mean = np.mean(data)
var_unbiased = np.var(data, ddof=1)
alpha_gamma = mean**2 / var_unbiased
beta_gamma = var_unbiased / mean
q_theoretical = stats.gamma.ppf(emp_prob, a=alpha_gamma, scale=beta_gamma)
valid = np.isfinite(q_theoretical) & np.isfinite(x_sorted)
q_valid = q_theoretical[valid]
x_valid = x_sorted[valid]
X = q_valid.reshape(-1, 1)
model = LinearRegression().fit(X, x_valid)
x_pred = model.predict(X)
r2 = model.score(X, x_valid)
a = model.coef_[0]
b = model.intercept_
print(f"\nАнаморфоза гамма-распределения:")
print(f"  R² = {r2:.4f}")
print(f"  Наклон (a) = {a:.4f}")
print(f"  Сдвиг (b) = {b:.4f}")
plt.figure(figsize=(8, 6))
plt.scatter(q_valid, x_valid, s=10, alpha=0.6, color='forestgreen', label='Данные')
plt.plot(q_valid, x_pred, color='red', linewidth=2, label=f'Линейный тренд (R² = {r2:.4f})')
plt.plot([q_valid.min(), q_valid.max()], [q_valid.min(), q_valid.max()], 'k--', lw=1, label='y = x')
plt.title('Анаморфоза гамма-распределения (QQ-plot)')
plt.xlabel('Теоретические квантили Gamma(α,β)')
plt.ylabel('Эмпирические значения (x)')
plt.legend()
plt.grid(True, linestyle='--', alpha=0.6)
plt.tight_layout()
plt.show()
