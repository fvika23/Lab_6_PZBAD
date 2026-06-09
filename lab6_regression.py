"""
Лабораторна робота 6 — лінійна регресія цін акцій (Data Mining).
Варіант: MSFT, VOD.L, ACF.AX, TUA.AX
"""

import warnings
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import yfinance as yf
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore", category=FutureWarning)

TICKERS = ["MSFT", "VOD.L", "ACF.AX", "TUA.AX"]
START_DATE = "2020-01-01"
END_DATE = "2026-04-12"
FEATURE_COLUMNS = ["Lag1", "Lag2", "Lag3", "MA5", "MA10", "Range", "Log_Volume"]
CORRELATION_THRESHOLD = 0.9

OUTPUT_DIR = Path(__file__).parent / "output"
OUTPUT_DIR.mkdir(exist_ok=True)


def flatten_yfinance_columns(data: pd.DataFrame) -> pd.DataFrame:
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)
    return data


def prepare_features(data: pd.DataFrame) -> pd.DataFrame:
    data = data.copy()
    data["Lag1"] = data["Close"].shift(1)
    data["Lag2"] = data["Close"].shift(2)
    data["Lag3"] = data["Close"].shift(3)
    data["MA5"] = data["Close"].rolling(window=5).mean()
    data["MA10"] = data["Close"].rolling(window=10).mean()
    data["Range"] = data["High"] - data["Low"]
    data["Log_Volume"] = np.log(data["Volume"] + 1)
    data.dropna(inplace=True)
    return data


def find_high_correlations(corr_matrix: pd.DataFrame, threshold: float = 0.9) -> list[tuple[str, str, float]]:
    pairs = []
    columns = corr_matrix.columns
    for i in range(len(columns)):
        for j in range(i + 1, len(columns)):
            value = corr_matrix.iloc[i, j]
            if abs(value) > threshold:
                pairs.append((columns[i], columns[j], value))
    return pairs


def plot_correlation_heatmap(ticker: str, X: pd.DataFrame, high_corr_pairs: list) -> None:
    corr_matrix = X[FEATURE_COLUMNS].corr()
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(
        corr_matrix,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
        square=True,
        ax=ax,
    )
    ax.set_title(f"{ticker}: кореляційна матриця ознак", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / f"{ticker}_correlation_heatmap.png", dpi=150)
    plt.close()

    if high_corr_pairs:
        print(f"  Критична кореляція (|r| > {CORRELATION_THRESHOLD}):")
        for feat_a, feat_b, corr_value in high_corr_pairs:
            print(f"    {feat_a} <-> {feat_b}: {corr_value:.4f}")
    else:
        print(f"  Критичної кореляції (|r| > {CORRELATION_THRESHOLD}) не знайдено.")


def run_regression_for_ticker(ticker: str) -> dict:
    print("\n" + "=" * 70)
    print(f" ТІКЕР: {ticker}")
    print("=" * 70)

    print("\n1. Завантаження даних з Yahoo Finance...")
    data = yf.download(ticker, start=START_DATE, end=END_DATE, progress=False)
    data = flatten_yfinance_columns(data)
    print(f"   Завантажено {len(data)} днів даних")

    print("\n2. Підготовка ознак...")
    data = prepare_features(data)
    print(f"   Після видалення пропусків: {len(data)} спостережень")

    X = data[FEATURE_COLUMNS]
    y = data["Close"]

    print("\n3. Аналіз кореляції ознак...")
    corr_matrix = X.corr()
    high_corr_pairs = find_high_correlations(corr_matrix, CORRELATION_THRESHOLD)
    plot_correlation_heatmap(ticker, X, high_corr_pairs)

    print("\n4. Розділення даних (80% навчання, 20% тест)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, shuffle=False, random_state=42
    )
    print(f"   Навчальна вибірка: {len(X_train)}")
    print(f"   Тестова вибірка: {len(X_test)}")

    print("\n5. Навчання лінійної регресії...")
    model = LinearRegression()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    y_test_values = y_test.values.flatten()
    y_pred = y_pred.flatten()

    r2 = r2_score(y_test_values, y_pred)
    mse = mean_squared_error(y_test_values, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_test_values, y_pred)
    mape = mean_absolute_percentage_error(y_test_values, y_pred) * 100
    n = len(y_test_values)
    p = X.shape[1]
    adjusted_r2 = 1 - (1 - r2) * (n - 1) / (n - p - 1)
    correlation = np.corrcoef(y_test_values, y_pred)[0, 1]
    residuals = y_test_values - y_pred

    print("\n" + "-" * 50)
    print(" МЕТРИКИ ЯКОСТІ")
    print("-" * 50)
    print(f" R²:           {r2:.4f}")
    print(f" Adjusted R²:  {adjusted_r2:.4f}")
    print(f" MSE:          {mse:.2f}")
    print(f" RMSE:         {rmse:.2f}")
    print(f" MAE:          {mae:.2f}")
    print(f" MAPE:         {mape:.2f}%")
    print(f" Кореляція:    {correlation:.4f}")

    test_index = y_test.index
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))

    axes[0, 0].plot(test_index, y_test_values, label="Фактичні", color="blue", linewidth=2)
    axes[0, 0].plot(test_index, y_pred, label="Передбачені", color="red", linestyle="--", alpha=0.7)
    axes[0, 0].set_title(f"{ticker}: Фактичні vs Передбачені ціни")
    axes[0, 0].set_xlabel("Дата")
    axes[0, 0].set_ylabel("Ціна")
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    axes[0, 1].scatter(y_test_values, y_pred, alpha=0.5, s=20)
    axes[0, 1].plot(
        [y_test_values.min(), y_test_values.max()],
        [y_test_values.min(), y_test_values.max()],
        "r--",
        linewidth=2,
        label="Ідеальна лінія",
    )
    axes[0, 1].set_xlabel("Фактичні ціни")
    axes[0, 1].set_ylabel("Передбачені ціни")
    axes[0, 1].set_title(f"Діаграма розсіювання (R² = {r2:.4f})")
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)

    axes[1, 0].plot(test_index, residuals, color="green", alpha=0.7)
    axes[1, 0].axhline(y=0, color="red", linewidth=2)
    axes[1, 0].fill_between(
        test_index,
        residuals,
        0,
        where=np.array(residuals) >= 0,
        alpha=0.2,
        color="green",
        interpolate=True,
    )
    axes[1, 0].fill_between(
        test_index,
        residuals,
        0,
        where=np.array(residuals) < 0,
        alpha=0.2,
        color="red",
        interpolate=True,
    )
    axes[1, 0].set_title("Графік залишків")
    axes[1, 0].set_xlabel("Дата")
    axes[1, 0].set_ylabel("Помилка")
    axes[1, 0].grid(True, alpha=0.3)

    axes[1, 1].hist(residuals, bins=30, edgecolor="black", alpha=0.7, color="purple")
    axes[1, 1].axvline(x=0, color="red", linewidth=2)
    axes[1, 1].set_title(f"Розподіл помилок (MAE = {mae:.2f})")
    axes[1, 1].set_xlabel("Помилка")
    axes[1, 1].set_ylabel("Частота")
    axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / f"{ticker}_regression_results.png", dpi=150)
    plt.close()

    coefficients = model.coef_.flatten()
    coef_df = pd.DataFrame(
        {
            "Ознака": FEATURE_COLUMNS,
            "Коефіцієнт": coefficients,
            "Вплив": ["позитивний" if c > 0 else "негативний" for c in coefficients],
        }
    )
    coef_df["Абсолютне значення"] = np.abs(coefficients)
    coef_df = coef_df.sort_values("Абсолютне значення", ascending=False)

    print("\n Коефіцієнти моделі:")
    print(coef_df[["Ознака", "Коефіцієнт", "Вплив"]].to_string(index=False))

    intercept = model.intercept_
    if isinstance(intercept, (np.ndarray, list)):
        intercept = float(intercept[0])
    print(f"\n Інтерсепт: {intercept:.4f}")

    return {
        "Тікер": ticker,
        "R²": round(r2, 4),
        "Adjusted R²": round(adjusted_r2, 4),
        "MSE": round(mse, 2),
        "RMSE": round(rmse, 2),
        "MAE": round(mae, 2),
        "MAPE (%)": round(mape, 2),
        "Кореляція": round(correlation, 4),
        "Критичні кореляції": "; ".join(
            f"{a}-{b}({v:.3f})" for a, b, v in high_corr_pairs
        )
        or "немає",
    }


def main() -> None:
    if sys.platform == "win32":
        sys.stdout.reconfigure(encoding="utf-8")
    print("ЛАБОРАТОРНА РОБОТА 6 — Лінійна регресія цін акцій")
    print(f"Тікери: {', '.join(TICKERS)}")
    print(f"Період: {START_DATE} — {END_DATE}")

    all_metrics = []
    for ticker in TICKERS:
        try:
            metrics = run_regression_for_ticker(ticker)
            all_metrics.append(metrics)
        except Exception as exc:
            print(f"\n[ПОМИЛКА] для {ticker}: {exc}")

    if all_metrics:
        summary_df = pd.DataFrame(all_metrics)
        summary_path = OUTPUT_DIR / "summary_metrics.csv"
        summary_df.to_csv(summary_path, index=False, encoding="utf-8-sig")

        print("\n" + "=" * 70)
        print(" ПІДСУМКОВА ТАБЛИЦЯ ДЛЯ ВСІХ ТІКЕРІВ")
        print("=" * 70)
        print(summary_df.to_string(index=False))
        print(f"\nРезультати збережено в: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
