import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from typing import Dict, Tuple, Union

import os
import matplotlib.pyplot as plt

def quadratic(x: np.ndarray, a: float, b: float, c: float) -> np.ndarray:
    return a * x**2 + b * x + c

def linear(x: np.ndarray, d: float, e: float) -> np.ndarray:
    return d * x + e

def calculate_rf_current_calibration(
    dc_file_path: str,
    rf_file_path: str,
    target_frequency_ghz: float
) -> dict:
    """
    ジュール熱測定データから高周波電流I_RFの較正係数を計算し、主要な結果をフラットな辞書で返す
    """
    # データの読み込み
    df_dc = pd.read_csv(dc_file_path, skiprows=8)
    df_rf = pd.read_csv(rf_file_path, skiprows=11)
    # RFデータを指定周波数でフィルタリング
    df_rf_filtered = df_rf[np.isclose(df_rf['frequency_GHz(GHz)'], target_frequency_ghz, rtol=1e-3)]
    if len(df_rf_filtered) == 0:
        raise ValueError(f'No data found for frequency {target_frequency_ghz} GHz')
    # DCデータのフィッティング
    i_dc = df_dc['I_dc(A)'].values
    r_dc = df_dc['R_dc(ohm)'].values
    popt_dc, pcov_dc = curve_fit(quadratic, i_dc, r_dc)
    a, b, c = popt_dc
    perr_dc = np.sqrt(np.diag(pcov_dc))
    # RFデータのフィッティング
    p_mw = df_rf_filtered['Pmw(mW)'].values
    r_rf = df_rf_filtered['R_rf(ohm)'].values
    popt_rf, pcov_rf = curve_fit(linear, p_mw, r_rf)
    d, e = popt_rf
    perr_rf = np.sqrt(np.diag(pcov_rf))
    # 較正係数の計算
    k = np.sqrt(2 * d / a)
    # 誤差伝播公式によるkのエラー
    dk_da = -d / (a**2 * k)
    dk_dd = 1 / (a * k)
    k_err = np.sqrt((dk_da * perr_dc[0])**2 + (dk_dd * perr_rf[0])**2)
    # フラットな辞書で返す
    return {
        'k': k,
        'k_err': k_err,
        'a_dc': a,
        'a_dc_err': perr_dc[0],
        'b_rf': d,
        'b_rf_err': perr_rf[0]
    }

def plot_jh_fitting(
    dc_file_path: str,
    rf_file_path: str,
    sample_name: str,
    sample_num: str,
    target_frequency_ghz: float,
    results_root: str
) -> None:
    """
    Plot raw JH DC and RF data with fit curves and save the figure.
    """
    # Load and fit DC data
    df_dc = pd.read_csv(dc_file_path, skiprows=8)
    i_dc = df_dc['I_dc(A)'].values
    r_dc = df_dc['R_dc(ohm)'].values
    popt_dc, _ = curve_fit(quadratic, i_dc, r_dc)
    a, b, c = popt_dc
    x_dc = np.linspace(i_dc.min(), i_dc.max(), 200)
    y_dc_fit = quadratic(x_dc, a, b, c)

    # Load and fit RF data
    df_rf = pd.read_csv(rf_file_path, skiprows=11)
    df_rf_filtered = df_rf[np.isclose(df_rf['frequency_GHz(GHz)'], target_frequency_ghz, rtol=1e-3)]
    p_rf = df_rf_filtered['Pmw(mW)'].values
    r_rf = df_rf_filtered['R_rf(ohm)'].values
    popt_rf, _ = curve_fit(linear, p_rf, r_rf)
    d, e = popt_rf
    x_rf = np.linspace(p_rf.min(), p_rf.max(), 200)
    y_rf_fit = linear(x_rf, d, e)

    # Create subplots
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))

    # DC plot: raw data as hollow circles, fit curve red
    axes[0].scatter(i_dc, r_dc, facecolors='none', edgecolors='b', label='Raw Data')
    axes[0].plot(x_dc, y_dc_fit, 'r-', linewidth=2,
                 label=('Fit Results:\n'
                        f'a = {a:.2e}\n'
                        f'b = {b:.2e}\n'
                        f'c = {c:.2e}'))
    axes[0].set_xlabel('I_dc (A)')
    axes[0].set_ylabel('R_dc (Ω)')
    axes[0].set_title(f'DC Fit for {sample_name} #{sample_num}')
    axes[0].grid(True)
    axes[0].legend(loc='best', fontsize='small')

    # RF plot
    axes[1].scatter(p_rf, r_rf, facecolors='none', edgecolors='b', label='Raw Data')
    axes[1].plot(x_rf, y_rf_fit, 'r-', linewidth=2,
                 label=( 'Fit Results:\n'
                         f'd = {d:.2e}\n'
                         f'e = {e:.2e}'))
    axes[1].set_xlabel('Pmw (mW)')
    axes[1].set_ylabel('R_rf (Ω)')
    axes[1].set_title(f'RF Fit for {sample_name} #{sample_num} @ {target_frequency_ghz:.1f} GHz')
    axes[1].grid(True)
    axes[1].legend(loc='best', fontsize='small')

    # Layout
    summary_csv = os.path.join(results_root, f'results_{sample_name}.csv')
    title = f'Joule Heating Fits: {sample_name} #{sample_num}'
    if os.path.exists(summary_csv):
        try:
            df_sum = pd.read_csv(summary_csv)
            # ensure sample_num matches type
            row = df_sum[df_sum['sample_num'].astype(str) == sample_num]
            if not row.empty and 't_Co' in row.columns:
                th = float(row['t_Co'].iloc[0])
                title += f', t_Co={th:.2f} nm'
        except Exception:
            pass
    fig.suptitle(title, fontsize=14)
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])

    # Save figure
    save_dir = os.path.join(results_root, 'JH', sample_name)
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, f'JH_{sample_name}_{sample_num}.png')
    # disable scientific notation on RF axis
    from matplotlib.ticker import FormatStrFormatter
    axes[1].yaxis.set_major_formatter(FormatStrFormatter('%.1f'))
    # axes[1].ticklabel_format(useOffset=False, style='plain', axis='y')  # not supported with non-ScalarFormatter
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)

if __name__ == "__main__":
    # 使用例
    """
    dc_path = "path/to/JHDC_data.csv"
    rf_path = "path/to/JHRF_data.csv"
    target_freq = 12.0  # GHz
    result = calculate_rf_current_calibration(dc_path, rf_path, target_freq)
    print(f"Calibration factor k = {result['k']:.3e} ± {result['k_err']:.3e}")
    print(f"At frequency = {target_freq} GHz")
    print(f"DC fitting parameter a = {result['a_dc']:.3e} ± {result['a_dc_err']:.3e}")
    print(f"RF fitting parameter b = {result['b_rf']:.3e} ± {result['b_rf_err']:.3e}")
    """
