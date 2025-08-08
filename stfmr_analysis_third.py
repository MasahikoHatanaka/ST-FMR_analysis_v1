import os
import glob
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import re
from natsort import natsorted
from src.fitting import fit_stfmr_lineshape
from scipy.optimize import curve_fit
import pprint

# 解析対象サンプルディレクトリと周波数（GHz）を指定
TARGET_SAMPLE_DIR = 'data/sample_Ti(10)_Pt(2)_Co(t)/04'  # 必要に応じて書き換えてください
TARGET_FREQ_GHZ = 12.0  # 必要に応じて書き換えてください
TARGET_FREQ_STRING = f'{TARGET_FREQ_GHZ:.2f}GHz'  # '8.00GHz' という文字列を生成

def theory_func(angle_deg, A):
    angle_rad = np.deg2rad(angle_deg)
    return A * np.cos(angle_rad) * np.sin(2 * angle_rad)

if __name__ == '__main__':
    data_dir = os.path.join(TARGET_SAMPLE_DIR, 'data')
    # 解析対象日付を指定
    target_date = '2025-06-26'
    # まず全てのmW_.csvファイルを検索
    all_fmr_files = natsorted(glob.glob(os.path.join(data_dir, '*mW_.csv')))
    # その中から目的の周波数文字列かつ指定日付を含むものだけを抽出
    file_list = [f for f in all_fmr_files if TARGET_FREQ_STRING in f and target_date in os.path.basename(f)]
    print(f"--- 1. ファイル検索結果 ---")
    print(f"対象周波数に一致したファイル数: {len(file_list)}")
    print(file_list)
    results_pos = []
    results_neg = []

    for f in file_list:
        print(f"\n--- 2. ファイル処理開始 ---")
        print(f"処理中のファイル: {f}")
        try:
            df = pd.read_csv(f, header=12, sep=',')
            print("--- 3. CSV読み込み確認 ---")
            print(f"読み込み成功。データ形状: {df.shape}")
            print(f"認識された列名: {df.columns.tolist()}")
            angle = df['angle(deg)'].iloc[0]
            print(f"--- 4. 角度抽出確認 ---")
            print(f"抽出された角度: {angle}")
            if 'magnetic field(mT)' in df.columns and 'Vol(V)' in df.columns:
                H = df['magnetic field(mT)'].values * 1e-3
                V = df['Vol(V)'].values
                fit_result = fit_stfmr_lineshape(H, V)
                print(f"--- 5. フィッティング結果確認 ---")
                pprint.pprint(fit_result)
                
                # Positive fit results
                pos = fit_result.get('positive_fit')
                if pos is not None and angle is not None:
                    results_pos.append({
                        'angle': angle,
                        'H_FMR': pos['hr'] * 1e3,
                        'Delta_H': 2 * pos['w'] * 1e3,
                        'V_sym': pos['V_sym'],
                        'V_asym': pos['V_asym']
                    })

                # Negative fit results
                neg = fit_result.get('negative_fit')
                if neg is not None and angle is not None:
                    results_neg.append({
                        'angle': angle,
                        'H_FMR': neg['hr'] * 1e3,
                        'Delta_H': 2 * neg['w'] * 1e3,
                        'V_sym': neg['V_sym'],
                        'V_asym': neg['V_asym']
                    })
        except Exception as e:
            print(f"[SKIP] {f}: {e}")

    df_pos = pd.DataFrame(results_pos)
    if not df_pos.empty:
        df_pos = df_pos.sort_values('angle')
    
    df_neg = pd.DataFrame(results_neg)
    if not df_neg.empty:
        df_neg = df_neg.sort_values('angle')

    if df_pos.empty and df_neg.empty:
        print('[ERROR] No valid data for either positive or negative fields.')
        exit(1)

    # --- グラフ作成 (1列4行レイアウト) ---
    fig, axes = plt.subplots(4, 1, figsize=(8, 12))  # removed sharex to enable separate x ticks

    # V_sym vs angle
    ax = axes[0]
    # Plot data
    if not df_pos.empty:
        ax.plot(df_pos['angle'], df_pos['V_sym'], 'o', color='red', label='V_sym (Pos)')
    if not df_neg.empty:
        neg_angles = df_neg['angle'] + 180
        ax.plot(neg_angles, df_neg['V_sym'], 'x', color='blue', label='V_sym (Neg)')
    # Combined fit for V_sym
    combined_angles = np.array([], dtype=float)
    combined_vs = np.array([], dtype=float)
    if not df_pos.empty:
        combined_angles = np.concatenate((combined_angles, df_pos['angle'].values))
        combined_vs = np.concatenate((combined_vs, df_pos['V_sym'].values))
    if not df_neg.empty:
        combined_angles = np.concatenate((combined_angles, df_neg['angle'].values + 180))
        combined_vs = np.concatenate((combined_vs, df_neg['V_sym'].values))
    if combined_angles.size > 0:
        try:
            popt, _ = curve_fit(theory_func, combined_angles, combined_vs)
            fit_angles = np.linspace(0, 360, 200)
            ax.plot(fit_angles, theory_func(fit_angles, *popt), '--', color='black', label=r'$\sin\theta\cos2\theta$ Fit')
        except Exception:
            pass
    ax.set_ylabel('V_sym')
    ax.set_title('V_sym vs Angle')
    ax.legend()
    ax.set_xlim(0, 360)
    ax.set_xticks(np.arange(0, 361, 15))

    # V_asym vs angle
    ax = axes[1]
    # Plot data
    if not df_pos.empty:
        ax.plot(df_pos['angle'], df_pos['V_asym'], 'o', color='red', label='V_asym (Pos)')
    if not df_neg.empty:
        neg_angles = df_neg['angle'] + 180
        v_asym_neg = -df_neg['V_asym']
        ax.plot(neg_angles, v_asym_neg, 'x', color='blue', label='V_asym (Neg, inverted)')
    # Combined fit for V_asym
    combined_angles = np.array([], dtype=float)
    combined_va = np.array([], dtype=float)
    if not df_pos.empty:
        combined_angles = np.concatenate((combined_angles, df_pos['angle'].values))
        combined_va = np.concatenate((combined_va, df_pos['V_asym'].values))
    if not df_neg.empty:
        combined_angles = np.concatenate((combined_angles, df_neg['angle'].values + 180))
        combined_va = np.concatenate((combined_va, -df_neg['V_asym'].values))
    if combined_angles.size > 0:
        try:
            popt, _ = curve_fit(theory_func, combined_angles, combined_va)
            fit_angles = np.linspace(0, 360, 200)
            ax.plot(fit_angles, theory_func(fit_angles, *popt), '--', color='black', label=r'$\sin\theta\cos2\theta$ Fit')
        except Exception:
            pass
    ax.set_ylabel('V_asym')
    ax.set_title('V_asym vs Angle')
    ax.legend()
    ax.set_xlim(0, 360)
    ax.set_xticks(np.arange(0, 361, 15))

    # H_FMR vs angle
    ax = axes[2]
    if not df_pos.empty:
        ax.plot(df_pos['angle'], df_pos['H_FMR'], 'o', color='red', label='H_FMR (Pos)')
    if not df_neg.empty:
        ax.plot(df_neg['angle'] + 180, np.abs(df_neg['H_FMR']), 'x', color='blue', label='|H_FMR (Neg)|')
    ax.set_ylabel('H_FMR (mT)')
    ax.set_title('H_FMR vs Angle')
    ax.legend()
    ax.set_xlim(0, 360)
    ax.set_xticks(np.arange(0, 361, 15))

    # Delta_H vs angle
    ax = axes[3]
    if not df_pos.empty:
        ax.plot(df_pos['angle'], df_pos['Delta_H'], 'o', color='red', label='Delta_H (Pos)')
    if not df_neg.empty:
        ax.plot(df_neg['angle'] + 180, df_neg['Delta_H'], 'x', color='blue', label='Delta_H (Neg)')
    ax.set_xlabel('Angle (deg)')
    ax.set_ylabel('Delta H (mT)')
    ax.set_title('Delta H vs Angle')
    ax.legend()
    ax.set_xlim(0, 360)
    ax.set_xticks(np.arange(0, 361, 15))

    sample_name = os.path.basename(os.path.dirname(TARGET_SAMPLE_DIR))
    sample_num = os.path.basename(TARGET_SAMPLE_DIR)

    fig.suptitle(f'Angle Dependence: {sample_name}_{sample_num}_{TARGET_FREQ_GHZ:.1f}GHz')
    plt.tight_layout(rect=[0, 0, 1, 0.96])

    outdir = os.path.join('results', 'stfmr', sample_name)
    os.makedirs(outdir, exist_ok=True)
    outpath = os.path.join(outdir, f'angle_dependence_{sample_num}_{TARGET_FREQ_GHZ:.1f}GHz.png')
    plt.savefig(outpath, dpi=300)
    plt.close()
    print(f"[SAVED] {outpath}")
