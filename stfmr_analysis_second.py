import os
import glob
import pandas as pd
import numpy as np
import re
import matplotlib.pyplot as plt
from natsort import natsorted
from src.fitting import fit_stfmr_lineshape, fit_kittel, fit_linewidth
from src.analysis import calculate_alpha
from scipy import stats

# ====================================
# 解析設定パラメータ
# ====================================
# 解析対象のサンプル名（フォルダ名）
TARGET_SAMPLE_NAME = 'sample_Ti(10)_Pt(2)_Co(t)'  # または 'sample_Pt(2)_Co(t)'

# ====================================
# 日付フィルタリング設定
# ====================================
# 角度依存性データの測定日付を指定（この日付のデータは除外する）
# 角度依存性データはすべて同じ日に測定されているため、この日付を除外することで
# 周波数依存性データのみを解析対象とする
EXCLUDE_DATE = '2025-06-26'  # 除外する日付（角度依存性データの測定日）

def analyze_freq_for_sample(sample_dir_path: str, exclude_date: str = None):
    """
    周波数依存性解析を指定サンプルディレクトリで実行
    
    Args:
        sample_dir_path (str): サンプルディレクトリのパス
        exclude_date (str): 除外する日付 (YYYY-MM-DD形式) - 角度依存性データの日付
    """
    # Normalize path and remove trailing separator
    sample_path = os.path.normpath(sample_dir_path)
    # paths
    data_dir = os.path.join(sample_path, 'data')
    file_list = natsorted(glob.glob(os.path.join(data_dir, '*.csv')))
    
    # ====================================
    # 日付フィルタリング処理
    # ====================================
    if exclude_date:
        print(f"[INFO] 角度依存性データの除外: {exclude_date}")
        filtered_file_list = []
        for f in file_list:
            # ファイル名から日付を抽出して、除外日付が含まれていない場合のみ追加
            filename = os.path.basename(f)
            if exclude_date not in filename:
                filtered_file_list.append(f)
        file_list = filtered_file_list
        print(f"[INFO] フィルタリング後のファイル数: {len(file_list)}")
        print(f"[INFO] 除外されたファイル数: {len(natsorted(glob.glob(os.path.join(data_dir, '*.csv')))) - len(file_list)}")
    
    results_list = []
    for f in file_list:
        try:
            df = pd.read_csv(f, header=12, sep=',')
            if 'magnetic field(mT)' in df.columns:
                H = df['magnetic field(mT)'].values * 1e-3
            else:
                continue
            if 'Vol(V)' in df.columns:
                V = df['Vol(V)'].values
            else:
                continue
            base = os.path.basename(f)
            if 'frequency(GHz)' in df.columns:
                freq = float(df['frequency(GHz)'].iloc[0])
            else:
                m = re.search(r'(\d+\.?\d*)GHz', base)
                freq = float(m.group(1)) if m else None
            fit_result = fit_stfmr_lineshape(H, V)
            pos = fit_result.get('positive_fit')
            neg = fit_result.get('negative_fit')
            row = {'frequency': freq, 'file': f}
            if pos is not None:
                row.update({
                    'H_FMR_pos': pos['hr'] * 1e3,
                    'H_FMR_err_pos': pos['hr_err'] * 1e3,
                    'Delta_H_pos': 2*pos['w'] * 1e3,
                    'Delta_H_err_pos': 2*pos['w_err'] * 1e3,
                    'V_sym_pos': pos['V_sym'],
                    'V_sym_err_pos': pos['V_sym_err'],
                    'V_asym_pos': pos['V_asym'],
                    'V_asym_err_pos': pos['V_asym_err']
                })
            if neg is not None:
                row.update({
                    'H_FMR_neg': neg['hr'] * 1e3,
                    'H_FMR_err_neg': neg['hr_err'] * 1e3,
                    'Delta_H_neg': 2*neg['w'] * 1e3,
                    'Delta_H_err_neg': 2*neg['w_err'] * 1e3,
                    'V_sym_neg': neg['V_sym'],
                    'V_sym_err_neg': neg['V_sym_err'],
                    'V_asym_neg': neg['V_asym'],
                    'V_asym_err_neg': neg['V_asym_err']
                })
            results_list.append(row)
        except Exception:
            continue
    df = pd.DataFrame(results_list).sort_values('frequency')
    # DataFrame df ready for fitting
    # --- 外れ値除去: エラーバーが大きすぎる周波数を除外 ---
    err_cols = ['H_FMR_err_pos', 'H_FMR_err_neg', 'Delta_H_err_pos', 'Delta_H_err_neg']
    mask_list = []
    for col in err_cols:
        if col in df.columns:
            # NaNを0にしてzスコア計算
            z = np.abs(stats.zscore(df[col].fillna(0)))
            # Debug: zスコアを表示
            freqs = df['frequency'].fillna(0).values
            print(f"[DEBUG] z-scores for {col}:")
            for fval, zv in zip(freqs, z):
                print(f"  {fval} GHz: {zv:.2f}")
            mask_list.append(z < 2.5)
    if mask_list:
        mask = np.logical_and.reduce(mask_list)
        removed = df.loc[~mask, 'frequency'].tolist()
        if removed:
            print(f"[INFO] Removed outlier frequencies (large error bars): {removed}")
        df = df[mask]

    # --- フィット（正・負それぞれ） ---
    kittel_res_pos = fit_kittel(df['H_FMR_pos'].dropna().values, df['frequency'].dropna().values)
    kittel_res_neg = fit_kittel(df['H_FMR_neg'].dropna().values, df['frequency'].dropna().values)
    linewidth_res_pos = fit_linewidth(df['frequency'].dropna().values, df['Delta_H_pos'].dropna().values)
    linewidth_res_neg = fit_linewidth(df['frequency'].dropna().values, df['Delta_H_neg'].dropna().values)
    alpha_pos = calculate_alpha(linewidth_res_pos['slope'])
    alpha_neg = calculate_alpha(linewidth_res_neg['slope'])
    # 傾きの誤差からαの誤差を計算
    slope_err_pos = linewidth_res_pos.get('slope_err')
    slope_err_neg = linewidth_res_neg.get('slope_err')
    alpha_err_pos = calculate_alpha(slope_err_pos) if slope_err_pos is not None else None
    alpha_err_neg = calculate_alpha(slope_err_neg) if slope_err_neg is not None else None
    print("\n[Kittelフィット結果]")
    print(kittel_res_pos)
    print(kittel_res_neg)
    print("\n[線幅フィット結果]")
    print(linewidth_res_pos)
    print(linewidth_res_neg)
    print(f"\n[ダンピング定数α]: {alpha_pos}, {alpha_neg}")
    print(f"[ダンピング定数αの誤差]: {alpha_err_pos}, {alpha_err_neg}")
    # サンプル名・膜厚情報をresultsから取得
    sample_name = os.path.basename(os.path.dirname(sample_path))
    sample_num = os.path.basename(sample_path)
    # robustly extract names from path: data/<sample_name>/<sample_num>
    parts = sample_path.replace('\\', '/').split('/')
    try:
        idx = parts.index('data')
        sample_name = parts[idx+1]
        sample_num = parts[idx+2]
    except (ValueError, IndexError):
        # fallback
        sample_name = os.path.basename(os.path.dirname(sample_path))
        sample_num = os.path.basename(sample_path)
    try:
        results_csv = os.path.join('results', f'results_{sample_name}.csv')
        results_df = pd.read_csv(results_csv)
        row = results_df[results_df['sample_num'].astype(str) == str(int(sample_num))]
        if not row.empty:
            thickness_strs = []
            for col in row.columns:
                if col.startswith('t_'):
                    thickness_strs.append(f"{col}={row.iloc[0][col]:.2f}nm")
            thickness_info = ', '.join(thickness_strs)
        else:
            thickness_info = '(thickness info unavailable: sample_num not found)'
    except Exception as e:
        thickness_info = f'(thickness info unavailable: {e})'
    # グラフ作成・CSV保存ディレクトリ
    outdir = os.path.join('results', 'stfmr', sample_name, sample_num, 'freq_dep')
    os.makedirs(outdir, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    # Kittelプロット
    ax = axes[0, 0]
    # 正磁場
    ax.errorbar(df['H_FMR_pos'], df['frequency'], xerr=df['H_FMR_err_pos'], fmt='o', color='red', label='positive')
    H_fit_pos = np.linspace(df['H_FMR_pos'].min(), df['H_FMR_pos'].max(), 200)
    if kittel_res_pos['M_eff'] is not None:
        f_fit_pos = 28.0 * np.sqrt((H_fit_pos*1e-3 + kittel_res_pos['H_a']) * (H_fit_pos*1e-3 + kittel_res_pos['M_eff'] + kittel_res_pos['H_a']))
        ax.plot(H_fit_pos, f_fit_pos, color='red', linestyle='-', label=f"Kittel Fit (pos, M_eff = {kittel_res_pos['M_eff']:.3f} T, H_a = {kittel_res_pos['H_a']:.5f} T)")
    # 負磁場
    ax.errorbar(df['H_FMR_neg'], df['frequency'], xerr=df['H_FMR_err_neg'], fmt='s', color='blue', label='negative')
    H_fit_neg = np.linspace(df['H_FMR_neg'].min(), df['H_FMR_neg'].max(), 200)
    if kittel_res_neg['M_eff'] is not None:
        H_fit_neg_abs = np.abs(H_fit_neg)
        f_fit_neg = 28.0 * np.sqrt((H_fit_neg_abs*1e-3 + kittel_res_neg['H_a']) * (H_fit_neg_abs*1e-3 + kittel_res_neg['M_eff'] + kittel_res_neg['H_a']))
        ax.plot(H_fit_neg, f_fit_neg, color='blue', linestyle='--', label=f"Kittel Fit (neg, M_eff = {kittel_res_neg['M_eff']:.3f} T, H_a = {kittel_res_neg['H_a']:.5f} T)")
    ax.set_xlabel('H_FMR (mT)')
    ax.set_ylabel('Frequency (GHz)')
    ax.set_title('Kittel Plot')
    ax.legend()
    # 線幅プロット
    ax = axes[0, 1]
    ax.errorbar(df['frequency'], df['Delta_H_pos'], yerr=df['Delta_H_err_pos'], fmt='o', color='red', label='positive')
    if linewidth_res_pos['slope'] is not None:
        f_fit = np.linspace(df['frequency'].min(), df['frequency'].max(), 200)
        dh_fit = linewidth_res_pos['slope'] * f_fit + linewidth_res_pos['intercept']
        ax.plot(f_fit, dh_fit, color='red', linestyle='-', label=f"Linear Fit (pos, α = {alpha_pos:.4f})")
    ax.errorbar(df['frequency'], df['Delta_H_neg'], yerr=df['Delta_H_err_neg'], fmt='s', color='blue', label='negative')
    if linewidth_res_neg['slope'] is not None:
        dh_fit = linewidth_res_neg['slope'] * f_fit + linewidth_res_neg['intercept']
        ax.plot(f_fit, dh_fit, color='blue', linestyle='--', label=f"Linear Fit (neg, α = {alpha_neg:.4f})")
    ax.set_xlabel('Frequency (GHz)')
    ax.set_ylabel('Delta H (mT)')
    ax.set_title('Linewidth vs Frequency')
    ax.legend()
    # V_symプロット
    ax = axes[1, 0]
    ax.errorbar(df['frequency'], df['V_sym_pos'], yerr=df['V_sym_err_pos'], fmt='o', color='red', label='positive')
    ax.errorbar(df['frequency'], df['V_sym_neg'], yerr=df['V_sym_err_neg'], fmt='s', color='blue', label='negative')
    ax.set_xlabel('Frequency (GHz)')
    ax.set_ylabel('S {V_sym}')
    ax.set_title('V_sym vs Frequency')
    ax.legend()
    # V_asymプロット
    ax = axes[1, 1]
    ax.errorbar(df['frequency'], df['V_asym_pos'], yerr=df['V_asym_err_pos'], fmt='o', color='red', label='positive')
    ax.errorbar(df['frequency'], df['V_asym_neg'], yerr=df['V_asym_err_neg'], fmt='s', color='blue', label='negative')
    ax.set_xlabel('Frequency (GHz)')
    ax.set_ylabel('A {V_asym}')
    ax.set_title('V_asym vs Frequency')
    ax.legend()
    fig.suptitle(f'Frequency Dependence: {sample_name}_{sample_num}\n{thickness_info}')
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    outpath = os.path.join(outdir, f'freq_dependence_{sample_name}_{sample_num}.png')
    plt.savefig(outpath, dpi=300)
    plt.close()
    print(f"[SAVED] {outpath}")
    # 結果をCSVで保存
    summary_csv_path = os.path.join(outdir, f'freq_dependence_{sample_name}_{sample_num}_summary.csv')
    summary_dict = {
        'M_eff_pos': kittel_res_pos.get('M_eff'),
        'M_eff_err_pos': kittel_res_pos.get('M_eff_err'),
        'H_a_pos': kittel_res_pos.get('H_a'),
        'H_a_err_pos': kittel_res_pos.get('H_a_err'),
        'linewidth_slope_pos': linewidth_res_pos.get('slope'),
        'linewidth_slope_err_pos': linewidth_res_pos.get('slope_err'),
        'linewidth_intercept_pos': linewidth_res_pos.get('intercept'),
        'linewidth_intercept_err_pos': linewidth_res_pos.get('intercept_err'),
        'alpha_pos': alpha_pos,
        'alpha_err_pos': alpha_err_pos,
        'M_eff_neg': kittel_res_neg.get('M_eff'),
        'M_eff_err_neg': kittel_res_neg.get('M_eff_err'),
        'H_a_neg': kittel_res_neg.get('H_a'),
        'H_a_err_neg': kittel_res_neg.get('H_a_err'),
        'linewidth_slope_neg': linewidth_res_neg.get('slope'),
        'linewidth_slope_err_neg': linewidth_res_neg.get('slope_err'),
        'linewidth_intercept_neg': linewidth_res_neg.get('intercept'),
        'linewidth_intercept_err_neg': linewidth_res_neg.get('intercept_err'),
        'alpha_neg': alpha_neg,
        'alpha_err_neg': alpha_err_neg
    }
    pd.DataFrame([summary_dict]).to_csv(summary_csv_path, index=False)
    print(f"[SAVED] {summary_csv_path}")

def main():
    """
    メイン実行関数：指定したサンプル名の全サンプル番号に対して解析を実行
    """
    # 解析対象のベースディレクトリ
    base_data_dir = os.path.join('data', TARGET_SAMPLE_NAME)
    
    if not os.path.exists(base_data_dir):
        print(f"[ERROR] サンプルディレクトリが見つかりません: {base_data_dir}")
        return
    
    # サンプル番号ディレクトリを取得（01, 02, 03, ...）
    sample_num_dirs = [d for d in os.listdir(base_data_dir) 
                      if os.path.isdir(os.path.join(base_data_dir, d))]
    sample_num_dirs = natsorted(sample_num_dirs)
    
    print(f"[INFO] 対象サンプル: {TARGET_SAMPLE_NAME}")
    print(f"[INFO] 検出されたサンプル番号: {sample_num_dirs}")
    print(f"[INFO] 除外する測定日付（角度依存性）: {EXCLUDE_DATE}")
    print("=" * 50)
    
    # 各サンプル番号に対して解析を実行
    for sample_num in sample_num_dirs:
        sample_dir_path = os.path.join(base_data_dir, sample_num)
        print(f"\n[INFO] 解析開始: {TARGET_SAMPLE_NAME}/{sample_num}")
        
        try:
            analyze_freq_for_sample(sample_dir_path, EXCLUDE_DATE)
            print(f"[SUCCESS] 解析完了: {TARGET_SAMPLE_NAME}/{sample_num}")
        except Exception as e:
            print(f"[ERROR] 解析失敗: {TARGET_SAMPLE_NAME}/{sample_num} - {e}")
            continue


if __name__ == '__main__':
    main()
