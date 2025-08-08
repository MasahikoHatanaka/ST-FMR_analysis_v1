import os
import glob
import pandas as pd
import matplotlib.pyplot as plt
plt.rcParams['font.family'] = 'Yu Gothic'
import numpy as np
import yaml

# 解析対象サンプル設定
SAMPLE_NAME = 'sample_Pt(2)_Co(t)'
SAMPLE_NUM = '01'

# 物理定数定義
e_charge = 1.602176634e-19  # 電子電荷 [C]
hbar = 1.054571817e-34     # プランク定数hbar [J·s]
mu0 = 4 * np.pi * 1e-7      # 真空透磁率 [N/A^2]

if __name__ == '__main__':
    # 全 sample_num を取得してループ処理
    base_dir = os.path.join('results', 'stfmr', SAMPLE_NAME)
    sample_nums = sorted([d for d in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, d))])
    for SAMPLE_NUM in sample_nums:
        print(f"Processing sample {SAMPLE_NUM}")
        # --- (a)i. Summary CSVから M_eff を取得 ---
        summary_csv = os.path.join(base_dir, SAMPLE_NUM, 'freq_dep',
                                   f'freq_dependence_{SAMPLE_NAME}_{SAMPLE_NUM}_summary.csv')
        if not os.path.exists(summary_csv):
            print(f"[WARNING] Freq summary not found: {summary_csv}, skipping.")
            continue
        df_summary = pd.read_csv(summary_csv)
        
        # Debug prints for df_summary load
        # print(f"[DEBUG] Loaded summary CSV: {summary_csv}")
        # print(f"[DEBUG] df_summary.shape: {df_summary.shape}")
        # print(f"[DEBUG] df_summary.columns: {df_summary.columns.tolist()}")
        # print(df_summary.head())
        
        # 正負それぞれの有効磁化を取得
        M_eff_pos = df_summary['M_eff_pos'].iat[0]
        M_eff_neg = df_summary['M_eff_neg'].iat[0]

        # --- (a)ii. M_sの取得: フィット結果から読み込む ---
        ms_file = os.path.join('results', 'stfmr', f'mu0_ms_ks_{SAMPLE_NAME}.csv')
        df_ms = pd.read_csv(ms_file)
        # print(f"[DEBUG] Loaded ms file: {ms_file}")
        # print(f"[DEBUG] df_ms columns: {df_ms.columns.tolist()}")
        # print(df_ms.head())
        mu0_Ms = df_ms['mu_0 M_s (T)'].iat[0]
        M_s = mu0_Ms / mu0

        # --- (a)iii. 膜厚の取得 ---
        res_csv = os.path.join('results', f'results_{SAMPLE_NAME}.csv')
        df_res = pd.read_csv(res_csv, dtype={'sample_num': str})
        # print(f"[DEBUG] Loaded results CSV: {res_csv}")
        # print(f"[DEBUG] df_res columns: {df_res.columns.tolist()}")
        # print(df_res.head())
        row = df_res[df_res['sample_num'] == SAMPLE_NUM]
        if row.empty:
            print(f"[WARNING] Sample {SAMPLE_NUM} not found in {res_csv}, skipping.")
            continue
        t_Co = row['t_Co'].iat[0]
        d_FM = t_Co * 1e-9
        
        # サンプル名に応じてTi層の有無を判定
        if 't_Ti' in df_res.columns:
            # Ti層がある場合（sample_Ti(10)_Pt(2)_Co(t)）
            d_NM = (row['t_Ti'].iat[0] + row['t_Pt'].iat[0]) * 1e-9
        else:
            # Ti層がない場合（sample_Pt(2)_Co(t)）
            d_NM = row['t_Pt'].iat[0] * 1e-9

        # --- (b) ξ_FMRの計算 ---
        xi_results = []
        fitting_dir = os.path.join('results', 'stfmr', SAMPLE_NAME, SAMPLE_NUM, 'fitting')
        pattern = os.path.join(fitting_dir, f"*_stfmr_fitting.csv")
        for filepath in sorted(glob.glob(pattern)):
            fname = os.path.basename(filepath)
            # ファイル名例: 01_12.0GHz_stfmr_fitting.csv
            import re
            m = re.search(r"(\d+\.?\d*)GHz", fname)
            freq = float(m.group(1)) if m else None

            df_fit = pd.read_csv(filepath)
            # print(f"[DEBUG] Loaded fit file: {filepath}")
            # print(f"[DEBUG] df_fit columns: {df_fit.columns.tolist()}")
            # print(df_fit.head())
            # positive field – read value and error
            V_sym_pos = df_fit.at[0, 'positive_fit_V_sym']
            V_sym_pos_err = df_fit.at[0, 'positive_fit_V_sym_err']
            V_asym_pos = df_fit.at[0, 'positive_fit_V_asym']
            V_asym_pos_err = df_fit.at[0, 'positive_fit_V_asym_err']
            H_FMR_pos = df_fit.at[0, 'positive_fit_hr']  # [T]
            H_FMR_pos_err = df_fit.at[0, 'positive_fit_hr_err']
            # M_eff error from summary
            M_eff_pos_err = df_summary['M_eff_err_pos'].iat[0]
            # propagate xi error: xi = C * (V_sym/V_asym) * sqrt(1 + H/M_eff)
            A_pos = V_sym_pos / V_asym_pos
            err_A_pos = A_pos * np.sqrt((V_sym_pos_err / V_sym_pos)**2 + (V_asym_pos_err / V_asym_pos)**2)
            B_pos = np.sqrt(1 + H_FMR_pos / M_eff_pos)
            err_B_pos = B_pos * 0.5 * np.sqrt((H_FMR_pos_err/M_eff_pos/(1 + H_FMR_pos/M_eff_pos))**2 +
                                          (M_eff_pos_err * H_FMR_pos/(M_eff_pos**2 * (1 + H_FMR_pos/M_eff_pos)))**2)
            xi_pos = (e_charge / hbar) * mu0 * M_s * d_FM * d_NM * A_pos * B_pos
            xi_pos_err = xi_pos * np.sqrt((err_A_pos/A_pos)**2 + (err_B_pos/B_pos)**2)
            xi_results.append({'frequency_GHz': freq, 'mode': 'pos',
                                'V_sym': V_sym_pos, 'V_sym_err': V_sym_pos_err,
                                'V_asym': V_asym_pos, 'V_asym_err': V_asym_pos_err,
                                'M_eff': M_eff_pos, 'M_eff_err': M_eff_pos_err,
                                'H_FMR': H_FMR_pos, 'H_FMR_err': H_FMR_pos_err,
                                'xi_FMR': xi_pos, 'xi_FMR_err': xi_pos_err})
            # negative field – read value and error
            V_sym_neg = df_fit.at[0, 'negative_fit_V_sym']
            V_sym_neg_err = df_fit.at[0, 'negative_fit_V_sym_err']
            V_asym_neg = df_fit.at[0, 'negative_fit_V_asym']
            V_asym_neg_err = df_fit.at[0, 'negative_fit_V_asym_err']
            H_FMR_neg = df_fit.at[0, 'negative_fit_hr']  # [T]
            H_FMR_neg_err = df_fit.at[0, 'negative_fit_hr_err']
            M_eff_neg_err = df_summary['M_eff_err_neg'].iat[0]
            A_neg = np.abs(V_sym_neg / V_asym_neg)
            err_A_neg = A_neg * np.sqrt((V_sym_neg_err / V_sym_neg)**2 + (V_asym_neg_err / V_asym_neg)**2)
            B_neg = np.sqrt(1 + H_FMR_neg / M_eff_neg)
            err_B_neg = B_neg * 0.5 * np.sqrt((H_FMR_neg_err/M_eff_neg/(1 + H_FMR_neg/M_eff_neg))**2 +
                                          (M_eff_neg_err * H_FMR_neg/(M_eff_neg**2 * (1 + H_FMR_neg/M_eff_neg)))**2)
            xi_neg = (e_charge / hbar) * mu0 * M_s * d_FM * d_NM * A_neg * B_neg
            xi_neg_err = xi_neg * np.sqrt((err_A_neg/A_neg)**2 + (err_B_neg/B_neg)**2)
            xi_results.append({'frequency_GHz': freq, 'mode': 'neg',
                                'V_sym': V_sym_neg, 'V_sym_err': V_sym_neg_err,
                                'V_asym': V_asym_neg, 'V_asym_err': V_asym_neg_err,
                                'M_eff': M_eff_neg, 'M_eff_err': M_eff_neg_err,
                                'H_FMR': H_FMR_neg, 'H_FMR_err': H_FMR_neg_err,
                                'xi_FMR': xi_neg, 'xi_FMR_err': xi_neg_err})

        # --- (c) CSV保存 ---
        out_dir = os.path.dirname(summary_csv)
        out_csv = os.path.join(out_dir, 'xi_FMR_vs_frequency.csv')
        # DataFrameを作成し、周波数ごとにpos/negを組み合わせてavgを計算
        df = pd.DataFrame(xi_results)
        records = []
        for freq in sorted(df['frequency_GHz'].unique()):
            grp = df[df['frequency_GHz'] == freq]
            pos = grp[grp['mode'] == 'pos'].iloc[0]
            neg = grp[grp['mode'] == 'neg'].iloc[0]
            # avg calculations
            V_sym_avg = (pos['V_sym'] - neg['V_sym']) / 2
            V_asym_avg = (pos['V_asym'] + neg['V_asym']) / 2
            M_eff_avg = (pos['M_eff'] + neg['M_eff']) / 2
            H_FMR_avg = (pos['H_FMR'] - neg['H_FMR']) / 2
            # avg error calculations
            V_sym_avg_err = 0.5 * np.sqrt(pos['V_sym_err']**2 + neg['V_sym_err']**2)
            V_asym_avg_err = 0.5 * np.sqrt(pos['V_asym_err']**2 + neg['V_asym_err']**2)
            M_eff_avg_err = 0.5 * np.sqrt(pos['M_eff_err']**2 + neg['M_eff_err']**2)
            H_FMR_avg_err = 0.5 * np.sqrt(pos['H_FMR_err']**2 + neg['H_FMR_err']**2)
            # xi_FMR_avg
            C = (e_charge / hbar) * mu0 * M_s * d_FM * d_NM
            A_avg = V_sym_avg / V_asym_avg if V_asym_avg != 0 else 0
            B_avg = np.sqrt(1 + (H_FMR_avg / M_eff_avg)) if M_eff_avg != 0 and (1 + (H_FMR_avg / M_eff_avg)) >= 0 else 0
            xi_avg = C * A_avg * B_avg
            # Propagate error for xi_avg
            xi_avg_err = 0
            if A_avg != 0 and B_avg != 0 and V_sym_avg != 0 and V_asym_avg != 0:
                err_A_avg = np.abs(A_avg) * np.sqrt((V_sym_avg_err / V_sym_avg)**2 + (V_asym_avg_err / V_asym_avg)**2)
                # Simplified error for B_avg
                err_B_avg = np.abs(0.5 / B_avg * (H_FMR_avg / M_eff_avg) * np.sqrt((H_FMR_avg_err/H_FMR_avg)**2 + (M_eff_avg_err/M_eff_avg)**2)) if H_FMR_avg != 0 else 0
                xi_avg_err = np.abs(xi_avg) * np.sqrt((err_A_avg/A_avg)**2 + (err_B_avg/B_avg)**2)

            records.append({
                'frequency_GHz': freq,
                'V_sym_pos': pos['V_sym'], 'V_sym_pos_err': pos['V_sym_err'],
                'V_sym_neg': neg['V_sym'], 'V_sym_neg_err': neg['V_sym_err'],
                'V_sym_avg': V_sym_avg, 'V_sym_avg_err': V_sym_avg_err,
                'V_asym_pos': pos['V_asym'], 'V_asym_pos_err': pos['V_asym_err'],
                'V_asym_neg': neg['V_asym'], 'V_asym_neg_err': neg['V_asym_err'],
                'V_asym_avg': V_asym_avg, 'V_asym_avg_err': V_asym_avg_err,
                'M_eff_pos': pos['M_eff'], 'M_eff_pos_err': pos['M_eff_err'],
                'M_eff_neg': neg['M_eff'], 'M_eff_neg_err': neg['M_eff_err'],
                'M_eff_avg': M_eff_avg, 'M_eff_avg_err': M_eff_avg_err,
                'H_FMR_pos': pos['H_FMR'], 'H_FMR_pos_err': pos['H_FMR_err'],
                'H_FMR_neg': neg['H_FMR'], 'H_FMR_neg_err': neg['H_FMR_err'],
                'H_FMR_avg': H_FMR_avg, 'H_FMR_avg_err': H_FMR_avg_err,
                'xi_FMR_pos': pos['xi_FMR'], 'xi_FMR_pos_err': pos['xi_FMR_err'],
                'xi_FMR_neg': neg['xi_FMR'], 'xi_FMR_neg_err': neg['xi_FMR_err'],
                'xi_FMR_avg': xi_avg, 'xi_FMR_avg_err': xi_avg_err
            })
        df_out = pd.DataFrame(records)
        df_out.to_csv(out_csv, index=False)
        print(f"[SAVED] {out_csv}")

        # --- (d) グラフ作成 ---
        df_out = pd.read_csv(out_csv)
        # 各 xi を10^-2スケールで追加
        df_out['xi_pos_scaled'] = df_out['xi_FMR_pos'] * 1e2
        df_out['xi_pos_err_scaled'] = df_out['xi_FMR_pos_err'] * 1e2
        df_out['xi_neg_scaled'] = df_out['xi_FMR_neg'] * 1e2
        df_out['xi_neg_err_scaled'] = df_out['xi_FMR_neg_err'] * 1e2
        df_out['xi_avg_scaled'] = df_out['xi_FMR_avg'] * 1e2
        df_out['xi_avg_err_scaled'] = df_out['xi_FMR_avg_err'] * 1e2
        fig, ax = plt.subplots(figsize=(6, 4))
        # 正磁場 (青)、負磁場 (オレンジ)、平均 (緑)
        ax.errorbar(df_out['frequency_GHz'], df_out['xi_pos_scaled'], yerr=df_out['xi_pos_err_scaled'],
                    fmt='o', color='blue', ecolor='blue', capsize=3, label='ξ_FMR_pos')
        ax.errorbar(df_out['frequency_GHz'], df_out['xi_neg_scaled'], yerr=df_out['xi_neg_err_scaled'],
                    fmt='s', color='orange', ecolor='orange', capsize=3, label='ξ_FMR_neg')
        ax.errorbar(df_out['frequency_GHz'], df_out['xi_avg_scaled'], yerr=df_out['xi_avg_err_scaled'],
                    fmt='^', color='green', ecolor='green', capsize=3, label='ξ_FMR_avg')
        # xi_FMR_avg の全周波数平均を点線で表示
        avg_all = df_out['xi_avg_scaled'].mean()
        ax.axhline(avg_all, color='red', linestyle='--', label=f'avg ξ_FMR_avg = {avg_all:.3f}')
        ax.set_xlabel('Frequency (GHz)')
        ax.set_ylabel(r'ξ_{FMR} ($\times10^{-2}$)')
        ax.set_ylim(0, 10)
        # タイトルに膜厚(Cobalt)を追加
        ax.set_title(f'ξ_FMR_avg vs Frequency, t_Co={t_Co:.2f} nm')
        ax.legend()
        out_png = os.path.join(out_dir, 'xi_FMR_vs_frequency.png')
        fig.savefig(out_png, dpi=300, bbox_inches='tight')
        plt.close(fig)
        print(f"[SAVED] {out_png}")
