import os
import glob
import pandas as pd
import matplotlib.pyplot as plt
from natsort import natsorted

# サンプル種別名
SAMPLE_NAME = 'sample_Pt(2)_Co(t)'
# 固定周波数（GHz）と角度（deg）
FIXED_FREQUENCY_GHZ = 12.0
FIXED_ANGLE_DEG = 135

if __name__ == '__main__':
    # 結果格納用リスト
    summary_list = []
    # 総合results csv読み込み（膜厚情報取得用）
    results_csv = os.path.join('results', f'results_{SAMPLE_NAME}.csv')
    results_df = pd.read_csv(results_csv)

    # 各サンプルディレクトリを走査
    base_dir = os.path.join('results', 'stfmr', SAMPLE_NAME)
    sample_dirs = natsorted(glob.glob(os.path.join(base_dir, '*/')))
    for sample_dir in sample_dirs:
        sample_dir_base = os.path.basename(os.path.normpath(sample_dir))
        sample_num = sample_dir_base  # e.g. '01', '02', ... keeps leading zeros
        # 共通膜厚値取得(t_Co を使用) - results_dfのsample_numは整数
        idx = int(sample_dir_base)
        row = results_df[results_df['sample_num'] == idx]
        if row.empty:
            continue
        thickness = row.iloc[0].get('t_Co', None)
        if thickness is None:
            continue
        inv_th = 1.0 / thickness

        # 周波数依存summary読み込み
        freq_csv = os.path.join(sample_dir, 'freq_dep',
                                f'freq_dependence_{SAMPLE_NAME}_{sample_num}_summary.csv')
        freq_df = pd.read_csv(freq_csv)
        M_eff_pos = freq_df.at[0, 'M_eff_pos']
        M_eff_err_pos = freq_df.at[0, 'M_eff_err_pos']
        M_eff_neg = freq_df.at[0, 'M_eff_neg']
        M_eff_err_neg = freq_df.at[0, 'M_eff_err_neg']
        alpha_pos = freq_df.at[0, 'alpha_pos']
        alpha_neg = freq_df.at[0, 'alpha_neg']
        deltaH0_pos = freq_df.at[0, 'linewidth_intercept_pos']
        deltaH0_err_pos = freq_df.at[0, 'linewidth_intercept_err_pos']
        deltaH0_neg = freq_df.at[0, 'linewidth_intercept_neg']
        deltaH0_err_neg = freq_df.at[0, 'linewidth_intercept_err_neg']

        # 特定周波数・角度のfitting結果読み込み
        fit_csv = os.path.join(sample_dir, 'fitting',
                               f'{sample_num}_{FIXED_FREQUENCY_GHZ}GHz_stfmr_fitting.csv')
        fit_df = pd.read_csv(fit_csv)
        # negative/positive fit entries
        Hpos = fit_df.at[0, 'positive_fit_hr'] * 1e3
        Herr_pos = fit_df.at[0, 'positive_fit_hr_err'] * 1e3
        Hneg = fit_df.at[0, 'negative_fit_hr'] * 1e3
        Herr_neg = fit_df.at[0, 'negative_fit_hr_err'] * 1e3
        Delpos = fit_df.at[0, 'positive_fit_w'] * 2 * 1e3
        Delerr_pos = fit_df.at[0, 'positive_fit_w_err'] * 2 * 1e3
        Delneg = fit_df.at[0, 'negative_fit_w'] * 2 * 1e3
        Delerr_neg = fit_df.at[0, 'negative_fit_w_err'] * 2 * 1e3
        Vsym_pos = fit_df.at[0, 'positive_fit_V_sym']
        Vsym_err_pos = fit_df.at[0, 'positive_fit_V_sym_err']
        Vsym_neg = fit_df.at[0, 'negative_fit_V_sym']
        Vsym_err_neg = fit_df.at[0, 'negative_fit_V_sym_err']
        Vasym_pos = fit_df.at[0, 'positive_fit_V_asym']
        Vasym_err_pos = fit_df.at[0, 'positive_fit_V_asym_err']
        Vasym_neg = fit_df.at[0, 'negative_fit_V_asym']
        Vasym_err_neg = fit_df.at[0, 'negative_fit_V_asym_err']

        summary_list.append({
            'sample_num': sample_num,
            'thickness_nm': thickness,
            'inv_thickness_nm1': inv_th,
            'M_eff_pos': M_eff_pos,
            'M_eff_err_pos': M_eff_err_pos,
            'M_eff_neg': M_eff_neg,
            'M_eff_err_neg': M_eff_err_neg,
            'alpha_pos': alpha_pos,
            'alpha_neg': alpha_neg,
            'deltaH0_pos_mT': deltaH0_pos,
            'deltaH0_err_pos_mT': deltaH0_err_pos,
            'deltaH0_neg_mT': deltaH0_neg,
            'deltaH0_err_neg_mT': deltaH0_err_neg,
            'H_FMR_pos_mT': Hpos,
            'H_FMR_err_pos_mT': Herr_pos,
            'H_FMR_neg_mT': Hneg,
            'H_FMR_err_neg_mT': Herr_neg,
            'Delta_H_pos_mT': Delpos,
            'Delta_H_err_pos_mT': Delerr_pos,
            'Delta_H_neg_mT': Delneg,
            'Delta_H_err_neg_mT': Delerr_neg,
            'V_sym_pos_V': Vsym_pos,
            'V_sym_err_pos_V': Vsym_err_pos,
            'V_sym_neg_V': Vsym_neg,
            'V_sym_err_neg_V': Vsym_err_neg,
            'V_asym_pos_V': Vasym_pos,
            'V_asym_err_pos_V': Vasym_err_pos,
            'V_asym_neg_V': Vasym_neg,
            'V_asym_err_neg_V': Vasym_err_neg
        })

    df_sum = pd.DataFrame(summary_list)
    # サマリーをCSVで保存
    summary_csv = os.path.join('results', 'stfmr', f'thickness_summary_{SAMPLE_NAME}.csv')
    df_sum.to_csv(summary_csv, index=False)
    print(f"[SAVED] {summary_csv}")

    # Linear fit of μ0*M_eff vs 1/thickness
    import numpy as np
    from scipy.optimize import curve_fit


    # プロット
    fig, axes = plt.subplots(3, 2, figsize=(12, 18))
    # 1行目: M_eff vs thickness
    # μ0*M_eff vs 1/thickness
    #axes[0, 0].scatter(x, y, color='black', label='Data')
    #x_line = np.linspace(x.min(), x.max(), 100)
    #axes[0, 0].plot(x_line, linear_fit(x_line, m_fit, c_fit), color='red',
    #               label=f"Fit\n$\mu_0M_s$={c_fit:.3g} T\n$M_s$={M_s:.3g} A/m\n$K_s$={K_s:.3g} J/m^2")
    #axes[0, 0].set_xlabel('1/thickness (1/nm)')
    #axes[0, 0].set_ylabel(r'$\mu_0 M_{eff}$ (T)')
    #axes[0, 0].set_title('$\mu_0M_{eff}$ vs 1/thickness')
    #axes[0, 0].legend()
    axes[0, 1].plot(df_sum['inv_thickness_nm1'], df_sum['alpha_pos'], 'o-', color='red', label='pos')
    axes[0, 1].plot(df_sum['inv_thickness_nm1'], df_sum['alpha_neg'], 's--', color='blue', label='neg')
    axes[0, 1].set_xlabel('1/thickness (1/nm)')
    axes[0, 1].set_ylabel(r'alpha')
    axes[0, 1].set_title('alpha vs 1/thickness')
    axes[0, 1].legend()
    # 2行目: delta_H0 vs thickness
    axes[1, 0].errorbar(df_sum['thickness_nm'], df_sum['deltaH0_pos_mT'], yerr=df_sum['deltaH0_err_pos_mT'], fmt='o', color='red', label='pos')
    axes[1, 0].errorbar(df_sum['thickness_nm'], df_sum['deltaH0_neg_mT'], yerr=df_sum['deltaH0_err_neg_mT'], fmt='s', color='blue', label='neg')
    axes[1, 0].set_xlabel('thickness (nm)')
    axes[1, 0].set_ylabel('delta H0 (mT)')
    axes[1, 0].set_title('delta H0 vs thickness')
    axes[1, 0].legend()
    # H_FMR at fixed freq vs thickness
    axes[1, 1].errorbar(df_sum['thickness_nm'], df_sum['H_FMR_pos_mT'], yerr=df_sum['H_FMR_err_pos_mT'], fmt='o', color='red', label='pos')
    axes[1, 1].errorbar(df_sum['thickness_nm'], df_sum['H_FMR_neg_mT'], yerr=df_sum['H_FMR_err_neg_mT'], fmt='s', color='blue', label='neg')
    axes[1, 1].set_xlabel('thickness (nm)')
    axes[1, 1].set_ylabel(f'H_FMR at {FIXED_FREQUENCY_GHZ} GHz (mT)')
    axes[1, 1].set_title('H_FMR vs thickness')
    axes[1, 1].legend()
    # 3行目: V_sym
    axes[2, 0].errorbar(df_sum['thickness_nm'], df_sum['V_sym_pos_V'], yerr=df_sum['V_sym_err_pos_V'], fmt='o', color='red', label='pos')
    axes[2, 0].errorbar(df_sum['thickness_nm'], df_sum['V_sym_neg_V'], yerr=df_sum['V_sym_err_neg_V'], fmt='s', color='blue', label='neg')
    axes[2, 0].set_xlabel('thickness (nm)')
    axes[2, 0].set_ylabel('V_sym (V)')
    axes[2, 0].set_title(f'V_sym at {FIXED_FREQUENCY_GHZ} GHz')
    axes[2, 0].legend()
    # V_asym
    axes[2, 1].errorbar(df_sum['thickness_nm'], df_sum['V_asym_pos_V'], yerr=df_sum['V_asym_err_pos_V'], fmt='o', color='red', label='pos')
    axes[2, 1].errorbar(df_sum['thickness_nm'], df_sum['V_asym_neg_V'], yerr=df_sum['V_asym_err_neg_V'], fmt='s', color='blue', label='neg')
    axes[2, 1].set_xlabel('thickness (nm)')
    axes[2, 1].set_ylabel('V_asym (V)')
    axes[2, 1].set_title(f'V_asym at {FIXED_FREQUENCY_GHZ} GHz')
    axes[2, 1].legend()

    plt.tight_layout(rect=[0, 0, 1, 0.97])
    plt.suptitle(f'Thickness Dependence: {SAMPLE_NAME}')
    outpath = os.path.join('results', 'stfmr', f'thickness_dependence_{SAMPLE_NAME}.png')
    plt.savefig(outpath, dpi=300)
    plt.close()
    print(f"[SAVED] {outpath}")

##### 膜厚依存性の要約プロット#################################
    # 非線形フィット (膜厚 t で) - 薄い方4点はフィットに含めないがプロットはする
    import numpy as np
    from scipy.optimize import curve_fit
    mu0 = 4 * np.pi * 1e-7 # 真空の透磁率 (N/A^2)
    # 平均値計算
    df_sum['M_eff_avg'] = (df_sum['M_eff_pos'] + df_sum['M_eff_neg']) / 2
    # フィット用データ: 薄い4点を除外
    df_fit_thick = df_sum.sort_values('thickness_nm').iloc[4:]
    t_fit = df_fit_thick['thickness_nm'].values
    y_fit = df_fit_thick['M_eff_avg'].values

    def meff_thickness_model(t, mu0_Ms, Ks_over_Ms):
        t_inv = np.divide(1.0, t, out=np.zeros_like(t, dtype=float), where=t!=0)
        return mu0_Ms - 2 * Ks_over_Ms * t_inv

    popt, _ = curve_fit(meff_thickness_model, t_fit, y_fit)
    mu0_Ms_fit, Ks_over_Ms_fit = popt
    M_s = mu0_Ms_fit / mu0
    K_s = Ks_over_Ms_fit * M_s
    print(f"[FIT RESULT] M_s = {M_s:.3g} A/m, K_s = {K_s*1e-9:.3g} J/m²")
    # --- フィット結果CSVの保存 ---
    import pandas as pd
    df_params = pd.DataFrame([{  
        'mu_0 M_s (T)': mu0_Ms_fit,
        'K_s (mJ/m²)': K_s*1e-6
    }])
    fit_params_csv = os.path.join('results', 'stfmr', f'mu0_ms_ks_{SAMPLE_NAME}.csv')
    df_params.to_csv(fit_params_csv, index=False)
    print(f"[SAVED] {fit_params_csv}")

    # プロット (非線形フィット)
    fig3, ax3 = plt.subplots(figsize=(6, 4))
    ax3.scatter(df_sum['thickness_nm'], df_sum['M_eff_pos'], color='red', marker='o', label='pos')
    ax3.scatter(df_sum['thickness_nm'], df_sum['M_eff_neg'], color='blue', marker='s', label='neg')
    ax3.scatter(df_sum['thickness_nm'], df_sum['M_eff_avg'], color='black', marker='x', label='avg')
    t_line = np.linspace(df_sum['thickness_nm'].min(), df_sum['thickness_nm'].max(), 200)
    meff_line = meff_thickness_model(t_line, mu0_Ms_fit, Ks_over_Ms_fit)
    ax3.plot(t_line, meff_line, color='green',
             label=f"Fit\n$μ₀M_s$={mu0_Ms_fit:.3g} T\n$K_s$={K_s*1e-6:.3g} mJ/m²")
    ax3.set_xlabel('Thickness (nm)')
    ax3.set_ylabel(r'$\mu_0 M_{eff}$ (T)')
    ax3.set_title(f'M_eff vs thickness fit for {SAMPLE_NAME}')
    ax3.legend()
    out3 = os.path.join('results', 'stfmr', f'M_eff_thickness_fit_{SAMPLE_NAME}.png')
    fig3.savefig(out3, dpi=300)
    plt.close(fig3)
    print(f"[SAVED] {out3}")

