import os
import pandas as pd
import numpy as np
import yaml

# --- 解析対象と定数の定義 ---
SAMPLE_NAME = 'sample_Pt(2)_Co(t)'
SAMPLE_NUM = '10'
TARGET_FREQ_GHZ = 12.0
TARGET_ANGLE_DEG = 135

# --- 物理基本定数 ---
e = 1.60217663e-19  # 素電荷 (C)
hbar = 1.05457182e-34 # ディラック定数 (J*s)
mu_0 = 4 * np.pi * 1e-7 # 真空の透磁率 (H/m)

# --- デバイス情報 (設定ファイルから読み込む) ---
# 電極間距離 l (m)
# FM層の膜厚 d_FM (m)
# NM層の膜厚 d_NM (m) - Ti + Pt の合計
l = 135e-6  # デフォルト値 (135 um) - bar_lengthから
d_FM = 1e-9 # デフォルト値 (1 nm) - Co層厚み
d_NM = 12e-9 # デフォルト値 (12 nm) - Ti(10nm) + Pt(2nm)

def load_settings(sample_name):
    """設定ファイルからデバイス情報を読み込む"""
    global l, d_FM, d_NM
    setting_path = f'src/setting/setting_{sample_name}.yml'
    if os.path.exists(setting_path):
        with open(setting_path, 'r') as f:
            settings = yaml.safe_load(f)
            # sputtering セクションから bar_length を取得
            sputtering = settings.get('sputtering', {})
            bar_length_um = sputtering.get('bar_length', 135)
            l = bar_length_um * 1e-6  # μm to m
            
            # physics セクションから nm_layer_thickness (Ti厚み) を取得
            physics = settings.get('physics', {})
            ti_thickness_nm = physics.get('nm_layer_thickness', 10)  # Ti層
            
            # サンプル名から Pt 厚みを推定 (sample_Ti(10)_Pt(2)_Co(t) から 2nm)
            pt_thickness_nm = 2  # デフォルト値
            if 'Pt(' in sample_name and ')' in sample_name:
                # サンプル名から Pt の厚みを抽出
                try:
                    pt_part = sample_name.split('Pt(')[1].split(')')[0]
                    pt_thickness_nm = float(pt_part)
                except (IndexError, ValueError):
                    pt_thickness_nm = 2  # デフォルト値
            
            # NM層の総厚み = Ti + Pt
            d_NM = (ti_thickness_nm + pt_thickness_nm) * 1e-9  # nm to m
            
            print(f"[INFO] Loaded settings from {setting_path}")
            print(f"[INFO] Ti thickness: {ti_thickness_nm} nm, Pt thickness: {pt_thickness_nm} nm")
            print(f"[INFO] Device parameters: l={l*1e6:.1f}μm, d_FM={d_FM*1e9:.1f}nm, d_NM={d_NM*1e9:.1f}nm")
    else:
        print(f"[WARNING] Setting file not found: {setting_path}. Using default values.")

def get_params_from_master_summary(sample_name, sample_num):
    """master_summary.csvからパラメータを取得"""
    path = f'results/stfmr/master_summary_{sample_name}.csv'
    if not os.path.exists(path):
        print(f"[ERROR] Master summary file not found: {path}")
        return None
    
    # コメント行(#)をスキップして読み込む
    df = pd.read_csv(path, comment='#')
    
    # sample_numは文字列として比較
    sample_data = df[df['sample_num'].astype(str).str.zfill(2) == sample_num]
    
    if sample_data.empty:
        print(f"[ERROR] Sample {sample_num} not found in {path}")
        return None
        
    return sample_data.iloc[0]

def get_amr_params(sample_name, sample_num):
    """AMRフィット結果からパラメータを取得"""
    # results/results_*.csvから読み込み
    path = f'results/results_{sample_name}.csv'
    if os.path.exists(path):
        df = pd.read_csv(path)
        # sample_numに対応する行を取得
        sample_data = df[df['sample_num'].astype(str).str.zfill(2) == sample_num]
        if not sample_data.empty:
            # Delta_R と R0 を取得
            result = {
                'delta_R_ohm': sample_data['Delta_R'].iloc[0],
                'R0_ohm': sample_data['R0'].iloc[0],
                't_Co_nm': sample_data['t_Co'].iloc[0]  # Co層の厚み
            }
            print(f"[INFO] Loaded AMR parameters from {path}")
            return pd.Series(result)
    
    print(f"[ERROR] AMR results file not found: {path}")
    return None

def get_irf(sample_name, sample_num):
    """kとRF電力からI_RFを計算"""
    # results/results_*.csvからkの値を取得
    path = f'results/results_{sample_name}.csv'
    if not os.path.exists(path):
        print(f"[ERROR] Results file not found: {path}")
        return None
    
    df = pd.read_csv(path)
    sample_data = df[df['sample_num'].astype(str).str.zfill(2) == sample_num]
    if sample_data.empty:
        print(f"[ERROR] Sample {sample_num} not found in {path}")
        return None
    
    k = sample_data['k'].iloc[0]  # A/√(mW) - unit confirmed from results CSV
    
    # RF電力を20mWに設定 (測定条件に合わせる)
    P_mW = 20.0  # mW
    
    # I_RF = k * sqrt(P) で計算 (k単位: A/√(mW), P単位: mW)
    I_RF = k * np.sqrt(P_mW)  # A
    
    print(f"[INFO] Calculated I_RF from k={k:.6e} A/√(mW) and P={P_mW}mW: I_RF={I_RF:.6f} A")
    return I_RF

def get_ms(sample_name):
    """mu0_ms_ks.csvからmu0*Msを取得"""
    path = f'results/stfmr/mu0_ms_ks_{sample_name}.csv'
    if not os.path.exists(path):
        print(f"[ERROR] mu0_ms_ks file not found: {path}")
        return None
    df = pd.read_csv(path)
    # 最初の行の 'mu_0 M_s (T)' の値を取得
    mu0_ms = df['mu_0 M_s (T)'].iloc[0]
    print(f"[INFO] Loaded mu0*Ms from {path}: {mu0_ms} T")
    return mu0_ms

def calculate_error_propagation(params, params_err, delta_R_ohm, R0_ohm, I_RF_A, mu0_Ms_T, l, d_FM, theta_rad, mu0_H_DL_T, E_Vm, xi_DL_E):
    """エラー伝播計算を実行"""
    
    V_sym_V = params['V_sym_V']
    H_FMR_T = params['H_FMR_T']
    Delta_H_T = params['Delta_H_T']
    M_eff_T = params['M_eff_T']
    
    V_sym_err = params_err.get('V_sym_err', 0)
    H_FMR_err = params_err.get('H_FMR_err', 0)
    Delta_H_err = params_err.get('Delta_H_err', 0)
    M_eff_err = params_err.get('M_eff_err', 0)
    
    # 各項の偏微分を計算
    # Term1 = 2*V_sym/(ΔR*I_RF*cos(θ)*sin(2θ))
    term1 = (2 * V_sym_V) / (delta_R_ohm * I_RF_A * np.cos(theta_rad) * np.sin(2 * theta_rad))
    dterm1_dVsym = 2 / (delta_R_ohm * I_RF_A * np.cos(theta_rad) * np.sin(2 * theta_rad))
    
    # Term2 = sqrt(1 + M_eff/H_FMR)
    term2 = np.sqrt(1 + (M_eff_T / H_FMR_T))
    dterm2_dMeff = 1 / (2 * term2 * H_FMR_T)
    dterm2_dHfmr = -M_eff_T / (2 * term2 * H_FMR_T**2)
    
    # Term3 = (2*H_FMR + M_eff)*ΔH/(H_FMR + M_eff)
    term3_num = (2 * H_FMR_T + M_eff_T) * Delta_H_T
    term3_den = H_FMR_T + M_eff_T
    term3 = term3_num / term3_den
    
    dterm3_dHfmr = Delta_H_T / term3_den
    dterm3_dMeff = 0  # (2*H_FMR + M_eff)/(H_FMR + M_eff) = 1 + H_FMR/(H_FMR + M_eff) なので、M_effに対する微分は0ではない
    dterm3_dMeff = Delta_H_T * H_FMR_T / (term3_den**2)
    dterm3_dDeltaH = (2 * H_FMR_T + M_eff_T) / term3_den
    
    # μ₀H_DL = term1 * term2 * term3 の偏微分
    dmu0HDL_dVsym = dterm1_dVsym * term2 * term3
    dmu0HDL_dHfmr = term1 * dterm2_dHfmr * term3 + term1 * term2 * dterm3_dHfmr
    dmu0HDL_dMeff = term1 * dterm2_dMeff * term3 + term1 * term2 * dterm3_dMeff
    dmu0HDL_dDeltaH = term1 * term2 * dterm3_dDeltaH
    
    # μ₀H_DLのエラー
    mu0_H_DL_err = np.sqrt(
        (dmu0HDL_dVsym * V_sym_err)**2 +
        (dmu0HDL_dHfmr * H_FMR_err)**2 +
        (dmu0HDL_dMeff * M_eff_err)**2 +
        (dmu0HDL_dDeltaH * Delta_H_err)**2
    )
    
    # E = R0*I_RF/l のエラー（R0とI_RFのエラーを仮定）
    # 簡略化のため、E_errは相対的に小さいと仮定
    E_err = 0  # 現在のところE自体のエラーは無視
    
    # ξ_DL^E = (2e/ħ) * μ₀*Ms * d_FM * (μ₀*H_DL/E) / μ₀ のエラー
    # ξ_DL^E ∝ μ₀*H_DL/E なので
    coeff_2e_hbar = (2 * e) / hbar
    coeff = coeff_2e_hbar * mu0_Ms_T * d_FM / mu_0
    
    # dξ/d(μ₀H_DL) = coeff / E
    # dξ/dE = -coeff * μ₀H_DL / E²
    dxi_dmu0HDL = coeff / E_Vm
    dxi_dE = -coeff * mu0_H_DL_T / (E_Vm**2)
    
    xi_DL_E_err = np.sqrt(
        (dxi_dmu0HDL * mu0_H_DL_err)**2 +
        (dxi_dE * E_err)**2
    )
    
    return {
        'mu0_H_DL_err': mu0_H_DL_err,
        'E_err': E_err,
        'xi_DL_E_err': abs(xi_DL_E_err)  # 絶対値を取る（負の値調整のため）
    }


if __name__ == '__main__':
    print(f"--- Calculating xi_DL_E for {SAMPLE_NAME}, Sample {SAMPLE_NUM} ---")
    print(f"--- Freq: {TARGET_FREQ_GHZ} GHz, Angle: {TARGET_ANGLE_DEG} deg ---")

    # 1. 全パラメータの読み込み
    load_settings(SAMPLE_NAME)
    summary_params = get_params_from_master_summary(SAMPLE_NAME, SAMPLE_NUM)
    amr_params = get_amr_params(SAMPLE_NAME, SAMPLE_NUM)
    I_RF_A = get_irf(SAMPLE_NAME, SAMPLE_NUM)
    mu0_Ms_T = get_ms(SAMPLE_NAME)

    # パラメータ取得チェック
    if summary_params is None or amr_params is None or I_RF_A is None or mu0_Ms_T is None:
        print("\n[FATAL] Could not retrieve all necessary parameters. Exiting.")
        exit()

    # 必要な変数を抽出 (SI基本単位系)
    # pos, neg, avg それぞれでパラメータを取得
    params_sets = {}
    errors_sets = {}
    
    for case in ['pos', 'neg', 'avg']:
        params = {}
        params_err = {}
        
        # V_sym
        try:
            if case == 'avg':
                params['V_sym_V'] = summary_params['xi_12.0GHz_V_sym_avg']
                params_err['V_sym_err'] = summary_params.get('xi_12.0GHz_V_sym_avg_err', 0)
            else:
                params['V_sym_V'] = summary_params[f'xi_12.0GHz_V_sym_{case}']
                params_err['V_sym_err'] = summary_params.get(f'xi_12.0GHz_V_sym_{case}_err', 0)
            print(f"[INFO] Using V_sym_{case}: {params['V_sym_V']} ± {params_err['V_sym_err']} V")
        except KeyError:
            print(f"[ERROR] V_sym_{case} not found in master summary.")
            continue
        
        # H_FMR
        try:
            if case == 'avg':
                params['H_FMR_T'] = abs(summary_params['xi_12.0GHz_H_FMR_avg'])
                params_err['H_FMR_err'] = summary_params.get('xi_12.0GHz_H_FMR_avg_err', 0)
            else:
                params['H_FMR_T'] = abs(summary_params[f'xi_12.0GHz_H_FMR_{case}'])
                params_err['H_FMR_err'] = summary_params.get(f'xi_12.0GHz_H_FMR_{case}_err', 0)
            print(f"[INFO] Using H_FMR_{case}: {params['H_FMR_T']} ± {params_err['H_FMR_err']} T")
        except KeyError:
            print(f"[ERROR] H_FMR_{case} not found in master summary.")
            continue
        
        # Delta_H
        try:
            if case == 'pos':
                params['Delta_H_T'] = abs(summary_params['fit_12.0GHz_positive_fit_w'])
                params_err['Delta_H_err'] = summary_params.get('fit_12.0GHz_positive_fit_w_err', 0)
                print(f"[INFO] Using Delta_H from positive fit: {params['Delta_H_T']} ± {params_err['Delta_H_err']} T")
            elif case == 'neg':
                params['Delta_H_T'] = abs(summary_params['fit_12.0GHz_negative_fit_w'])
                params_err['Delta_H_err'] = summary_params.get('fit_12.0GHz_negative_fit_w_err', 0)
                print(f"[INFO] Using Delta_H from negative fit: {params['Delta_H_T']} ± {params_err['Delta_H_err']} T")
            elif case == 'avg':
                # avgの場合はpositive と negativeの平均値を計算
                pos_delta_h = summary_params['fit_12.0GHz_positive_fit_w']
                neg_delta_h = summary_params['fit_12.0GHz_negative_fit_w']
                params['Delta_H_T'] = abs((pos_delta_h + neg_delta_h) / 2)
                # エラーも平均（独立エラーの場合は二乗平均の平方根/2）
                pos_err = summary_params.get('fit_12.0GHz_positive_fit_w_err', 0)
                neg_err = summary_params.get('fit_12.0GHz_negative_fit_w_err', 0)
                params_err['Delta_H_err'] = np.sqrt(pos_err**2 + neg_err**2) / 2
                print(f"[INFO] Using Delta_H from average of pos({pos_delta_h}) and neg({neg_delta_h}): {params['Delta_H_T']} ± {params_err['Delta_H_err']} T")
        except KeyError as e:
            print(f"[ERROR] Delta_H column not found for {case}: {e}")
            continue
        
        # M_eff
        try:
            if case == 'avg':
                params['M_eff_T'] = summary_params['xi_12.0GHz_M_eff_avg']
                params_err['M_eff_err'] = summary_params.get('xi_12.0GHz_M_eff_avg_err', 0)
            else:
                params['M_eff_T'] = summary_params[f'xi_12.0GHz_M_eff_{case}']
                params_err['M_eff_err'] = summary_params.get(f'xi_12.0GHz_M_eff_{case}_err', 0)
            print(f"[INFO] Using M_eff_{case}: {params['M_eff_T']} ± {params_err['M_eff_err']} T")
        except KeyError:
            print(f"[WARNING] M_eff_{case} not found, using mu0*Ms as proxy: {mu0_Ms_T} T")
            params['M_eff_T'] = mu0_Ms_T
            params_err['M_eff_err'] = 0  # mu0*Msのエラーは仮定として0とする
        
        params_sets[case] = params
        errors_sets[case] = params_err

    # AMRパラメータ
    delta_R_ohm = amr_params['delta_R_ohm']
    R0_ohm = amr_params['R0_ohm']
    
    # Co層の厚みをd_FMとして使用
    d_FM = amr_params['t_Co_nm'] * 1e-9  # nm to m
    print(f"[INFO] Using Co thickness as d_FM: {d_FM*1e9:.3f} nm")
    
    theta_rad = np.deg2rad(TARGET_ANGLE_DEG)

    # 各ケース (pos, neg, avg) について計算を実行
    results = {}
    
    for case in ['pos', 'neg', 'avg']:
        if case not in params_sets:
            print(f"[WARNING] Skipping {case} due to missing parameters")
            continue
            
        params = params_sets[case]
        params_err = errors_sets[case]
        V_sym_V = params['V_sym_V']
        H_FMR_T = params['H_FMR_T']
        Delta_H_T = params['Delta_H_T']
        M_eff_T = params['M_eff_T']
        
        print(f"\n" + "="*60)
        print(f"CALCULATION FOR {case.upper()} CASE")
        print("="*60)
        print(f"V_sym: {V_sym_V:.6e} ± {params_err.get('V_sym_err', 0):.6e} V")
        print(f"H_FMR: {H_FMR_T:.6e} ± {params_err.get('H_FMR_err', 0):.6e} T")
        print(f"Delta_H: {Delta_H_T:.6e} ± {params_err.get('Delta_H_err', 0):.6e} T")
        print(f"M_eff: {M_eff_T:.6e} ± {params_err.get('M_eff_err', 0):.6e} T")
        print(f"Delta_R: {delta_R_ohm:.3f} Ω")
        print(f"R0: {R0_ohm:.3f} Ω")
        print(f"I_RF: {I_RF_A:.6f} A")
        print(f"Angle: {TARGET_ANGLE_DEG}° ({theta_rad:.3f} rad)")
        print(f"cos(θ): {np.cos(theta_rad):.6f}")
        print(f"sin(2θ): {np.sin(2 * theta_rad):.6f}")
        print(f"Device length: {l*1e6:.1f} μm")
        print(f"FM thickness: {d_FM*1e9:.3f} nm")
        print(f"NM thickness: {d_NM*1e9:.1f} nm")
        print(f"mu0*Ms: {mu0_Ms_T:.6e} T")
        
        # 2. μ₀H_DL の計算 (修正された式)
        term1 = (2 * V_sym_V) / (delta_R_ohm * I_RF_A * np.cos(theta_rad) * np.sin(2 * theta_rad))
        term2 = np.sqrt(1 + (M_eff_T / H_FMR_T))
        term3_num = (2 * H_FMR_T + M_eff_T) * Delta_H_T
        term3_den = H_FMR_T + M_eff_T
        term3 = term3_num / term3_den
        
        print(f"\nμ₀H_DL Calculation:")
        print(f"Term1 = 2*V_sym/(ΔR*I_RF*cos(θ)*sin(2θ)) = {term1:.6e}")
        print(f"Term2 = sqrt(1 + M_eff/H_FMR) = {term2:.6f}")
        print(f"Term3 = (2*H_FMR + M_eff)*ΔH/(H_FMR + M_eff) = {term3:.6e}")
        
        mu0_H_DL_T = term1 * term2 * term3  # 単位: T
        H_DL_T = mu0_H_DL_T / mu_0  # H_DLを求める場合（参考）
        H_DL_mT = H_DL_T * 1e3

        # 3. E の計算
        E_Vm = (R0_ohm * I_RF_A) / l
        print(f"\nElectric Field Calculation:")
        print(f"E = R0*I_RF/l = {R0_ohm}*{I_RF_A}/{l*1e6}μm = {E_Vm:.6e} V/m")

        # 4. xi_DL^E の計算
        coeff_2e_hbar = (2 * e) / hbar  # [A*s²/(kg*m²)]
        ratio_H_E = mu0_H_DL_T / E_Vm  # [kg*A⁻¹*s⁻²] / [kg*m*A⁻¹*s⁻³] = [m⁻¹*s]
        
        xi_DL_E = coeff_2e_hbar * mu0_Ms_T * d_FM * ratio_H_E / mu_0
        xi_DL_E = -xi_DL_E  # 負の値にすることで、正の値を出力するように調整
        
        print(f"\nxi_DL^E Calculation:")
        print(f"ξ_DL^E = (2e/ħ) * μ₀*Ms * d_FM * (μ₀*H_DL/E) / μ₀")
        print(f"ξ_DL^E = {xi_DL_E:.6e} [Ω⁻¹*m⁻¹]")
        
        # 5. エラー計算
        error_results = calculate_error_propagation(
            params, params_err, delta_R_ohm, R0_ohm, I_RF_A, mu0_Ms_T, 
            l, d_FM, theta_rad, mu0_H_DL_T, E_Vm, xi_DL_E
        )
        
        print(f"\nError Analysis:")
        print(f"μ₀H_DL error: {error_results['mu0_H_DL_err']:.6e} T")
        print(f"ξ_DL^E error: {error_results['xi_DL_E_err']:.6e} [Ω⁻¹*m⁻¹]")
        
        # 結果を保存
        results[case] = {
            'mu0_H_DL_T': mu0_H_DL_T,
            'H_DL_T': H_DL_T,
            'H_DL_mT': H_DL_mT,
            'E_Vm': E_Vm,
            'xi_DL_E': xi_DL_E,
            'mu0_H_DL_err': error_results['mu0_H_DL_err'],
            'E_err': error_results['E_err'],
            'xi_DL_E_err': error_results['xi_DL_E_err']
        }

    # 5. 全ケースの結果表示
    print("\n" + "="*70)
    print("FINAL RESULTS SUMMARY (WITH UNCERTAINTIES)")
    print("="*70)
    for case in ['pos', 'neg', 'avg']:
        if case in results:
            result = results[case]
            print(f"\n--- {case.upper()} CASE ---")
            print(f"μ₀H_DL: ({result['mu0_H_DL_T']:.6e} ± {result['mu0_H_DL_err']:.6e}) [T]")
            print(f"H_DL: {result['H_DL_mT']:.4f} [mT] = {result['H_DL_T']:.6e} [T] (reference)")
            print(f"E   : ({result['E_Vm']:.6e} ± {result['E_err']:.6e}) [V/m]")
            print(f"xi_DL^E: ({result['xi_DL_E']/100:.6e} ± {result['xi_DL_E_err']/100:.6e}) [Ω⁻¹*cm⁻¹]")
            
            # 相対誤差も表示
            rel_err_mu0HDL = abs(result['mu0_H_DL_err'] / result['mu0_H_DL_T'] * 100) if result['mu0_H_DL_T'] != 0 else 0
            rel_err_xi = abs(result['xi_DL_E_err'] / result['xi_DL_E'] * 100) if result['xi_DL_E'] != 0 else 0
            print(f"Relative errors: μ₀H_DL = {rel_err_mu0HDL:.2f}%, xi_DL^E = {rel_err_xi:.2f}%")
        else:
            print(f"\n--- {case.upper()} CASE ---")
            print("CALCULATION SKIPPED (missing parameters)")
    print("="*70)
