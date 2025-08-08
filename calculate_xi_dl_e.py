import os
import pandas as pd
import numpy as np
import yaml
import matplotlib.pyplot as plt
from datetime import datetime

# --- 解析対象と定数の定義 ---
SAMPLE_NAME = 'sample_Ti(10)_Pt(2)_Co(t)'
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
    print(f"--- Calculating xi_DL_E for {SAMPLE_NAME} (ALL SAMPLES) ---")
    print(f"--- Freq: {TARGET_FREQ_GHZ} GHz, Angle: {TARGET_ANGLE_DEG} deg ---")

    # 利用可能なサンプル番号を取得
    results_path = f'results/results_{SAMPLE_NAME}.csv'
    if not os.path.exists(results_path):
        print(f"[FATAL] Results file not found: {results_path}")
        exit()
    
    results_df = pd.read_csv(results_path)
    available_samples = results_df['sample_num'].astype(str).str.zfill(2).tolist()
    
    print(f"[INFO] Found {len(available_samples)} samples: {', '.join(available_samples)}")
    
    # 設定ファイルを一度だけ読み込み
    load_settings(SAMPLE_NAME)
    
    # mu0*Msは全サンプル共通として一度だけ読み込み
    mu0_Ms_T = get_ms(SAMPLE_NAME)
    if mu0_Ms_T is None:
        print("[FATAL] Could not retrieve mu0*Ms. Exiting.")
        exit()
    
    # 全サンプルの結果を保存する辞書とリスト
    all_results = {}
    results_list = []
    
    for SAMPLE_NUM in available_samples:
        print(f"\n{'='*80}")
        print(f"PROCESSING SAMPLE {SAMPLE_NUM}")
        print(f"{'='*80}")
        
        # 1. 各サンプルのパラメータの読み込み
        summary_params = get_params_from_master_summary(SAMPLE_NAME, SAMPLE_NUM)
        amr_params = get_amr_params(SAMPLE_NAME, SAMPLE_NUM)
        I_RF_A = get_irf(SAMPLE_NAME, SAMPLE_NUM)

        # パラメータ取得チェック
        if summary_params is None or amr_params is None or I_RF_A is None:
            print(f"[ERROR] Could not retrieve all necessary parameters for sample {SAMPLE_NUM}. Skipping.")
            continue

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
                print(f"[INFO] Using V_sym_{case}: {params['V_sym_V']:.6e} ± {params_err['V_sym_err']:.6e} V")
            except KeyError:
                print(f"[ERROR] V_sym_{case} not found in master summary for sample {SAMPLE_NUM}.")
                continue
            
            # H_FMR
            try:
                if case == 'avg':
                    params['H_FMR_T'] = abs(summary_params['xi_12.0GHz_H_FMR_avg'])
                    params_err['H_FMR_err'] = summary_params.get('xi_12.0GHz_H_FMR_avg_err', 0)
                else:
                    params['H_FMR_T'] = abs(summary_params[f'xi_12.0GHz_H_FMR_{case}'])
                    params_err['H_FMR_err'] = summary_params.get(f'xi_12.0GHz_H_FMR_{case}_err', 0)
                print(f"[INFO] Using H_FMR_{case}: {params['H_FMR_T']:.6e} ± {params_err['H_FMR_err']:.6e} T")
            except KeyError:
                print(f"[ERROR] H_FMR_{case} not found in master summary for sample {SAMPLE_NUM}.")
                continue
            
            # Delta_H
            try:
                if case == 'pos':
                    params['Delta_H_T'] = abs(summary_params['fit_12.0GHz_positive_fit_w'])
                    params_err['Delta_H_err'] = summary_params.get('fit_12.0GHz_positive_fit_w_err', 0)
                    print(f"[INFO] Using Delta_H from positive fit: {params['Delta_H_T']:.6e} ± {params_err['Delta_H_err']:.6e} T")
                elif case == 'neg':
                    params['Delta_H_T'] = abs(summary_params['fit_12.0GHz_negative_fit_w'])
                    params_err['Delta_H_err'] = summary_params.get('fit_12.0GHz_negative_fit_w_err', 0)
                    print(f"[INFO] Using Delta_H from negative fit: {params['Delta_H_T']:.6e} ± {params_err['Delta_H_err']:.6e} T")
                elif case == 'avg':
                    # avgの場合はpositive と negativeの平均値を計算
                    pos_delta_h = summary_params['fit_12.0GHz_positive_fit_w']
                    neg_delta_h = summary_params['fit_12.0GHz_negative_fit_w']
                    params['Delta_H_T'] = abs((pos_delta_h + neg_delta_h) / 2)
                    # エラーも平均（独立エラーの場合は二乗平均の平方根/2）
                    pos_err = summary_params.get('fit_12.0GHz_positive_fit_w_err', 0)
                    neg_err = summary_params.get('fit_12.0GHz_negative_fit_w_err', 0)
                    params_err['Delta_H_err'] = np.sqrt(pos_err**2 + neg_err**2) / 2
                    print(f"[INFO] Using Delta_H from average: {params['Delta_H_T']:.6e} ± {params_err['Delta_H_err']:.6e} T")
            except KeyError as e:
                print(f"[ERROR] Delta_H column not found for {case} in sample {SAMPLE_NUM}: {e}")
                continue
            
            # M_eff
            try:
                if case == 'avg':
                    params['M_eff_T'] = summary_params['xi_12.0GHz_M_eff_avg']
                    params_err['M_eff_err'] = summary_params.get('xi_12.0GHz_M_eff_avg_err', 0)
                else:
                    params['M_eff_T'] = summary_params[f'xi_12.0GHz_M_eff_{case}']
                    params_err['M_eff_err'] = summary_params.get(f'xi_12.0GHz_M_eff_{case}_err', 0)
                print(f"[INFO] Using M_eff_{case}: {params['M_eff_T']:.6e} ± {params_err['M_eff_err']:.6e} T")
            except KeyError:
                print(f"[WARNING] M_eff_{case} not found for sample {SAMPLE_NUM}, using mu0*Ms as proxy: {mu0_Ms_T:.6e} T")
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
        sample_results = {}
        
        for case in ['pos', 'neg', 'avg']:
            if case not in params_sets:
                print(f"[WARNING] Skipping {case} for sample {SAMPLE_NUM} due to missing parameters")
                continue
                
            params = params_sets[case]
            params_err = errors_sets[case]
            V_sym_V = params['V_sym_V']
            H_FMR_T = params['H_FMR_T']
            Delta_H_T = params['Delta_H_T']
            M_eff_T = params['M_eff_T']
            
            # 2. μ₀H_DL の計算 (修正された式)
            term1 = (2 * V_sym_V) / (delta_R_ohm * I_RF_A * np.cos(theta_rad) * np.sin(2 * theta_rad))
            term2 = np.sqrt(1 + (M_eff_T / H_FMR_T))
            term3_num = (2 * H_FMR_T + M_eff_T) * Delta_H_T
            term3_den = H_FMR_T + M_eff_T
            term3 = term3_num / term3_den
            
            mu0_H_DL_T = term1 * term2 * term3  # 単位: T
            H_DL_T = mu0_H_DL_T / mu_0  # H_DLを求める場合（参考）
            H_DL_mT = H_DL_T * 1e3

            # 3. E の計算
            E_Vm = (R0_ohm * I_RF_A) / l

            # 4. xi_DL^E の計算
            coeff_2e_hbar = (2 * e) / hbar  # [A*s²/(kg*m²)]
            ratio_H_E = mu0_H_DL_T / E_Vm  # [kg*A⁻¹*s⁻²] / [kg*m*A⁻¹*s⁻³] = [m⁻¹*s]
            
            xi_DL_E = coeff_2e_hbar * mu0_Ms_T * d_FM * ratio_H_E / mu_0
            xi_DL_E = -xi_DL_E  # 負の値にすることで、正の値を出力するように調整
            
            # *** IMPORTANT: neg case の値は絶対値を取る ***
            # *** For negative field case, we take absolute value for display ***
            if case == 'neg':
                xi_DL_E = abs(xi_DL_E)
            
            # 5. エラー計算
            error_results = calculate_error_propagation(
                params, params_err, delta_R_ohm, R0_ohm, I_RF_A, mu0_Ms_T, 
                l, d_FM, theta_rad, mu0_H_DL_T, E_Vm, xi_DL_E
            )
            
            # 結果を保存
            sample_results[case] = {
                'mu0_H_DL_T': mu0_H_DL_T,
                'H_DL_T': H_DL_T,
                'H_DL_mT': H_DL_mT,
                'E_Vm': E_Vm,
                'xi_DL_E': xi_DL_E,
                'mu0_H_DL_err': error_results['mu0_H_DL_err'],
                'E_err': error_results['E_err'],
                'xi_DL_E_err': error_results['xi_DL_E_err'],
                't_Co_nm': amr_params['t_Co_nm']  # Co厚みも保存
            }
        
        all_results[SAMPLE_NUM] = sample_results
        
        # 結果をCSV用リストに追加
        for case in ['pos', 'neg', 'avg']:
            if case in sample_results:
                result = sample_results[case]
                
                # *** IMPORTANT: neg case の値は絶対値で保存 ***
                # *** For negative field case, store absolute value ***
                xi_value = result['xi_DL_E']
                if case == 'neg':
                    xi_value = abs(xi_value)
                
                results_list.append({
                    'sample_number': SAMPLE_NUM,
                    'case': case,
                    't_Co_nm': result['t_Co_nm'],
                    'I_RF_A': I_RF_A,
                    'E_V_m': result['E_Vm'],
                    'mu0_H_DL_T': result['mu0_H_DL_T'],
                    'xi_DL_E_inv_Ohm_inv_m': xi_value,
                    'xi_DL_E_inv_Ohm_inv_cm': xi_value / 100,  # m⁻¹ to cm⁻¹
                    'xi_DL_E_x10_2_inv_Ohm_inv_cm': xi_value / 100 * 100,  # *10^2 unit
                    'mu0_H_DL_err_T': result['mu0_H_DL_err'],
                    'xi_DL_E_err_inv_Ohm_inv_m': result['xi_DL_E_err'],
                    'xi_DL_E_err_inv_Ohm_inv_cm': result['xi_DL_E_err'] / 100,
                    'xi_DL_E_err_x10_2_inv_Ohm_inv_cm': result['xi_DL_E_err'] / 100 * 100,  # *10^2 unit
                    'mu0_H_DL_rel_error_percent': (result['mu0_H_DL_err'] / abs(result['mu0_H_DL_T'])) * 100 if result['mu0_H_DL_T'] != 0 else np.nan,
                    'xi_DL_E_rel_error_percent': (result['xi_DL_E_err'] / abs(xi_value)) * 100 if xi_value != 0 else np.nan
                })

    # 6. 全サンプルの結果をサマリー表示
    print(f"\n{'='*100}")
    print("SUMMARY OF ALL SAMPLES")
    print(f"{'='*100}")
    
    # ヘッダー行
    print(f"{'Sample':<8} {'t_Co(nm)':<10} {'Case':<5} {'μ₀H_DL(T)':<15} {'±Error':<10} {'xi_DL^E':<15} {'±Error':<10} {'Unit':<15}")
    print("-" * 100)
    
    for sample_num in sorted(all_results.keys()):
        sample_data = all_results[sample_num]
        for case in ['pos', 'neg', 'avg']:
            if case in sample_data:
                result = sample_data[case]
                
                # *** IMPORTANT: neg case は絶対値で表示 ***
                # *** For negative field case, display absolute value ***
                xi_DL_E_display = result['xi_DL_E']
                if case == 'neg':
                    xi_DL_E_display = abs(xi_DL_E_display)
                
                xi_DL_E_cm = xi_DL_E_display / 100  # m⁻¹ to cm⁻¹
                xi_DL_E_err_cm = result['xi_DL_E_err'] / 100
                
                print(f"{sample_num:<8} {result['t_Co_nm']:<10.3f} {case:<5} "
                      f"{result['mu0_H_DL_T']:<15.6e} {result['mu0_H_DL_err']:<10.2e} "
                      f"{xi_DL_E_cm:<15.6e} {xi_DL_E_err_cm:<10.2e} {'[Ω⁻¹*cm⁻¹]':<15}")
    
    # 統計情報を表示
    if results_list:
        results_df = pd.DataFrame(results_list)
        
        print(f"\n{'='*60}")
        print("SUMMARY STATISTICS")
        print(f"{'='*60}")
        
        for case in ['pos', 'neg', 'avg']:
            case_data = results_df[results_df['case'] == case]
            if not case_data.empty:
                # *** IMPORTANT: neg case は絶対値で統計計算 ***
                # *** For negative field case, use absolute values for statistics ***
                if case == 'neg':
                    xi_values = case_data['xi_DL_E_inv_Ohm_inv_cm'].abs()
                else:
                    xi_values = case_data['xi_DL_E_inv_Ohm_inv_cm']
                
                rel_errors = case_data['xi_DL_E_rel_error_percent'].dropna()
                
                print(f"\nξ_DL^E ({case.upper()}):")
                print(f"  Mean: {xi_values.mean():.3e} [Ω⁻¹cm⁻¹]")
                print(f"  Std:  {xi_values.std():.3e} [Ω⁻¹cm⁻¹]")
                print(f"  Range: {xi_values.min():.3e} to {xi_values.max():.3e} [Ω⁻¹cm⁻¹]")
                if len(rel_errors) > 0:
                    print(f"  Mean relative error: {rel_errors.mean():.1f}%")
        
        # CSVファイルに保存
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        csv_filename = f"results/xi_DL_E_{SAMPLE_NAME}.csv"
        
        # resultsディレクトリが存在しない場合は作成
        os.makedirs("results", exist_ok=True)
        
        results_df.to_csv(csv_filename, index=False)
        print(f"\nResults saved to: {csv_filename}")
        
        # プロット作成 (t_Co vs xi_DL^E)
        # *** NOTE: LinearFit graph removed as requested ***
        # *** グラフの縦軸を xi_DL^E (ohm^-1 cm^-1) に変更 ***
        fig, ax = plt.subplots(1, 1, figsize=(10, 6))
        
        # 各ケースについてプロット - 添付画像の色に合わせる
        colors = {'pos': 'red', 'neg': 'blue', 'avg': 'black'}
        markers = {'pos': 'o', 'neg': 's', 'avg': '^'}
        
        for case in ['pos', 'neg', 'avg']:
            case_data = results_df[results_df['case'] == case]
            if not case_data.empty:
                # *** IMPORTANT: neg case は絶対値でプロット ***
                # *** For negative field case, plot absolute values ***
                y_values = case_data['xi_DL_E_inv_Ohm_inv_cm']
                if case == 'neg':
                    y_values = y_values.abs()
                
                # 縦軸の値を10^2で割って見やすくする（1/100倍）
                y_values_scaled = y_values / 100  # ÷10² for display
                y_errors_scaled = case_data['xi_DL_E_err_inv_Ohm_inv_cm'] / 100
                
                ax.errorbar(
                    case_data['t_Co_nm'],
                    y_values_scaled,
                    yerr=y_errors_scaled,
                    fmt=markers[case],
                    color=colors[case],
                    label=f'ξ_DL^E ({case})',
                    markersize=8,
                    capsize=5,
                    capthick=2
                )
        
        ax.set_xlabel('t_Co [nm]', fontsize=12)
        ax.set_ylabel('ξ_DL^E (×10² Ω⁻¹cm⁻¹)', fontsize=12)
        ax.set_title(f'Co Thickness vs ξ_DL^E\n{SAMPLE_NAME}', fontsize=14)
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # 縦軸の範囲を0~25に設定
        ax.set_ylim(0, 25)
        
        # 科学記数法を無効にして、通常の数値表示にする（÷10²スケールなので）
        ax.ticklabel_format(style='plain', axis='y')
        
        plt.tight_layout()
        
        # プロットを保存 (PNGのみ)
        png_filename = f"results/xi_DL_E_{SAMPLE_NAME}.png"
        
        plt.savefig(png_filename, dpi=300, bbox_inches='tight')
        
        print(f"Plot saved to:")
        print(f"  PNG: {png_filename}")
        
        # 比較用マルチプロットシートを作成
        print("\n[INFO] Creating comparison plots...")
        
        # avgケースのデータのみを抽出
        avg_data = results_df[results_df['case'] == 'avg'].copy()
        
        if not avg_data.empty:
            # 追加データを取得（V_sym、ΔR、ΔH）
            additional_data = []
            for _, row in avg_data.iterrows():
                sample_num = row['sample_number']
                
                # master_summaryからV_symとΔHを取得
                summary_params = get_params_from_master_summary(SAMPLE_NAME, sample_num)
                amr_params = get_amr_params(SAMPLE_NAME, sample_num)
                
                if summary_params is not None and amr_params is not None:
                    v_sym_avg = summary_params.get('xi_12.0GHz_V_sym_avg', 0)
                    delta_h_pos = abs(summary_params.get('fit_12.0GHz_positive_fit_w', 0))
                    delta_h_neg = abs(summary_params.get('fit_12.0GHz_negative_fit_w', 0))
                    delta_h_avg = (delta_h_pos + delta_h_neg) / 2
                    delta_r = amr_params['delta_R_ohm']
                    
                    additional_data.append({
                        'sample_number': sample_num,
                        'V_sym_avg': v_sym_avg,
                        'delta_H_avg': delta_h_avg,
                        'delta_R': delta_r
                    })
            
            # 追加データをDataFrameに変換
            additional_df = pd.DataFrame(additional_data)
            
            # avgデータと結合
            avg_data = avg_data.merge(additional_df, on='sample_number', how='left')
            
            # 3x1のサブプロットを作成（縦一列、大きく表示）
            fig, axes = plt.subplots(2, 1, figsize=(8, 16))
            fig.suptitle(f'Comparison Plots for {SAMPLE_NAME}', fontsize=16)
            
            # 1. xi_DL^E vs t_Co
            ax1 = axes[0]
            y_values_xi = avg_data['xi_DL_E_inv_Ohm_inv_cm'] / 100  # ÷10²
            y_errors_xi = avg_data['xi_DL_E_err_inv_Ohm_inv_cm'] / 100
            ax1.errorbar(avg_data['t_Co_nm'], y_values_xi, yerr=y_errors_xi, 
                        fmt='o', color='black', markersize=8, capsize=5)
            ax1.set_xlabel('t_Co [nm]', fontsize=12)
            ax1.set_ylabel('ξ_DL^E (×10² Ω⁻¹cm⁻¹)', fontsize=12)
            ax1.set_title('1. ξ_DL^E vs t_Co', fontsize=14)
            ax1.grid(True, alpha=0.3)
            ax1.set_ylim(0, 25)
            
            # 2. μ₀H_DL/E vs t_Co
            ax2 = axes[1]
            # y = μ₀H_DL / E の計算
            y_values_s_m = -avg_data['mu0_H_DL_T'] / avg_data['E_V_m']
            # 単位変換とスケーリング: [s/m] -> [mT/(V/m)] -> [×10^-4 mT/(V/m)]
            # 1 [s/m] = 1 [T/(V/m)] = 1000 [mT/(V/m)]
            # 表示値 = (物理値) / 10^-4
            y_values_scaled = (y_values_s_m * 1000) / 1e-4

            # エラー伝播も同様にスケーリング
            y_errors_s_m = abs(y_values_s_m) * (avg_data['mu0_H_DL_err_T'] / abs(avg_data['mu0_H_DL_T']))
            y_errors_scaled = (y_errors_s_m * 1000) / 1e-4

            ax2.errorbar(avg_data['t_Co_nm'], y_values_scaled, yerr=y_errors_scaled,
                        fmt='o', color='black', markersize=8, capsize=5)
            ax2.set_xlabel('t_Co [nm]', fontsize=12)
            ax2.set_ylabel('μ₀H_DL / E [×10⁻⁴ mT/(V/m)]', fontsize=12)
            ax2.set_title('2. μ₀H_DL/E vs t_Co', fontsize=14)
            ax2.grid(True, alpha=0.3)
            ax2.ticklabel_format(style='scientific', axis='y', scilimits=(-2, 2))

           
            
            # 比較プロットを保存
            compare_filename = f"results/xi_DL_E_compare_{SAMPLE_NAME}.png"
            plt.savefig(compare_filename, dpi=300, bbox_inches='tight')
            
            print(f"Comparison plots saved to: {compare_filename}")
            
            # プロットを閉じる
            plt.close(fig)
        
    else:
        print("No valid results to save or plot.")
    
    print(f"\n{'='*100}")
    print(f"Total samples processed: {len(all_results)}")
    print(f"{'='*100}")
