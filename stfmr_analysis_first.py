import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
from src.fitting import fit_stfmr_lineshape
import glob
from natsort import natsorted

# 解析対象サンプルディレクトリを指定
TARGET_SAMPLE_DIR = 'data/sample_Pt(2)_Co(t)/04'  # 必要に応じて書き換えてください

def analyze_and_plot_single_spectrum(fmr_file_path: str):
    # データ読み込み
    df = pd.read_csv(fmr_file_path, header=12, sep=',')
    # データ抽出
    if 'magnetic field(mT)' in df.columns:
        H = df['magnetic field(mT)'].values * 1e-3  # T単位に変換
    else:
        raise ValueError("磁場カラムが見つかりません")
    if 'Vol(V)' in df.columns:
        V = df['Vol(V)'].values
    else:
        raise ValueError("電圧カラムが見つかりません")
    # サンプル名・番号・周波数の抽出
    import re
    path_parts = fmr_file_path.replace('\\', '/').split('/')
    # サンプル名はdata/の次の部分
    try:
        sample_idx = path_parts.index('data') + 1
        sample_name = path_parts[sample_idx]
        sample_num = path_parts[sample_idx + 1]
    except Exception:
        sample_name = 'unknown_sample'
        sample_num = 'unknown_num'
    base = os.path.basename(fmr_file_path)
    freq = None
    if 'frequency(GHz)' in df.columns:
        freq = df['frequency(GHz)'].iloc[0]
    else:
        m = re.search(r'(\d+\.?\d*)GHz', base)
        if m:
            freq = m.group(1)
        else:
            freq = 'unknown'

    # --- 初期値の推定 ---
    def estimate_initial_params(h_data, v_data):
        if len(h_data) < 10:  # データが少なすぎる場合はNone
            return None
        
        # 1. 背景成分(c, d)の推定
        # 最初と最後の10%のデータから線形フィット
        num_points = len(h_data) // 10
        if num_points < 2:
            num_points = 2
        
        h_bg = np.concatenate([h_data[:num_points], h_data[-num_points:]])
        v_bg = np.concatenate([v_data[:num_points], v_data[-num_points:]])
        
        try:
            p_bg = np.polyfit(h_bg, v_bg, 1)
            c_init, d_init = p_bg[0], p_bg[1]
        except np.linalg.LinAlgError:
            c_init = (v_data[-1] - v_data[0]) / (h_data[-1] - h_data[0]) if (h_data[-1] - h_data[0]) != 0 else 0
            d_init = v_data[0] - c_init * h_data[0]

        # 2. 背景を引いたデータでピークを探す
        v_corrected = v_data - (c_init * h_data + d_init)
        
        # 3. hr (共鳴磁場) の推定
        # 最も変化が大きい点をhrとする
        hr_init_idx = np.argmax(np.abs(v_corrected))
        hr_init = h_data[hr_init_idx]

        # 4. V_sym, V_asym の推定
        v_peak = v_corrected[hr_init_idx]
        
        # 反対称成分は、ピーク位置の前後での最大・最小値の差から推定
        v_before_peak = v_corrected[:hr_init_idx]
        v_after_peak = v_corrected[hr_init_idx:]
        
        v_asym_init = 0.0
        if len(v_before_peak) > 0 and len(v_after_peak) > 0:
            v_asym_init = (np.max(v_before_peak) - np.min(v_after_peak)) / 2.0

        # 対称成分は、ピーク高さから反対称成分の寄与を大まかに引いて推定
        v_sym_init = v_peak - v_asym_init

        # 5. w (線幅) の推定
        # 磁場範囲の10%を初期値とする
        w_init = (h_data.max() - h_data.min()) * 0.1

        return {'V_sym': v_sym_init, 'V_asym': v_asym_init, 'hr': hr_init, 'w': w_init, 'c': c_init, 'd': d_init}

    # 正負の磁場領域でそれぞれ初期値を推定
    initial_params = {}
    zero_field_threshold = 5e-3  # 5mTをしきい値とする
    mask_pos = H > zero_field_threshold
    if np.any(mask_pos):
        print(f"[DEBUG] Positive data shape: H={H[mask_pos].shape}, V={V[mask_pos].shape}")
        initial_params['positive'] = estimate_initial_params(H[mask_pos], V[mask_pos])
    
    mask_neg = H < -zero_field_threshold
    if np.any(mask_neg):
        print(f"[DEBUG] Negative data shape: H={H[mask_neg].shape}, V={V[mask_neg].shape}")
        initial_params['negative'] = estimate_initial_params(H[mask_neg], V[mask_neg])

    # フィッティング (初期値を渡す)
    # 0磁場付近のデータを除外したデータでフィッティングを行う
    valid_mask = (H > zero_field_threshold) | (H < -zero_field_threshold)
    fit_results = fit_stfmr_lineshape(H[valid_mask], V[valid_mask], initial_params=initial_params)
    
    print("\n[フィット結果]")
    for region in ['negative_fit', 'positive_fit']:
        print(f"--- {region} ---")
        if fit_results[region] is not None:
            for k, v in fit_results[region].items():
                print(f"{k}: {v}")
        else:
            print("Fit failed or insufficient data.")
    # グラフ保存用ディレクトリ
    outdir = os.path.join('results', 'stfmr', sample_name, sample_num, 'fitting')
    os.makedirs(outdir, exist_ok=True)
    # 膜厚情報をresultsから取得
    thickness_info = ''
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
    # Figureとサブプロット作成
    fig = plt.figure(figsize=(12, 6))
    ax_neg = fig.add_subplot(1, 2, 1)
    ax_pos = fig.add_subplot(1, 2, 2)
    # 負磁場側
    neg = fit_results['negative_fit']
    mask_neg = H < 0
    if neg is not None and np.any(mask_neg):
        ax_neg.scatter(H[mask_neg], V[mask_neg], label='Raw Data', color='black', s=20)
        h_fit = np.linspace(H[mask_neg].min(), H[mask_neg].max(), 400)
        lorentz = neg['w']**2 / ((h_fit - neg['hr'])**2 + neg['w']**2)
        disp = neg['w'] * (h_fit - neg['hr']) / ((h_fit - neg['hr'])**2 + neg['w']**2)
        v_fit = neg['V_sym'] * lorentz + neg['V_asym'] * disp + neg['c'] * h_fit + neg['d']
        ax_neg.plot(h_fit, v_fit, color='blue', label='Negative Fit')
        ax_neg.plot(h_fit, neg['V_sym'] * lorentz + neg['d'], '--', color='red', label='Neg Sym (Lorentz)')
        ax_neg.plot(h_fit, neg['V_asym'] * disp + neg['d'], '--', color='green', label='Neg Asym (Disp)')
    ax_neg.set_title('Negative Field Region')
    ax_neg.set_xlabel('Magnetic Field H (T)')
    ax_neg.set_ylabel('Voltage V (V)')
    ax_neg.legend()
    # 正磁場側
    pos = fit_results['positive_fit']
    mask_pos = H > 0
    if pos is not None and np.any(mask_pos):
        ax_pos.scatter(H[mask_pos], V[mask_pos], label='Raw Data', color='black', s=20)
        h_fit = np.linspace(H[mask_pos].min(), H[mask_pos].max(), 400)
        lorentz = pos['w']**2 / ((h_fit - pos['hr'])**2 + pos['w']**2)
        disp = pos['w'] * (h_fit - pos['hr']) / ((h_fit - pos['hr'])**2 + pos['w']**2)
        v_fit = pos['V_sym'] * lorentz + pos['V_asym'] * disp + pos['c'] * h_fit + pos['d']
        ax_pos.plot(h_fit, v_fit, color='orange', label='Positive Fit')
        ax_pos.plot(h_fit, pos['V_sym'] * lorentz + pos['d'], '--', color='magenta', label='Pos Sym (Lorentz)')
        ax_pos.plot(h_fit, pos['V_asym'] * disp + pos['d'], '--', color='cyan', label='Pos Asym (Disp)')
    ax_pos.set_title('Positive Field Region')
    ax_pos.set_xlabel('Magnetic Field H (T)')
    ax_pos.set_ylabel('Voltage V (V)')
    ax_pos.legend()
    # --- グラフの横軸表示領域を拡大 ---
    # Negative field axis margin
    if np.any(mask_neg):
        x_neg = H[mask_neg]
        x_min, x_max = x_neg.min(), x_neg.max()
        dx = (x_max - x_min) * 0.1
        ax_neg.set_xlim(x_min - dx, x_max + dx)
    # Positive field axis margin
    if np.any(mask_pos):
        x_pos = H[mask_pos]
        x_min2, x_max2 = x_pos.min(), x_pos.max()
        dx2 = (x_max2 - x_min2) * 0.1
        ax_pos.set_xlim(x_min2 - dx2, x_max2 + dx2)
    # ファイル名をタイトルに含める
    file_label = os.path.splitext(os.path.basename(fmr_file_path))[0]
    fig.suptitle(f'ST-FMR Spectrum Fitting\n{sample_name} {sample_num}  {thickness_info}')
    # タイトルにファイルラベルを追加
    fig.suptitle(f'ST-FMR Spectrum Fitting\n{sample_name}_{sample_num}  {freq} GHz   {thickness_info}')
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    outpath = os.path.join(outdir, f"{sample_num}_data_{freq}GHz_fit.png")
    plt.savefig(outpath, dpi=300)
    plt.close()
    print(f"[SAVED] {outpath}")
    # フィット結果をCSVとして保存
    fit_result_dict = {}
    for region in ['negative_fit', 'positive_fit']:
        if fit_results[region] is not None:
            for k, v in fit_results[region].items():
                fit_result_dict[f"{region}_{k}"] = v
        else:
            fit_result_dict[f"{region}_fit"] = "Fit failed or insufficient data."
    fit_result_df = pd.DataFrame([fit_result_dict])
    csv_outpath = os.path.join(outdir, f"{sample_num}_{freq}GHz_stfmr_fitting.csv")
    fit_result_df.to_csv(csv_outpath, index=False)
    print(f"[SAVED] {csv_outpath}")

if __name__ == '__main__':
    # TARGET_SAMPLE_DIR内の有効なデータファイルを検索し、すべて解析対象とする
    data_dir = os.path.join(TARGET_SAMPLE_DIR, 'data')
    # 処理対象の日付を指定
    target_date = '2025-05-20'
    # 角度135degかつ指定日付のファイルのみを対象にする
    pattern = f"{target_date}*135deg*.csv"
    all_files = natsorted(glob.glob(os.path.join(data_dir, pattern)))
    valid_files = []
    for f in all_files:
        try:
            df_test = pd.read_csv(f, header=12, sep=',')
            if 'magnetic field(mT)' in df_test.columns and 'Vol(V)' in df_test.columns:
                valid_files.append(f)
            else:
                print(f"[SKIP] {f}: 必要なカラムがありません。スキップします。")
        except Exception as e:
            print(f"[SKIP] {f}: 読み込みエラー ({e})。スキップします。")
    if not valid_files:
        print(f"[ERROR] 有効なデータファイルが見つかりませんでした: {data_dir}")
        exit(1)
    print(f"--- Analyzing {len(valid_files)} spectra from {TARGET_SAMPLE_DIR} ---")
    for target_file in valid_files:
        print(f"\nAnalyzing: {target_file}")
        try:
            analyze_and_plot_single_spectrum(target_file)
        except FileNotFoundError:
            print(f"[ERROR] ファイルが見つかりません: {target_file}")
        except Exception as e:
            print(f"[ERROR] {target_file} の解析中にエラー: {e}")
