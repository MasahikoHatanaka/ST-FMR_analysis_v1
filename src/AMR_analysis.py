import os
import re
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
import matplotlib.pyplot as plt

def amr_fit_model(x, R0, dR, alpha, drift):
    """
    異方性磁気抵抗(AMR)のフィッティングモデル。
    R(θ) = R0 + dR * cos²( (π/180) * (θ + alpha) ) + drift * x
    """
    rad = np.deg2rad(x + alpha)
    return R0 + dR * (np.cos(rad))**2 + drift * x

def analyze_and_plot_amr(amr_file_path: str) -> dict:
    """
    AMRデータを読み込み、フィッティングとプロットを行い、結果を返す。

    Args:
        amr_file_path (str): AMRデータCSVファイルのフルパス。

    Returns:
        dict: フィットされたパラメータを格納した辞書。
    """
    # --- 1. ファイルパスから情報を抽出 ---
    # NOTE: パス構造が "data/<sample_name>/<sample_num>/..." であることを前提としています。
    # 異なる場合は、以下の正規表現を修正する必要があります。
    match = re.search(r"data[\\/](.*?)[\\/](\d+)[\\/]", amr_file_path)
    if not match:
        print(f"[ERROR] Could not extract sample_name and sample_num from path: {amr_file_path}")
        return None
        
    sample_name = match.group(1)
    sample_num = match.group(2)
    print(f"[INFO] Sample Name: {sample_name}, Sample Number: {sample_num}")
    
    # --- 2. データの読み込みと準備 ---
    # Debug and attempt to locate file
    abs_path = os.path.abspath(amr_file_path)
    # print(f"[DEBUG] cwd={os.getcwd()}, trying file: {abs_path}")
    if not os.path.exists(abs_path):
        # fallback: search for AMR*.csv in the same directory
        dir_path = os.path.dirname(abs_path)
        import glob
        files = glob.glob(os.path.join(dir_path, 'AMR*.csv'))
        # print(f"[DEBUG] files in {dir_path}: {files}")
        if files:
            abs_path = files[0]
            # print(f"[DEBUG] using found file: {abs_path}")
        else:
            print(f"[ERROR] AMR file not found: {amr_file_path}")
            return None
    # load CSV and extract columns
    try:
        df = pd.read_csv(abs_path, header=8)
        x_data = df['angle(deg)'].values
        y_data = df['R(ohm)'].values
    except KeyError:
        print(f"[ERROR] Required columns ('angle(deg)', 'R(ohm)') not found in {abs_path}")
        return None
    

    # --- 3. フィッティングの実行 ---
    try:
        # パラメータの初期値と境界を設定
        initial_params = [y_data.mean(), (y_data.max() - y_data.min()), 0, 0]
        bounds = ([np.inf, -np.inf, -180, -np.inf], [np.inf, np.inf, 180, np.inf])
        
        popt, pcov = curve_fit(amr_fit_model, x_data, y_data, p0=initial_params)
        
        perr = np.sqrt(np.diag(pcov))
        
        fit_results = {
            'R0': popt[0],
            'Delta_R': popt[1],
            'alpha_deg': popt[2],
            'drift': popt[3],
            'R0_err': perr[0],
            'Delta_R_err': perr[1],
            'alpha_deg_err': perr[2],
            'drift_err': perr[3],
        }
    except RuntimeError:
        print(f"[ERROR] AMR curve_fit failed for {amr_file_path}")
        return None

    # --- 4. グラフの作成と保存 ---
    # 保存先ディレクトリの準備
    output_dir = os.path.join('results', 'AMR', sample_name, sample_num)
    os.makedirs(output_dir, exist_ok=True)
    
    # プロット
    plt.figure(figsize=(8, 6))
    plt.scatter(x_data, y_data, label='Raw Data', facecolors='none', edgecolors='b')
    
    x_fit = np.linspace(min(x_data), max(x_data), 200)
    y_fit = amr_fit_model(x_fit, *popt)
    
    label_text = (f"Fit Results:\n"
                  f"$R_0$ = {fit_results['R0']:.2f} $\\Omega$\n"
                  f"$\\Delta R$ = {fit_results['Delta_R']:.2f} $\\Omega$\n"
                  f"$\\alpha$ = {fit_results['alpha_deg']:.2f}$^\\circ$")
                  
    plt.plot(x_fit, y_fit, 'r-', label=label_text)
    
    # load thickness from summary CSV and include in title
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
    summary_csv = os.path.join(project_root, 'results', f'results_{sample_name}.csv')
    title = f'AMR Analysis for {sample_name} {sample_num}'
    if os.path.exists(summary_csv):
        df_sum = pd.read_csv(summary_csv)
        if 't_Co' in df_sum.columns:
            try:
                num_int = int(sample_num)
                row = df_sum[df_sum['sample_num'] == num_int]
                if not row.empty:
                    th = row['t_Co'].iat[0]
                    title += f', t_Co={th:.2f} nm'
            except Exception as warn:
                print(f"[WARNING] Cannot load t_Co for sample {sample_name} {sample_num}: {warn}")
    plt.title(title)
    
    plt.xlabel('Angle (deg)')
    plt.ylabel('Resistance (ohm)')
    plt.legend()
    plt.grid(True)
    
    # ファイルに保存
    output_path = os.path.join(output_dir, f'AMR_fit_{sample_name}_{sample_num}.png')
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close() # メモリ解放のためプロットを閉じる
    print(f"[SAVED] AMR plot saved to {output_path}")

    # --- 5. 結果を返す ---
    return fit_results

if __name__ == '__main__':
    # このファイルを直接実行した際のテストコード
    # NOTE: 以下のパスは、ご自身の環境に合わせて修正してください。
    test_file_path = 'data/sample_Ti(10)_Pt(2)_Co(t)/01/data/AMR_2025-06-03_1_200.0mT.csv'
    
    results = analyze_and_plot_amr(test_file_path)
    
    if results:
        print("\n--- Fit Parameters ---")
        for key, val in results.items():
            print(f"{key}: {val}")