import os
import pandas as pd
import glob
from natsort import natsorted

# --- 解析条件を指定 ---
TARGET_SAMPLE_NAME = 'sample_Pt(2)_Co(t)'
TARGET_FREQ_GHZ = 12.0
TARGET_ANGLE_DEG = 135 # この角度のデータは現在利用されていませんが、ヘッダー情報として使用します。

def get_sample_info(sample_name):
    """サンプル名からサンプル番号のリストと厚み情報を取得"""
    path = f'results/stfmr/thickness_summary_{sample_name}.csv'
    if not os.path.exists(path):
        print(f"[ERROR] Thickness summary file not found: {path}")
        return [], None
    df = pd.read_csv(path)
    sample_nums = df['sample_num'].astype(str).str.zfill(2).tolist()
    # sample_numをキーにしたthicknessの辞書を作成
    thickness_map = df.set_index('sample_num')['thickness_nm'].to_dict()
    return sample_nums, thickness_map

def read_mu0_ms_ks(sample_name):
    """飽和磁化と界面異方性を読み込む"""
    path = f'results/stfmr/mu0_ms_ks_{sample_name}.csv'
    if not os.path.exists(path):
        print(f"[WARNING] Ms/Ks file not found: {path}")
        return None
    return pd.read_csv(path)

def read_freq_dep_summary(sample_name, sample_num):
    """周波数依存性の集計結果を読み込む"""
    path = f'results/stfmr/{sample_name}/{sample_num}/freq_dep/freq_dependence_{sample_name}_{sample_num}_summary.csv'
    if not os.path.exists(path):
        print(f"[WARNING] Freq-dep summary not found for {sample_num}: {path}")
        return None
    return pd.read_csv(path)

def read_single_fit(sample_name, sample_num, freq_ghz):
    """個別スペクトルフィッティング結果を読み込む"""
    path = f'results/stfmr/{sample_name}/{sample_num}/fitting/{sample_num}_{freq_ghz:.1f}GHz_stfmr_fitting.csv'
    if not os.path.exists(path):
        print(f"[WARNING] Single fit file not found for {sample_num} at {freq_ghz}GHz: {path}")
        return None
    return pd.read_csv(path)

def read_xi_fmr(sample_name, sample_num, freq_ghz):
    """指定周波数のxi_FMRを読み込む"""
    path = f'results/stfmr/{sample_name}/{sample_num}/freq_dep/xi_FMR_vs_frequency.csv'
    if not os.path.exists(path):
        # Fallback to the other possible filename
        path = f'results/stfmr/{sample_name}/{sample_num}/freq_dep/xi_FMR_{sample_name}_{sample_num}.csv'
        if not os.path.exists(path):
            print(f"[WARNING] xi_FMR file not found for {sample_num}: tried two patterns.")
            return None
    df = pd.read_csv(path)
    # 指定周波数のデータのみを抽出
    df_freq = df[df['frequency_GHz'] == freq_ghz]
    if df_freq.empty:
        print(f"[WARNING] xi_FMR data not found for {sample_num} at {freq_ghz}GHz.")
        return None
    # frequency_GHz列以外のカラムを取得
    relevant_columns = [col for col in df_freq.columns if col != 'frequency_GHz']
    # 指定周波数の行から関連データを取得
    result_data = {}
    for col in relevant_columns:
        result_data[col] = df_freq[col].iloc[0]
    
    return pd.DataFrame([result_data])


if __name__ == '__main__':
    sample_nums, thickness_map = get_sample_info(TARGET_SAMPLE_NAME)
    if not sample_nums:
        exit()

    df_ms_ks = read_mu0_ms_ks(TARGET_SAMPLE_NAME)
    
    all_sample_data = []

    for sample_num in natsorted(sample_nums):
        print(f"--- Processing sample: {sample_num} ---")
        
        # 各データを読み込む
        df_freq_dep = read_freq_dep_summary(TARGET_SAMPLE_NAME, sample_num)
        df_single_fit = read_single_fit(TARGET_SAMPLE_NAME, sample_num, TARGET_FREQ_GHZ)
        df_xi_fmr = read_xi_fmr(TARGET_SAMPLE_NAME, sample_num, TARGET_FREQ_GHZ)

        # 1行のデータフレームにまとめる
        # sample_numとthicknessを最初に追加
        single_row_data = pd.DataFrame({'sample_num': [sample_num]})
        if thickness_map:
            single_row_data['thickness_nm'] = thickness_map.get(int(sample_num))

        # 読み込んだデータを結合
        if df_freq_dep is not None:
            single_row_data = pd.concat([single_row_data, df_freq_dep.add_prefix('freq_dep_')], axis=1)
        if df_single_fit is not None:
            single_row_data = pd.concat([single_row_data, df_single_fit.add_prefix(f'fit_{TARGET_FREQ_GHZ}GHz_')], axis=1)
        if df_xi_fmr is not None:
            # frequency_GHz列は不要なので削除
            df_xi_fmr = df_xi_fmr.drop(columns=['frequency_GHz'], errors='ignore')
            single_row_data = pd.concat([single_row_data, df_xi_fmr.add_prefix(f'xi_{TARGET_FREQ_GHZ}GHz_')], axis=1)
            
        all_sample_data.append(single_row_data)

    # 全サンプルのデータを結合
    if not all_sample_data:
        print("[ERROR] No data could be processed. Master file will not be created.")
        exit()
        
    master_df = pd.concat(all_sample_data, ignore_index=True)

    # --- ヘッダーを作成してファイルに書き込む ---
    output_path = f'results/stfmr/master_summary_{TARGET_SAMPLE_NAME}.csv'
    
    header_content = [
        f"# Master Summary File",
        f"# Sample Name: {TARGET_SAMPLE_NAME}",
        f"# Target Frequency (GHz): {TARGET_FREQ_GHZ}",
        f"# Target Angle (deg): {TARGET_ANGLE_DEG}",
        f"#"
    ]

    if df_ms_ks is not None:
        header_content.append(f"# --- Thickness-dependent parameters ---")
        for index, row in df_ms_ks.iterrows():
            header_content.append(f"# mu_0 M_s (T): {row.get('mu_0 M_s (T)', 'N/A')}")
            header_content.append(f"# K_s (mJ/m^2): {row.get('K_s (mJ/m^2)', 'N/A')}")
    else:
        header_content.append(f"# Ms and Ks data not found.")
    
    header_content.append("#")

    with open(output_path, 'w') as f:
        f.write("\n".join(header_content) + "\n")

    # データフレームをCSVとして追記
    master_df.to_csv(output_path, index=False, mode='a')

    print(f"\n[SUCCESS] Master summary file created at: {output_path}")
