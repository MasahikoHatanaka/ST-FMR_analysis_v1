import os
import glob
import pandas as pd
from natsort import natsorted
from stfmr_analysis_first import analyze_and_plot_single_spectrum
from stfmr_analysis_second import analyze_freq_for_sample

# 親フォルダにあるサンプル名ディレクトリを指定（例：sample_Ti(10)_Pt(2)_Co(t)）
SAMPLE_NAME = 'sample_Pt(2)_Co(t)'  # 必要に応じて変更してください
BASE_DIR = os.path.join('data', SAMPLE_NAME)

if __name__ == '__main__':
    # 各サンプル番号ディレクトリを取得（01, 02, ...）
    sample_dirs = natsorted(glob.glob(os.path.join(BASE_DIR, '*/')))
    if not sample_dirs:
        print(f"[ERROR] サンプル番号ディレクトリが見つかりません: {BASE_DIR}")
        exit(1)

    for sample_dir in sample_dirs:
        sample_num = os.path.basename(os.path.normpath(sample_dir))
        print(f"\n=== Processing Sample {SAMPLE_NAME} {sample_num} ===")
        data_dir = os.path.join(sample_dir, 'data')
        # dataフォルダ内のCSVファイルを取得
        files = natsorted(glob.glob(os.path.join(data_dir, '*.csv')))
        if not files:
            print(f"[WARNING] データファイルがありません: {data_dir}")
            continue

        # Step 1: Single-spectrum fitting
        for f in files:
            print(f"\n--- Analyzing (spectrum): {f} ---")
            try:
                analyze_and_plot_single_spectrum(f)
            except ValueError as e:
                print(f"[SKIP] {f}: {e}")
            except Exception as e:
                print(f"[ERROR] {f} の解析中にエラー: {e}")

        # Step 2: Frequency dependence analysis for this sample
        print(f"\n--- Running frequency-dependence analysis for sample {sample_num} ---")
        try:
            analyze_freq_for_sample(sample_dir)
        except Exception as e:
            print(f"[ERROR] Frequency analysis failed for {sample_num}: {e}")
