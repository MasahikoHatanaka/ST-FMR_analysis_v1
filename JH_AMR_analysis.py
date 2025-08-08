import os
import glob
import yaml
import pandas as pd
from pprint import pprint
from natsort import natsorted

# srcモジュールのimport
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))
from data_loader import parse_layer_structure
from thickness_calc import calc_variable_thickness, load_setting
from jouleheating import calculate_rf_current_calibration, plot_jh_fitting
from src.AMR_analysis import analyze_and_plot_amr
from plotting import create_summary_plots

def main():
    data_root = os.path.join(os.path.dirname(__file__), 'data')
    setting_root = os.path.join(os.path.dirname(__file__), 'src', 'setting')
    results_root = os.path.join(os.path.dirname(__file__), 'results')
    os.makedirs(results_root, exist_ok=True)

    # サンプル種別ディレクトリの検出
    sample_types = [d for d in glob.glob(os.path.join(data_root, 'sample_*')) if os.path.isdir(d)]
    for sample_type_dir in natsorted(sample_types):
        sample_type = os.path.basename(sample_type_dir)
        print(f"\n=== {sample_type} ===")
        # 設定ファイルの読み込み
        # YAMLファイル名に"sample_"を含む既存の命名規則に合わせる
        setting_path = os.path.join(setting_root, f'setting_{sample_type}.yml')
        if not os.path.isfile(setting_path):
            print(f"設定ファイルが見つかりません: {setting_path}")
            continue
        setting = load_setting(setting_path)

        # 代表サンプル番号（最初のサンプル）で較正係数kを計算
        # sample_num_dirs = [d for d in glob.glob(os.path.join(sample_type_dir, '*')) if os.path.isdir(d)]
        sample_num_dirs = [d for d in glob.glob(os.path.join(sample_type_dir, '*')) if os.path.isdir(d)]
        sample_num_dirs = natsorted(sample_num_dirs)
        if not sample_num_dirs:
            print(f"サンプル番号フォルダが見つかりません: {sample_type_dir}")
            continue
        # rep_sample_dir = sample_num_dirs[0]
        # rep_data_dir = os.path.join(rep_sample_dir, 'data')
        # try:
        #     dc_file = glob.glob(os.path.join(rep_data_dir, '*JHDC*.csv'))[0]
        #     rf_file = glob.glob(os.path.join(rep_data_dir, '*JHRF*.csv'))[0]
        #     # 周波数は12.0GHz固定（必要に応じて変更）
        #     k, k_params = calculate_rf_current_calibration(dc_file, rf_file, 12.0)
        # except Exception as e:
        #     print(f"較正係数kの計算に失敗: {e}")
        #     k = None
        #     k_params = {}

        results_list = []
        # サンプル番号ごとにループ
        for sample_dir in sample_num_dirs:
            sample_num = os.path.basename(sample_dir)
            data_dir = os.path.join(sample_dir, 'data')
            try:
                # 膜厚計算
                layer_dict = parse_layer_structure(sample_type)
                thicknesses = {}
                for layer, val in layer_dict.items():
                    if val == 't':
                        thicknesses[layer] = calc_variable_thickness(int(sample_num), setting)
                    else:
                        thicknesses[layer] = float(val)
                # AMR解析
                amr_file = glob.glob(os.path.join(data_dir, 'AMR*.csv'))
                if not amr_file:
                    raise FileNotFoundError('AMRデータが見つかりません')
                amr_result = analyze_and_plot_amr(amr_file[0])
                # 電流較正（サンプルごと）
                try:
                    dc_file = glob.glob(os.path.join(data_dir, '*JHDC*.csv'))[0]
                    rf_file = glob.glob(os.path.join(data_dir, '*JHRF*.csv'))[0]
                    calibration_results = calculate_rf_current_calibration(dc_file, rf_file, 12.0)
                    # Plot and save Joule heating fit curves
                    plot_jh_fitting(dc_file, rf_file, sample_type, sample_num, 12.0, results_root)
                except Exception as e:
                    print(f"サンプル {sample_num} の較正係数k計算エラー: {e}")
                    calibration_results = {}
                # (将来の拡張用) ここにST-FMR解析のロジックを追加
                # 結果の集約
                result = {
                    'sample_num': sample_num,
                    **thicknesses,
                    'Delta_R': amr_result.get('Delta_R'),
                    'R0': amr_result.get('R0'),
                }
                result.update(calibration_results)
                results_list.append(result)
            except Exception as e:
                print(f"サンプル {sample_num} の解析でエラー: {e}")
                continue
        # DataFrame化・保存
        if results_list:
            df = pd.DataFrame(results_list)
            out_csv = os.path.join(results_root, f'results_{sample_type}.csv')
            df.to_csv(out_csv, index=False)
            print(f"保存しました: {out_csv}")
            # --- ここにグラフ作成処理を追加 ---
            print(f"{sample_type} のサマリーグラフを作成中...")
            try:
                create_summary_plots(csv_path=out_csv, output_dir=results_root)
                print("グラフの保存が完了しました。")
            except Exception as e:
                print(f"グラフ作成中にエラーが発生しました: {e}")
        else:
            print(f"{sample_type} の有効なデータがありませんでした")

if __name__ == '__main__':
    main()
