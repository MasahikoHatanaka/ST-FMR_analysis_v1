import yaml
import os
import csv
from typing import List, Union, Dict
from src.data_loader import parse_layer_structure


def load_setting(yaml_path: str = 'setting.yml') -> dict:
    """
    Load experiment settings from YAML file.
    """
    # setting.ymlの絶対パスを取得
    if not os.path.isabs(yaml_path):
        yaml_path = os.path.join(os.path.dirname(__file__), yaml_path)
    with open(yaml_path, encoding='utf-8') as f:
        return yaml.safe_load(f)


def calc_variable_thickness(sample_number: Union[int, float], setting: dict, deltat: float = 0.0) -> float:
    """
    傾斜膜厚の計算（元のcalc_thicknessをリネーム）
    """
    sput = setting['sputtering']
    rate = sput['sputtering_rate']
    dist_bar = sput['distance_between_bars']
    v = sput['speed_shutter']
    time = sput['sputtering_time']
    num_bar = sput['number_of_bars']
    x_bar_max = sput['right_end_bar_position']
    x_sub = sput['substrate_size']

    slope = rate * dist_bar / v
    intercept = rate * time - slope * num_bar - rate * (x_sub - x_bar_max) / v
    thickness = sample_number * slope + intercept + deltat
    return thickness


def calc_all_thicknesses(sample_number: int, sample_folder: str, setting: dict) -> Dict[str, float]:
    """
    すべての層の膜厚を計算
    """
    # 積層構造を解析
    layer_structure = parse_layer_structure(sample_folder)
    thicknesses = {}

    # 各層の膜厚を決定
    for layer_name, thickness_value in layer_structure.items():
        if isinstance(thickness_value, str) and thickness_value == 't':
            # 可変膜厚層の場合は計算
            thicknesses[layer_name] = calc_variable_thickness(sample_number, setting)
        else:
            # 固定膜厚層はそのままコピー
            thicknesses[layer_name] = float(thickness_value)

    return thicknesses


def get_sample_numbers_grouped(data_dir: str):
    """
    Return a dict: {sample_xx: [番号, ...], ...} for all sample_〇〇フォルダごとにサブフォルダ番号リスト
    """
    data_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', data_dir))
    if not os.path.isdir(data_dir):
        raise FileNotFoundError(f"data_dir not found: {data_dir}")
    sample_folders = [f for f in os.listdir(data_dir) if f.startswith('sample_') and os.path.isdir(os.path.join(data_dir, f))]
    grouped = {}
    for sample_folder in sample_folders:
        sample_path = os.path.join(data_dir, sample_folder)
        numbers = []
        for sub in os.listdir(sample_path):
            if os.path.isdir(os.path.join(sample_path, sub)):
                try:
                    numbers.append(int(sub))
                except ValueError:
                    continue
        if numbers:
            grouped[sample_folder] = sorted(numbers)
    return grouped


def main():
    # src/setting/setting_〇〇.ymlをサンプルごとに使う
    setting_dir = os.path.join(os.path.dirname(__file__), 'setting')
    results_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'results', 'thickness'))
    os.makedirs(results_dir, exist_ok=True)
    grouped = get_sample_numbers_grouped(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'data')))

    for sample_folder, numbers in grouped.items():
        sample_name = sample_folder.replace('sample_', '')
        setting_path = os.path.join(setting_dir, f'setting_{sample_name}.yml')
        if not os.path.isfile(setting_path):
            print(f'Warning: {setting_path} not found. Skipped.')
            continue

        setting = load_setting(setting_path)
        rows = []

        # ヘッダーの準備（最初のサンプルから層構造を取得）
        first_sample_thicknesses = calc_all_thicknesses(numbers[0], sample_folder, setting)
        headers = ['SampleNumber'] + list(first_sample_thicknesses.keys())

        # 各サンプルの膜厚を計算
        for num in numbers:
            thicknesses = calc_all_thicknesses(num, sample_folder, setting)
            row = [num] + [thicknesses[key] for key in headers[1:]]
            rows.append(row)

            # コンソールに出力
            print(f'Sample {num} thicknesses:')
            for key, value in thicknesses.items():
                print(f'  {key}: {value:.4f} nm')
            print()

        # CSVに保存
        csv_path = os.path.join(results_dir, f'thickness_{sample_name}.csv')
        with open(csv_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(headers)
            writer.writerows(rows)
        print(f'Saved: {csv_path}')


if __name__ == '__main__':
    main()
