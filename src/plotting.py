import os
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.font_manager import FontProperties
import numpy as np  # for I_RF calculation

def create_summary_plots(csv_path: str, output_dir: str):
    """
    解析結果CSVから主要パラメータの膜厚依存性サマリーグラフを作成
    Args:
        csv_path: 入力CSVファイルパス
        output_dir: グラフ保存先ディレクトリ
    """
    # 日本語フォント指定（Windows向け）
    plt.rcParams['font.family'] = 'Yu Gothic'
    plt.rcParams['axes.unicode_minus'] = False
    jp_font = FontProperties(fname=font_manager.findfont('Yu Gothic'))
    # CSV読み込み
    df = pd.read_csv(csv_path)
    # calculate I_RF for fixed power 20 mW
    FIXED_POWER_MW = 20
    if 'k' in df.columns:
        df['I_RF'] = df['k'] * np.sqrt(FIXED_POWER_MW)
        # propagate k error to I_RF error
        if 'k_err' in df.columns:
            df['I_RF_err'] = df['k_err'] * np.sqrt(FIXED_POWER_MW)

    # 可変膜厚カラムの自動特定
    t_cols = [col for col in df.columns if col.startswith('t_') and df[col].nunique() > 1]
    if not t_cols:
        print("可変膜厚カラムが見つかりません。t_で始まり値が複数あるカラムが必要です。")
        return
    t_col = t_cols[0]
    # プロット対象パラメータ（左: k, a_dc, b_rf, I_RF / 右: Delta_R, R0）
    left_params = [
        ('k', 'k (A/W^0.5)', 'k_err'),
        ('a_dc', 'a_dc (Ω/A²)', 'a_dc_err'),
        ('b_rf', 'b_rf (Ω/mW)', 'b_rf_err'),
        ('I_RF', 'I_RF (A)', 'I_RF_err')
    ]
    right_params = [
        ('Delta_R', 'ΔR (Ω)'),
        ('R0', 'R₀ (Ω)')
    ]
    # サンプル種別名の取得
    sample_name = os.path.splitext(os.path.basename(csv_path))[0].replace('results_', '')
    # 2x4サブプロット作成（I_RF追加分）
    n_left = len(left_params)
    fig, axes = plt.subplots(2, n_left, figsize=(4 * n_left, 8), sharex=True)
    axes = axes.flatten()
    # 上段（0〜len(left_params)-1）: JH関連（青）
    for i, (param, ylabel, err_col) in enumerate(left_params):
        ax = axes[i]
        if param in df.columns:
            if err_col and err_col in df.columns:
                ax.errorbar(df[t_col], df[param], yerr=df[err_col], fmt='o', color='C0', capsize=3)  # 青
            else:
                ax.scatter(df[t_col], df[param], color='C0', s=40)
        else:
            ax.text(0.5, 0.5, f'{param} データなし', ha='center', va='center', transform=ax.transAxes, fontproperties=jp_font)
        ax.set_ylabel(ylabel, fontproperties=jp_font)
        ax.set_xlabel(f'{t_col} (nm)', fontproperties=jp_font)
        ax.grid(True, ls='--', alpha=0.5)
    # 上段にもx軸目盛ラベルを表示
    for ax in axes[:n_left]:
        ax.tick_params(axis='x', labelbottom=True)
    # 下段（3,4）: AMR関連（赤）
    amr_colors = ['C3', 'C3']  # 赤色
    # 下段は左から start=n_left
    for idx_r, (param, ylabel) in enumerate(right_params):
        i = n_left + idx_r
        ax = axes[i]
        color = amr_colors[idx_r]
        if param in df.columns:
            ax.scatter(df[t_col], df[param], color=color, s=40)
        else:
            ax.text(0.5, 0.5, f'{param} データなし', ha='center', va='center', transform=ax.transAxes, fontproperties=jp_font)
        ax.set_ylabel(ylabel, fontproperties=jp_font)
        ax.set_xlabel(f'{t_col} (nm)', fontproperties=jp_font)
        ax.grid(True, ls='--', alpha=0.5)
    # 残りのサブプロットは非表示
    for ax in axes[n_left + len(right_params):]:
        ax.axis('off')
    fig.suptitle(f'{sample_name} 主要パラメータの膜厚依存性', fontsize=14, fontproperties=jp_font)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    # 保存
    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, f'summary_plot_{sample_name}.png')
    plt.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f'グラフを保存しました: {out_path}')
