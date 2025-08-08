import os
import glob
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from natsort import natsorted

# サンプル種別名を設定
SAMPLE_NAME = 'sample_Pt(2)_Co(t)'

if __name__ == '__main__':
    # freq_depディレクトリを持つサンプル番号フォルダを取得
    base_dir = os.path.join('results', 'stfmr', SAMPLE_NAME)
    pattern = os.path.join(base_dir, '*/freq_dep/')
    sample_freq_dirs = natsorted(glob.glob(pattern))
    if not sample_freq_dirs:
        print(f"[ERROR] freq_depディレクトリが見つかりません: {pattern}")
        exit(1)

    n_samples = len(sample_freq_dirs)
    # グリッド配置: 5列で行数を計算
    cols = 5
    rows = (n_samples + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(cols * 6, rows * 5))
    axes = axes.flatten() if isinstance(axes, (list, np.ndarray)) else [axes]

    for ax, freq_dir in zip(axes, sample_freq_dirs):
        # sample_numを取得
        sample_num = os.path.basename(os.path.dirname(os.path.normpath(freq_dir)))
        # 既存PNGを読み込み
        img_name = f'freq_dependence_{SAMPLE_NAME}_{sample_num}.png'
        img_path = os.path.join(freq_dir, img_name)
        if os.path.exists(img_path):
            img = mpimg.imread(img_path)
            ax.imshow(img)
            ax.set_title(f'Sample {sample_num}')
        else:
            ax.set_title(f'Sample {sample_num} (no image)')
        ax.axis('off')

    # 余分な軸を非表示
    for ax in axes[n_samples:]:
        ax.axis('off')

    plt.suptitle(f'Frequency Dependence Summary: {SAMPLE_NAME}', fontsize=16)
    plt.tight_layout(rect=[0, 0, 1, 0.96])

    # 保存
    out_path = os.path.join('results', 'stfmr', f'freq_dependence_summary_{SAMPLE_NAME}.png')
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"[SAVED] {out_path}")

    # --- AMRフィット結果の集約 ---
    # AMR用の画像パスを検索
    amr_pattern = os.path.join('results', 'AMR', SAMPLE_NAME, '*', f'AMR_fit_{SAMPLE_NAME}_*.png')
    amr_imgs = natsorted(glob.glob(amr_pattern))
    if amr_imgs:
        n_amr = len(amr_imgs)
        cols_amr = 5
        rows_amr = (n_amr + cols_amr - 1) // cols_amr
        fig2, axes2 = plt.subplots(rows_amr, cols_amr, figsize=(cols_amr * 4, rows_amr * 3))
        axes2 = axes2.flatten() if hasattr(axes2, 'flatten') else [axes2]
        for ax, img_path in zip(axes2, amr_imgs):
            img = mpimg.imread(img_path)
            ax.imshow(img)
            sample_num = os.path.basename(os.path.dirname(img_path))
            ax.set_title(f'{sample_num}')
            ax.axis('off')
        # hide extras
        for ax in axes2[n_amr:]:
            ax.axis('off')
        plt.suptitle(f'AMR Fit Summary: {SAMPLE_NAME}')
        plt.tight_layout(rect=[0, 0, 1, 0.96])
        # 保存先ディレクトリを作成
        out_dir = os.path.join('results', 'AMR')
        os.makedirs(out_dir, exist_ok=True)
        out_amr = os.path.join(out_dir, f'AMR_fit_summary_{SAMPLE_NAME}.png')
        fig2.savefig(out_amr, dpi=300)
        plt.close(fig2)
        print(f"[SAVED] {out_amr}")
    else:
        print(f"[WARNING] AMR fit images not found: {amr_pattern}")

    # --- JHフィット結果の集約 ---
    jh_pattern = os.path.join('results', 'JH', SAMPLE_NAME, f'JH_{SAMPLE_NAME}_*.png')
    jh_imgs = natsorted(glob.glob(jh_pattern))
    if jh_imgs:
        n_jh = len(jh_imgs)
        cols_jh = 4
        rows_jh = (n_jh + cols_jh - 1) // cols_jh
        fig3, axes3 = plt.subplots(rows_jh, cols_jh, figsize=(cols_jh * 6, rows_jh * 5))
        axes3 = axes3.flatten() if isinstance(axes3, (list, np.ndarray)) else [axes3]
        for ax, img_path in zip(axes3, jh_imgs):
            img = mpimg.imread(img_path)
            ax.imshow(img)
            sample_num = os.path.basename(os.path.dirname(img_path))
            ax.set_title(f'{sample_num}')
            ax.axis('off')
        # hide extras
        for ax in axes3[n_jh:]:
            ax.axis('off')
        plt.suptitle(f'Joule Heating Summary: {SAMPLE_NAME}', fontsize=16)
        plt.tight_layout(rect=[0, 0, 1, 0.96])
        # 保存先ディレクトリを作成
        out_dir_jh = os.path.join('results', 'JH')
        os.makedirs(out_dir_jh, exist_ok=True)
        out_jh = os.path.join(out_dir_jh, f'JH_fit_summary_{SAMPLE_NAME}.png')
        fig3.savefig(out_jh, dpi=300)
        plt.close(fig3)
        print(f"[SAVED] {out_jh}")
    else:
        print(f"[WARNING] JH images not found: {jh_pattern}")

    # --- xi_FMRプロット結果の集約 ---
    xi_pattern = os.path.join('results', 'stfmr', SAMPLE_NAME, '*', 'freq_dep', 'xi_FMR_vs_frequency.png')
    xi_imgs = natsorted(glob.glob(xi_pattern))
    if xi_imgs:
        n_xi = len(xi_imgs)
        cols_xi = 5
        rows_xi = (n_xi + cols_xi - 1) // cols_xi
        fig_xi, axes_xi = plt.subplots(rows_xi, cols_xi, figsize=(cols_xi * 6, rows_xi * 5))
        axes_xi = axes_xi.flatten() if hasattr(axes_xi, 'flatten') else [axes_xi]
        for ax, img_path in zip(axes_xi, xi_imgs):
            img = mpimg.imread(img_path)
            ax.imshow(img)
            sample_num = os.path.basename(os.path.dirname(os.path.dirname(img_path)))
            ax.set_title(f'{sample_num}')
            ax.axis('off')
        for ax in axes_xi[n_xi:]:
            ax.axis('off')
        plt.suptitle(f'ξ_FMR Summary: {SAMPLE_NAME}', fontsize=16)
        plt.tight_layout(rect=[0, 0, 1, 0.96])
        out_xi = os.path.join('results', 'stfmr', f'xi_FMR_summary_{SAMPLE_NAME}.png')
        fig_xi.savefig(out_xi, dpi=300)
        plt.close(fig_xi)
        print(f"[SAVED] {out_xi}")
    else:
        print(f"[WARNING] xi_FMR images not found: {xi_pattern}")
