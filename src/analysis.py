import numpy as np

def calculate_alpha(slope):
    """
    線幅プロットの傾き(mT/GHz)からダンピング定数αを計算
    Args:
        slope: 線幅-周波数フィットの傾き (mT/GHz)
    Returns:
        alpha: 無次元ダンピング定数
    """
    gamma = 1.761e11  # rad/s/T
    # mT/GHz → T/Hz: 1 mT = 1e-3 T, 1 GHz = 1e9 Hz
    # a [mT/GHz] * 1e-3 / 1e9 = a * 1e-12 [T/Hz]
    alpha = slope * gamma / (2 * np.pi) * 1e-12
    return alpha
