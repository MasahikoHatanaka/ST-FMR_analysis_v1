import numpy as np
from scipy.optimize import curve_fit

def _stfmr_model(h, hr, s, a, w, c, d):
    """
    ST-FMR lineshape model: 対称・反対称ローレンツ＋線形バックグラウンド
    V(h) = s*w^2/((h-hr)^2+w^2) + a*w*(h-hr)/((h-hr)^2+w^2) + c*h + d
    """
    lorentz = w**2 / ((h - hr)**2 + w**2)
    dispersion = w * (h - hr) / ((h - hr)**2 + w**2)
    return s * lorentz + a * dispersion + c * h + d

def fit_stfmr_lineshape(h_data, v_data, initial_params=None):
    """
    ST-FMRスペクトルを正負磁場で分割し、それぞれローレンツ型でフィッティング
    Args:
        h_data: 1次元np.ndarray, 磁場
        v_data: 1次元np.ndarray, 電圧
        initial_params (dict, optional): 初期値の辞書. Defaults to None.
            e.g. {'positive': {'hr': ..., 'V_sym': ...}, 'negative': ...}
    Returns:
        dict: {'negative_fit': {...}, 'positive_fit': {...}}
    """
    h_data = np.asarray(h_data)
    v_data = np.asarray(v_data)
    # 負磁場・正磁場で分割
    mask_neg = h_data < 0
    mask_pos = h_data > 0
    results = {}
    for label, mask in zip(['negative_fit', 'positive_fit'], [mask_neg, mask_pos]):
        h = h_data[mask]
        v = v_data[mask]
        if len(h) < 5:
            results[label] = None
            continue

        # --- 初期値と境界 ---
        use_external_initial_params = False
        if initial_params is not None:
            region_key = label.replace('_fit', '')  # 'negative_fit' -> 'negative'
            if region_key in initial_params and initial_params[region_key] is not None:
                use_external_initial_params = True
                p0_dict = initial_params[region_key]
                # パラメータの順序: hr, s(V_sym), a(V_asym), w, c, d
                para_ini = [p0_dict['hr'], p0_dict['V_sym'], p0_dict['V_asym'], p0_dict['w'], p0_dict['c'], p0_dict['d']]

        if not use_external_initial_params:
            # 従来の方法で初期値を推定
            hr0 = h[np.argmax(np.abs(v))]
            s0 = np.max(v) - np.min(v)
            a0 = 0.0
            w0 = (np.max(h) - np.min(h)) / 10
            c0 = 0.0
            d0 = np.mean(v)
            para_ini = [hr0, s0, a0, w0, c0, d0]

        para_bounds = ([np.min(h), -np.inf, -np.inf, 1e-6, -np.inf, -np.inf],
                       [np.max(h), np.inf, np.inf, np.max(h)-np.min(h), np.inf, np.inf])
        try:
            popt, pcov = curve_fit(_stfmr_model, h, v, p0=para_ini, bounds=para_bounds, maxfev=10000)
            hr, s, a, w, c, d = popt
            perr = np.sqrt(np.diag(pcov)) if pcov is not None and pcov.shape == (6,6) else [np.nan]*6
            hr_err, s_err, a_err, w_err, c_err, d_err = perr
            results[label] = {
                'hr': hr,
                'hr_err': hr_err,
                'V_sym': s,
                'V_sym_err': s_err,
                'V_asym': a,
                'V_asym_err': a_err,
                'w': w,
                'w_err': w_err,
                'c': c,
                'c_err': c_err,
                'd': d,
                'd_err': d_err
            }
        except Exception as e:
            results[label] = None
    return results

def _kittel_func(H_res, M_eff, H_a, gamma=28.0):
    """
    Kittelの式: f = (gamma/2pi) * sqrt((H_res + H_a) * (H_res + M_eff + H_a))
    H_res, M_eff, H_a: T単位
    gamma: GHz/T (デフォルト28.0)
    戻り値: f (GHz)
    """
    return gamma * np.sqrt((H_res + H_a) * (H_res + M_eff + H_a))

def fit_kittel(h_res_values, frequencies):
    """
    Kittelの式でf-Hresデータをフィットし、M_eff, H_aを推定
    Args:
        h_res_values: 共鳴磁場 (mT) のNumPy配列
        frequencies: 周波数 (GHz) のNumPy配列
    Returns:
        dict: {'M_eff': ..., 'M_eff_err': ..., 'H_a': ..., 'H_a_err': ...}
    """
    H_res_T = np.abs(np.asarray(h_res_values)) * 1e-3  # mT→T, 絶対値を取る
    f_GHz = np.asarray(frequencies)
    print('[fit_kittel] 入力 H_res_T:', H_res_T)
    print('[fit_kittel] 入力 f_GHz:', f_GHz)
    p0 = [1.0, 0.0]
    bounds = ([0, -np.inf], [10, 10])
    try:
        popt, pcov = curve_fit(_kittel_func, H_res_T, f_GHz, p0=p0, bounds=bounds)
        M_eff, H_a = popt
        perr = np.sqrt(np.diag(pcov)) if pcov is not None and pcov.shape == (2,2) else [np.nan]*2
        M_eff_err, H_a_err = perr
        return {'M_eff': M_eff, 'M_eff_err': M_eff_err, 'H_a': H_a, 'H_a_err': H_a_err}
    except Exception as e:
        return {'M_eff': None, 'M_eff_err': None, 'H_a': None, 'H_a_err': None, 'error': str(e)}

def _linear_func(x, m, c):
    """
    線形モデル: y = m*x + c
    """
    return m * x + c

def fit_linewidth(frequencies, linewidth_values):
    """
    線幅-周波数データを線形フィットし、傾きと切片を返す
    Args:
        frequencies: 周波数 (GHz) のNumPy配列
        linewidth_values: 線幅 ΔH (mT) のNumPy配列
    Returns:
        dict: {'slope': m, 'slope_err': ..., 'intercept': c, 'intercept_err': ...}
    """
    x = np.asarray(frequencies)
    y = np.asarray(linewidth_values)
    p0 = [1.0, 0.0]
    try:
        popt, pcov = curve_fit(_linear_func, x, y, p0=p0)
        m, c = popt
        perr = np.sqrt(np.diag(pcov)) if pcov is not None and pcov.shape == (2,2) else [np.nan]*2
        m_err, c_err = perr
        return {'slope': m, 'slope_err': m_err, 'intercept': c, 'intercept_err': c_err}
    except Exception as e:
        return {'slope': None, 'slope_err': None, 'intercept': None, 'intercept_err': None, 'error': str(e)}
