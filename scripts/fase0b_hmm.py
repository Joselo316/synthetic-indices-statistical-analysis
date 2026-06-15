import os, re
import pandas as pd
import numpy as np
from hmmlearn import hmm
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

# ── parser y carga ───────────────────────────────────────────────────────────
def parse_filename(filename):
    name = filename.replace('.csv', '')
    m = re.match(r'^(.+?)\s+(\d+)([A-Z]\d*[A-Z]?[\d]*)$', name)
    if m:
        symbol = m.group(1) + ' ' + m.group(2)
        timeframe = m.group(3)
    else:
        symbol = name
        timeframe = 'UNKNOWN'
    return symbol, timeframe

def load_csv(filepath):
    df = pd.read_csv(filepath, encoding='utf-16-le', header=None,
                     names=['datetime','open','high','low','close','vol','spread'])
    df['datetime'] = pd.to_datetime(df['datetime'], format='%Y.%m.%d %H:%M')
    return df.set_index('datetime')[['open','high','low','close']]

# ── features para HMM ────────────────────────────────────────────────────────
def build_features(df, window=20):
    """
    Features sobre volatilidad (no sobre precio/dirección):
    - vol_roll: volatilidad rodante (std de retornos)
    - vol_abs:  retorno absoluto (proxy de volatilidad instantánea)
    - vol_range: high-low normalizado (volatilidad intravela)
    - vol_accel: cambio en volatilidad rodante (segunda derivada)
    """
    returns = df['close'].pct_change()
    features = pd.DataFrame(index=df.index)
    features['vol_roll']  = returns.rolling(window).std()
    features['vol_abs']   = returns.abs()
    features['vol_range'] = (df['high'] - df['low']) / df['close']
    features['vol_accel'] = features['vol_roll'].diff()
    features = features.dropna()
    return features

# ── selección del número óptimo de estados ───────────────────────────────────
def select_n_states(features_scaled, max_states=5, n_iter=200):
    """
    Prueba HMM con 2 a max_states estados.
    Criterio: BIC (menor = mejor, penaliza complejidad)
    Retorna: n_states óptimo, scores BIC por estado
    """
    n_samples = len(features_scaled)
    n_features = features_scaled.shape[1]
    bic_scores = {}

    for n in range(2, max_states + 1):
        try:
            model = hmm.GaussianHMM(
                n_components=n,
                covariance_type='full',
                n_iter=n_iter,
                random_state=42,
                tol=1e-4
            )
            model.fit(features_scaled)
            log_likelihood = model.score(features_scaled)
            # BIC = -2*logL + k*log(n)
            # k = parámetros: transmat (n²-n) + means (n*f) + covars (n*f*f) + startprob (n-1)
            k = n * (n - 1) + n * n_features + n * n_features * n_features + (n - 1)
            bic = -2 * log_likelihood * n_samples + k * np.log(n_samples)
            bic_scores[n] = bic
        except Exception as e:
            bic_scores[n] = np.nan

    valid = {k: v for k, v in bic_scores.items() if not np.isnan(v)}
    best_n = min(valid, key=valid.get) if valid else 2
    return best_n, bic_scores

# ── ajuste del HMM final ─────────────────────────────────────────────────────
def fit_hmm(features_scaled, n_states, n_iter=500):
    model = hmm.GaussianHMM(
        n_components=n_states,
        covariance_type='full',
        n_iter=n_iter,
        random_state=42,
        tol=1e-6
    )
    model.fit(features_scaled)
    return model

# ── caracterización de estados ───────────────────────────────────────────────
def characterize_states(model, features, features_scaled, scaler):
    """
    Para cada estado:
    - volatilidad media (en escala original)
    - % tiempo en ese estado
    - duración media de permanencia
    - etiqueta: LOW / MEDIUM / HIGH volatility
    """
    states = model.predict(features_scaled)
    n_states = model.n_components

    state_info = []
    for s in range(n_states):
        mask = states == s
        vol_mean = features['vol_roll'][mask].mean()
        vol_std  = features['vol_roll'][mask].std()
        pct_time = mask.mean()

        # duración media de rachas en este estado
        in_state = mask.astype(int)
        changes  = np.diff(np.concatenate([[0], in_state, [0]]))
        starts   = np.where(changes == 1)[0]
        ends     = np.where(changes == -1)[0]
        durations = ends - starts if len(starts) > 0 else [0]
        mean_dur = np.mean(durations)

        state_info.append({
            'state': s,
            'vol_mean': vol_mean,
            'vol_std': vol_std,
            'pct_time': pct_time,
            'mean_duration_bars': mean_dur
        })

    # ordenar por volatilidad para etiquetar
    state_info_sorted = sorted(state_info, key=lambda x: x['vol_mean'])
    labels = ['LOW', 'MEDIUM', 'HIGH'] if n_states == 3 else \
             ['LOW', 'HIGH'] if n_states == 2 else \
             [f'VOL_{i}' for i in range(n_states)]

    for i, s in enumerate(state_info_sorted):
        s['label'] = labels[i] if i < len(labels) else f'VOL_{i}'

    # reordenar a índice original
    label_map = {s['state']: s['label'] for s in state_info_sorted}
    state_info = sorted(state_info, key=lambda x: x['state'])
    for s in state_info:
        s['label'] = label_map[s['state']]

    return state_info, states, label_map

# ── matriz de transición ─────────────────────────────────────────────────────
def transition_analysis(model, label_map):
    """
    Analiza la matriz de transición:
    - diagonal alta = estados muy persistentes
    - probabilidad de pasar de LOW a HIGH directamente
    """
    trans = model.transmat_
    n = model.n_components
    result = {}
    for i in range(n):
        for j in range(n):
            from_label = label_map[i]
            to_label   = label_map[j]
            result[f'P({from_label}->{to_label})'] = round(float(trans[i, j]), 4)
    return result, trans

# ── análisis por archivo ──────────────────────────────────────────────────────
def analyze_symbol(filepath, max_states=4):
    df       = load_csv(filepath)
    features = build_features(df)

    scaler          = StandardScaler()
    features_scaled = scaler.fit_transform(features)

    # selección de estados óptimos
    best_n, bic_scores = select_n_states(features_scaled, max_states=max_states)

    # ajuste final
    model = fit_hmm(features_scaled, best_n)
    log_likelihood = model.score(features_scaled)

    # caracterización
    state_info, states, label_map = characterize_states(model, features, features_scaled, scaler)

    # transiciones
    trans_probs, trans_matrix = transition_analysis(model, label_map)

    # estado más reciente (últimas 10 barras)
    recent_states  = states[-10:]
    current_state  = states[-1]
    current_label  = label_map[current_state]
    current_probs  = model.predict_proba(features_scaled[-1:])

    res = {
        'n_obs':          len(df),
        'n_states_opt':   best_n,
        'log_likelihood': log_likelihood,
        'current_state':  current_label,
        'current_prob':   round(float(current_probs[0][current_state]), 4),
        'bic_2states':    bic_scores.get(2, np.nan),
        'bic_3states':    bic_scores.get(3, np.nan),
        'bic_4states':    bic_scores.get(4, np.nan),
    }

    # info de cada estado
    for s in state_info:
        lbl = s['label']
        res[f'state_{lbl}_vol_mean']    = round(s['vol_mean'], 6)
        res[f'state_{lbl}_pct_time']    = round(s['pct_time'], 4)
        res[f'state_{lbl}_mean_dur_bars'] = round(s['mean_duration_bars'], 2)

    # probabilidades de transición
    res.update(trans_probs)

    # guardar secuencia de estados
    state_series = pd.Series(
        [label_map[s] for s in states],
        index=features.index,
        name='hmm_state'
    )

    return res, state_series

# ── main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    # Instrumentos prioritarios según Bloques A+B+C
    PRIORITY_FILES = [
        'TrendX 1800M5.csv',
        'TrendX 1800M15.csv',
        'TrendX 1800M30.csv',
        'TrendX 1800H1.csv',
        'TrendX 1200M5.csv',
        'TrendX 1200M15.csv',
        'SwitchX 1800M5.csv',
        'SwitchX 1800M15.csv',
        'SwitchX 1200M5.csv',
        'PainX 800H1.csv',
        'PainX 800M15.csv',
    ]

    data_dir       = "./data"
    result_dir     = "./results"
    states_dir     = "./results/hmm_states"
    os.makedirs(result_dir, exist_ok=True)
    os.makedirs(states_dir, exist_ok=True)

    # verificar archivos disponibles
    available = os.listdir(data_dir)
    files = [f for f in PRIORITY_FILES if f in available]
    if not files:
        print("No se encontraron archivos prioritarios. Corriendo todos los disponibles.")
        files = [f for f in available if f.endswith('.csv')]

    print(f"Archivos a procesar: {len(files)}")
    print(f"Instrumentos: {files}\n")

    rows = []
    for i, f in enumerate(files, 1):
        print(f"[{i:02d}/{len(files)}] {f} ...", end=' ', flush=True)
        try:
            symbol, tf = parse_filename(f)
            res, state_series = analyze_symbol(
                os.path.join(data_dir, f),
                max_states=4
            )
            res['symbol']    = symbol
            res['timeframe'] = tf
            rows.append(res)

            # guardar serie de estados
            state_out = f.replace('.csv', '_hmm_states.csv')
            state_series.to_csv(os.path.join(states_dir, state_out))

            n_opt   = res['n_states_opt']
            current = res['current_state']
            prob    = res['current_prob']
            print(f"OK | n_states={n_opt} | current={current} ({prob:.0%})")

        except Exception as e:
            print(f"ERROR: {e}")

    out = pd.DataFrame(rows)

    # columnas base primero
    base_cols = ['symbol','timeframe','n_obs','n_states_opt',
                 'log_likelihood','current_state','current_prob',
                 'bic_2states','bic_3states','bic_4states']
    other_cols = [c for c in out.columns if c not in base_cols]
    out = out[base_cols + other_cols]

    out_path = os.path.join(result_dir, 'fase0b_hmm.csv')
    out.to_csv(out_path, index=False)

    print(f"\n{'='*60}")
    print(f"Resultados guardados en {out_path}")
    print(f"Series de estados guardadas en {states_dir}/")

    print(f"\n── Número óptimo de estados por instrumento ──")
    print(out[['symbol','timeframe','n_states_opt','current_state',
               'current_prob']].to_string(index=False))

    print(f"\n── Duración media de regímenes (barras) ──")
    dur_cols = ['symbol','timeframe'] + [c for c in out.columns if 'mean_dur' in c]
    print(out[[c for c in dur_cols if c in out.columns]].to_string(index=False))

    print(f"\n── Probabilidades de transición clave ──")
    trans_cols = ['symbol','timeframe'] + [c for c in out.columns if 'P(' in c]
    print(out[[c for c in trans_cols if c in out.columns]].to_string(index=False))