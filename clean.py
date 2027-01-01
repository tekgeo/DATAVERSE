"""Reproducible cleaning pipeline for the Polimi Data Quality Challenge (flight airborne-time data).

    python clean.py train.csv cleaned_train.csv
"""
import sys, numpy as np, pandas as pd
def letters(s): return s.str.replace(r'[^A-Za-z]','',regex=True).str.upper()
def _one_edit(a,b):
    if a==b: return True
    if len(a)==len(b): return sum(x!=y for x,y in zip(a,b))==1
    if abs(len(a)-len(b))==1:
        s,l=(a,b) if len(a)<len(b) else (b,a)
        return any(l[:i]+l[i+1:]==s for i in range(len(l)))
    return False
def fix_code(v,valid):
    if pd.isna(v) or v in valid: return v
    c=[x for x in valid if _one_edit(v,x)]
    return c[0] if len(c)==1 else v
def hav(a,b,c,d):
    R=3958.8; a,b,c,d=map(np.radians,(a,b,c,d))
    x=np.sin((c-a)/2)**2+np.cos(a)*np.cos(c)*np.sin((d-b)/2)**2
    return 2*R*np.arcsin(np.sqrt(x))
ORIGINS={'EWR':(40.6925,-74.1687),'JFK':(40.6398,-73.7789),'LGA':(40.7769,-73.8740)}

PLACE_RM = (0, 99999)
RM_MIN, RM_MAX = 60, 5200   # route_miles outside this range are poisoned (placeholders 0/99999, tiny or ~10^4 outliers)
def valid_rm(x): return RM_MIN <= x <= RM_MAX
ARR_COLS = ['arrival_airport_name','arrival_latitude','arrival_longitude','arrival_elevation_ft',
            'arrival_utc_offset','arrival_dst_rule','arrival_timezone']
WX = ['dep_temperature_f','dep_dewpoint_f','dep_humidity_pct','dep_wind_direction_deg','dep_wind_speed_mph',
      'dep_wind_gust_mph','dep_precipitation_in','dep_pressure_mb','dep_visibility_mi']
AC = ['aircraft_build_year','aircraft_category','aircraft_maker','aircraft_model','engine_count','seat_capacity','engine_type']
KEY = ['flight_month','flight_day','airline_code','flight_number','planned_departure_hhmm','aircraft_registration']

def mode(s):
    s = s.dropna()
    return s.mode().iloc[0] if len(s) else np.nan

def step_codes(df):
    valid = set(df.arrival_airport[df.arrival_airport.str.fullmatch('[A-Z]{3}')])
    df['departure_airport'] = letters(df.departure_airport.dropna()).reindex(df.index).apply(lambda v: fix_code(v, set(ORIGINS)))
    arr = letters(df.arrival_airport.where(df.arrival_airport != 'Unknown'))
    df['arrival_airport'] = arr.apply(lambda v: fix_code(v, valid))
    return df, valid

def build_ref(df):
    c = df[df.arrival_airport.notna()]
    ref = pd.DataFrame(index=sorted(c.arrival_airport.unique()))
    nm = c.arrival_airport_name.where(c.arrival_airport_name != 'Unknown')
    nm = nm.str.replace(r'\s+', ' ', regex=True).str.strip()
    ref['arrival_airport_name'] = nm.groupby(c.arrival_airport).agg(mode)
    for col in ['arrival_latitude','arrival_longitude','arrival_elevation_ft','arrival_utc_offset']:
        v = c[col].where(c.arrival_latitude != 0)
        v = v.where(c.arrival_timezone != 'Unknown') if col == 'arrival_utc_offset' else v
        ref[col] = v.groupby(c.arrival_airport).agg(mode)
    for col in ['arrival_dst_rule','arrival_timezone']:
        ref[col] = c[col].where(c[col] != 'Unknown').groupby(c.arrival_airport).agg(mode)
    return ref

def pair_table(df):
    v = df[df.departure_airport.notna() & df.arrival_airport.notna() & df.route_miles.between(RM_MIN, RM_MAX)]
    return v.groupby(['departure_airport','arrival_airport']).route_miles.agg(mode)

def rm_expected(dep, arr, pt, ref):
    if (dep, arr) in pt.index: return pt[(dep, arr)]
    return np.nan

CAL = {}
def fit_origins(pt, ref):
    """fit the origin coordinates + earth radius so that great-circle distance reproduces route_miles"""
    from scipy.optimize import least_squares
    t = pt.reset_index().join(ref[['arrival_latitude','arrival_longitude']], on='arrival_airport')
    names = ['EWR','JFK','LGA']
    def pred(p):
        out = np.zeros(len(t))
        for k, o in enumerate(names):
            m = (t.departure_airport == o).values
            out[m] = hav(p[2*k], p[2*k+1], t.arrival_latitude[m].values, t.arrival_longitude[m].values) * p[6] / 3958.8
        return out
    x0 = [*ORIGINS['EWR'], *ORIGINS['JFK'], *ORIGINS['LGA'], 3958.8]
    p = least_squares(lambda p: pred(p) - t.route_miles.values, x0).x
    CAL['p'] = p; CAL['names'] = names

def hav_rm(dep, arr, ref):
    la, lo = ref.loc[arr, ['arrival_latitude','arrival_longitude']]
    p = CAL['p']; k = CAL['names'].index(dep)
    return hav(p[2*k], p[2*k+1], la, lo) * p[6] / 3958.8
TOL = 4.5

def recover_airports(df, ref, pt):
    """fill missing arrival (given dep + route_miles) and missing departure (given arrival + route_miles)"""
    prior_arr = df.groupby('departure_airport').arrival_airport.agg(lambda s: s.value_counts(normalize=True)).to_dict() if False else None
    flight_arr = df[df.arrival_airport.notna()].groupby(['airline_code','flight_number','departure_airport']).arrival_airport.agg(mode)
    flight_dep = df[df.departure_airport.notna()].groupby(['airline_code','flight_number','arrival_airport']).departure_airport.agg(mode)
    ptd = pt.reset_index().rename(columns={'route_miles':'rm'})
    fit_origins(pt, ref)
    arr_prior = df[df.arrival_airport.notna()].groupby('departure_airport').arrival_airport.agg(lambda s: s.value_counts().to_dict()).to_dict()
    # ---- arrival
    for i in df.index[df.arrival_airport.isna()]:
        r = df.loc[i]; dep = r.departure_airport
        cand = set(ref.index)
        if r.arrival_latitude != 0:  # coordinates survived
            m = ref[(ref.arrival_latitude.sub(r.arrival_latitude).abs() < 1e-3) & (ref.arrival_longitude.sub(r.arrival_longitude).abs() < 1e-3)]
            if len(m): cand &= set(m.index)
        if r.arrival_timezone != 'Unknown': cand &= set(ref.index[ref.arrival_timezone == r.arrival_timezone])
        if pd.notna(dep) and valid_rm(r.route_miles):
            exact = set(ptd[(ptd.departure_airport == dep) & (ptd.rm == r.route_miles)].arrival_airport)
            if exact & cand: cand = exact & cand
            else:
                near = {a for a in cand if (dep, a) not in pt.index and abs(hav_rm(dep, a, ref) - r.route_miles) <= TOL}
                if near: cand = near
        if len(cand) == 1: df.at[i, 'arrival_airport'] = next(iter(cand))
        elif len(cand) > 1 and pd.notna(dep):
            fa = flight_arr.get((r.airline_code, r.flight_number, dep), np.nan)
            if fa in cand: df.at[i, 'arrival_airport'] = fa
            else:   # most frequent arrival (given departure) among the remaining candidates
                pr = arr_prior.get(dep, {})
                best = sorted(cand, key=lambda a: (-pr.get(a, 0), a))[0]
                df.at[i, 'arrival_airport'] = best
    # ---- departure
    for i in df.index[df.departure_airport.isna()]:
        r = df.loc[i]; arr = r.arrival_airport
        if pd.isna(arr): continue
        cand = set(ORIGINS)
        if valid_rm(r.route_miles):
            exact = {d for d in cand if (d, arr) in pt.index and pt[(d, arr)] == r.route_miles}
            if exact: cand = exact
            else:
                near = {d for d in cand if (d, arr) not in pt.index and abs(hav_rm(d, arr, ref) - r.route_miles) <= TOL}
                if near: cand = near
        if len(cand) == 1: df.at[i, 'departure_airport'] = next(iter(cand))
        else:
            fd = flight_dep.get((r.airline_code, r.flight_number, arr), np.nan)
            if fd in cand: df.at[i, 'departure_airport'] = fd
    dep_prior = df[df.departure_airport.notna()].groupby('arrival_airport').departure_airport.agg(mode)
    m = df.departure_airport.isna() & df.arrival_airport.notna()
    df.loc[m, 'departure_airport'] = df.loc[m, 'arrival_airport'].map(dep_prior)
    return df

def fill_from_ref(df, ref):
    for col in ARR_COLS:
        df[col] = df.arrival_airport.map(ref[col])
    return df

def fill_route_miles(df, pt, ref):
    key = list(zip(df.departure_airport, df.arrival_airport))
    exp = pd.Series([pt.get(k, np.nan) for k in key], index=df.index)
    df['route_miles'] = exp.where(exp.notna(), df.route_miles.where(df.route_miles.between(RM_MIN, RM_MAX)))
    return df

def fill_aircraft(df):
    for col in AC:
        reg = df.groupby('aircraft_registration')[col].agg(mode)
        df[col] = df.aircraft_registration.map(reg)
    df['airline'] = df.airline_code.map(df.groupby('airline_code').airline.agg(mode))
    df['planned_departure_hour'] = df.planned_departure_hhmm // 100
    return df

def clean_weather(df):
    wx0 = (df.dep_temperature_f == 0) & (df.dep_dewpoint_f == 0) & (df.dep_humidity_pct == 0) & (df.dep_pressure_mb == 0) & (df.dep_visibility_mi == 0)
    df.loc[wx0, WX] = np.nan
    return df, wx0

def dup_consensus(df, cols, wx0=None):
    """within groups of the same flight take the most common non-missing value"""
    g = df.groupby(KEY)
    for c in cols:
        m = g[c].transform(mode)
        df[c] = df[c].where(df[c].notna(), m)
    return df

def hm(x): return (x // 100) * 60 + x % 100

def block_minutes(df):
    """scheduled block time in minutes (local clock difference corrected for time zones)"""
    active = df.flight_month.between(3, 11)
    arr_eff = df.arrival_utc_offset + ((df.arrival_dst_rule == 'A') & active).astype(float)
    dep_eff = -5 + active.astype(float)
    b = (hm(df.planned_arrival_hhmm) - hm(df.planned_departure_hhmm) - 60 * (arr_eff - dep_eff)) % 1440
    return b

def target_features(df):
    X = pd.DataFrame(index=df.index)
    X['block'] = block_minutes(df)
    X['rm'] = df.route_miles
    for c in ['flight_month','planned_departure_hhmm','seat_capacity','aircraft_build_year','dep_wind_speed_mph',
              'dep_wind_direction_deg','dep_visibility_mi','dep_pressure_mb','dep_temperature_f','arrival_elevation_ft']:
        X[c] = df[c]
    for c in ['departure_airport','arrival_airport','airline_code','aircraft_model']:
        X[c] = df[c].astype('category')
    return X

def step_target(df, wx0, thr=110):
    """1) conflicting duplicates -> consensus; 2) outlier targets -> model-based imputation"""
    import lightgbm as lgb
    y = df.airborne_minutes.astype(float).copy()
    dup = df.duplicated(KEY, keep=False)
    # pair medians from non-duplicated rows (reference for outlier detection)
    pmed = df[~dup & df.route_miles.between(RM_MIN, RM_MAX) & (y > 0)].groupby(['departure_airport','arrival_airport']).airborne_minutes.median()
    ref_pm = pd.Series([pmed.get(k, np.nan) for k in zip(df.departure_airport, df.arrival_airport)], index=df.index)
    # duplicate groups: one original row + poisoned copies. Copies carry a shifted target (+-20) and/or zeroed weather.
    # The original level is the one with no zeroed-weather row; structural rules break the remaining ties.
    for _, idx in df[dup].groupby(KEY).groups.items():
        v = y[idx]; vc = v.value_counts()
        if len(vc) == 1: continue
        levels = sorted(vc.index)
        flagged = {lv for lv in levels if wx0[v.index[v == lv]].any()}
        cand = [lv for lv in levels if lv not in flagged] or levels
        if len(cand) > 1:
            n = len(idx); counts = sorted(vc.values)
            if n == 3 and len(levels) == 3: cand = [levels[1]]                      # original sits between the two shifted copies
            elif n == 3: cand = [vc.index[vc == 1][0]] if (vc == 1).any() and vc.index[vc == 1][0] in cand else cand   # two copies share a shift
            elif n == 4 and counts == [1, 1, 2]: cand = [vc.index[0]]               # original + exact duplicate form the doubled level
        if len(cand) > 1:
            ref_v = ref_pm[idx].iloc[0]
            cand = [min(cand, key=lambda t: (abs(t - ref_v) if pd.notna(ref_v) else 0, t))]
        y[idx] = cand[0]
    # outliers
    bad = (y == 0) | (ref_pm.notna() & ((y - ref_pm).abs() > thr)) | (y > 700)
    X = target_features(df)
    trusted = ~bad & (y > 0)
    params = dict(n_estimators=400, learning_rate=0.05, num_leaves=31, min_child_samples=20, random_state=42,
                  n_jobs=1, deterministic=True, force_row_wise=True, verbose=-1)
    m = lgb.LGBMRegressor(**params).fit(X[trusted], y[trusted])
    y_new = y.copy()
    y_new[bad] = np.round(m.predict(X[bad]))
    df['airborne_minutes'] = y_new
    return df, bad, X, trusted

def main(src, dst):
    raw = pd.read_csv(src)
    df = raw.copy()
    df, valid = step_codes(df)
    ref = build_ref(df); pt = pair_table(df)
    df = recover_airports(df, ref, pt)
    ref = build_ref(df); pt = pair_table(df)   # second pass with recovered rows
    df = recover_airports(df, ref, pt)
    df = fill_from_ref(df, ref)
    df = fill_route_miles(df, pt, ref)
    df = fill_aircraft(df)
    df, wx0 = clean_weather(df)
    df = dup_consensus(df, WX)
    df, bad, X, trusted = step_target(df, wx0)
    df.attrs['bad'] = bad; df.attrs['X'] = X; df.attrs['trusted'] = trusted
    return raw, df

if __name__ == '__main__':
    src, dst = sys.argv[1], sys.argv[2]
    raw, df = main(src, dst)
    out = df[list(raw.columns)]
    out.to_csv(dst, index=False)
    print('rows', len(out), 'cols', out.shape[1], '->', dst)
