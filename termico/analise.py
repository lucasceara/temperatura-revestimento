"""Análises do perfil térmico do revestimento.

Convenção dos canais: a anotação de cada sensor deve conter "C<ponto>-P<profundidade em cm>"
(ex.: "BREJ-C1-P2.5") e o sensor do ar deve conter "AIR" (ou "AR").
"""
import re

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

W_DIA = 2 * np.pi / 24          # rad/h
OMEGA = W_DIA / 3600            # rad/s
PADRAO_SENSOR = re.compile(r"C(\d+)-P(\d+(?:[.,]\d+)?)", re.I)


# ----------------------------------------------------------------------------
# Identificação dos canais e preparação
# ----------------------------------------------------------------------------
def identificar(df):
    sens, col_ar = {}, None
    for c in df.columns[1:]:
        m = PADRAO_SENSOR.search(str(c))
        if m:
            sens[c] = (f"C{int(m.group(1))}", float(m.group(2).replace(",", ".")))
        elif col_ar is None and re.search(r"\bAIR\b|-AIR|\bAR\b|-AR\b|AMB", str(c), re.I):
            col_ar = c
    if not sens:
        raise ValueError('Nenhum sensor no padrão "C<ponto>-P<profundidade>" (ex.: BREJ-C1-P2.5) foi encontrado '
                         "nas anotações dos canais.")
    if col_ar is None:
        raise ValueError('O canal de temperatura do ar não foi encontrado (a anotação deve conter "AIR").')
    return sens, col_ar


def preparar(df):
    sens, col_ar = identificar(df)
    prof = sorted({z for _, z in sens.values()})
    pontos = sorted({p for p, _ in sens.values()}, key=lambda s: int(s[1:]))
    if len(prof) < 3:
        raise ValueError("São necessárias pelo menos três profundidades.")
    passo = max(1, int(round(df["Data/hora"].diff().dt.total_seconds().median() / 60)))
    freq = f"{passo}min"

    # Medições por sensor, em grade regular (falhas de até 3 leituras são interpoladas)
    med = pd.DataFrame({"ar": df[col_ar].values}, index=df["Data/hora"].dt.round(freq))
    for c, (p, z) in sens.items():
        med[f"{p}_{z:g}"] = df[c].values
    med = med[~med.index.duplicated()].asfreq(freq)
    faltantes = int(med["ar"].isna().sum())
    med = med.interpolate(limit=3, limit_area="inside")
    n_interp = faltantes - int(med["ar"].isna().sum())

    M = pd.DataFrame({"ar": med["ar"]}, index=med.index)
    for z in prof:
        M[z] = med[[f"{p}_{z:g}" for p in pontos if f"{p}_{z:g}" in med]].mean(axis=1)
    return {"med": med, "M": M, "prof": prof, "pontos": pontos, "passo": passo,
            "n_interp": n_interp, "n_falha": int(M.isna().any(axis=1).sum())}


def trechos_continuos(M, minimo=6):
    ok = ~M.isna().any(axis=1)
    grupo = (ok != ok.shift()).cumsum()
    return [M.loc[g.index] for _, g in ok.groupby(grupo) if g.iloc[0] and len(g) >= minimo]


# ----------------------------------------------------------------------------
# Estatísticas descritivas
# ----------------------------------------------------------------------------
def resumo(P):
    M, prof = P["M"], P["prof"]
    rev = M[prof].mean(axis=1)
    return {"max_top": M[prof[0]].max(), "min_top": M[prof[0]].min(), "t_max_top": M[prof[0]].idxmax(),
            "med_rev": rev.mean(), "med_ar": M["ar"].mean(), "dif": rev.mean() - M["ar"].mean(),
            "inicio": M.index[0], "fim": M.index[-1], "dias": (M.index[-1] - M.index[0]).total_seconds() / 86400,
            "n": int((~M.isna().any(axis=1)).sum())}


def ciclo_diario(P):
    M = P["M"]
    h = M.index.hour + M.index.minute / 60
    return M.groupby(np.round(h, 4)).mean()


def envelope(P):
    M = P["M"]
    return pd.DataFrame({"z": P["prof"], "min": [M[z].min() for z in P["prof"]], "max": [M[z].max() for z in P["prof"]]})


def comparacao_pontos(P):
    med, linhas = P["med"], []
    for z in P["prof"]:
        cols = [f"{p}_{z:g}" for p in P["pontos"] if f"{p}_{z:g}" in med]
        sub = med[cols]
        linha = {"Profundidade (cm)": z}
        for c in cols:
            linha[c.split("_")[0] + " (°C)"] = sub[c].mean()
        linha["Maior diferença (°C)"] = (sub.max(axis=1) - sub.min(axis=1)).max()
        linhas.append(linha)
    return pd.DataFrame(linhas)


# ----------------------------------------------------------------------------
# Onda térmica: amplitude, atraso e difusividade
# ----------------------------------------------------------------------------
def onda_termica(P):
    M, prof = P["M"].dropna(), P["prof"]
    th = (M.index - M.index[0]).total_seconds().values / 3600
    X = np.column_stack([np.ones_like(th), np.cos(W_DIA * th), np.sin(W_DIA * th),
                         np.cos(2 * W_DIA * th), np.sin(2 * W_DIA * th), th])
    amp, fase = [], []
    for z in prof:
        b, *_ = np.linalg.lstsq(X, M[z].values, rcond=None)
        amp.append(np.hypot(b[1], b[2]))
        fase.append(np.arctan2(b[2], b[1]))
    amp, fase = np.array(amp), np.unwrap(np.array(fase))
    zm = np.array(prof) / 100
    s1, i1 = np.polyfit(zm, np.log(amp), 1)
    s2, i2 = np.polyfit(zm, fase, 1)
    d_amp, d_fase = -1 / s1, 1 / s2
    tab = pd.DataFrame({"z": prof, "amp": amp, "amp_rel": amp / amp[0], "atraso_h": (fase - fase[0]) / W_DIA,
                        "amp_ajuste": np.exp(i1 + s1 * zm), "atraso_ajuste": s2 * (zm - zm[0]) / W_DIA})
    dif = {"Amortecimento da amplitude": (d_amp, OMEGA * d_amp ** 2 / 2 * 1e6),
           "Atraso de fase": (d_fase, OMEGA * d_fase ** 2 / 2 * 1e6)}
    return tab, dif


# ----------------------------------------------------------------------------
# Modelo físico: condução de calor 1D (Crank-Nicolson), contornos medidos no topo e na base
# ----------------------------------------------------------------------------
class Conducao1D:
    def __init__(self, prof, passo_min, dz=0.0025, dt=20.0):
        self.prof = prof
        self.zg = np.arange(prof[0] / 100, prof[-1] / 100 + dz / 2, dz)
        self.dz, self.nsub = dz, max(1, int(round(passo_min * 60 / dt)))
        self.dt = passo_min * 60 / self.nsub
        self.idx = [int(np.argmin(np.abs(self.zg - z / 100))) for z in prof[1:-1]]

    def simula(self, alfa, seg):
        n = len(self.zg) - 2
        r = alfa * self.dt / self.dz ** 2
        L = np.diag(-2 * np.ones(n)) + np.diag(np.ones(n - 1), 1) + np.diag(np.ones(n - 1), -1)
        Ainv = np.linalg.inv(np.eye(n) - r / 2 * L)
        Pm = Ainv @ (np.eye(n) + r / 2 * L)
        a0, an = Ainv[:, 0] * r / 2, Ainv[:, -1] * r / 2
        T = np.interp(self.zg, np.array(self.prof) / 100, seg.iloc[0][self.prof].values.astype(float))[1:-1]
        top, bot = seg[self.prof[0]].values, seg[self.prof[-1]].values
        out = np.empty((len(seg), len(self.idx)))
        out[0] = np.interp(self.zg, np.array(self.prof) / 100, seg.iloc[0][self.prof].values.astype(float))[self.idx]
        for k in range(1, len(seg)):
            for s in range(self.nsub):
                f0, f1 = s / self.nsub, (s + 1) / self.nsub
                tt0, tt1 = top[k - 1] + (top[k] - top[k - 1]) * f0, top[k - 1] + (top[k] - top[k - 1]) * f1
                bb0, bb1 = bot[k - 1] + (bot[k] - bot[k - 1]) * f0, bot[k - 1] + (bot[k] - bot[k - 1]) * f1
                T = Pm @ T + a0 * (tt0 + tt1) + an * (bb0 + bb1)
            out[k] = np.concatenate([[0], T, [0]])[self.idx]
        return out

    def erro(self, alfa, trechos):
        e = np.concatenate([(self.simula(alfa, s) - s[self.prof[1:-1]].values).ravel() for s in trechos])
        return float(np.sqrt(np.mean(e ** 2)))

    def calibra(self, trechos):
        r = minimize_scalar(lambda la: self.erro(10 ** la, trechos), bounds=(-7, -5.3), method="bounded",
                            options={"xatol": 1e-3})
        return 10 ** r.x


# ----------------------------------------------------------------------------
# Modelos de regressão e rede neural
# ----------------------------------------------------------------------------
def _features(P):
    M, prof, k = P["M"], P["prof"], 60 // P["passo"]
    top = prof[0]
    hod = M.index.hour + M.index.minute / 60
    F = pd.DataFrame(index=M.index)
    F["ar"] = M["ar"]
    for h in (1, 3, 6):
        F[f"ar_l{h}"] = M["ar"].shift(h * k)
    F["ar_m24"] = M["ar"].rolling(24 * k).mean()
    F["sin"], F["cos"] = np.sin(W_DIA * hod), np.cos(W_DIA * hod)
    F["T0"] = M[top]
    for h in (1, 2, 3, 4, 6):
        F[f"T0_l{h}"] = M[top].shift(h * k)
    F["T0_m24"] = M[top].rolling(24 * k).mean()
    F = F.dropna()
    D = pd.concat([F.assign(z=z, y=M.loc[F.index, z]) for z in prof[1:]]).dropna()
    D["lz"] = np.log10(D["z"])
    for c in ["T0", "ar", "ar_l3", "ar_l6", "ar_m24", "sin", "cos", "T0_l1", "T0_l2", "T0_l3", "T0_l4", "T0_l6", "T0_m24"]:
        D[c + "_lz"] = D[c] * D["lz"]
    D["T0_sin"], D["T0_cos"] = D["T0"] * D["sin"], D["T0"] * D["cos"]
    return D


HIST = ["T0_l1", "T0_l2", "T0_l3", "T0_l4", "T0_l6", "T0_m24"]
LIN = {"A": ["T0", "ar", "ar_m24", "sin", "cos", "lz", "T0_lz", "ar_m24_lz", "sin_lz", "cos_lz", "T0_sin", "T0_cos"],
       "B": ["ar", "ar_l1", "ar_l3", "ar_l6", "ar_m24", "sin", "cos", "lz", "ar_lz", "ar_l3_lz", "ar_l6_lz",
             "ar_m24_lz", "sin_lz", "cos_lz"],
       "D": ["T0"] + HIST + ["ar", "ar_m24", "sin", "cos", "lz", "T0_lz"] + [h + "_lz" for h in HIST]
            + ["ar_m24_lz", "sin_lz", "cos_lz"]}
BRUTO = {"A": ["T0", "ar", "ar_m24", "sin", "cos", "z"],
         "B": ["ar", "ar_l1", "ar_l3", "ar_l6", "ar_m24", "sin", "cos", "z"],
         "D": ["T0"] + HIST + ["ar", "ar_m24", "sin", "cos", "z"]}


def _mlp(seed=0):
    return make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(32, 16), alpha=1.0, max_iter=3000,
                                                        random_state=seed))


def _metricas(y, p):
    return mean_squared_error(y, p) ** 0.5, mean_absolute_error(y, p), r2_score(y, p)


def modelos(P, progresso=None):
    """Treina nos primeiros 2/3 do período e testa no restante. Devolve (tabela, previsões, info)."""
    M, prof = P["M"], P["prof"]
    top, bot = prof[0], prof[-1]
    meio = min(prof[1:-1], key=lambda z: abs(z - (top + bot) / 2))
    ini = M.index[0] + pd.Timedelta("24h")
    corte = (ini + (M.index[-1] - ini) * 2 / 3).round("1D")
    if (M.index[-1] - M.index[0]) < pd.Timedelta("3D") or corte <= ini or corte >= M.index[-1]:
        raise ValueError("São necessários pelo menos 3 dias de registro para treinar e testar os modelos.")
    D = _features(P)
    tr, te = D[D.index < corte], D[D.index >= corte]
    tl = lambda z: f"{z:g}".replace(".", ",")
    nomes = {"A": f"A: {tl(top)} cm + ar + hora", "B": "B: só ar + hora",
             "D": f"D: {tl(top)} cm com histórico de 6 h + ar + hora"}
    linhas, prev = [], te[["z", "y"]].copy()
    etapas, feito = 10, 0

    def avanca(msg):
        nonlocal feito
        feito += 1
        if progresso:
            progresso(feito / etapas, msg)

    m_meio = (te["z"] == meio).values
    for cen in ["A", "B", "D"]:
        for chave, nome, modelo, cols in [
                ("lin", "Regressão linear (tipo BELLS)", make_pipeline(StandardScaler(), LinearRegression()), LIN[cen]),
                ("mlp", "Rede neural MLP (32, 16)", None, BRUTO[cen]),
                ("gb", "Gradient boosting", HistGradientBoostingRegressor(random_state=0), BRUTO[cen])]:
            if chave == "mlp":
                p = np.mean([_mlp(s).fit(tr[cols], tr["y"]).predict(te[cols]) for s in range(2)], axis=0)
            else:
                p = modelo.fit(tr[cols], tr["y"]).predict(te[cols])
            prev[f"{chave}_{cen}"] = p
            rmse, mae, r2 = _metricas(te["y"], p)
            linhas.append({"Cenário": nomes[cen], "Modelo": nome, "RMSE (°C)": rmse,
                           f"RMSE a {tl(meio)} cm (°C)": _metricas(te["y"][m_meio], p[m_meio])[0],
                           "MAE (°C)": mae, "R²": r2})
        avanca(f"Cenário {cen} concluído")

    # Condução 1D
    cond = Conducao1D(prof, P["passo"])
    tre = [s for s in trechos_continuos(M[(M.index >= ini) & (M.index < corte)])]
    alfa = cond.calibra(tre)
    avanca("Modelo de condução calibrado")
    fis = []
    for s in trechos_continuos(M[M.index >= corte]):
        fis.append(pd.DataFrame(cond.simula(alfa, s), index=s.index, columns=prof[1:-1]))
    fis = pd.concat(fis)
    prev["fisico"] = [fis.at[t, z] if (t in fis.index and z in fis.columns) else np.nan
                      for t, z in zip(prev.index, prev["z"])]
    ok = prev["fisico"].notna().values
    rmse, mae, r2 = _metricas(prev["y"][ok], prev["fisico"][ok])
    linhas.append({"Cenário": f"C: {tl(top)} cm e {tl(bot)} cm medidos ({tl(prof[1])} a {tl(prof[-2])} cm)",
                   "Modelo": "Condução de calor 1D", "RMSE (°C)": rmse,
                   f"RMSE a {tl(meio)} cm (°C)": _metricas(prev["y"][ok & m_meio], prev["fisico"][ok & m_meio])[0],
                   "MAE (°C)": mae, "R²": r2})
    info = {"treino": (tr.index.min(), tr.index.max()), "teste": (te.index.min(), te.index.max()),
            "alfa": alfa, "meio": meio}
    return pd.DataFrame(linhas), prev, info
