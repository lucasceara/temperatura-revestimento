"""Painel de temperaturas no revestimento asfáltico (datalogger Graphtec GL840).

O usuário envia o .zip com os arquivos .GBD (ou .csv / .xlsx já convertidos) e o painel é recalculado.
"""
import hashlib
import io
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from termico import analise as A
from termico.entrada import ler_arquivos

st.set_page_config(page_title="Temperaturas no revestimento asfáltico", page_icon="🌡️", layout="wide")

COR_AR = "#2166ac"
COR_PROF = ["#7f2704", "#a63603", "#d94801", "#f16913", "#fd8d3c", "#fdae6b", "#fdd0a2", "#fee6ce"]
COR_MOD = {"obs": "#1a1a1a", "lin_A": "#0072B2", "mlp_D": "#E69F00", "mlp_B": "#009E73", "fisico": "#CC79A7"}
NOME_MOD = {"obs": "Medido", "lin_A": "Linear (A)", "mlp_D": "Rede neural com histórico (D)",
            "mlp_B": "Rede neural (B, só ar)", "fisico": "Condução 1D (C)"}
LAYOUT = dict(template="simple_white", margin=dict(l=10, r=10, t=30, b=10), hovermode="x unified",
              separators=",.", legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
              font=dict(family="Inter, Segoe UI, sans-serif", size=13))


def zl(z):
    return f"{z:g}".replace(".", ",") + " cm"


def br(v, casas=1):
    return f"{v:.{casas}f}".replace(".", ",")


# ----------------------------------------------------------------------------
# Leitura (com cache)
# ----------------------------------------------------------------------------
@st.cache_data(show_spinner="Lendo e convertendo os arquivos...")
def carregar(arquivos):
    return ler_arquivos(list(arquivos))


@st.cache_data(show_spinner="Calculando o perfil térmico...")
def preparar(df):
    P = A.preparar(df)
    tab, dif = A.onda_termica(P)
    return P, tab, dif


@st.cache_data(show_spinner=False)
def rodar_modelos(df):
    P = A.preparar(df)
    return A.modelos(P)


def para_excel(df):
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        df.to_excel(xw, sheet_name="Consolidado", index=False)
    return buf.getvalue()


# ----------------------------------------------------------------------------
# Barra lateral
# ----------------------------------------------------------------------------
with st.sidebar:
    st.header("Dados")
    envios = st.file_uploader("Envie o .zip com os arquivos .GBD", type=["zip", "gbd", "csv", "xlsx"],
                              accept_multiple_files=True,
                              help="Também aceita .GBD soltos, os .csv do conversor e o GBD_consolidado.xlsx. "
                                   "Vários arquivos são unidos em ordem cronológica e leituras repetidas são descartadas.")
    st.caption('Convenção dos canais: a anotação de cada sensor deve conter "C<ponto>-P<profundidade>" '
               '(ex.: BREJ-C1-P2.5) e a do ar, "AIR".')

arquivos = tuple((f.name, f.getvalue()) for f in (envios or []))
if not arquivos:
    st.title("Temperaturas no revestimento asfáltico por profundidade")
    st.markdown(
        "Envie os dados do datalogger Graphtec GL840 na barra lateral para gerar o painel.\n\n"
        "- **Formato:** o .zip com os arquivos .GBD (pode ter subpastas). Também são aceitos .GBD soltos, os .csv do "
        "conversor e o GBD_consolidado.xlsx.\n"
        "- **Várias campanhas:** envie todos os arquivos juntos. Eles são unidos em ordem cronológica e as leituras "
        "repetidas são descartadas.\n"
        "- **Privacidade:** os arquivos ficam só na sua sessão. Não são gravados no servidor nem vistos por outros "
        "visitantes.\n\n"
        "O painel mostra a série completa, o perfil diário, o mapa de calor, a onda térmica e a difusividade, os "
        "modelos de previsão (regressão, rede neural e condução 1D) e permite baixar o consolidado em .xlsx ou .csv.")
    st.stop()
try:
    df_total, avisos, lidos = carregar(arquivos)
except Exception as e:
    st.error(f"Não foi possível ler os arquivos: {e}")
    st.stop()

with st.sidebar:
    t_ini, t_fim = df_total["Data/hora"].min().date(), df_total["Data/hora"].max().date()
    if t_fim > t_ini:
        periodo = st.slider("Período analisado", min_value=t_ini, max_value=t_fim, value=(t_ini, t_fim),
                            format="DD/MM/YYYY")
    else:
        periodo = (t_ini, t_fim)

df = df_total[(df_total["Data/hora"].dt.date >= periodo[0]) & (df_total["Data/hora"].dt.date <= periodo[1])]
df = df.reset_index(drop=True)
try:
    P, onda, dif = preparar(df)
except Exception as e:
    st.error(str(e))
    st.stop()

M, prof, pontos = P["M"], P["prof"], P["pontos"]
R = A.resumo(P)
cores = {z: COR_PROF[min(i, len(COR_PROF) - 1)] for i, z in enumerate(prof)}
chave = hashlib.md5(pd.util.hash_pandas_object(df, index=False).values.tobytes()).hexdigest()

# ----------------------------------------------------------------------------
# Cabeçalho e indicadores
# ----------------------------------------------------------------------------
st.title("Temperaturas no revestimento asfáltico por profundidade")
z0, zb = prof[0], prof[-1]
a_fundo = onda.iloc[-1]
st.markdown(
    f"Entre **{R['inicio']:%d/%m/%Y}** e **{R['fim']:%d/%m/%Y}** ({br(R['dias'])} dias), a {zl(z0)} a média dos "
    f"{len(pontos)} pontos chegou a **{br(R['max_top'])} °C** e o revestimento ficou, em média, "
    f"**{br(R['dif'])} °C** acima do ar. A onda térmica diária chegou a {zl(zb)} com **{br(a_fundo.atraso_h)} h** "
    f"de atraso e **{a_fundo.amp_rel * 100:.0f}%** da amplitude registrada a {zl(z0)}.")

c1, c2, c3, c4 = st.columns(4)
for col, rotulo, valor, sub in [
        (c1, f"Máxima a {zl(z0)}", f"{br(R['max_top'])} °C", f"Mínima: {br(R['min_top'])} °C"),
        (c2, "Revestimento acima do ar", f"+{br(R['dif'])} °C",
         f"Revestimento {br(R['med_rev'])} °C · ar {br(R['med_ar'])} °C"),
        (c3, "Difusividade térmica", f"{br(dif['Amortecimento da amplitude'][1], 2)} mm²/s",
         f"Pela amplitude; pela fase: {br(dif['Atraso de fase'][1], 2)} mm²/s"),
        (c4, f"Atraso do pico, {zl(z0)} → {zl(zb)}", f"{br(a_fundo.atraso_h)} h",
         f"Amplitude a {zl(zb)}: {br(a_fundo.amp)} °C ({zl(z0)}: {br(onda.iloc[0].amp)} °C)")]:
    with col.container(border=True):
        st.metric(rotulo, valor)
        st.caption(sub)

for a in avisos:
    st.info(a)
if P["n_interp"]:
    st.caption(f"{P['n_interp']} leitura(s) ausente(s) foram interpoladas na grade de {P['passo']} min.")
if P["n_falha"]:
    st.warning(f"Há {P['n_falha']} instantes sem leitura (falhas maiores que 3 leituras). "
               "O modelo de condução é aplicado separadamente em cada trecho contínuo.")

abas = st.tabs(["Série e perfil", "Mapa de calor", "Onda térmica", "Modelos", "Pontos", "Dados",
                "PCR (aplicação futura)", "Método"])

# ----------------------------------------------------------------------------
# 1) Série completa e perfil diário
# ----------------------------------------------------------------------------
with abas[0]:
    st.subheader("Série completa: média dos pontos por profundidade")
    fig = go.Figure()
    for z in prof:
        fig.add_scatter(x=M.index, y=M[z], name=zl(z), line=dict(color=cores[z], width=1.6),
                        hovertemplate="%{y:.1f} °C")
    fig.add_scatter(x=M.index, y=M["ar"], name="Ar", line=dict(color=COR_AR, width=1.6), hovertemplate="%{y:.1f} °C")
    fig.update_layout(**LAYOUT, height=420, yaxis_title="°C", xaxis=dict(tickformat="%d/%m"))
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Perfil de temperatura ao longo do dia (ciclo médio)")
    st.caption("A linha é o perfil médio na hora escolhida, sobre todos os dias. A faixa vai da menor à maior "
               "temperatura registrada em cada profundidade.")
    cic = A.ciclo_diario(P)
    env = A.envelope(P)
    horas = cic.index.values
    h = st.select_slider("Hora do dia", options=list(horas), value=horas[np.argmin(np.abs(horas - 15.5))],
                         format_func=lambda v: f"{int(v):02d}:{int(round((v % 1) * 60)):02d}")
    perfil = cic.loc[h, prof].values.astype(float)
    fig = go.Figure()
    fig.add_scatter(x=np.r_[env["min"], env["max"][::-1]], y=np.r_[env["z"], env["z"][::-1]], fill="toself", mode="lines",
                    fillcolor="rgba(217,72,1,0.15)", line=dict(width=0), name="Mínimo e máximo registrados",
                    hoverinfo="skip")
    fig.add_scatter(x=perfil, y=prof, mode="lines+markers", name="Perfil médio na hora",
                    line=dict(color="#a63603", width=2.4), marker=dict(size=9),
                    hovertemplate="%{y:g} cm: %{x:.1f} °C<extra></extra>")
    fig.add_vline(x=float(cic.loc[h, "ar"]), line=dict(color=COR_AR, dash="dot", width=2),
                  annotation_text=f"ar {br(float(cic.loc[h, 'ar']))} °C", annotation_position="bottom right")
    fig.update_layout(**{**LAYOUT, "hovermode": "closest"}, height=420, xaxis_title="Temperatura (°C)",
                      yaxis=dict(title="Profundidade (cm)", autorange="reversed", tickvals=prof))
    st.plotly_chart(fig, use_container_width=True)

# ----------------------------------------------------------------------------
# 2) Mapa de calor
# ----------------------------------------------------------------------------
with abas[1]:
    st.subheader("Mapa de calor: profundidade × tempo")
    fonte = st.radio("Pontos", ["Média"] + pontos, horizontal=True)
    if fonte == "Média":
        Z = M[prof].T.values
    else:
        Z = np.array([P["med"][f"{fonte}_{z:g}"].values if f"{fonte}_{z:g}" in P["med"] else np.full(len(M), np.nan)
                      for z in prof])
    fig = go.Figure(go.Heatmap(x=M.index, y=[zl(z) for z in prof], z=Z, colorscale="RdBu_r",
                               colorbar=dict(title="°C"), hovertemplate="%{x|%d/%m %H:%M} · %{y}: %{z:.1f} °C<extra></extra>"))
    fig.update_layout(**{**LAYOUT, "hovermode": "closest"}, height=380,
                      yaxis=dict(autorange="reversed", type="category"), xaxis=dict(tickformat="%d/%m"))
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Escala divergente vermelho-azul (RdBu): vermelho para as maiores temperaturas, azul para as menores.")

# ----------------------------------------------------------------------------
# 3) Onda térmica e difusividade
# ----------------------------------------------------------------------------
with abas[2]:
    st.subheader("Amortecimento e atraso da onda térmica diária")
    st.caption("Pontos: valores medidos; linha tracejada: ajuste exponencial (amplitude) e linear (atraso). "
               "Ajuste harmônico (24 h + 12 h + tendência) da média dos pontos em cada profundidade. Pela solução "
               "da condução em meio semi-infinito, a amplitude decai como e^(−z/d) e o atraso cresce como z/d, "
               "com d = √(2α/ω).")
    g1, g2 = st.columns(2)
    for col, campo, ajuste, titulo in [(g1, "amp", "amp_ajuste", "Amplitude diária (°C)"),
                                       (g2, "atraso_h", "atraso_ajuste", f"Atraso em relação a {zl(z0)} (h)")]:
        fig = go.Figure()
        fig.add_scatter(x=onda["z"], y=onda[ajuste], mode="lines", name="Ajuste", line=dict(color="#999", dash="dash"))
        fig.add_scatter(x=onda["z"], y=onda[campo], mode="markers", name="Medido",
                        marker=dict(color="#a63603", size=10))
        fig.update_layout(**{**LAYOUT, "hovermode": "closest"}, height=320, showlegend=False,
                          yaxis_title=titulo, xaxis=dict(title="Profundidade (cm)", tickvals=prof))
        col.plotly_chart(fig, use_container_width=True)
    tab_dif = pd.DataFrame([{"Método": k, "Profundidade de amortecimento d (m)": v[0], "α (mm²/s)": v[1]}
                            for k, v in dif.items()])
    st.dataframe(tab_dif.style.format({"Profundidade de amortecimento d (m)": "{:.3f}", "α (mm²/s)": "{:.2f}"},
                                      decimal=","), hide_index=True, use_container_width=True)
    st.caption("A difusividade calibrada pelo modelo de condução 1D aparece na aba Modelos.")

# ----------------------------------------------------------------------------
# 4) Modelos
# ----------------------------------------------------------------------------
with abas[3]:
    st.subheader("Modelos para prever a temperatura em profundidade")
    st.markdown(
        f"Treino nos primeiros 2/3 do período (o primeiro dia fica para as médias móveis de 24 h) e teste no "
        f"restante, que os modelos não viram. **A** usa {zl(z0)}, o ar e a hora; **B** usa só o ar (atual, "
        f"defasado e média de 24 h) e a hora; **D** usa o mesmo que A e também {zl(z0)} de 1 a 6 h antes e sua "
        f"média de 24 h; **C** é o modelo físico de condução 1D, que recebe as temperaturas medidas a {zl(z0)} e "
        f"{zl(zb)} e calcula as intermediárias.")
    if st.session_state.get("modelos") != chave:
        st.info("O treino leva cerca de 30 s para 15 dias de dados.")
        if st.button("Treinar e testar os modelos", type="primary"):
            st.session_state["modelos"] = chave
            st.rerun()
    else:
        with st.spinner("Treinando regressões, redes neurais e o modelo de condução..."):
            try:
                tab_mod, prev, info = rodar_modelos(df)
            except Exception as e:
                st.error(str(e))
                st.stop()
        st.caption(f"Treino: {info['treino'][0]:%d/%m %H:%M} a {info['treino'][1]:%d/%m %H:%M} · "
                   f"teste: {info['teste'][0]:%d/%m %H:%M} a {info['teste'][1]:%d/%m %H:%M} · "
                   f"α calibrado no modelo 1D: {br(info['alfa'] * 1e6, 3)} mm²/s")
        col_meio = [c for c in tab_mod.columns if c.startswith("RMSE a")][0]
        melhor = tab_mod.loc[~tab_mod["Cenário"].str.startswith("C"), "RMSE (°C)"].min()
        st.dataframe(
            tab_mod.style.format({"RMSE (°C)": "{:.2f}", col_meio: "{:.2f}", "MAE (°C)": "{:.2f}", "R²": "{:.3f}"},
                                 decimal=",")
            .apply(lambda r: ["font-weight: bold" if (r["RMSE (°C)"] == melhor or r["Cenário"].startswith("C"))
                              and c in ("Modelo", "RMSE (°C)") else "" for c in r.index], axis=1),
            hide_index=True, use_container_width=True)
        st.caption(f"A, B e D são avaliados de {zl(prof[1])} a {zl(zb)}; C, de {zl(prof[1])} a {zl(prof[-2])}. "
                   f"A coluna de {zl(info['meio'])}, próxima da metade da camada instrumentada, compara todos na "
                   "mesma profundidade.")

        st.markdown("**Medido × previsto no período de teste**")
        zsel = st.selectbox("Profundidade", prof[1:-1], index=min(1, len(prof) - 3), format_func=zl)
        sub = prev[prev["z"] == zsel]
        fig = go.Figure()
        for k in ["lin_A", "mlp_B", "fisico", "mlp_D"]:
            fig.add_scatter(x=sub.index, y=sub[k], name=NOME_MOD[k], line=dict(color=COR_MOD[k], width=1.6),
                            hovertemplate="%{y:.2f} °C")
        fig.add_scatter(x=sub.index, y=sub["y"], name="Medido", line=dict(color=COR_MOD["obs"], width=2.4),
                        hovertemplate="%{y:.2f} °C")
        fig.update_layout(**LAYOUT, height=380, yaxis_title="°C", xaxis=dict(tickformat="%d/%m %Hh"))
        st.plotly_chart(fig, use_container_width=True)

# ----------------------------------------------------------------------------
# 5) Pontos
# ----------------------------------------------------------------------------
with abas[4]:
    st.subheader(f"Diferença entre os pontos ({', '.join(pontos)})")
    st.caption("Média do período em cada ponto e a maior diferença instantânea entre eles. Diferenças maiores perto "
               "da superfície podem vir de pequenas variações na profundidade de instalação dos sensores ou na "
               "espessura local do revestimento.")
    cp = A.comparacao_pontos(P)
    st.dataframe(cp.style.format({c: "{:.2f}" for c in cp.columns if c != "Profundidade (cm)"} |
                                 {"Profundidade (cm)": "{:g}"}, decimal=","), hide_index=True, use_container_width=True)

# ----------------------------------------------------------------------------
# 6) Dados
# ----------------------------------------------------------------------------
with abas[5]:
    st.subheader("Arquivos lidos")
    st.dataframe(lidos, hide_index=True, use_container_width=True,
                 column_config={"Início": st.column_config.DatetimeColumn(format="DD/MM/YYYY HH:mm"),
                                "Fim": st.column_config.DatetimeColumn(format="DD/MM/YYYY HH:mm")})
    st.markdown(f"Série unida: **{len(df_total)} leituras**, de {df_total['Data/hora'].min():%d/%m/%Y %H:%M} "
                f"a {df_total['Data/hora'].max():%d/%m/%Y %H:%M}.")
    d1, d2 = st.columns(2)
    d1.download_button("Baixar consolidado (.xlsx)", para_excel(df_total), "GBD_consolidado.xlsx",
                       "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    d2.download_button("Baixar consolidado (.csv)",
                       df_total.to_csv(index=False, sep=";", decimal=",", date_format="%d/%m/%Y %H:%M:%S")
                       .encode("utf-8-sig"), "GBD_consolidado.csv", "text/csv")
    with st.expander("Ver tabela"):
        st.dataframe(df_total, hide_index=True, use_container_width=True)

# ----------------------------------------------------------------------------
# 7) PCR: aplicação futura
# ----------------------------------------------------------------------------
with abas[6]:
    st.subheader("PCR em função da temperatura")
    st.warning("Aplicação futura, em desenvolvimento. Os campos abaixo ainda não executam cálculos.")
    st.markdown(
        "A proposta é usar o perfil térmico medido para obter o módulo de cada subcamada asfáltica e recalcular a "
        "capacidade de suporte da pista ao longo do dia, em vez de adotar um módulo fixo para o revestimento, "
        "como no FAARFIELD (1.379 MPa).\n\n"
        "1. **Perfil térmico:** temperatura horária em cada subcamada, a partir das medições ou dos modelos.\n"
        "2. **Módulo × temperatura:** MR(T) de cada mistura, por ensaio ou curva mestra.\n"
        "3. **Análise estrutural:** tensões e deformações por camadas elásticas para a frota.\n"
        "4. **PCR horário:** variação do PCR ao longo do dia e nos horários mais quentes.")
    with st.form("pcr"):
        c = st.columns(3)
        c[0].number_input("Espessura do revestimento (cm)", value=10.0, disabled=True)
        c[1].number_input("Espessura da base (cm)", value=25.0, disabled=True)
        c[2].number_input("CBR do subleito (%)", value=10.0, disabled=True)
        c = st.columns(3)
        c[0].selectbox("Modelo MR × T", ["MR = a · exp(−b·T)", "Curva mestra (sigmoidal)"], disabled=True)
        c[1].number_input("a (MPa)", value=20000.0, disabled=True)
        c[2].number_input("b (1/°C)", value=0.05, disabled=True)
        st.form_submit_button("Calcular PCR horário", disabled=True)

# ----------------------------------------------------------------------------
# 8) Método
# ----------------------------------------------------------------------------
with abas[7]:
    st.subheader("Como os números foram obtidos")
    st.markdown(
        f"As leituras são alinhadas a uma grade regular de {P['passo']} min; falhas de até 3 leituras são "
        "interpoladas. As médias por profundidade usam todos os pontos disponíveis.")
    st.markdown("**Difusividade pela onda térmica (meio semi-infinito)**")
    st.latex(r"A(z) = A_0\,e^{-z/d}, \qquad \varphi(z) = z/d, \qquad d = \sqrt{2\alpha/\omega}, \qquad "
             r"\alpha = \frac{\omega d^2}{2}")
    st.markdown("**Modelo de condução 1D**, resolvido por Crank-Nicolson (Δz = 2,5 mm, Δt = 20 s), com as "
                f"temperaturas medidas a {zl(z0)} e {zl(zb)} como contorno e α calibrado no período de treino:")
    st.latex(r"\frac{\partial T}{\partial t} = \alpha\,\frac{\partial^2 T}{\partial z^2}")
    st.markdown(
        "**Regressão linear (tipo BELLS):** termos em log(z) e interações com a temperatura de superfície, "
        "com a média do ar em 24 h e com a hora (seno e cosseno).\n\n"
        "**Rede neural:** perceptron multicamadas (32, 16), regularização α = 1, média de 2 inicializações. "
        "**Gradient boosting:** HistGradientBoosting do scikit-learn.\n\n"
        "Os resultados valem para o período e o clima registrados; não devem ser extrapolados para o período "
        "chuvoso sem novos dados.")
    st.caption("Código: termico/gbd.py (leitura dos .GBD), termico/analise.py (análises) e app.py (painel).")
