"""Leitura dos arquivos enviados: .zip (com .GBD, .csv ou .xlsx dentro), .GBD, .csv e .xlsx.

Tudo é unido em uma tabela única ('Data/hora' + canais), em ordem cronológica e sem leituras repetidas.
"""
import io
import os
import re
import zipfile

import pandas as pd

from .gbd import ler_gbd


def _datas(serie):
    """Datas em ISO (2026-12-03 14:24) ou no padrão brasileiro (03/12/2026 14:24)."""
    if pd.api.types.is_datetime64_any_dtype(serie):
        return serie
    txt = serie.astype(str).str.strip()
    iso = txt.str.match(r"^\d{4}-").mean() > 0.5
    return pd.to_datetime(txt, format="ISO8601" if iso else None, dayfirst=not iso, errors="coerce")


def _ler_csv(dados: bytes):
    txt = dados.decode("utf-8-sig", errors="replace")
    primeira = txt.splitlines()[0] if txt else ""
    if primeira.count(";") >= primeira.count(","):
        df = pd.read_csv(io.StringIO(txt), sep=";", decimal=",")
    else:
        df = pd.read_csv(io.StringIO(txt), sep=",", decimal=".")
    col_t = df.columns[0]
    df[col_t] = _datas(df[col_t])
    return df.rename(columns={col_t: "Data/hora"}).dropna(subset=["Data/hora"])


def _ler_xlsx(dados: bytes):
    xl = pd.ExcelFile(io.BytesIO(dados))
    aba = "Consolidado" if "Consolidado" in xl.sheet_names else xl.sheet_names[0]
    df = pd.read_excel(xl, sheet_name=aba)
    df = df.rename(columns={df.columns[0]: "Data/hora"})
    df["Data/hora"] = _datas(df["Data/hora"])
    return df.dropna(subset=["Data/hora"])


def _um_arquivo(nome, dados, tabelas, avisos, lidos):
    ext = os.path.splitext(nome)[1].lower()
    base = os.path.basename(nome)
    if base.startswith("._") or "__MACOSX" in nome:
        return
    if ext == ".zip":
        with zipfile.ZipFile(io.BytesIO(dados)) as z:
            for info in z.infolist():
                if not info.is_dir():
                    _um_arquivo(info.filename, z.read(info), tabelas, avisos, lidos)
        return
    try:
        if ext == ".gbd":
            df, av = ler_gbd(dados, base)
            avisos += av
        elif ext == ".csv":
            df = _ler_csv(dados)
        elif ext in (".xlsx", ".xls"):
            df = _ler_xlsx(dados)
        else:
            return
    except Exception as e:  # um arquivo ruim não derruba os demais
        avisos.append(f"{base}: não foi possível ler ({e}).")
        return
    df = df.drop(columns=[c for c in df.columns if re.match(r"(Alarm|AlarmOut|Arquivo de origem)", str(c))], errors="ignore")
    tabelas.append(df)
    lidos.append({"Arquivo": base, "Leituras": len(df),
                  "Início": df["Data/hora"].min(), "Fim": df["Data/hora"].max()})


def ler_arquivos(arquivos):
    """arquivos: lista de (nome, bytes). Devolve (DataFrame unido, avisos, tabela de arquivos lidos)."""
    tabelas, avisos, lidos = [], [], []
    for nome, dados in arquivos:
        _um_arquivo(nome, dados, tabelas, avisos, lidos)
    if not tabelas:
        raise ValueError("Nenhum arquivo .GBD, .csv ou .xlsx foi encontrado.")
    df = pd.concat(tabelas, ignore_index=True)
    antes = len(df)
    df = df.drop_duplicates("Data/hora").sort_values("Data/hora").reset_index(drop=True)
    if antes > len(df):
        avisos.append(f"{antes - len(df)} leituras repetidas entre arquivos foram descartadas.")
    return df, avisos, pd.DataFrame(lidos).sort_values("Início")
