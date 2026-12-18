"""Leitura de arquivos GBD (Graphtec GL840 / GL240 / GL220 / GL820) a partir dos bytes do arquivo.

Valor físico = valor bruto (int16) x faixa / 20000.
Ex.: canal de temperatura na faixa "100degC" -> °C = bruto / 200.
Leituras 32767 / -32768 / -32767 (fora de faixa ou sensor aberto) ficam vazias.
"""
import re
import datetime as dt

import numpy as np
import pandas as pd

ESCALA_GBD = 20000.0


def _secoes(texto):
    secoes, atual = {}, None
    for linha in texto.splitlines():
        s = linha.strip()
        if not s:
            continue
        if s.startswith("$"):
            atual = s.lstrip("$")
            secoes.setdefault(atual, {})
            continue
        if "=" in s and atual is not None:
            k, v = s.split("=", 1)
            secoes[atual][k.strip()] = v.strip()
    return secoes


def ler_cabecalho(dados: bytes):
    inicio = dados[:4096].decode("latin-1", errors="replace")
    m = re.search(r"HeaderSiz[e]?\s*=\s*(\d+)", inicio)
    if not m:
        raise ValueError("não parece ser um arquivo GBD (campo HeaderSiz ausente)")
    tam_cab = int(m.group(1))
    texto = dados[:tam_cab].decode("latin-1", errors="replace").split("$EndHeader")[0]
    sec = _secoes(texto)
    d, tempo = sec.get("Data", {}), sec.get("Time", {})
    tipo = d.get("Type", "BigEndian, Short").lower()
    return {
        "tam_cab": tam_cab,
        "endian": "<" if "little" in tipo else ">",
        "float": "float" in tipo,
        "ordem": [c.strip() for c in d.get("Order", "").split(",") if c.strip()],
        "amostragem": d.get("Sample", ""),
        "n_registros": int(d.get("Counts", "0") or 0),
        "inicio": tempo.get("Start", ""),
        "amp": sec.get("Amp", {}),
        "anotacao": {k: v.strip('"').strip() for k, v in sec.get("Annotation", {}).items()},
    }


def _intervalo_segundos(txt):
    m = re.match(r"\s*([\d.]+)\s*(ms|s|sec|min|m|h|hr|hour)?\s*$", txt, re.I)
    if not m:
        raise ValueError(f"intervalo de amostragem não reconhecido: {txt!r}")
    u = (m.group(2) or "s").lower()
    return float(m.group(1)) * {"ms": 1e-3, "s": 1, "sec": 1, "min": 60, "m": 60,
                                "h": 3600, "hr": 3600, "hour": 3600}[u]


def _data_hora(txt):
    txt = txt.replace(",", " ").strip()
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y/%m/%d %H:%M:%S", "%Y-%m-%d %H:%M:%S.%f"):
        try:
            return dt.datetime.strptime(txt, fmt)
        except ValueError:
            pass
    raise ValueError(f"data/hora inicial não reconhecida: {txt!r}")


def _fator(linha_amp):
    campos = [c.strip() for c in linha_amp.split(",")]
    if len(campos) < 3 or campos[0].upper() in ("NC", "OFF", ""):
        return None, ""
    if campos[1].upper().startswith("TEMP") and len(campos) >= 6:
        m = re.match(r"([\d.]+)\s*deg([CFK])", campos[5], re.I)
        if m:
            return float(m.group(1)) / ESCALA_GBD, "°" + m.group(2).upper()
    m = re.match(r"([\d.]+)\s*(mV|V|kV)", campos[2], re.I)
    if m:
        return float(m.group(1)) * {"mv": 1e-3, "v": 1.0, "kv": 1e3}[m.group(2).lower()] / ESCALA_GBD, "V"
    return 1.0, ""


def ler_gbd(dados: bytes, nome="arquivo.GBD"):
    """Devolve (DataFrame com 'Data/hora' + um canal por coluna, lista de avisos)."""
    cab = ler_cabecalho(dados)
    corpo = dados[cab["tam_cab"]:]
    avisos = []
    if corpo.count(b"\xef\xbf\xbd") > 20:
        raise ValueError(f"{nome}: arquivo danificado (bytes trocados ao ser copiado como texto). "
                         "Envie o .GBD original compactado em .zip.")
    ordem = cab["ordem"]
    analogicos = [c for c in ordem if re.fullmatch(r"CH\d+", c, re.I)]
    n, tv = cab["n_registros"], (4 if cab["float"] else 2)
    colunas = ordem if (n and len(corpo) >= n * len(ordem) * tv) else analogicos
    tam_reg = len(colunas) * tv
    if n == 0 or len(corpo) < n * tam_reg:
        lidos = len(corpo) // tam_reg
        if n:
            avisos.append(f"{nome}: esperados {n} registros, lidos {lidos}.")
        n = lidos
    tipo = cab["endian"] + ("f4" if cab["float"] else "i2")
    bruto = np.frombuffer(corpo[: n * tam_reg], dtype=tipo).reshape(n, len(colunas))

    t0 = _data_hora(cab["inicio"])
    passo = _intervalo_segundos(cab["amostragem"])
    df = pd.DataFrame({"Data/hora": pd.to_datetime(t0) + pd.to_timedelta(np.arange(n) * passo, unit="s")})
    for j, c in enumerate(colunas):
        if c not in cab["amp"] or not re.fullmatch(r"CH\d+", c, re.I):
            continue                      # alarmes, lógica e pulso não entram na análise
        fat, uni = _fator(cab["amp"][c])
        if fat is None:
            continue
        v = bruto[:, j].astype(float)
        if not cab["float"]:
            v[np.isin(bruto[:, j], [32767, -32768, -32767])] = np.nan
        rot = cab["anotacao"].get(c, "")
        nome_col = f"{c} {rot}".strip() + (f" ({uni})" if uni else "")
        df[nome_col] = np.round(v * fat, 4)
    return df, avisos
