#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
gbd_para_csv.py  -  Conversor de arquivos GBD (Graphtec GL840 / GL240 / GL220 / GL820)
para CSV e Excel (.xlsx).

USO
  1) Dar dois cliques no arquivo: abre uma janela para escolher a pasta com os .GBD.
  2) Pelo terminal:
       python gbd_para_csv.py                      (abre a janela de escolha de pasta)
       python gbd_para_csv.py C:\\dados\\logger     (converte todos os .GBD da pasta)
       python gbd_para_csv.py arq1.GBD arq2.GBD    (converte arquivos específicos)
     Opções:
       --sep-ponto     CSV com separador "," e decimal "." (padrão: ";" e "," para Excel em português)
       --sem-xlsx      não gera o arquivo Excel consolidado
       --saida PASTA   pasta de saída (padrão: subpasta "convertidos" ao lado dos arquivos)

SAÍDA
  - Um CSV por arquivo GBD (mesmo nome, extensão .csv).
  - Um Excel "GBD_consolidado.xlsx" com:
      aba "Consolidado": todos os arquivos juntos, em ordem cronológica;
      uma aba por arquivo;
      aba "Info": cabeçalho resumido de cada arquivo.
    (O Excel exige o pacote openpyxl: pip install openpyxl. Sem ele, só os CSV são gerados.)

CONVERSÃO
  Valor físico = valor bruto (int16) x faixa / 20000
  Ex.: canal de temperatura na faixa "100degC" -> °C = bruto / 200.
  Canais de tensão (DC) usam a faixa em volts (ex.: "1V", "100mV").
  Leituras de 32767 / -32768 / -32767 (fora de faixa ou sensor aberto) ficam vazias.
"""

import os
import re
import sys
import csv
import glob
import struct
import datetime as dt

ESCALA_GBD = 20000.0


# ----------------------------------------------------------------------------
# Leitura do cabeçalho
# ----------------------------------------------------------------------------
def ler_cabecalho(caminho):
    with open(caminho, "rb") as f:
        inicio = f.read(4096).decode("latin-1", errors="replace")
    m = re.search(r"HeaderSiz[e]?\s*=\s*(\d+)", inicio)
    if not m:
        raise ValueError("não parece ser um arquivo GBD (campo HeaderSiz ausente)")
    tam_cab = int(m.group(1))
    with open(caminho, "rb") as f:
        texto = f.read(tam_cab).decode("latin-1", errors="replace")
    texto = texto.split("$EndHeader")[0]

    secoes = {}
    atual = None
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

    dados = secoes.get("Data", {})
    tempo = secoes.get("Time", {})
    amp = secoes.get("Amp", {})
    anot = secoes.get("Annotation", {})
    escala = secoes.get("Scale", {})

    tipo = dados.get("Type", "BigEndian, Short").lower()
    endian = "<" if "little" in tipo else ">"
    if "float" in tipo:
        fmt_val, tam_val = "f", 4
    else:
        fmt_val, tam_val = "h", 2

    ordem = [c.strip() for c in dados.get("Order", "").split(",") if c.strip()]
    return {
        "arquivo": caminho,
        "tam_cab": tam_cab,
        "modelo": secoes.get("Common", {}).get("Model", "").strip('"'),
        "endian": endian,
        "fmt_val": fmt_val,
        "tam_val": tam_val,
        "ordem": ordem,
        "amostragem": dados.get("Sample", ""),
        "n_registros": int(dados.get("Counts", "0") or 0),
        "inicio": tempo.get("Start", ""),
        "fim": tempo.get("Stop", ""),
        "amp": amp,
        "anotacao": {k: v.strip('"').strip() for k, v in anot.items()},
        "escala": escala,
    }


def intervalo_segundos(txt):
    m = re.match(r"\s*([\d.]+)\s*(ms|s|sec|min|m|h|hr|hour)?\s*$", txt, re.I)
    if not m:
        raise ValueError(f"intervalo de amostragem não reconhecido: {txt!r}")
    v = float(m.group(1))
    u = (m.group(2) or "s").lower()
    return v * {"ms": 1e-3, "s": 1, "sec": 1, "min": 60, "m": 60,
                "h": 3600, "hr": 3600, "hour": 3600}[u]


def ler_data_hora(txt):
    txt = txt.replace(",", " ").strip()
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y/%m/%d %H:%M:%S", "%Y-%m-%d %H:%M:%S.%f"):
        try:
            return dt.datetime.strptime(txt, fmt)
        except ValueError:
            pass
    raise ValueError(f"data/hora inicial não reconhecida: {txt!r}")


def faixa_para_fator(linha_amp):
    """Retorna (fator, unidade) a partir da linha da seção $Amp."""
    campos = [c.strip() for c in linha_amp.split(",")]
    if len(campos) < 3 or campos[0].upper() in ("NC", "OFF", ""):
        return None, ""
    entrada = campos[1].upper()
    if entrada.startswith("TEMP") and len(campos) >= 6:
        m = re.match(r"([\d.]+)\s*deg([CFK])", campos[5], re.I)
        if m:
            return float(m.group(1)) / ESCALA_GBD, "°" + m.group(2).upper()
    m = re.match(r"([\d.]+)\s*(mV|V|kV)", campos[2], re.I)
    if m:
        mult = {"mv": 1e-3, "v": 1.0, "kv": 1e3}[m.group(2).lower()]
        return float(m.group(1)) * mult / ESCALA_GBD, "V"
    return 1.0, "bruto"


# ----------------------------------------------------------------------------
# Leitura dos dados
# ----------------------------------------------------------------------------
def ler_gbd(caminho):
    cab = ler_cabecalho(caminho)
    with open(caminho, "rb") as f:
        f.seek(cab["tam_cab"])
        corpo = f.read()

    avisos = []
    if corpo.count(b"\xef\xbf\xbd") > 20:
        avisos.append("ARQUIVO DANIFICADO: contém sequências EF BF BD (bytes trocados ao ser "
                      "copiado como texto). Os valores convertidos NÃO são confiáveis.")

    ordem = cab["ordem"]
    analogicos = [c for c in ordem if re.fullmatch(r"CH\d+", c, re.I)]
    n = cab["n_registros"]
    tv = cab["tam_val"]

    # O GL840 grava só os canais analógicos; outros modelos podem gravar alarmes/lógica também.
    if n and len(corpo) >= n * len(ordem) * tv:
        colunas = ordem
    else:
        colunas = analogicos
    tam_reg = len(colunas) * tv
    if n == 0 or len(corpo) < n * tam_reg:
        n_lidos = len(corpo) // tam_reg
        if n:
            avisos.append(f"esperados {n} registros, lidos {n_lidos}.")
        n = n_lidos

    fatores, unidades = [], []
    for c in colunas:
        if c in cab["amp"]:
            fat, uni = faixa_para_fator(cab["amp"][c])
        else:
            fat, uni = None, ""          # alarmes, lógica, pulso: valor bruto
        fatores.append(fat)
        unidades.append(uni)
        lin_esc = cab["escala"].get(c, "")
        if lin_esc and not lin_esc.upper().startswith("OFF"):
            avisos.append(f"{c}: escala de engenharia (Scale) ativa no logger; "
                          "aplicada apenas a conversão pela faixa.")

    fmt = cab["endian"] + cab["fmt_val"] * len(colunas)
    t0 = ler_data_hora(cab["inicio"])
    dtseg = intervalo_segundos(cab["amostragem"])

    linhas = []
    for i in range(n):
        brutos = struct.unpack_from(fmt, corpo, i * tam_reg)
        vals = []
        for b, fat in zip(brutos, fatores):
            if fat is None:
                vals.append(b)
            elif cab["fmt_val"] == "h" and b in (32767, -32768, -32767):
                vals.append(None)
            else:
                vals.append(round(b * fat, 4))
        linhas.append((t0 + dt.timedelta(seconds=i * dtseg), vals))

    nomes = []
    for c, u in zip(colunas, unidades):
        rot = cab["anotacao"].get(c, "")
        nome = f"{c} {rot}".strip()
        nomes.append(f"{nome} ({u})" if u and u != "bruto" else nome)

    return cab, nomes, linhas, avisos


# ----------------------------------------------------------------------------
# Escrita
# ----------------------------------------------------------------------------
def escrever_csv(destino, nomes, linhas, sep=";", dec=","):
    with open(destino, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f, delimiter=sep)
        w.writerow(["Data/hora"] + nomes)
        for t, vals in linhas:
            lin = [t.strftime("%d/%m/%Y %H:%M:%S")]
            for v in vals:
                if v is None:
                    lin.append("")
                elif isinstance(v, float):
                    lin.append(f"{v:.2f}".replace(".", dec))
                else:
                    lin.append(str(v))
            w.writerow(lin)


def nome_aba(base, usados):
    nome = re.sub(r"[\[\]\*\?/\\:]", "_", base)[:31]
    k = 2
    orig = nome
    while nome in usados:
        suf = f"_{k}"
        nome = orig[:31 - len(suf)] + suf
        k += 1
    usados.add(nome)
    return nome


def escrever_xlsx(destino, resultados):
    try:
        from openpyxl import Workbook
        from openpyxl.styles import Font, Alignment
        from openpyxl.utils import get_column_letter
    except ImportError:
        print("  (openpyxl não instalado: Excel não gerado. Instale com: pip install openpyxl)")
        return False

    wb = Workbook()
    usados = set()
    negrito = Font(bold=True)

    def preencher(ws, nomes, linhas, extra_nome=None, extra=None):
        cab = ["Data/hora"] + nomes + ([extra_nome] if extra_nome else [])
        ws.append(cab)
        for i, (t, vals) in enumerate(linhas):
            ws.append([t] + list(vals) + ([extra[i]] if extra_nome else []))
        for c in ws[1]:
            c.font = negrito
            c.alignment = Alignment(wrap_text=True, vertical="top")
        for lin in ws.iter_rows(min_row=2, max_col=1):
            lin[0].number_format = "dd/mm/yyyy hh:mm:ss"
        for lin in ws.iter_rows(min_row=2, min_col=2, max_col=len(nomes) + 1):
            for c in lin:
                if isinstance(c.value, float):
                    c.number_format = "0.00"
        ws.column_dimensions["A"].width = 20
        for j in range(2, len(cab) + 1):
            ws.column_dimensions[get_column_letter(j)].width = 13
        ws.freeze_panes = "B2"

    # Consolidado (só faz sentido se os canais forem os mesmos)
    ws = wb.active
    ws.title = nome_aba("Consolidado", usados)
    nomes_ref = resultados[0][2]
    if all(r[2] == nomes_ref for r in resultados):
        todas = []
        for arq, cab, nomes, linhas, av in resultados:
            base = os.path.basename(arq)
            todas += [(t, v, base) for t, v in linhas]
        todas.sort(key=lambda x: x[0])
        preencher(ws, nomes_ref, [(t, v) for t, v, _ in todas],
                  "Arquivo de origem", [b for _, _, b in todas])
    else:
        ws.append(["Os arquivos têm canais diferentes; ver as abas individuais."])

    for arq, cab, nomes, linhas, av in resultados:
        base = os.path.splitext(os.path.basename(arq))[0]
        preencher(wb.create_sheet(nome_aba(base, usados)), nomes, linhas)

    wi = wb.create_sheet(nome_aba("Info", usados))
    wi.append(["Arquivo", "Modelo", "Início", "Fim", "Amostragem", "Registros", "Avisos"])
    for c in wi[1]:
        c.font = negrito
    for arq, cab, nomes, linhas, av in resultados:
        wi.append([os.path.basename(arq), cab["modelo"], cab["inicio"], cab["fim"],
                   cab["amostragem"], len(linhas), " | ".join(av)])
    for col, w in zip("ABCDEFG", (40, 10, 22, 22, 12, 10, 80)):
        wi.column_dimensions[col].width = w

    wb.save(destino)
    return True


# ----------------------------------------------------------------------------
# Programa principal
# ----------------------------------------------------------------------------
def escolher_pasta():
    try:
        import tkinter as tk
        from tkinter import filedialog
        raiz = tk.Tk()
        raiz.withdraw()
        pasta = filedialog.askdirectory(title="Escolha a pasta com os arquivos .GBD")
        raiz.destroy()
        return pasta
    except Exception:
        return input("Pasta com os arquivos .GBD: ").strip().strip('"')


def main(argv):
    sep, dec = ";", ","
    gerar_xlsx = True
    saida = None
    entradas = []
    it = iter(argv)
    for a in it:
        if a == "--sep-ponto":
            sep, dec = ",", "."
        elif a == "--sem-xlsx":
            gerar_xlsx = False
        elif a == "--saida":
            saida = next(it, None)
        else:
            entradas.append(a)

    interativo = not entradas
    if interativo:
        p = escolher_pasta()
        if not p:
            print("Nenhuma pasta escolhida.")
            return 1
        entradas = [p]

    arquivos = []
    for e in entradas:
        if os.path.isdir(e):
            arquivos += [f for f in glob.glob(os.path.join(e, "*")) if f.lower().endswith(".gbd")]
        elif os.path.isfile(e):
            arquivos.append(e)
        else:
            print(f"Não encontrado: {e}")
    arquivos = sorted(set(arquivos))
    if not arquivos:
        print("Nenhum arquivo .GBD encontrado.")
        return 1

    if saida is None:
        saida = os.path.join(os.path.dirname(os.path.abspath(arquivos[0])), "convertidos")
    os.makedirs(saida, exist_ok=True)

    resultados = []
    for arq in arquivos:
        print(f"Lendo {os.path.basename(arq)} ...")
        try:
            cab, nomes, linhas, avisos = ler_gbd(arq)
        except Exception as ex:
            print(f"  ERRO: {ex}")
            continue
        for a in avisos:
            print(f"  AVISO: {a}")
        destino = os.path.join(saida, os.path.splitext(os.path.basename(arq))[0] + ".csv")
        escrever_csv(destino, nomes, linhas, sep, dec)
        print(f"  {len(linhas)} registros -> {destino}")
        resultados.append((arq, cab, nomes, linhas, avisos))

    if resultados and gerar_xlsx:
        destino = os.path.join(saida, "GBD_consolidado.xlsx")
        if escrever_xlsx(destino, resultados):
            print(f"Excel consolidado -> {destino}")

    print("Concluído.")
    if interativo:
        input("Pressione Enter para fechar.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
