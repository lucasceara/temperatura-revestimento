# Temperaturas no revestimento asfáltico

Painel em Streamlit para os dados do datalogger Graphtec GL840. O usuário envia o **.zip com os arquivos .GBD**
e o painel converte, une as campanhas e recalcula todas as análises.

## O que o painel faz

- Lê `.zip` (com `.GBD`, `.csv` ou `.xlsx` dentro, inclusive em subpastas), `.GBD` soltos, os `.csv` do conversor
  e o `GBD_consolidado.xlsx`; une tudo em ordem cronológica e descarta leituras repetidas.
- Opção de somar o envio aos dados já carregados no painel (para acrescentar uma nova campanha).
- Indicadores, série completa, perfil diário, mapa de calor (RdBu), amortecimento e atraso da onda térmica,
  difusividade térmica, comparação entre pontos.
- Modelos: regressão tipo BELLS, rede neural (MLP), gradient boosting e condução de calor 1D, com treino nos
  primeiros 2/3 do período e teste no restante.
- Download do consolidado em `.xlsx` e `.csv`.

## Convenção dos canais

A anotação de cada sensor no logger deve conter `C<ponto>-P<profundidade em cm>` (ex.: `BREJ-C1-P2.5`) e a do
sensor do ar, `AIR` (ex.: `BREJ-AIR`). O número de pontos e de profundidades é detectado automaticamente
(mínimo de três profundidades).

## Estrutura

```
app.py                 painel (Streamlit)
termico/gbd.py         leitura dos arquivos .GBD
termico/entrada.py     leitura de .zip, .csv e .xlsx e união das campanhas
termico/analise.py     análises e modelos
dados/exemplo.csv.gz   dados já carregados (BREJ, 03 a 18/12/2026)
scripts/               conversor offline (gbd_para_csv.py) e notebook do Colab
```

## Publicar no Streamlit Community Cloud

1. Crie um repositório no GitHub e envie estes arquivos (mantendo as pastas).
2. Acesse https://share.streamlit.io, entre com a conta do GitHub e clique em **Create app**.
3. Escolha o repositório, a branch `main` e o arquivo `app.py`. Em *Advanced settings*, selecione Python 3.12.
4. Clique em **Deploy**. O link gerado (`https://<nome>.streamlit.app`) abre sem login.

Os dados que aparecem ao abrir o painel são todos os arquivos da pasta `dados/` (`.zip`, `.GBD`, `.csv`, `.xlsx`
ou `.csv.gz`). Para deixar uma nova campanha fixa no painel, basta enviar o `.zip` dela para essa pasta no GitHub;
o Streamlit atualiza o app sozinho.

## Rodar localmente

```
pip install -r requirements.txt
streamlit run app.py
```
